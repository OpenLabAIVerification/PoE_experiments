"""Kernel-level panel sweep with the same op as the vLLM plugin (s2w_vllm/core.py): the linear layers of L real
Qwen3-32B layers (qkv, o, gate_up, down, merged as in vLLM), captured in one CUDA graph per variant, at M tokens:
plain (torch.mm on the whole matrix, as F.linear) vs the panel op in mode copy or s2w, panel size P MiB, sequential or
pipelined (suffix p). Back to back at the cap: per (variant, M) >= WARM s of replays, then >= MEAS s timed (CUDA
events per replay); rounds interleave the variants.

  S2W_DECODER=standin|real python panel_sweep.py --out results/X.json --variants plain,copy@16,s2w@16,copy@16p,...
"""
import argparse
import glob
import json
import os
import statistics
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--first-layer", type=int, default=8)
ap.add_argument("--variants", default="plain,copy@16,s2w@16")
ap.add_argument("--ms", default="1,8,32,64,128,512,2048,8192")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--warm", type=float, default=0.5)
ap.add_argument("--meas", type=float, default=1.5)
args = ap.parse_args()

os.environ["S2W_MODE"] = "s2w"
from s2w_vllm import core  # noqa: E402

KEY = core.SESSION_KEY
REV = "9216db5781bf21249d130ec9da846c4624c16137"
dev = "cuda"
import pynvml  # noqa: E402
pynvml.nvmlInit()
H = pynvml.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
T0 = time.perf_counter()
SAMPLES = []


def nvml_loop():
    while True:
        SAMPLES.append((time.perf_counter() - T0, pynvml.nvmlDeviceGetClockInfo(H, pynvml.NVML_CLOCK_SM),
                        pynvml.nvmlDeviceGetPowerUsage(H) / 1e3))
        time.sleep(0.05)


threading.Thread(target=nvml_loop, daemon=True).start()

variants = []
for v in args.variants.split(","):
    if v == "plain":
        variants.append(("plain", 0, False))
    else:
        mode, rest = v.split("@")
        variants.append((mode, float(rest.rstrip("p")), rest.endswith("p")))
mibs = sorted({v[1] for v in variants if v[0] != "plain"})

from safetensors import safe_open  # noqa: E402
from placeholders import get as placeholder  # noqa: E402
snap = glob.glob(f"{placeholder('POE_MODEL_CACHE')}/models--Qwen--Qwen3-32B/snapshots/{REV}")[0]
index = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
fh = {}


def get(name):
    f = index[name]
    if f not in fh:
        fh[f] = safe_open(os.path.join(snap, f), framework="pt", device="cpu")
    return fh[f].get_tensor(name)


# size the scratch buffers once for the largest panel and two buffers (never reallocated after the first capture)
core.set_pipe(True)
mats = []   # (name, plain [N,K], encoded [N,K], matrix_id)
for li in range(args.first_layer, args.first_layer + args.layers):
    b = f"model.layers.{li}."
    for kind, parts in (("self_attn.qkv_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                        ("self_attn.o_proj", ["self_attn.o_proj"]), ("mlp.gate_up_proj", ["mlp.gate_proj", "mlp.up_proj"]),
                        ("mlp.down_proj", ["mlp.down_proj"])):
        w = torch.cat([get(b + x + ".weight") for x in parts], 0).to(dev).contiguous()
        e = w.clone()
        core.set_schedule(str(max(mibs)))
        mid = core.register(e, prefix=b + kind)          # mode s2w: encodes e in place
        mats.append((b + kind, w, e, mid))
torch.cuda.synchronize()
bufs0 = [x.data_ptr() for x in core._BUFS]
enc_changed = [float((e.view(torch.int64) != w.view(torch.int64)).double().mean()) for _, w, e, _ in mats]
print("weights", sum(m[1].numel() * 2 for m in mats) / 2 ** 30, "GiB per copy; words changed by encoding",
      min(enc_changed), max(enc_changed), "; decoder", core.dec.__file__, flush=True)


def make(variant, xs):
    mode = variant[0]
    if mode == "plain":
        def f():
            return [torch.mm(x, w.t()) for (nm, w, e, mid), x in zip(mats, xs)]       # as F.linear
        return f

    def f():
        return [torch.ops.s2wdemo.panel_linear(x, w if mode == "copy" else e, mid) for (nm, w, e, mid), x in zip(mats, xs)]
    return f


def name(v):
    return "plain" if v[0] == "plain" else f"{v[0]}@{v[1]:g}{'p' if v[2] else ''}"


ms = [int(x) for x in args.ms.split(",")]
res = {name(v): {} for v in variants}
check = {}
for M in ms:
    xs = [(torch.randn(M, w.shape[1], device=dev) * 0.5).bfloat16() for _, w, _, _ in mats]
    graphs, outs_by, pools = {}, {}, {}
    for v in variants:
        if v[0] != "plain":
            core.set_mode(v[0])
            core.set_schedule(str(v[1]))
            core.set_pipe(v[2])
        f = make(v, xs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = f()
        g.replay()
        torch.cuda.synchronize()
        graphs[v], outs_by[v] = g, outs
    assert [x.data_ptr() for x in core._BUFS] == bufs0
    base = {}
    for v in variants:
        if v[0] == "plain":
            continue
        key = (v[1], v[2])
        if v[0] == "copy":
            check[f"M{M}_copy@{v[1]:g}{'p' if v[2] else ''}_eq_plain"] = all(torch.equal(a, b) for a, b in zip(outs_by[v], outs_by[variants[0]]))
            check[f"M{M}_copy@{v[1]:g}{'p' if v[2] else ''}_maxdiff_plain"] = max((a.float() - b.float()).abs().max().item() for a, b in zip(outs_by[v], outs_by[variants[0]]))
        base.setdefault(key, {})[v[0]] = outs_by[v]
    for key, d in base.items():
        if "copy" in d and "s2w" in d:
            check[f"M{M}_s2w_eq_copy@{key[0]:g}{'p' if key[1] else ''}"] = all(torch.equal(a, b) for a, b in zip(d["s2w"], d["copy"]))
    for r in range(args.rounds):
        order = variants[r % len(variants):] + variants[: r % len(variants)]
        for v in order:
            g = graphs[v]
            t_end = time.perf_counter() + args.warm
            while time.perf_counter() < t_end:
                g.replay()
                torch.cuda.synchronize()
            times = []
            ta = time.perf_counter()
            while True:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b))
                if time.perf_counter() - ta >= args.meas and len(times) >= 5:
                    break
            tb = time.perf_counter()
            sm = [x for x in SAMPLES if ta - T0 <= x[0] <= tb - T0]
            res[name(v)].setdefault(str(M), []).append(dict(median_ms=statistics.median(times), n=len(times),
                                                            min_ms=min(times), max_ms=max(times),
                                                            sm_mhz=statistics.median(x[1] for x in sm) if sm else None,
                                                            power_w=statistics.fmean(x[2] for x in sm) if sm else None))
    pm = statistics.median(x["median_ms"] for x in res["plain"][str(M)])
    line = [f"M={M:5d}", f"plain {pm:8.3f} ms"]
    for v in variants[1:]:
        t = statistics.median(x["median_ms"] for x in res[name(v)][str(M)])
        pw = statistics.median(x["power_w"] for x in res[name(v)][str(M)])
        line.append(f"{name(v)} {100 * (t / pm - 1):+6.1f}% ({pw:.0f} W)")
    print("  ".join(line), flush=True)
    del graphs, outs_by, xs
    torch.cuda.empty_cache()
out = dict(plugin=core.summary(), decoder=core.DECODER, decoder_file=os.path.abspath(core.dec.__file__), standin_copy=getattr(core.dec, "KIND", None),
           layers=list(range(args.first_layer, args.first_layer + args.layers)),
           gpu=pynvml.nvmlDeviceGetPciInfo(H).busId if isinstance(pynvml.nvmlDeviceGetPciInfo(H).busId, str) else pynvml.nvmlDeviceGetPciInfo(H).busId.decode(),
           power_limit_w=pynvml.nvmlDeviceGetPowerManagementLimit(H) / 1e3, args=vars(args), checks=check,
           words_changed_by_encoding=[min(enc_changed), max(enc_changed)], results=res,
           date_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           time="CUDA events around one graph replay (all linear layers of the given layers), back to back at the cap")
json.dump(out, open(args.out, "w"), indent=1)
print("checks", json.dumps(check))
