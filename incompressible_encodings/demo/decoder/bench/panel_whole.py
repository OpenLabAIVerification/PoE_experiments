"""Supplement to measurement 3: the unpanelled baseline. torch.mm on the whole plain gate_up [51200, 5120] (one cuBLAS
call per matrix, as vLLM runs it without s2w), same x as bench/panel.py, same harness and conditions (one CUDA graph
per unit, stamped single after >= 120 ms idle, ROUNDS interleaved rounds; cap 3.5 s back to back, first 1 s dropped,
CAP_ROUNDS rounds). Reported per 1,600-row panel (whole-matrix time / 32) to compare with results/panel.json.
Usage: python bench/panel_whole.py [rounds] [cap_rounds]"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "bench"))
import common  # noqa: E402

torch = common.start(__file__)
from safetensors import safe_open  # noqa: E402

import harness as H  # noqa: E402
import s2w  # noqa: E402

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CAP_ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SNAP = os.path.join(os.environ.get("POE_MODEL_CACHE") or sys.exit(
    "POE_MODEL_CACHE is not set. It must point to the Hugging Face hub cache with the model snapshots (e.g. "
    "~/.cache/huggingface/hub); see 'Placeholders' in the repository's README.md."),
    "models--Qwen--Qwen3-32B", "snapshots", "9216db5781bf21249d130ec9da846c4624c16137")
PR = 1600
MS = {1: 12, 64: 12, 512: 4, 2048: 1, 8192: 1}           # M -> whole-matrix GEMMs per unit
idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(SNAP, idx[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


t_start = time.time()
wp = torch.cat([get("model.layers.0.mlp.gate_proj.weight"), get("model.layers.0.mlp.up_proj.weight")], 0).cuda()
N, K = wp.shape
NP = N // PR
sink = torch.zeros(64, dtype=torch.int64, device="cuda")
rec_st = torch.zeros(8, dtype=torch.int64, device="cuda")
B0 = s2w._base0(1, common.SESSION_KEY)
sampler = common.Sampler()
torch.manual_seed(3)
xs = {m: (torch.randn(m, K, device="cuda") * 0.5).to(torch.bfloat16) for m in MS}   # same x as bench/panel.py
ys = {m: torch.empty(m, N, dtype=torch.bfloat16, device="cuda") for m in MS}


def stamp(i):
    s2w._launch("read", sink.data_ptr(), sink.data_ptr() + 256, 0, 1, 4, B0, 0, rec=rec_st.data_ptr() + 32 * i,
                clk=True)


def graph(body):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        body()
    return g


def body_of(m, n, stamped):
    def body():
        if stamped:
            stamp(0)
        for _ in range(n):
            torch.mm(xs[m], wp.t(), out=ys[m])
        if stamped:
            stamp(1)
    return body


vs = []
for m, n in MS.items():
    vs.append(H.Variant(f"whole_gemm_M{m}", [graph(body_of(m, n, True)).replay], N * K * 2 * n,
                        dict(kind="whole_gemm", M=m, gemms_per_unit=n, stamped=True), rec=rec_st,
                        cap_units=[graph(body_of(m, n, False)).replay]))
for v in vs:
    v.units[0]()
    v.cap_units[0]()
torch.cuda.synchronize()
print(f"setup done {time.time() - t_start:.0f} s", flush=True)
H.single_rounds(torch, vs, ROUNDS, gap=0.12, sampler=sampler)
H.cap_rounds(torch, vs, CAP_ROUNDS, sampler, seconds=3.5, warm=1.0, idle_s=0.5)
sampler.stop()
rows = {v.key: H.summarize(v) for v in vs}
per = {}
for v in vs:
    n = v.info["gemms_per_unit"] * NP
    sp = [x["span_ms"] * 1e3 / n for x in v.single]
    cp = []
    for c in v.cap:
        cp += [c["ms"][i] * 1e3 / n for i in c["steady"]]
    per[v.key] = dict(single_us=common.stats(sp), cap_us=common.stats(cp),
                      cap_sm_mhz=rows[v.key]["cap"]["sm_mhz_nvml"], cap_power_w=rows[v.key]["cap"]["power_from_energy_w"])
    s, c = per[v.key]["single_us"], per[v.key]["cap_us"]
    print(f"{v.key:18s} per panel: single {s['median']:7.2f} us [{s['min']:.2f}-{s['max']:.2f}]  cap {c['median']:7.2f} "
          f"[{c['p10']:.2f}-{c['p90']:.2f}]  whole-matrix rate single {N * K * 2 / (s['median'] * NP) / 1e3:.0f} GB/s  "
          f"cap MHz {per[v.key]['cap_sm_mhz']} W {[round(w) for w in per[v.key]['cap_power_w'] if w]}", flush=True)
common.write("panel_whole.json", dict(meta=common.meta(__file__, notes=__doc__), per_panel=per, variants=rows,
                                      rounds=ROUNDS, cap_rounds=CAP_ROUNDS, gemms_per_unit=MS))
