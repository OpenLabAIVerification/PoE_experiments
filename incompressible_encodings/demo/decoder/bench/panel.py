"""Measurement 3 of README.md (panel pattern), GPU 07 only.

Matrix: Qwen3-32B layer-0 gate_proj and up_proj concatenated as vLLM merges them, gate_up [51200, 5120] BF16 (500 MiB),
from the safetensors in <POE_MODEL_CACHE> (revision 9216db57); encoded copy with encode_ (matrix_id 2001).
Panel: 1,600 rows (16,384,000 B = 15.6 MiB; 32 panels per matrix; a row count with 16-byte-aligned GEMM output rows).
x: [M, 5120] BF16 random; y = x @ W_panel^T [M, 1600] by torch.mm (cuBLAS) into a preallocated output.
Variants per M (one unit = n_M panel steps, panels rotating over the matrix, so every panel comes from HBM):
  plain_gemm    torch.mm on the plain panel (the unencoded model)
  dec_gemm      decode_rows(enc -> 16 MiB scratch) then torch.mm on the scratch      (the s2w pattern)
  copy_gemm     copy_rows(enc -> scratch) then torch.mm on the scratch                  (null decoder pattern)
  dec_only      decode_rows alone
  copy_only     copy_rows alone
  scratch_gemm  torch.mm on the (L2-resident) scratch alone (the GEMM half of dec_gemm in isolation)
Every unit is one CUDA graph. single: after >= 120 ms idle, the unit's graph bracketed by two one-block stamp kernels;
time = first stamp's end -> second stamp's start (globaltimer); ROUNDS interleaved rounds (all variants of all M in a
fresh random order). cap: the unit graph back to back for 3.5 s, first 1 s dropped, CAP_ROUNDS rounds; NVML 10 ms.
Usage: python bench/panel.py [rounds] [cap_rounds]"""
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
MID, SK = 2001, common.SESSION_KEY
PR = 1600
MS = {1: 96, 64: 96, 512: 64, 2048: 32, 8192: 8}          # M -> panels per unit (unit ~2 ms)

idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(SNAP, idx[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


t_start = time.time()
wp = torch.cat([get("model.layers.0.mlp.gate_proj.weight"), get("model.layers.0.mlp.up_proj.weight")], 0).cuda()
N, K = wp.shape
NP = N // PR
assert N % PR == 0 and wp.dtype == torch.bfloat16
enc = wp.clone()
s2w.encode_(enc, MID, SK)
scratch = torch.empty(PR * K, dtype=torch.bfloat16, device="cuda")
sw = scratch.view(PR, K)
sink = torch.zeros(64, dtype=torch.int64, device="cuda")
rec_st = torch.zeros(8, dtype=torch.int64, device="cuda")
B0 = s2w._base0(MID, SK)
sampler = common.Sampler()
torch.manual_seed(3)
xs = {m: (torch.randn(m, K, device="cuda") * 0.5).to(torch.bfloat16) for m in MS}
ys = {m: torch.empty(m, PR, dtype=torch.bfloat16, device="cuda") for m in MS}


def stamp(i):
    s2w._launch("read", sink.data_ptr(), sink.data_ptr() + 256, 0, 1, 4, B0, 0, rec=rec_st.data_ptr() + 32 * i,
                clk=True)


def graph(body):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        body()                                                   # warm-up outside capture (plans, cuBLAS handles)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        body()
    return g


# ---------------------------------------------------------------- correctness of the pattern (before timing)
checks = {}
for m in MS:
    p = 5
    s2w.decode_rows(enc, scratch, p * PR, PR, MID, SK)
    y1 = torch.mm(xs[m], sw.t())
    y0 = torch.mm(xs[m], wp[p * PR:(p + 1) * PR].t())
    torch.cuda.synchronize()
    checks[m] = dict(panel_equal=torch.equal(sw, wp[p * PR:(p + 1) * PR]), gemm_equal=torch.equal(y0, y1))
    print(f"M={m}: decoded panel == plain panel {checks[m]['panel_equal']}; mm on it == mm on plain "
          f"{checks[m]['gemm_equal']}", flush=True)
assert all(c["panel_equal"] for c in checks.values())


def body_of(kind, m, n, u, stamped):
    x, y = xs[m], ys[m]

    def body():
        if stamped:
            stamp(0)
        for i in range(n):
            p = (u * n + i) % NP
            r0 = p * PR
            if kind == "plain_gemm":
                torch.mm(x, wp[r0:r0 + PR].t(), out=y)
            elif kind in ("dec_gemm", "dec_only"):
                s2w.decode_rows(enc, scratch, r0, PR, MID, SK)
            elif kind in ("copy_gemm", "copy_only"):
                s2w.copy_rows(enc, scratch, r0, PR, MID, SK)
            if kind in ("dec_gemm", "copy_gemm", "scratch_gemm"):
                torch.mm(x, sw.t(), out=y)
        if stamped:
            stamp(1)
    return body


KINDS = ["plain_gemm", "dec_gemm", "copy_gemm", "dec_only", "copy_only", "scratch_gemm"]
vs = []
for m, n in MS.items():
    nu = NP // __import__("math").gcd(n, NP)                     # distinct units before the rotation repeats
    for kind in KINDS:
        single = [graph(body_of(kind, m, n, u, True)).replay for u in range(nu)]
        cap = [graph(body_of(kind, m, n, u, False)).replay for u in range(nu)]
        vs.append(H.Variant(f"{kind}_M{m}", single, PR * K * 2 * n,
                            dict(kind=kind, M=m, panels_per_unit=n, panel_rows=PR, stamped=True), rec=rec_st,
                            cap_units=cap))
for v in vs:
    for f in v.units + v.cap_units:
        f()
torch.cuda.synchronize()
print(f"setup done ({len(vs)} variants) {time.time() - t_start:.0f} s", flush=True)
H.single_rounds(torch, vs, ROUNDS, gap=0.12, sampler=sampler)
print(f"single done {time.time() - t_start:.0f} s", flush=True)
H.cap_rounds(torch, vs, CAP_ROUNDS, sampler, seconds=3.5, warm=1.0, idle_s=0.5)
print(f"cap done {time.time() - t_start:.0f} s", flush=True)
sampler.stop()

rows = {v.key: H.summarize(v) for v in vs}
per = {}
for v in vs:
    n = v.info["panels_per_unit"]
    sp = [x["span_ms"] * 1e3 / n for x in v.single]
    cp = []
    for c in v.cap:
        cp += [c["ms"][i] * 1e3 / n for i in c["steady"]]
    per[v.key] = dict(single_us=common.stats(sp), cap_us=common.stats(cp))
table = []
for m in MS:
    g = lambda k, c: per[f"{k}_M{m}"][f"{c}_us"]["median"]
    for c in ("single", "cap"):
        pg, dg, cg, do, co, sg = (g(k, c) for k in KINDS)
        table.append(dict(M=m, condition=c, plain_gemm_us=pg, dec_gemm_us=dg, copy_gemm_us=cg, dec_only_us=do,
                          copy_only_us=co, scratch_gemm_us=sg, dec_over_gemm=do / pg, dec_over_scratch_gemm=do / sg,
                          dec_gemm_over_plain=dg / pg, copy_gemm_over_plain=cg / pg,
                          decode_extra_over_copy_us=dg - cg, decode_extra_over_plain_us=dg - pg,
                          dec_rate_gbs=PR * K * 2 / do / 1e3))
print(f"{'M':>5s} {'cond':6s} {'plain':>8s} {'dec+mm':>8s} {'copy+mm':>8s} {'dec':>8s} {'copy':>8s} {'mm(scr)':>8s}  "
      f"{'dec/mm':>6s} {'(dec+mm)/mm':>11s} {'(copy+mm)/mm':>12s}   (us per 16 MiB panel)")
for r in table:
    print(f"{r['M']:5d} {r['condition']:6s} {r['plain_gemm_us']:8.2f} {r['dec_gemm_us']:8.2f} {r['copy_gemm_us']:8.2f} "
          f"{r['dec_only_us']:8.2f} {r['copy_only_us']:8.2f} {r['scratch_gemm_us']:8.2f}  {r['dec_over_gemm']:6.3f} "
          f"{r['dec_gemm_over_plain']:11.3f} {r['copy_gemm_over_plain']:12.3f}", flush=True)
caps = {v.key: dict(sm_mhz=rows[v.key]["cap"]["sm_mhz_nvml"], power_w=rows[v.key]["cap"]["power_from_energy_w"],
                    flag=rows[v.key]["cap"]["cap_flag"]) for v in vs}
for k in [f"{kk}_M{m}" for m in (1, 8192) for kk in ("plain_gemm", "dec_gemm", "dec_only")]:
    print(f"  cap NVML {k:18s} MHz {caps[k]['sm_mhz']} W {[round(w) for w in caps[k]['power_w'] if w]} "
          f"flag {[round(f, 2) for f in caps[k]['flag']]}")
common.write("panel.json", dict(meta=common.meta(__file__, notes=__doc__), checks=checks, table=table, per_panel=per,
                                cap_nvml=caps, variants=rows, rounds=ROUNDS, cap_rounds=CAP_ROUNDS,
                                plan_panel=s2w._plan(K // 4, PR, 2, 132), panels_per_unit=MS))
