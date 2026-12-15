"""Panel GEMM into a column slice of the output: kernels launched (is there a copy?), bitwise vs F.linear, and the
time of the panel loop (stand-in copy) vs one F.linear, for a gate_up-shaped matrix with random bf16 weights."""
import json
import sys

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

torch.manual_seed(0)
dev = "cuda"
N, K = 51200, 5120
w = (torch.randn(N, K, device=dev) * 0.02).bfloat16()
rows = 1600
sc = torch.empty(rows * K, dtype=torch.bfloat16, device=dev)
res = {}


def panel(x):
    y = torch.empty(x.shape[0], N, dtype=x.dtype, device=dev)
    for r0 in range(0, N, rows):
        n = min(rows, N - r0)
        sc[: n * K].copy_(w[r0:r0 + n].reshape(-1))
        torch.mm(x, sc[: n * K].view(n, K).t(), out=y[:, r0:r0 + n])
    return y


for M in (1, 8, 64, 512, 2048, 8192):
    x = torch.randn(M, K, device=dev).bfloat16()
    ref = F.linear(x, w)
    y = panel(x)
    torch.cuda.synchronize()
    eq = torch.equal(ref, y)
    md = (ref.float() - y.float()).abs().max().item()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        panel(x)
        torch.cuda.synchronize()
    kn = {}
    for e in prof.events():
        if e.device_type.name == "CUDA":
            kn[e.name[:90]] = kn.get(e.name[:90], 0) + 1
    # timing: CUDA graphs of both (no host overhead), 20 replays
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        F.linear(x, w); panel(x)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g1):
        o1 = F.linear(x, w)
    with torch.cuda.graph(g2):
        o2 = panel(x)
    t = {}
    for nm, g in (("linear", g1), ("panel", g2), ("linear2", g1), ("panel2", g2)):
        g.replay(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):
            g.replay()
        b.record(); torch.cuda.synchronize()
        t[nm] = a.elapsed_time(b) / 20
    res[M] = dict(bitwise_equal_to_linear=eq, max_abs_diff=md, kernels=kn, ms=t)
    print(M, eq, md, {k: round(v, 4) for k, v in t.items()}, kn, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
