"""cuBLAS kernel choice and rate for one panel GEMM at small M: rows n per panel, K = 5120, output contiguous or a
column slice of a wide output, torch's cublasLt (default) vs cublas backends. Panel L2-warm (the same panel every
time) or HBM (distinct panels of a 4 GiB matrix). CUDA graphs of 64 GEMMs, median of 15 replays."""
import json
import statistics
import sys

import torch
from torch.profiler import ProfilerActivity, profile

dev = "cuda"
K = 5120
W = (torch.randn(4 * 2 ** 30 // (2 * K), K, device=dev) * 0.02).bfloat16()
res = []


def timeit(f, reps=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    for _ in range(3):
        g.replay()
    t = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        t.append(a.elapsed_time(b))
    return statistics.median(t)


for lib in ("cublaslt", "cublas"):
    torch.backends.cuda.preferred_blas_library(lib)
    for M in (1, 8, 64):
        x = torch.randn(M, K, device=dev).bfloat16()
        for n in (1024, 1664, 2048, 3328, 4096, 8192, 16384, 51200):
            P = 64
            y = torch.empty(M, n * P, dtype=torch.bfloat16, device=dev)
            yc = torch.empty(M, n, dtype=torch.bfloat16, device=dev)
            panel = W[:n]

            def warm_slice():
                for i in range(P):
                    torch.mm(x, panel.t(), out=y[:, i * n:(i + 1) * n])

            def warm_contig():
                for i in range(P):
                    torch.mm(x, panel.t(), out=yc)
            npan = min(P, W.shape[0] // n)

            def hbm_slice():
                for i in range(npan):
                    torch.mm(x, W[i * n:(i + 1) * n].t(), out=y[:, i * n:(i + 1) * n])
            r = dict(lib=lib, M=M, rows=n, panel_mib=n * K * 2 / 2 ** 20)
            for nm, f, cnt in (("l2_warm_slice", warm_slice, P), ("l2_warm_contig", warm_contig, P), ("hbm_slice", hbm_slice, npan)):
                ms = timeit(f)
                r[nm + "_us"] = 1e3 * ms / cnt
                r[nm + "_gb_s"] = n * K * 2 * cnt / ms / 1e6
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                torch.mm(x, panel.t(), out=y[:, :n])
                torch.cuda.synchronize()
            r["kernels"] = sorted({e.name[:70] for e in prof.events() if e.device_type.name == "CUDA"})
            res.append(r)
            print(lib, M, n, f"{r['panel_mib']:.1f} MiB", {k: round(v, 1) for k, v in r.items() if k.endswith(("_us", "_gb_s"))}, r["kernels"], flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
