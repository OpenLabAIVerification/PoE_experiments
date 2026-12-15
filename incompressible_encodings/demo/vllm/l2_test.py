"""Does a decoded panel stay in L2? SM copy (int32 OR 0) of a 4 GiB source panel by panel into (a) one rotating
scratch of P MiB, (b) a full-size destination; GEMV (M=1) on (c) the same panel again and again (L2-warm), (d) panels
of a 4 GiB matrix (HBM); and the panel pattern (copy panel -> GEMV on it) vs plain GEMV over the whole 4 GiB.
CUDA graphs, CUDA events, median of 20 replays after warm-up."""
import json
import statistics
import sys

import torch

dev = "cuda"
K = 5120
TOT = 4 * 2 ** 30
N = TOT // (2 * K)
src = torch.randint(-2 ** 31, 2 ** 31 - 1, (N, K // 2), dtype=torch.int32, device=dev).view(torch.bfloat16)
dst = torch.empty_like(src)
x = torch.randn(1, K, device=dev).bfloat16()
res = {}


def timeit(f, reps=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    for _ in range(5):
        g.replay()
    t = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        t.append(a.elapsed_time(b))
    return statistics.median(t)


def cp(a, b):
    torch.bitwise_or(a.reshape(-1).view(torch.int32), 0, out=b.reshape(-1).view(torch.int32))


for mib in (4, 8, 16, 32):
    rows = mib * 2 ** 20 // (2 * K)
    npan = N // rows
    sc = torch.empty(rows, K, dtype=torch.bfloat16, device=dev)
    y = torch.empty(1, N, dtype=torch.bfloat16, device=dev)

    def a_():
        for i in range(npan):
            cp(src[i * rows:(i + 1) * rows], sc)

    def b_():
        for i in range(npan):
            cp(src[i * rows:(i + 1) * rows], dst[i * rows:(i + 1) * rows])

    def c_():
        for i in range(npan):
            torch.mm(x, sc.t(), out=y[:, i * rows:(i + 1) * rows])

    def d_():
        for i in range(npan):
            torch.mm(x, src[i * rows:(i + 1) * rows].t(), out=y[:, i * rows:(i + 1) * rows])

    def e_():
        for i in range(npan):
            cp(src[i * rows:(i + 1) * rows], sc)
            torch.mm(x, sc.t(), out=y[:, i * rows:(i + 1) * rows])

    def f_():
        torch.mm(x, src[: npan * rows].t(), out=y[:, : npan * rows])
    r = {}
    gb = npan * rows * K * 2 / 1e9
    for nm, f in (("copy_to_scratch", a_), ("copy_to_full", b_), ("gemv_l2_warm_panel", c_), ("gemv_hbm_panels", d_),
                  ("panel_pattern", e_), ("plain_gemv_whole", f_)):
        ms = timeit(f)
        r[nm] = dict(ms=ms, us_per_panel=1e3 * ms / npan, gb_s_of_panel_bytes=gb / ms * 1e3)
    res[mib] = r
    print(mib, "MiB", {k: f"{v['us_per_panel']:.2f} us/panel {v['gb_s_of_panel_bytes']:.0f} GB/s" for k, v in r.items()}, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
