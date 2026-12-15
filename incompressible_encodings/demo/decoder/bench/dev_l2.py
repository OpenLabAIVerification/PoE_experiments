"""Development check: L2-resident panel rates with launches replayed from a CUDA graph, and the kernels' own span."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
torch = common.start(__file__)
import s2w
K = 5120; rb = 2 * K
MB = float(sys.argv[1]) if len(sys.argv) > 1 else 16
rows = int(MB * 2**20) // rb
src = torch.randint(-2**15, 2**15, (rows, K), dtype=torch.int16, device="cuda")
s2w.encode_(src, 1, common.SESSION_KEY)
out = torch.empty_like(src)
rec = torch.zeros(4, dtype=torch.int64, device="cuda")
s = common.Sampler()
torch.cuda.synchronize()
for kind in ["decode", "copy", "read"]:
    b0 = s2w._base0(1, common.SESSION_KEY)
    def go(clk=False):
        s2w._launch(kind, src.data_ptr(), out.data_ptr(), 0, rows, K // 4, b0, 0, rec=rec.data_ptr() if clk else 0, clk=clk)
    go(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        with torch.cuda.graph(g, stream=st):
            for _ in range(200): go()
    torch.cuda.synchronize()
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter(); e0.record()
    for _ in range(20): g.replay()
    e1.record(); e1.synchronize(); t1 = time.perf_counter()
    us = e0.elapsed_time(e1) * 1e3 / 4000
    w = s.window(t0, t1)
    spans = []
    for _ in range(20):
        rec.copy_(torch.tensor([-1, 0, 0, 0], dtype=torch.int64)); go(True); torch.cuda.synchronize()
        r = rec.cpu().tolist(); spans.append(((r[1] - r[0]) / 1e3, r[2] / r[3] * 1e3))
    spans.sort()
    sp, mhz = spans[len(spans)//2]
    print(f"{kind:6s} {MB:.0f} MiB L2: graph {us:6.2f} us/launch = {rows*rb/us/1e3:7.1f} GB/s | span {sp:6.2f} us = {rows*rb/sp/1e3:7.1f} GB/s at {mhz:.0f} MHz | NVML {w['sm_mhz_median']:.0f} MHz {w['power_w_median']:.0f} W", flush=True)
s.stop()
