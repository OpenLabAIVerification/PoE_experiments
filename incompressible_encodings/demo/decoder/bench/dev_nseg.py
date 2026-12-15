"""Development: decode span of a 16 MiB L2-resident panel vs the number of segments per row (K = 5120 and 25600)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
torch = common.start(__file__)
import s2w
for K in (5120, 8192, 25600):
    rb = 2 * K; rows = (16 * 2**20) // rb
    src = torch.randint(-2**15, 2**15, (rows, K), dtype=torch.int16, device="cuda")
    s2w.encode_(src, 1, common.SESSION_KEY)
    out = torch.empty_like(src)
    rec = torch.zeros(4, dtype=torch.int64, device="cuda")
    b0 = s2w._base0(1, common.SESSION_KEY)
    steps = -(-(K // 4) // 128)
    auto = s2w._plan(K // 4, rows, 2, 132)
    for nseg in sorted(set([1, 2, 3, 4, 5, 8, 10, steps])):
        if nseg > steps: continue
        sp = []
        for _ in range(30):
            rec.copy_(torch.tensor([-1, 0, 0, 0], dtype=torch.int64))
            s2w._launch("decode", src.data_ptr(), out.data_ptr(), 0, rows, K // 4, b0, 0, rec=rec.data_ptr(), clk=True, nseg=nseg)
            torch.cuda.synchronize()
            r = rec.cpu().tolist(); sp.append(((r[1] - r[0]) / 1e3, r[2] / r[3] * 1e3))
        sp.sort(); s, m = sp[15]
        print(f"K={K:5d} rows={rows:5d} steps/row={steps:3d} nseg={nseg:3d} tasks={rows*nseg:6d}: span {s:6.2f} us ({rows*rb/s/1e3:6.1f} GB/s at {m:.0f} MHz){'  <- auto' if nseg == auto[1] else ''}", flush=True)
