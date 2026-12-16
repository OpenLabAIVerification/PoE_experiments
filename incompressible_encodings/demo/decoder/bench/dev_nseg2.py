"""Development: decode span vs segments per row, all distinct segment lengths, several panel sizes and K."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
torch = common.start(__file__)
import s2w
res = []
big = torch.randint(-2**15, 2**15, (64 * 2**20 // 2,), dtype=torch.int16, device="cuda")
out = torch.empty_like(big)
rec = torch.zeros(4, dtype=torch.int64, device="cuda")
b0 = s2w._base0(1, common.SESSION_KEY)
for K in (5120, 8192, 25600):
    for MB in (8, 16, 32):
        rows = (MB * 2**20) // (2 * K)
        spr = -(-(K // 4) // 128)
        segs = sorted(set(-(-spr // s) for s in range(1, spr + 1)))
        for nseg in segs:
            sp = []
            for _ in range(15):
                rec.copy_(torch.tensor([-1, 0, 0, 0], dtype=torch.int64))
                s2w._launch("decode", big.data_ptr(), out.data_ptr(), 0, rows, K // 4, b0, 0, rec=rec.data_ptr(), clk=True, nseg=nseg)
                torch.cuda.synchronize()
                r = rec.cpu().tolist(); sp.append((r[1] - r[0]) / 1e3)
            sp.sort()
            res.append(dict(K=K, MB=MB, rows=rows, spr=spr, nseg=nseg, seg_steps=-(-spr // nseg), span_us=sp[7], gbs=rows * 2 * K / sp[7] / 1e3))
            print(res[-1], flush=True)
json.dump(res, open(os.path.join(common.HERE, "logs", "dev_nseg2.json"), "w"))
