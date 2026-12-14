"""1 KiB-read challenge: GPU checkpoints equal the host replay; speed warm and right after big GEMMs, against chal.py's
128-byte lane chain on the same region.
  python chal_kb_test.py OUT [--small]   (--small: 64 MiB, 4 rounds, for compute-sanitizer)"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import chal, chal_kb  # noqa: E402

small = "--small" in sys.argv
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
P = chal.PAGE
if small:
    npages = 32
else:
    npages = ((torch.cuda.mem_get_info()[0] - (5 << 30)) // P) // 16 * 16
buf = torch.empty(npages * P, dtype=torch.uint8, device="cuda")
buf.view(torch.int64).random_()
pt = (buf.data_ptr() + torch.arange(npages, dtype=torch.int64, device="cuda") * P).contiguous()
S = 4 if small else 600
c128 = chal.Challenge(pt, G=16, S=S, C=1, contig=1)
ckb = chal_kb.ChallengeKB(pt, G=16, S=S, C=1, contig=1, share=c128)

# 1. replay
nonce = b"kb-replay"
n0, n1 = ckb.run(nonce, 1)
torch.cuda.synchronize()
ck = ckb.ck.view(4224, S).cpu().numpy().view(np.uint64)
host = buf.cpu().numpy() if small else None
def read_unit(page, unit):
    o = page * P + unit * 1024
    if host is not None:
        return host[o:o + 1024].tobytes()
    return buf[o:o + 1024].cpu().numpy().tobytes()
lanes = [0, 1, 17, 2047, 4223] if small else [0, 5, 4223]
rounds = S if small else 40
for L in lanes:
    want = chal_kb.replay_lane(read_unit, npages, 16, L, n0, n1, S, 1, rounds=rounds)
    assert [int(v) for v in ck[L][:rounds]] == want, f"lane {L} differs"
ckb.run(b"ro", 0)
torch.cuda.synchronize()
print(f"replay: {len(lanes)} lanes x {rounds} rounds equal to the host", flush=True)
if small:
    sys.exit(0)

# 2. speed: warm vs right after 0.5 s of 8,192 x 5,120 x 25,600 GEMMs
A = torch.randn(8192, 5120, dtype=torch.bfloat16, device="cuda")
W = torch.randn(25600, 5120, dtype=torch.bfloat16, device="cuda")
Cm = torch.empty(8192, 25600, dtype=torch.bfloat16, device="cuda")
def t_run(c, mode, tag):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); c.run(tag, mode); e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1)
res = []
print(f"region {npages * P / 2**30:.1f} GiB, {ckb.bytes_read() / 1e9:.2f} GB read per run", flush=True)
for name, c in (("128 B reads (chal.py)", c128), ("1 KiB reads (chal_kb.py)", ckb)) * 2:
    for mode in (0, 1):
        for i in range(5):
            t_run(c, mode, b"w%d" % i)
        warm = [t_run(c, mode, b"warm%d" % i) for i in range(20)]
        after = []
        for k in range(8):
            for i in range(3):
                t_run(c, mode, b"x%d" % i)
            t_end = time.time() + 0.5
            while time.time() < t_end:
                for _ in range(8):
                    torch.mm(A, W.t(), out=Cm)
                torch.cuda.synchronize()
            after.append(t_run(c, mode, b"a%d" % k))
        w, a = np.median(warm), np.median(after)
        res.append(dict(name=name, mode=mode, warm=warm, after=after))
        print(f"{name}, {'read-only reference' if mode == 0 else 'full chain'}: warm {w:.3f} ms "
              f"({c.bytes_read() / w / 1e9 / 3.9:.1%} of 3.9 TB/s), right after the GEMMs {a:.3f} ms "
              f"(x{a / w:.3f}, max x{max(after) / w:.3f})", flush=True)
json.dump(res, open(f"{out}/results.json", "w"))
