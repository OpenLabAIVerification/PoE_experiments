"""Challenge kernel: host replay of lanes vs the GPU checkpoints; speed over a large image of separate tensors."""
import os, sys, time, json
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import chal  # noqa: E402

mode = sys.argv[1]
torch.manual_seed(0)
if mode == "small":       # sanitizer-sized: 48 pages in 3 tensors of different sizes
    regions = [torch.randint(-2**31, 2**31 - 1, (n * chal.PAGE // 4,), dtype=torch.int32, device="cuda") for n in (20, 17, 11)]
    S, C = 20, 10
else:                      # large: GiB tensors until ~free - 3 GiB
    free = torch.cuda.mem_get_info()[0]
    regions, tot = [], 0
    target = int(sys.argv[2]) << 30 if len(sys.argv) > 2 else free - (3 << 30)
    while tot + (1 << 30) <= target:
        t = torch.empty(1 << 30, dtype=torch.uint8, device="cuda"); t.random_(); regions.append(t); tot += 1 << 30
    S, C = 600, 10
pt = torch.tensor([r.data_ptr() + i * chal.PAGE for r in regions for i in range(r.numel() * r.element_size() // chal.PAGE)],
                  dtype=torch.int64, device="cuda")
npages = pt.numel()
G = int(sys.argv[3]) if len(sys.argv) > 3 else 8
contig = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ch = chal.Challenge(pt, G=G, S=S, C=C, contig=contig)
n0, n1 = ch.run(b"nonce-1")
torch.cuda.synchronize()
ck = ch.ck.view(ch.nlanes, S // C).cpu().numpy().view(np.uint64)
ptl = pt.cpu().tolist()
# host replay of a few lanes, reading blocks from the GPU
def rb(p, b):
    addr = ptl[p] + b * 128
    for r in regions:
        base = r.data_ptr()
        if base <= addr < base + r.numel() * r.element_size():
            o = addr - base
            return r.view(torch.uint8)[o:o + 128].cpu().numpy().tobytes()
    raise KeyError(addr)
lanes = [0, 1, 7, 8, 4223] if mode == "small" else [0, 4223]
for L in lanes:
    want = chal.replay_lane(rb, npages, G, L, n0, n1, S, C, rounds=S if mode == "small" else 20, contig=contig)
    got = [int(v) for v in ck[L][:len(want)]]
    assert got == want, (L, got[:2], want[:2])
print(f"replay: lanes {lanes} match ({'all' if mode == 'small' else 20} rounds)")
if mode == "small":
    sys.exit(0)
res = {}
for m in (0, 1):
    ts = []
    for i in range(7):
        torch.cuda.synchronize(); time.sleep(0.01)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); ch.run(b"nonce-%d" % i, mode=m); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    med = sorted(ts)[len(ts) // 2]
    res[m] = med
    print(f"mode {m} ({'read-only' if m == 0 else 'full response'}): {npages} pages = {npages * 2 / 1024:.2f} GiB, G={G} contig={contig}: "
          f"median {med:.3f} ms, {ch.bytes_read() / med / 1e9:.1f} TB/s = {100 * ch.bytes_read() / med / 1e9 / 3.9:.1f}% of 3.9")
