"""Timing vs relocation: part of the challenged space moved to the NVLink peer GPU or to pinned host memory.
Device 0 = the challenged GPU, device 1 = its NVLink peer. 88 GiB space, G=16 contiguous slices, S=600, C=1.
Honest: 41 trials -> median, p99 (max). Each cheat: 11 trials -> median and the share of trials above honest max."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import rowmeta  # noqa: E402
import chal
torch.cuda.set_device(0)
loc = [torch.empty(1 << 30, dtype=torch.uint8, device="cuda:0") for _ in range(88)]
for t in loc: t.random_()
assert chal.ext().enable_peer(1) == 0, "peer access"
peer = [torch.empty(1 << 30, dtype=torch.uint8, device="cuda:1") for _ in range(4)]
host = [torch.empty(1 << 30, dtype=torch.uint8).pin_memory() for _ in range(4)]
torch.cuda.synchronize()
base = [t.data_ptr() + i * chal.PAGE for t in loc for i in range(512)]
NP = len(base)

def table(kind, gib, spread):
    pt = list(base)
    if kind != "none":
        src = peer if kind == "peer" else host
        moved = [t.data_ptr() + i * chal.PAGE for t in src[:gib if gib >= 1 else 1] for i in range(512)][:int(gib * 512)]
        if spread:      # every k-th page of the whole space
            k = NP // len(moved)
            idx = [j * k for j in range(len(moved))]
        else:           # one contiguous run in the middle of the space
            idx = list(range(NP // 2, NP // 2 + len(moved)))
        for j, p in zip(idx, moved):
            pt[j] = p
    return torch.tensor(pt, dtype=torch.int64, device="cuda:0")

def trials(pt, n):
    ch = chal.Challenge(pt, G=16, S=600, C=1, contig=1)
    ts = []
    for i in range(n):
        torch.cuda.synchronize(); time.sleep(0.01)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); ch.run(b"r-%d" % i, 1); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    return sorted(ts)

res = {}
h = trials(table("none", 0, False), 41)
res["honest"] = dict(median=round(h[20], 4), max=round(h[-1], 4), min=round(h[0], 4))
print("honest", res["honest"], flush=True)
for kind in ("peer", "host"):
    for spread in (False, True):
        for gib in (0.5, 1, 2, 4):
            ts = trials(table(kind, gib, spread), 11)
            r = dict(median=round(ts[5], 4), over_honest_max=sum(t > h[-1] for t in ts) / len(ts),
                     slowdown_pct=round(100 * (ts[5] / h[20] - 1), 2))
            res[f"{kind}_{'spread' if spread else 'contig'}_{gib}"] = r
            print(kind, "spread" if spread else "contiguous", gib, "GiB:", r, flush=True)
res["meta"] = rowmeta.meta(__file__, extra_files=rowmeta.src_files())
json.dump(res, open(sys.argv[1], "w"), indent=1)
