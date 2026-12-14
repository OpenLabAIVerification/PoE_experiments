"""Forward as a CUDA graph (gates inside), a challenge at a random time in it: pause latency, response time against
idle (warm: back to back; rested: after 1 s), forward cost of gates and cut GEMMs. python pause_graph.py OUT"""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import prover  # noqa: E402
import rowmeta  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
img = prover.Image(5527, prover.Keys(b"p" * 32, b"v" * 32), workspace_bytes=1558183936)
rng = np.random.default_rng(11)
ctl = img.pause_ctl(); c = ctl.numpy(); c[:] = 0
sA, _ = img.streams()
log = open(f"{out}/log.txt", "a")
def say(m):
    print(m, flush=True); log.write(m + "\n"); log.flush()

for i in range(5):
    img.idle_response_ms(b"w%d" % i)
warm = np.array([img.idle_response_ms(b"warm%d" % i)[0] for i in range(30)])
rested = []
for i in range(10):
    time.sleep(1.0)
    rested.append(img.idle_response_ms(b"rest%d" % i)[0])
rested = np.array(rested)
say(f"idle response: warm median {np.median(warm):.3f} ms (max {warm.max():.3f}); rested median {np.median(rested):.3f} "
    f"(max {rested.max():.3f})")
res = dict(warm=warm.tolist(), rested=rested.tolist(), configs=[])

def capture(n, pieces, gates, fine):
    slots = torch.from_numpy(rng.choice(img.nslots, n, replace=False).astype(np.int64)).cuda()
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.stream(sA):                       # warm-up outside the capture
        img.forward_proxy(slots, n, ctl=ctl if gates else None, pieces=pieces, fine=fine, layers=8)
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=sA):
        img.forward_proxy(slots, n, ctl=ctl if gates else None, pieces=pieces, fine=fine)
    torch.cuda.synchronize()
    return g, slots

def timed(g, reps=5):
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(sA):
            e0.record(); g.replay(); e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return float(np.median(ts))

configs = [(25, 1, False), (25, 1, True), (1024, 1, True), (1024, 4, True), (2048, 1, True), (2048, 8, True),
           (2048, 16, True), (8192, 32, True)]
for n, pieces, fine in configs:
    g0, _ = capture(n, 1, False, True); base = timed(g0); del g0
    gc, _ = capture(n, pieces, False, True); cut = timed(gc); del gc
    gg, _ = capture(n, pieces, True, fine); gated = timed(gg)
    rs, ps, frozen, skipped = [], [], [], 0
    for k in range(30):
        c[:] = 0
        torch.cuda.synchronize()
        ef = torch.cuda.Event()
        t_launch = time.perf_counter()
        with torch.cuda.stream(sA):
            gg.replay(); ef.record()
        t_trig = t_launch + float(rng.uniform(0.05, 0.9)) * gated / 1e3
        while time.perf_counter() < t_trig:
            pass
        t0 = time.perf_counter()
        c[0] = 1
        while c[1] == 0 and not ef.query():
            pass
        t_park = time.perf_counter()
        gid = int(c[1]) - 1
        if gid < 0:
            c[0] = 0; skipped += 1; torch.cuda.synchronize(); continue
        img.respond(b"g%d-%d-%d-%d" % (n, pieces, fine, k))
        t1 = time.perf_counter()
        frozen.append(int(c[1]) - 1 == gid)
        c[0] = 0
        torch.cuda.synchronize()
        rs.append(1e3 * (t1 - t0)); ps.append(1e3 * (t_park - t0))
    del gg
    rs, ps = np.array(rs), np.array(ps)
    cfg = dict(tokens=n, pieces=pieces, gates="per GEMM piece and KV write" if fine else "per layer", fwd_ms=base,
               fwd_cut_ms=cut, fwd_gated_ms=gated, response_ms=rs.tolist(), pause_ms=ps.tolist(), skipped=skipped,
               all_frozen=bool(all(frozen)))
    res["configs"].append(cfg)
    wm, rm = np.median(warm), np.median(rested)
    say(f"{n:5d} tokens, {pieces:2d} piece(s), gates {cfg['gates']}: forward {base:.2f} ms, cut +{100 * (cut / base - 1):.1f}%, "
        f"gated +{100 * (gated / base - 1):.1f}% in all; {len(rs)} challenges ({skipped} after the step ended): pause median "
        f"{np.median(ps) * 1e3:.0f} µs, p90 {np.percentile(ps, 90) * 1e3:.0f}, max {ps.max() * 1e3:.0f}; response median "
        f"{np.median(rs):.3f} ms = x{np.median(rs) / wm:.3f} warm / x{np.median(rs) / rm:.3f} rested idle, max "
        f"{rs.max():.3f} = x{rs.max() / wm:.3f} / x{rs.max() / rm:.3f}; frozen {all(frozen)}")
res["meta"] = rowmeta.meta(__file__, extra_files=rowmeta.src_files())
json.dump(res, open(f"{out}/results.json", "w"))
say("done")
