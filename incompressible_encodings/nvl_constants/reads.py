"""Items 4 and 7: HBM reads and L2 reads.

  python reads.py hbm   80 GiB region (filled with mix64 words):
                        bulk, every byte once: the whole 80 GiB per launch (~23 ms) and an 8 GiB slice at a random
                        offset (~2 ms); independent random reads of 128 B and 1 KiB units (k_rand, OPK 0) over the
                        80 GiB and over a 32 GiB prefix (below the ~64 GiB translation reach seen on 13 Dec);
                        dependent-load latency (one-thread pointer chase) over 80 GiB and 4 GiB.
  python reads.py l2    random 128 B reads over regions of 4-128 MiB (README.md: 8, 16, 32, 48 MiB, plus context) and
                        over 4 GiB (HBM reference, same run); pointer-chase latency in 16 MiB and 4 GiB.
Single launches after a 100 ms gap (15 rounds, all variants interleaved) and back to back for 3 s (first 1 s dropped),
2 rounds interleaved. Rates in bytes read per kernel time (CUDA events); % of the advertised 3.9 TB/s.
"""
import random
import sys
import time

import numpy as np

import nvc

GAP, EGAP, ROUNDS, CAP_S, CAP_ROUNDS, TARGET_MS = 0.1, 0.025, 15, 3.0, 2, 2.0
if "--quick" in sys.argv:
    ROUNDS, CAP_S, CAP_ROUNDS = 3, 1.5, 1
GiB, MiB = nvc.GiB, nvc.MiB


def rand_variant(E, torch, key, base, region_bytes, U, out, info, seeds):
    nunits = region_bytes // U
    blocks = E.grid_threads(0, U, 0) // 256
    nth = blocks * 256
    clk = torch.zeros(blocks * 4, dtype=torch.int64, device="cuda")
    E.rand_read(U, 0, base, nunits, 64, 0, 1, 0, 0, out.data_ptr(), 0, 0)
    ms = sorted(nvc.one(lambda _i: E.rand_read(U, 0, base, nunits, 64, 0, 2 + j, 0, 0, out.data_ptr(), clk.data_ptr(), 0),
                        0.01, clk)[0] for j in range(3))[1]
    iters = max(1, int(round(64 * TARGET_MS / ms)))

    def launch(cp):
        seeds[0] += 1
        E.rand_read(U, 0, base, nunits, iters, 0, seeds[0], 0, 0, out.data_ptr(), cp, 0)
    work = nth * iters * 64
    print(f"{key:16s} U={U} region {region_bytes / GiB:.4f} GiB, iters {iters}, calib {ms:.3f} ms "
          f"({nth * 64 * 64 / ms / 1e6:.0f} GB/s)", flush=True)
    return nvc.V(key, launch, work, blocks, dict(info, unit_bytes=U, region_bytes=region_bytes, iters=iters,
                                                  threads=nth, bytes_per_launch=work), est_ms=TARGET_MS)


def chase_ns(E, torch, region, region_bytes, n_nodes, steps, reps, seed, warm, flush):
    """Dependent loads: one thread follows a random cycle through n_nodes 128 B-aligned slots of the region.
    warm=False (HBM latency): L2 flushed (256 MiB written) before each rep, and each rep walks its own part of the cycle
    (no node visited twice). warm=True (L2 latency): one full lap first, then reps over the warm cycle."""
    g = np.random.default_rng(seed)
    slots = region_bytes // 128
    pos = np.unique(g.integers(0, slots, size=int(n_nodes * 1.3)))[:n_nodes]
    g.shuffle(pos)
    idx = torch.from_numpy(pos * 16).cuda()                       # u64 index of each node
    region.view(torch.int64)[idx] = torch.roll(idx, -1)
    torch.cuda.synchronize()
    out = torch.zeros(3, dtype=torch.int64, device="cuda")
    n = len(pos)
    assert warm or reps * steps <= n, "cold chase needs disjoint segments"
    if warm:
        E.chase(0, region.data_ptr(), int(idx[0].item()), n, out.data_ptr())
    ns, cyc = [], []
    for r in range(reps):
        if not warm:
            flush.add_(1)
        torch.cuda.synchronize()
        time.sleep(GAP)
        start = int(idx[(r * steps) % n].item())
        E.chase(0, region.data_ptr(), start, steps, out.data_ptr())
        torch.cuda.synchronize()
        cyc.append(int(out[1].item()) / steps)
        ns.append(int(out[2].item()) / steps)
    return dict(nodes=n, steps=steps, reps=reps, warm=warm, region_bytes=region_bytes, ns_per_load=nvc.stats(ns),
                cycles_per_load=nvc.stats(cyc))


def main(mode):
    torch = nvc.start(__file__)
    E = nvc.ext()
    S = nvc.Sampler(0.01)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    out = torch.zeros(2 * 2048 * sms, dtype=torch.int64, device="cuda")
    seeds = [1000]
    vs, chases = [], {}
    if mode == "hbm":
        RB = 80 * GiB
        t0 = time.time()
        region = torch.empty(RB, dtype=torch.uint8, device="cuda")
        E.fill(region.data_ptr(), RB // 8, 20261214)
        torch.cuda.synchronize()
        base = region.data_ptr()
        print(f"80 GiB region filled in {time.time() - t0:.1f} s", flush=True)
        bb = E.grid_threads(1, 0, 0) // 256
        clk = torch.zeros(bb * 4, dtype=torch.int64, device="cuda")
        E.bulk(base, RB // 16, out.data_ptr(), 0, 0)
        torch.cuda.synchronize()
        ms_full = nvc.one(lambda _i: E.bulk(base, RB // 16, out.data_ptr(), clk.data_ptr(), 0), 0.01, clk)[0]
        vs.append(nvc.V("bulk_80GiB", lambda cp: E.bulk(base, RB // 16, out.data_ptr(), cp, 0), RB, bb,
                        dict(item=4, kind="bulk", region_bytes=RB, bytes_per_launch=RB), est_ms=ms_full))
        rng = random.Random(9)
        SL = 8 * GiB

        def slice_launch(cp):
            off = rng.randrange(0, (RB - SL) // 4096) * 4096
            E.bulk(base + off, SL // 16, out.data_ptr(), cp, 0)
        vs.append(nvc.V("bulk_8GiB_slice", slice_launch, SL, bb,
                        dict(item=4, kind="bulk", region_bytes=RB, bytes_per_launch=SL,
                             note="8 GiB contiguous slice at a random 4 KiB-aligned offset of the 80 GiB region"),
                        est_ms=ms_full * SL / RB))
        for U in (128, 1024):
            for rb, tag in ((RB, "80GiB"), (32 * GiB, "32GiB")):
                vs.append(rand_variant(E, torch, f"rand{U}_{tag}", base, rb, U, out, dict(item=4, kind="random"), seeds))
    else:
        RB = 128 * MiB
        region = torch.empty(RB, dtype=torch.uint8, device="cuda")
        E.fill(region.data_ptr(), RB // 8, 7)
        hbm = torch.empty(4 * GiB, dtype=torch.uint8, device="cuda")
        E.fill(hbm.data_ptr(), 4 * GiB // 8, 8)
        torch.cuda.synchronize()
        for mib in (4, 8, 16, 24, 32, 40, 48, 64, 128):
            vs.append(rand_variant(E, torch, f"l2_rand128_{mib}MiB", region.data_ptr(), mib * MiB, 128, out,
                                   dict(item=7, kind="random"), seeds))
        vs.append(rand_variant(E, torch, "hbm_rand128_4GiB", hbm.data_ptr(), 4 * GiB, 128, out,
                               dict(item=7, kind="random", note="HBM reference in the same run"), seeds))
    for v in vs:
        v.launch(0)
    torch.cuda.synchronize()
    t0 = time.time()
    nvc.single_rounds(vs, ROUNDS, GAP)
    print(f"single rounds done in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    nvc.cap_rounds(vs, CAP_ROUNDS, CAP_S, S, warm_s=1.0)
    print(f"cap rounds done in {time.time() - t0:.0f} s", flush=True)
    nvc.assert_alone()
    flush = torch.zeros(256 * MiB // 4, dtype=torch.int32, device="cuda")
    if mode == "hbm":
        chases["chase_80GiB_cold"] = chase_ns(E, torch, region, 80 * GiB, 70000, 10000, 7, 1, False, flush)
        chases["chase_4GiB_cold"] = chase_ns(E, torch, region, 4 * GiB, 70000, 10000, 7, 2, False, flush)
    else:
        chases["chase_16MiB_warm"] = chase_ns(E, torch, region, 16 * MiB, 50000, 20000, 7, 3, True, flush)
        chases["chase_4GiB_cold"] = chase_ns(E, torch, hbm, 4 * GiB, 70000, 10000, 7, 4, False, flush)
    for k, c in chases.items():
        print(f"{k:14s} {c['ns_per_load']['median']:.1f} ns per dependent load ({c['cycles_per_load']['median']:.0f} cycles)",
              flush=True)
    S.stop()
    rows = []
    for v in vs:
        r = nvc.summarize(v, sms)
        for c in ("single", "cap"):
            r[c]["pct_of_3p9"] = 100 * r[c]["rate_per_s"]["median"] / nvc.ADV_HBM
        rows.append(r)
        nv = r["cap"]["rounds"][0]["nvml"]
        print(f"{v.key:18s} single {r['single']['rate_per_s']['median'] / 1e9:8.0f} GB/s ({r['single']['pct_of_3p9']:5.1f}%) "
              f"@ {r['single']['sm_mhz']['median']:.0f} MHz | cap {r['cap']['rate_per_s']['median'] / 1e9:8.0f} GB/s "
              f"({r['cap']['pct_of_3p9']:5.1f}%) @ {r['cap']['sm_mhz']['median']:.0f} MHz, {nv.get('power_w_median', 0):.0f} W",
              flush=True)
    nvc.write(f"reads_{mode}_{nvc.bus_label()}.json", dict(meta=nvc.meta(__file__, notes=dict(
        gap_s=GAP, rounds=ROUNDS, cap_s=CAP_S, cap_rounds=CAP_ROUNDS, target_ms=TARGET_MS,
        advertised_hbm_bps=nvc.ADV_HBM)), rows=rows, chase=chases))


if __name__ == "__main__":
    main(sys.argv[1])
