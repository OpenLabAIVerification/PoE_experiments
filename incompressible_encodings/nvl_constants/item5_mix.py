"""Item 5: random 128 B reads with k integer operations per byte read in the same kernel (k_rand<128, OPK>).

Each thread reads 4 x 16 B (four random 128 B units shared by groups of 8 threads) per iteration, issues the next
iteration's loads first, then folds the 64 bytes and runs M operations on 4 chains that consume the folded data:
k = M / 64 operations per byte. OPK 1: IMAD (mad.lo.u32), 2: 64-bit Montgomery modmul (mod 2^64 - 189), 3: Goldilocks
modmul. OPK 0 (fold only) is the plain read reference. Region: 32 GiB (below the ~64 GiB translation reach), or
--region-gib G. Single launches of ~2 ms after a 100 ms gap (15 rounds, all points interleaved) and back to back for
2.5 s (first 0.8 s dropped), 2 rounds interleaved. Reported per OPK: the read rate at each k as % of 3.9 TB/s and as a
ratio to the same kernel's k = 0, and the largest k at which the rate stays within 2% and 5% of k = 0 (linear
interpolation between grid points; 95% bootstrap interval over the launches).

  python item5_mix.py [--region-gib 32] [--quick]
"""
import sys
import time

import numpy as np

import nvc

GAP, EGAP, ROUNDS, CAP_S, CAP_ROUNDS, TARGET_MS, WARM = 0.1, 0.025, 15, 3.0, 2, 2.0, 1.0
if "--quick" in sys.argv:
    ROUNDS, CAP_S, CAP_ROUNDS = 3, 1.2, 1
REGION_GIB = int(sys.argv[sys.argv.index("--region-gib") + 1]) if "--region-gib" in sys.argv else 32
M_IMAD = [0, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 512, 768, 1024, 2048, 4096]
M_MOD = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512]
# streaming (added 14 Dec): k = 0..6 ops/B of a butterfly-decoder mix (IMAD, LOP3, funnel shift, XOR in turn)
M_STREAM = [0, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 296, 320, 352, 384]
OPK_NAME = {0: "read-only", 1: "IMAD", 2: "MODMUL.MONT", 3: "MODMUL.GOLD", 4: "MIX4"}
DROPS = (0.02, 0.05, 0.10)


def threshold(ks, ratios, drop):
    """Largest k (linear interpolation) before the ratio first falls below 1 - drop; grid point before the crossing."""
    lim = 1 - drop
    for i in range(1, len(ks)):
        if ratios[i] < lim:
            k0, k1, r0, r1 = ks[i - 1], ks[i], ratios[i - 1], ratios[i]
            interp = k0 + (k1 - k0) * (r0 - lim) / (r0 - r1) if r0 != r1 else k0
            return dict(k_interp=float(interp), k_grid=float(k0), k_first_below=float(k1))
    return dict(k_interp=None, k_grid=float(ks[-1]), k_first_below=None, note="never below within the sweep")


def thresholds(points, rates_of, rng, nboot=2000):
    """points: list of (k, variant) sorted by k with k[0] = 0. rates_of(v) -> per-launch rates."""
    ks = [k for k, _ in points]
    rs = [np.asarray(rates_of(v), dtype=float) for _, v in points]
    if any(len(r) == 0 for r in rs):
        return None
    med = [float(np.median(r)) for r in rs]
    ratios = [m / med[0] for m in med]
    out = dict(k=ks, rate_median=med, ratio=ratios, pct_of_3p9=[100 * m / nvc.ADV_HBM for m in med])
    for d in DROPS:
        t = threshold(ks, ratios, d)
        boots = []
        for _ in range(nboot):
            bm = [float(np.median(r[rng.integers(0, len(r), len(r))])) for r in rs]
            bt = threshold(ks, [m / bm[0] for m in bm], d)["k_interp"]
            boots.append(np.nan if bt is None else bt)
        b = np.asarray(boots)
        t["ci95"] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))] if np.isfinite(b).any() else None
        t["boot_never_below_frac"] = float(np.mean(~np.isfinite(b)))
        out[f"within_{int(d * 100)}pct"] = t
    return out


def main():
    torch = nvc.start(__file__)
    E = nvc.ext()
    S = nvc.Sampler(0.01)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    p, pinv = nvc.P_MONT - 2 ** 64, nvc.PINV_MONT - 2 ** 64
    RB = REGION_GIB * nvc.GiB
    region = torch.empty(RB, dtype=torch.uint8, device="cuda")
    E.fill(region.data_ptr(), RB // 8, 5150)
    base, nunits = region.data_ptr(), RB // 128
    out = torch.zeros(2048 * sms, dtype=torch.int64, device="cuda")
    seeds = [7000]
    vs, pts = [], {1: [], 2: [], 3: [], "S4": []}
    plan = [(0, 0)] + [(1, M) for M in M_IMAD] + [(2, M) for M in M_MOD] + [(3, M) for M in M_MOD]
    import random as _r
    srng = _r.Random(17)
    for opk, M in [(0, 0)] + [(4, M) for M in M_STREAM]:          # streaming variants
        blocks = E.grid_threads(2, 128, opk) // 256
        nth = blocks * 256
        clk = torch.zeros(blocks * 4, dtype=torch.int64, device="cuda")
        it0 = 64
        E.stream_read(opk, base, RB, it0, M, out.data_ptr(), 0, 0)
        ms = sorted(nvc.one(lambda _i: E.stream_read(opk, base, RB, it0, M, out.data_ptr(), clk.data_ptr(), 0), 0.01, clk)[0]
                    for _ in range(3))[1]
        iters = max(2, int(round(it0 * TARGET_MS / ms)))
        need = nth * iters * 64
        assert need <= RB

        def launch(cp, opk=opk, M=M, iters=iters, need=need):
            off = srng.randrange(0, (RB - need) // 4096 + 1) * 4096
            E.stream_read(opk, base + off, RB - off, iters, M, out.data_ptr(), cp, 0)
        name = "STREAM." + OPK_NAME[opk]
        v = nvc.V(f"{name}_M{M}", launch, need, blocks,
                  dict(item=5, mode="stream", opk=opk, op=name, M_per_64B=M, k_ops_per_byte=M / 64, iters=iters,
                       threads=nth, blocks_per_sm=blocks // sms, bytes_per_launch=need, int_ops_per_launch=nth * iters * M,
                       region_bytes=RB), est_ms=TARGET_MS)
        vs.append(v)
        if opk == 4:
            pts["S4"].append((M / 64, v))
        print(f"{v.key:22s} k={M / 64:8.4f} blocks/SM {blocks // sms} iters {iters:6d} calib {ms:.3f} ms "
              f"({nth * it0 * 64 / ms / 1e6:.0f} GB/s)", flush=True)
    for opk, M in plan:
        blocks = E.grid_threads(0, 128, opk) // 256
        nth = blocks * 256
        clk = torch.zeros(blocks * 4, dtype=torch.int64, device="cuda")
        it0 = 32 if M <= 512 else 4
        E.rand_read(128, opk, base, nunits, 4, M, 1, p, pinv, out.data_ptr(), 0, 0)
        ms, f, _, _ = nvc.one(lambda _i: E.rand_read(128, opk, base, nunits, it0, M, 2, p, pinv, out.data_ptr(),
                                                     clk.data_ptr(), 0), 0.01, clk)
        iters = max(2, int(round(it0 * TARGET_MS / ms)))

        def launch(cp, opk=opk, M=M, iters=iters):
            seeds[0] += 1
            E.rand_read(128, opk, base, nunits, iters, M, seeds[0], p, pinv, out.data_ptr(), cp, 0)
        work = nth * iters * 64
        k = M / 64
        v = nvc.V(f"{OPK_NAME[opk]}_M{M}", launch, work, blocks,
                  dict(item=5, mode="random", opk=opk, op=OPK_NAME[opk], M_per_64B=M, k_ops_per_byte=k, iters=iters, threads=nth,
                       blocks_per_sm=blocks // sms, bytes_per_launch=work, int_ops_per_launch=nth * iters * M,
                       region_bytes=RB), est_ms=TARGET_MS)
        vs.append(v)
        if opk == 0:
            ref = v
        else:
            pts[opk].append((k, v))
        print(f"{v.key:18s} k={k:8.4f} blocks/SM {blocks // sms} iters {iters:6d} calib {ms:.3f} ms "
              f"({nth * it0 * 64 / ms / 1e6:.0f} GB/s)", flush=True)
    for v in vs:
        v.launch(0)
    torch.cuda.synchronize()
    t0 = time.time()
    nvc.single_rounds(vs, ROUNDS, GAP)
    print(f"single rounds done in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    nvc.cap_rounds(vs, CAP_ROUNDS, CAP_S, S, warm_s=WARM)
    print(f"cap rounds done in {time.time() - t0:.0f} s", flush=True)
    S.stop()
    rows = [nvc.summarize(v, sms) for v in vs]
    for r, v in zip(rows, vs):
        for c in ("single", "cap"):
            r[c]["pct_of_3p9"] = 100 * r[c]["rate_per_s"]["median"] / nvc.ADV_HBM
            M = v.info["M_per_64B"]
            r[c]["int_ops_per_s"] = r[c]["rate_per_s"]["median"] / 64 * M
            if r[c].get("sm_mhz") and M:
                r[c]["int_ops_per_sm_per_clk"] = r[c]["int_ops_per_s"] / (r[c]["sm_mhz"]["median"] * 1e6) / sms
    rng = np.random.default_rng(11)
    single_rates = lambda v: [v.work / ((s.get("span_ms") or s["ms"]) / 1e3) for s in v.single]
    cap_rates = lambda v: [v.work / (c["ms"][i] / 1e3) for c in v.cap for i in c["steady"]]
    th = {}
    for opk in (1, 2, 3, "S4"):
        nm = "STREAM.MIX4" if opk == "S4" else OPK_NAME[opk]
        th[nm] = dict(single=thresholds(pts[opk], single_rates, rng), cap=thresholds(pts[opk], cap_rates, rng))
        th[nm]["cap_per_round"] = []
        for rd in range(CAP_ROUNDS):
            rr = lambda v, rd=rd: [v.work / (c["ms"][i] / 1e3) for c in v.cap if c["round"] == rd for i in c["steady"]]
            t = thresholds(pts[opk], rr, rng, nboot=1)
            th[nm]["cap_per_round"].append({d: t[d]["k_interp"] for d in ("within_2pct", "within_5pct", "within_10pct")})
        for c in ("single", "cap"):
            t = th[nm][c]
            ks, rat = t["k"], t["ratio"]
            t["ratio_at_k4.6_interp"] = float(np.interp(4.6, ks, rat)) if ks[-1] >= 4.6 else None
            print(f"{nm:12s} {c:6s}: k=0 {t['pct_of_3p9'][0]:5.1f}% of 3.9 TB/s; within 2%: k <= "
                  f"{t['within_2pct']['k_interp']} (CI {t['within_2pct']['ci95']}); 5%: k <= "
                  f"{t['within_5pct']['k_interp']} (CI {t['within_5pct']['ci95']}); 10%: k <= "
                  f"{t['within_10pct']['k_interp']} (CI {t['within_10pct']['ci95']})", flush=True)
    for r in rows:
        print(f"{r['key']:22s} k={r['k_ops_per_byte']:8.4f} single {r['single']['pct_of_3p9']:5.1f}% @ "
              f"{r['single']['sm_mhz']['median']:.0f} MHz | cap {r['cap']['pct_of_3p9']:5.1f}% @ "
              f"{r['cap']['sm_mhz']['median']:.0f} MHz, {r['cap']['rounds'][0]['nvml'].get('power_w_median', 0):.0f} W",
              flush=True)
    nvc.write(f"item5_mix_{REGION_GIB}GiB_{nvc.bus_label()}.json", dict(meta=nvc.meta(__file__, notes=dict(
        gap_s=GAP, rounds=ROUNDS, cap_s=CAP_S, cap_rounds=CAP_ROUNDS, warm_s=WARM, target_ms=TARGET_MS,
        region_gib=REGION_GIB, montgomery_prime=str(nvc.P_MONT))), rows=rows, thresholds=th))


if __name__ == "__main__":
    main()
