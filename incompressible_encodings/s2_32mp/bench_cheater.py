"""Experiment 3: Exhaustive Cheater CUDA Benchmarks on H100 NVL (400 W cap).

1. Bit-exact verification of ALL INT32 (Mont, Cr5), FP64 (DFMA), and Hybrid (INT32+FP64) cheaters vs CPU reference.
2. Bulk / time-shared rebuild throughput (single-launch burst AND steady-state 400 W cap >= 2.8 s, drop 0.9 s):
   - Reports GB/s, G roots/s, SM MHz, power W, pJ/B, MB regenerated in 1 ms, and time-shared undetected % of 94.3 GiB
     at 1.10 T_h (0.1863 ms) and 1.31 T_h (0.5775 ms) vs the 0.54% host-offload floor.
3. Sparse 128-B probe cheater:
   - Throughput (probes/s) at single-launch AND 400 W cap for S2-32-MP (64 roots/probe) & S2-32-MP-W512 (256 roots/probe + D).
   - Dependent latency (us/probe) over 600 hash-dependent rounds (1-warp & 4-warp CTA).
   - Measured Omega (vs honest probe time 45.9428 ps) and persistent undetected saving % at 1.10 T_h and 1.31 T_h!

Run with:
  python3 bench_cheater.py
"""
import ctypes
import json
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpu_checks as REF
import gpu_common as GC

KERNELS = [
    "cheat_bulk_mont_c5", "cheat_bulk_cr5_c5", "cheat_bulk_fp64_c5",
    "cheat_bulk_hyb_int_m_c5", "cheat_bulk_hyb_int_cr_c5",
    "cheat_bulk_hyb_ws_m_c5", "cheat_bulk_hyb_ws_cr_c5",
    "cheat_bulk_mont_c6993", "cheat_bulk_fp64_c6993", "cheat_bulk_hyb_ws_c6993",
    "cheat_bulk_w512_hyb_c5", "cheat_bulk_w512_hyb_c6993",
    "cheat_sparse_s2_c5", "cheat_sparse_s2_c6993",
    "cheat_sparse_w512_c5", "cheat_sparse_w512_c6993",
    "lat_s2_cr5_c5", "lat_s2_fp64_c5", "lat_s2_mont_c6993", "lat_s2_fp64_c6993",
    "lat_w512_1w_hyb_c5", "lat_w512_1w_fp64_c5", "lat_w512_1w_mont_c6993", "lat_w512_1w_fp64_c6993",
    "lat_w512_4w_cr5_c5", "lat_w512_4w_fp64_c5", "lat_w512_4w_mont_c6993", "lat_w512_4w_fp64_c6993",
]

# Accounting protocol constants (exact match to COST_MODEL.md & sloth_model.py)
LANES = 4224
ROUNDS = 600
READS = 16
N_PROBES = LANES * ROUNDS * READS            # 40,550,400 probes of 128 B = 5.190 GB
T_H = 1.863e-3                               # 1.863 ms honest answer
HONEST_PROBE_S = T_H / N_PROBES              # 45.9428267 ps
M_IMAGE_B = 94304 * (1 << 20)                # 94,304 MiB = 98,884,911,104 B (~94.3 GiB)
F_KV_BF16 = 22108.0 / 94304.0                # 0.234433 (BF16 KV pool share)
RHO = (N_PROBES * 128.0) / M_IMAGE_B         # 0.0524897
SCRATCH_CACHE_B = 80e6                       # 80 MB unchallenged L2+staging cache (sloth_model.py)
HOST_FLOOR_PCT = 100.0 * (0.5 * (1 << 30)) / M_IMAGE_B  # 0.5429% (~0.54%)


def poisson_max(mu, n=LANES):
    if mu <= 0:
        return 0
    k, p, cdf = 0, math.exp(-mu), math.exp(-mu)
    while cdf ** n < 0.5:
        k += 1
        p *= mu / k
        cdf += p
    return k


def on_demand_time(t_probe_s, lat_s, s_frac, f_region, phi, kappa, w512_cache=False):
    """Exact sloth_model.py on-demand answer time for removing fraction s_frac of a region of share f_region."""
    n_reg = N_PROBES * f_region
    hits = n_reg * s_frac
    eff_t = t_probe_s
    if w512_cache:
        # 512-B block = 4 probes of 128 B -> expected hits/block = 4 * RHO = 0.210 -> cache factor 0.902
        blk_hits = 4.0 * RHO
        cache_fac = (1.0 - math.exp(-blk_hits)) / blk_hits
        dropped_blocks = s_frac * f_region * M_IMAGE_B / 512.0
        need = dropped_blocks * (1.0 - math.exp(-blk_hits)) * 512.0
        frac = min(1.0, SCRATCH_CACHE_B / need) if need > 0 else 1.0
        eff_t = t_probe_s * (1.0 - (1.0 - cache_fac) * frac)
    work = hits * eff_t
    work_added = max(0.0, work - phi * T_H)
    p_round = 1.0 - (1.0 - f_region * s_frac) ** READS
    mu = ROUNDS * p_round
    kmax = poisson_max(mu, LANES)
    stall = kappa * kmax * lat_s
    return T_H + work_added + stall, work, stall


def solve_undetected_s(t_probe_s, lat_s, deadline_mult, f_region, phi, kappa, w512_cache=False):
    """Largest fraction s_frac of region (returns image % = 100 * s_frac * f_region) staying <= deadline_mult * T_H."""
    target = deadline_mult * T_H
    if on_demand_time(t_probe_s, lat_s, 1.0, f_region, phi, kappa, w512_cache)[0] <= target:
        return 100.0 * f_region
    lo, hi = 1e-8, 1.0
    if on_demand_time(t_probe_s, lat_s, lo, f_region, phi, kappa, w512_cache)[0] > target:
        return 0.0
    for _ in range(64):
        mid = math.sqrt(lo * hi)
        if on_demand_time(t_probe_s, lat_s, mid, f_region, phi, kappa, w512_cache)[0] <= target:
            lo = mid
        else:
            hi = mid
    return 100.0 * lo * f_region


def verify_all_cheaters(torch, mod):
    print("=== [Verify] Bit-exact check of ALL cheater kernels vs Python CPU reference ===", flush=True)
    rng = random.Random(777)
    n_blk = 16  # 16 blocks = 1,024 u64 words (covers even & odd warps in warp-split!)
    B0 = GC.base0_of(31)
    plain_list = [rng.getrandbits(64) for _ in range(n_blk * 64)]
    # Inject edge values >= p for both primes in block 0 & block 1 (even & odd warps!)
    for blk in (0, 1):
        plain_list[blk * 64 + 0] = 0
        plain_list[blk * 64 + 1] = 0xFFFFFFFFFFFFFFFF
        plain_list[blk * 64 + 2] = ((0xFFFFFFFB) << 32) | 0xFFFFE4AF
    t_plain = torch.from_numpy(np.array(plain_list, dtype=np.uint64).view(np.int64).copy()).cuda()
    t_out = torch.empty_like(t_plain)

    refs = {}
    for c_val in (5, 6993):
        p_val = (1 << 32) - c_val
        s2_ref = []
        w512_ref = []
        for blk in range(n_blk):
            S, T = REF.row_st(B0, blk)
            ks = [(T + S * (j + 1)) & REF.M64 for j in range(64)]
            ws = plain_list[blk * 64:(blk + 1) * 64]
            s2_blk = [REF.s2_32_encode_word(ws[j], ks[j], p_val) for j in range(64)]
            s2_ref.extend(s2_blk)
            w512_ref.extend(REF.w512_encode_block(ws, ks, p_val))
        refs[(c_val, False)] = np.array(s2_ref, dtype=np.uint64)
        refs[(c_val, True)] = np.array(w512_ref, dtype=np.uint64)

    bulk_checks = [
        ("cheat_bulk_mont_c5",        5, False),
        ("cheat_bulk_cr5_c5",         5, False),
        ("cheat_bulk_fp64_c5",        5, False),
        ("cheat_bulk_hyb_int_m_c5",   5, False),
        ("cheat_bulk_hyb_int_cr_c5",  5, False),
        ("cheat_bulk_hyb_ws_m_c5",    5, False),
        ("cheat_bulk_hyb_ws_cr_c5",   5, False),
        ("cheat_bulk_mont_c6993",  6993, False),
        ("cheat_bulk_fp64_c6993",  6993, False),
        ("cheat_bulk_hyb_ws_c6993",6993, False),
        ("cheat_bulk_w512_hyb_c5",    5, True),
        ("cheat_bulk_w512_hyb_c6993",6993, True),
    ]
    for kname, c_val, is_w512 in bulk_checks:
        t_out.zero_()
        mod.launch(kname, (n_blk + 7) // 8, 256, [
            ctypes.c_uint64(t_plain.data_ptr()), ctypes.c_uint64(t_out.data_ptr()),
            ctypes.c_uint64(B0), ctypes.c_uint32(n_blk)
        ])
        torch.cuda.synchronize()
        got = t_out.cpu().numpy().view(np.uint64)
        exp = refs[(c_val, is_w512)]
        assert np.array_equal(got, exp), f"MISMATCH in {kname}!"
    print(f"  PASS: All {len(bulk_checks)} bulk cheater kernels 100% BIT-EXACT vs CPU reference!", flush=True)

    # Verify sparse probe throughput kernels produce exact XOR digest of probed 128-B lines!
    n_p = 32
    p_idx_np = np.array([rng.randrange(n_blk * 4) for _ in range(n_p)], dtype=np.uint32)
    t_pidx = torch.from_numpy(p_idx_np.view(np.int32).copy()).cuda()
    t_dig = torch.empty(n_p, dtype=torch.int64, device="cuda")
    for kname, c_val, is_w512, th_per_p in [
        ("cheat_sparse_s2_c5",        5, False, 8),
        ("cheat_sparse_s2_c6993",  6993, False, 8),
        ("cheat_sparse_w512_c5",      5, True, 32),
        ("cheat_sparse_w512_c6993",6993, True, 32),
    ]:
        grid = (n_p * th_per_p + 255) // 256
        mod.launch(kname, grid, 256, [
            ctypes.c_uint64(t_plain.data_ptr()), ctypes.c_uint64(t_pidx.data_ptr()),
            ctypes.c_uint64(t_dig.data_ptr()), ctypes.c_uint64(B0), ctypes.c_uint32(n_p)
        ])
        torch.cuda.synchronize()
        got = t_dig.cpu().numpy().view(np.uint64)
        ref_arr = refs[(c_val, is_w512)]
        exp = np.array([int(np.bitwise_xor.reduce(ref_arr[int(line) * 16:(int(line) + 1) * 16])) for line in p_idx_np],
                       dtype=np.uint64)
        assert np.array_equal(got, exp), f"MISMATCH in {kname}!"
    print("  PASS: All 4 sparse 128-B probe throughput cheaters 100% BIT-EXACT!", flush=True)

    # Verify dependent latency kernels across pipes match each other (same final hash state!)
    t_rec = torch.zeros(3, dtype=torch.int64, device="cuda")
    for grp, klist, blk_sz in [
        ("lat_s2_c5",       ["lat_s2_cr5_c5", "lat_s2_fp64_c5"], 32),
        ("lat_s2_c6993",    ["lat_s2_mont_c6993", "lat_s2_fp64_c6993"], 32),
        ("lat_w512_c5",     ["lat_w512_1w_hyb_c5", "lat_w512_1w_fp64_c5", "lat_w512_4w_cr5_c5", "lat_w512_4w_fp64_c5"], None),
        ("lat_w512_c6993",  ["lat_w512_1w_mont_c6993", "lat_w512_1w_fp64_c6993", "lat_w512_4w_mont_c6993", "lat_w512_4w_fp64_c6993"], None),
    ]:
        states = []
        for kn in klist:
            bs = blk_sz if blk_sz else (128 if "_4w_" in kn else 32)
            mod.launch(kn, 1, bs, [
                ctypes.c_uint64(t_plain.data_ptr()), ctypes.c_uint32(n_blk * 4 - 1),
                ctypes.c_uint64(B0), ctypes.c_uint32(20), ctypes.c_uint64(t_rec.data_ptr())
            ])
            torch.cuda.synchronize()
            states.append(int(t_rec[2].item()))
        assert len(set(states)) == 1, f"Dependent latency state mismatch in {grp}: {states}"
    print("  PASS: All 12 dependent latency cheater kernels produce IDENTICAL hash-chain states!", flush=True)


def run_bulk_cheaters(torch, mod, sampler):
    print("\n================ PART 1: Bulk / Time-Shared Rebuild Cheaters (400 W Cap & Burst) ================", flush=True)
    # 512 MiB buffer = 1,048,576 blocks of 512 B (100% HBM-cold, ~2-4 ms per launch!)
    n_blocks = 512 * 1024  # 256 MiB = 524,288 blocks -> ~1.5-2.5 ms per launch!
    nb = n_blocks * 512
    B0 = GC.base0_of(41)
    src = torch.randint(-2**15, 2**15, (n_blocks, 256), dtype=torch.int16, device="cuda").contiguous()
    dst = torch.empty_like(src)
    grid = (n_blocks + 7) // 8

    bulk_list = [
        ("mont_c5",        "cheat_bulk_mont_c5",        "INT32 Mont (c=5, 35m)"),
        ("cr5_c5",         "cheat_bulk_cr5_c5",         "INT32 Cr5 shift-add (c=5, 35m)"),
        ("fp64_c5",        "cheat_bulk_fp64_c5",        "FP64 DFMA (c=5, 35m)"),
        ("hyb_int_m_c5",   "cheat_bulk_hyb_int_m_c5",   "Hybrid Intra Mont+FP64 (c=5)"),
        ("hyb_int_cr_c5",  "cheat_bulk_hyb_int_cr_c5",  "Hybrid Intra Cr5+FP64 (c=5)"),
        ("hyb_ws_m_c5",    "cheat_bulk_hyb_ws_m_c5",    "Hybrid WarpSplit Mont+FP64 (c=5)"),
        ("hyb_ws_cr_c5",   "cheat_bulk_hyb_ws_cr_c5",   "Hybrid WarpSplit Cr5+FP64 (c=5)"),
        ("mont_c6993",     "cheat_bulk_mont_c6993",     "INT32 Mont (c=6993 med, 37m)"),
        ("fp64_c6993",     "cheat_bulk_fp64_c6993",     "FP64 DFMA (c=6993 med, 37m)"),
        ("hyb_ws_c6993",   "cheat_bulk_hyb_ws_c6993",   "Hybrid WarpSplit (c=6993 med)"),
        ("w512_hyb_c5",    "cheat_bulk_w512_hyb_c5",    "W512 Hybrid Cr5+FP64 (c=5)"),
        ("w512_hyb_c6993", "cheat_bulk_w512_hyb_c6993", "W512 Hybrid Mont+FP64 (c=6993)"),
    ]

    args = [ctypes.c_uint64(src.data_ptr()), ctypes.c_uint64(dst.data_ptr()),
            ctypes.c_uint64(B0), ctypes.c_uint32(n_blocks)]

    results = {}
    print(f"  {'variant':16s} {'burst GB/s':>10s} | {'cap GB/s':>9s} {'G roots/s':>9s} {'MB/ms':>7s} "
          f"{'1.10Th %':>9s} {'1.31Th %':>9s} {'MHz':>6s} {'W':>6s} {'pJ/B':>7s}", flush=True)

    for key, kname, desc in bulk_list:
        GC.verify_gpu_clean(allow_self=True)
        # Warmup
        mod.launch(kname, grid, 256, args)
        torch.cuda.synchronize()

        # Single-launch burst (10 reps after 80 ms idle -> unthrottled 1785 MHz peak!)
        burst_ms = []
        for _ in range(10):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            time.sleep(0.08)
            e0.record()
            mod.launch(kname, grid, 256, args)
            e1.record()
            e1.synchronize()
            burst_ms.append(e0.elapsed_time(e1))
        burst_med_ms = float(np.median(burst_ms))
        burst_gbs = nb / (burst_med_ms / 1e3) / 1e9

        # Steady-state 400 W cap (2 rounds x 2.8 s, drop 0.9 s)
        cap_rounds = []
        all_ms = []
        for rd in range(2):
            time.sleep(0.4)
            res = GC.b2b_cap(torch, lambda kn=kname: mod.launch(kn, grid, 256, args),
                             seconds=2.8, est_ms=burst_med_ms, sampler=sampler, warm_s=0.9)
            all_ms.extend(res["steady_ms"])
            nv = res.get("nvml", {})
            pj = (nv["energy_j"] / (nb * len(res["steady_ms"])) * 1e12) if (nv.get("energy_j") and res["steady_ms"]) else None
            cap_rounds.append(dict(
                round=rd, n_steady=len(res["steady_ms"]),
                gbs_median=float(np.median([nb / (m / 1e3) / 1e9 for m in res["steady_ms"]])),
                sm_mhz=nv.get("sm_mhz_median"),
                power_w=nv.get("power_from_energy_w") or nv.get("power_w_median"),
                cap_flag=nv.get("sw_power_cap_frac"),
                pj_b=pj,
            ))

        cap_gbs = float(np.median([nb / (m / 1e3) / 1e9 for m in all_ms]))
        cap_groots = cap_gbs * 0.5  # 4 roots per 8 B = 0.5 roots/B
        mb_per_ms_cap = cap_gbs     # 1 GB/s = 1 MB/ms (decimal MB)
        mb_per_ms_burst = burst_gbs
        # Undetected % of 94.3 GiB (98.885 GB) at 1.10 T_h (0.1863 ms) and 1.31 T_h (0.5775 ms)
        u110_cap = 100.0 * (cap_gbs * 1e9 * (0.10 * T_H)) / M_IMAGE_B
        u131_cap = 100.0 * (cap_gbs * 1e9 * (0.31 * T_H)) / M_IMAGE_B
        u110_burst = 100.0 * (burst_gbs * 1e9 * (0.10 * T_H)) / M_IMAGE_B
        u131_burst = 100.0 * (burst_gbs * 1e9 * (0.31 * T_H)) / M_IMAGE_B
        cmhz = float(np.median([r["sm_mhz"] for r in cap_rounds if r["sm_mhz"]]))
        pw = float(np.median([r["power_w"] for r in cap_rounds if r["power_w"]]))
        pj = float(np.median([r["pj_b"] for r in cap_rounds if r["pj_b"]]))

        results[key] = dict(
            desc=desc, kernel=kname,
            burst_gbs=burst_gbs, burst_groots_s=burst_gbs * 0.5, burst_mb_per_ms=mb_per_ms_burst,
            burst_undetected_110_pct=u110_burst, burst_undetected_131_pct=u131_burst,
            cap_gbs=cap_gbs, cap_groots_s=cap_groots, cap_mb_per_ms=mb_per_ms_cap,
            cap_undetected_110_pct=u110_cap, cap_undetected_131_pct=u131_cap,
            cap_sm_mhz=cmhz, cap_power_w=pw, cap_pj_per_byte=pj,
            cap_rounds=cap_rounds,
        )
        print(f"  {key:16s} {burst_gbs:10.1f} | {cap_gbs:9.1f} {cap_groots:9.1f} {mb_per_ms_cap:7.1f} "
              f"{u110_cap:8.4f}% {u131_cap:8.4f}% {cmhz:6.0f} {pw:6.1f} {pj:7.0f}", flush=True)

    del src, dst
    torch.cuda.empty_cache()
    return results


def run_sparse_cheaters(torch, mod, sampler):
    print("\n================ PART 2: Sparse 128-B Probe Cheaters (Throughput & Dependent Latency) ================", flush=True)
    # 512 MiB plaintext pool = 1,048,576 blocks of 512 B = 4,194,304 lines of 128 B (> 8x L2 -> true random HBM access!)
    n_blocks = 1024 * 1024
    n_lines = n_blocks * 4
    B0 = GC.base0_of(53)
    plain = torch.randint(-2**15, 2**15, (n_blocks, 256), dtype=torch.int16, device="cuda").contiguous()

    # Random probe arrays
    n_probes_s2 = 2 * 1024 * 1024     # 2M probes x 128 B = 256 MB rebuilt -> ~1.5-2.5 ms/launch
    n_probes_w512 = 512 * 1024        # 512k probes x 512 B = 256 MB rebuilt -> ~1.5-2.5 ms/launch
    torch.manual_seed(2026)
    pidx_s2 = torch.randint(0, n_lines, (n_probes_s2,), dtype=torch.int32, device="cuda").contiguous()
    pidx_w512 = torch.randint(0, n_lines, (n_probes_w512,), dtype=torch.int32, device="cuda").contiguous()
    dig = torch.empty(n_probes_s2, dtype=torch.int64, device="cuda")

    # 2A. Throughput (probes/s) at single-launch burst & steady-state 400 W cap
    tp_specs = [
        ("sparse_s2_c5",       "cheat_sparse_s2_c5",       pidx_s2,   n_probes_s2,   8,  64),
        ("sparse_s2_c6993",    "cheat_sparse_s2_c6993",    pidx_s2,   n_probes_s2,   8,  64),
        ("sparse_w512_c5",     "cheat_sparse_w512_c5",     pidx_w512, n_probes_w512, 32, 256),
        ("sparse_w512_c6993",  "cheat_sparse_w512_c6993",  pidx_w512, n_probes_w512, 32, 256),
    ]
    tp_res = {}
    print(f"  {'variant':20s} {'burst Mp/s':>10s} {'cap Mp/s':>9s} {'ns/probe':>9s} {'Omega(cap)':>10s} "
          f"{'Omega(bst)':>10s} {'MHz':>6s} {'W':>6s}", flush=True)
    for key, kname, pidx, n_p, th_per_p, roots_per_p in tp_specs:
        grid = (n_p * th_per_p + 255) // 256
        args = [ctypes.c_uint64(plain.data_ptr()), ctypes.c_uint64(pidx.data_ptr()),
                ctypes.c_uint64(dig.data_ptr()), ctypes.c_uint64(B0), ctypes.c_uint32(n_p)]
        mod.launch(kname, grid, 256, args)
        torch.cuda.synchronize()
        b_ms = []
        for _ in range(10):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            time.sleep(0.08)
            e0.record()
            mod.launch(kname, grid, 256, args)
            e1.record()
            e1.synchronize()
            b_ms.append(e0.elapsed_time(e1))
        b_med = float(np.median(b_ms))
        b_pps = n_p / (b_med / 1e3)

        all_ms = []
        rd_nv = []
        for rd in range(2):
            time.sleep(0.4)
            res = GC.b2b_cap(torch, lambda kn=kname, g=grid, a=args: mod.launch(kn, g, 256, a),
                             seconds=2.8, est_ms=b_med, sampler=sampler, warm_s=0.9)
            all_ms.extend(res["steady_ms"])
            rd_nv.append(res.get("nvml", {}))
        c_med = float(np.median(all_ms))
        c_pps = n_p / (c_med / 1e3)
        t_probe_cap = 1.0 / c_pps
        t_probe_bst = 1.0 / b_pps
        omega_cap = t_probe_cap / HONEST_PROBE_S
        omega_bst = t_probe_bst / HONEST_PROBE_S
        cmhz = float(np.median([x["sm_mhz_median"] for x in rd_nv if x.get("sm_mhz_median")]))
        pw = float(np.median([(x.get("power_from_energy_w") or x.get("power_w_median")) for x in rd_nv]))
        tp_res[key] = dict(
            roots_per_probe=roots_per_p,
            burst_probes_s=b_pps, cap_probes_s=c_pps,
            cap_ns_per_probe=t_probe_cap * 1e9, burst_ns_per_probe=t_probe_bst * 1e9,
            omega_cap=omega_cap, omega_burst=omega_bst,
            cap_sm_mhz=cmhz, cap_power_w=pw,
        )
        print(f"  {key:20s} {b_pps/1e6:10.2f} {c_pps/1e6:9.2f} {t_probe_cap*1e9:9.2f} {omega_cap:10.1f} "
              f"{omega_bst:10.1f} {cmhz:6.0f} {pw:6.1f}", flush=True)

    # 2B. Dependent Latency (us/probe) over 600 hash-dependent rounds
    print("  --- Dependent 128-B Probe Latency (600 serial hash-dependent rounds, %globaltimer) ---", flush=True)
    lat_specs = [
        ("lat_s2_cr5_c5",          32),
        ("lat_s2_fp64_c5",         32),
        ("lat_s2_mont_c6993",      32),
        ("lat_s2_fp64_c6993",      32),
        ("lat_w512_1w_hyb_c5",     32),
        ("lat_w512_1w_fp64_c5",    32),
        ("lat_w512_1w_mont_c6993", 32),
        ("lat_w512_1w_fp64_c6993", 32),
        ("lat_w512_4w_cr5_c5",    128),
        ("lat_w512_4w_fp64_c5",   128),
        ("lat_w512_4w_mont_c6993",128),
        ("lat_w512_4w_fp64_c6993",128),
    ]
    rec = torch.zeros(3, dtype=torch.int64, device="cuda")
    lat_res = {}
    mask = n_lines - 1
    for kname, bs in lat_specs:
        args = [ctypes.c_uint64(plain.data_ptr()), ctypes.c_uint32(mask),
                ctypes.c_uint64(B0), ctypes.c_uint32(ROUNDS), ctypes.c_uint64(rec.data_ptr())]
        # Warmup
        mod.launch(kname, 1, bs, args)
        torch.cuda.synchronize()
        us_list, clk_list = [], []
        for _ in range(12):
            mod.launch(kname, 1, bs, args)
            torch.cuda.synchronize()
            ns, cyc, _ = rec.cpu().tolist()
            us_list.append((ns / 1e3) / ROUNDS)
            clk_list.append((cyc / ns) * 1e3)
        med_us = float(np.median(us_list))
        med_mhz = float(np.median(clk_list))
        lat_res[kname] = dict(us_per_probe=med_us, min_us=float(min(us_list)), max_us=float(max(us_list)),
                              sm_mhz_kernel=med_mhz, total_600_ms=med_us * ROUNDS / 1e3)
        print(f"  {kname:24s}: {med_us:6.3f} us/probe (600 rds = {med_us*ROUNDS/1e3:.3f} ms @ {med_mhz:.0f} MHz)", flush=True)

    # 2C. Persistent Undetected Saving % at 1.10 T_h and 1.31 T_h (using exact measured Omega & dependent latency!)
    print("  --- Persistent Undetected Saving (% of 94.3 GiB image) via sloth_model.py On-Demand Model ---", flush=True)
    # Pick fastest measured dependent latency for each scheme & prime:
    min_lat = {
        "sparse_s2_c5":      min(lat_res["lat_s2_cr5_c5"]["us_per_probe"], lat_res["lat_s2_fp64_c5"]["us_per_probe"]) * 1e-6,
        "sparse_s2_c6993":   min(lat_res["lat_s2_mont_c6993"]["us_per_probe"], lat_res["lat_s2_fp64_c6993"]["us_per_probe"]) * 1e-6,
        "sparse_w512_c5":    min(lat_res["lat_w512_1w_hyb_c5"]["us_per_probe"], lat_res["lat_w512_1w_fp64_c5"]["us_per_probe"],
                                 lat_res["lat_w512_4w_cr5_c5"]["us_per_probe"], lat_res["lat_w512_4w_fp64_c5"]["us_per_probe"]) * 1e-6,
        "sparse_w512_c6993": min(lat_res["lat_w512_1w_mont_c6993"]["us_per_probe"], lat_res["lat_w512_1w_fp64_c6993"]["us_per_probe"],
                                 lat_res["lat_w512_4w_mont_c6993"]["us_per_probe"], lat_res["lat_w512_4w_fp64_c6993"]["us_per_probe"]) * 1e-6,
    }
    od_res = {}
    for key in ("sparse_s2_c5", "sparse_s2_c6993", "sparse_w512_c5", "sparse_w512_c6993"):
        is_w512 = "w512" in key
        lat_s = min_lat[key]
        od_res[key] = {}
        for mode_lbl, tp_s in [("cap", 1.0 / tp_res[key]["cap_probes_s"]), ("burst", 1.0 / tp_res[key]["burst_probes_s"])]:
            od_res[key][mode_lbl] = {}
            for prof_lbl, phi, kappa, cache_on in [
                ("central", 0.07, 0.4, is_w512),
                ("strong",  0.15, 0.2, is_w512),
                ("work_only_bound", 0.15, 0.0, is_w512),
            ]:
                # Full image (weights + KV, f_region = 1.0) AND KV-only (f_region = 0.2344)
                s110_full = solve_undetected_s(tp_s, lat_s, 1.10, 1.0, phi, kappa, cache_on)
                s131_full = solve_undetected_s(tp_s, lat_s, 1.31, 1.0, phi, kappa, cache_on)
                s110_kv = solve_undetected_s(tp_s, lat_s, 1.10, F_KV_BF16, phi, kappa, cache_on)
                s131_kv = solve_undetected_s(tp_s, lat_s, 1.31, F_KV_BF16, phi, kappa, cache_on)
                od_res[key][mode_lbl][prof_lbl] = dict(
                    full_110_pct=round(s110_full, 4), full_131_pct=round(s131_full, 4),
                    kv_110_pct=round(s110_kv, 4), kv_131_pct=round(s131_kv, 4),
                )
        r_c = od_res[key]["cap"]["central"]
        r_s = od_res[key]["cap"]["strong"]
        r_b = od_res[key]["burst"]["strong"]
        print(f"  {key:18s} (lat {lat_s*1e6:.2f} us): cap central 1.10/1.31 = {r_c['full_110_pct']:.3f}% / {r_c['full_131_pct']:.3f}% "
              f"| cap strong = {r_s['full_110_pct']:.3f}% / {r_s['full_131_pct']:.3f}% "
              f"| burst strong = {r_b['full_110_pct']:.3f}% / {r_b['full_131_pct']:.3f}%", flush=True)

    del plain, pidx_s2, pidx_w512, dig
    torch.cuda.empty_cache()
    return dict(throughput=tp_res, latency=lat_res, min_latency_us={k: v * 1e6 for k, v in min_lat.items()},
                on_demand_undetected_pct=od_res)


def main():
    t0 = time.time()
    torch = GC.start_torch()
    cubin = os.path.join(HERE, "build", "s2_32mp_cheater.cubin")
    mod = GC.CubinModule(torch, cubin, KERNELS)

    verify_all_cheaters(torch, mod)

    sampler = GC.Sampler()
    try:
        bulk = run_bulk_cheaters(torch, mod, sampler)
        sparse = run_sparse_cheaters(torch, mod, sampler)
    finally:
        sampler.stop()

    out = dict(
        meta=GC.gpu_meta(torch),
        constants=dict(T_H_ms=T_H * 1e3, honest_probe_ps=HONEST_PROBE_S * 1e12,
                       M_image_gib=M_IMAGE_B / (1 << 30), host_offload_floor_pct=HOST_FLOOR_PCT),
        bulk=bulk,
        sparse=sparse,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_path = os.path.join(HERE, "cheater_bench.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path} in {out['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
