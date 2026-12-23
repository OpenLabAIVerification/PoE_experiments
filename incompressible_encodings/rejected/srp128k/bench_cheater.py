#!/usr/bin/env python3
"""
Experiment 3: Publication-grade GPU evaluation of SRP-128K Cheater Kernels on H100 NVL (400 W cap).
Measures:
  3A. Optimal checkpointed sparse 128-B probe cheater:
      - Cold-HBM 1.5 GiB checkpoint pool (12,288 checkpoints x 128 KiB = 30x L2 size)
      - Also L2-cached 16 MiB checkpoint pool (optimistic cheater bound)
      - Sweep gap D in {96, 128, 192, 256} KiB -> throughput (probes/s), whole-GPU ns/hit,
        Omega per hit, hit amplification amp(D) = D/(D-64), effective Omega_net!
      - Dependent single-probe latency chain (1 CTA boost & 132 CTAs 400 W cap) -> us/probe!
      - Exact accounting-chain persistent undetected saving % at 1.10 T_h and 1.31 T_h
        (both uncached and with 80 MB first-hit cache per sloth_model.py, across phi/kappa profiles).
  3B. Bulk / time-shared rebuild cheater:
      - Measure bulk pad generation -> HBM write (8 GiB) at 400 W cap for S in {132, 64, 32, 16} streams!
      - Report GB/s, MB regenerated in 1 ms, and time-shared undetected % at 1.10 T_h (0.1863 ms) and 1.31 T_h (0.5775 ms).
"""
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_guard
from verify_bitexact import load_lib, KEY0, KEY1
from bench_honest import measure_single, measure_steady_400w

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Accounting protocol constants (exact match to COST_MODEL.md T0 and kv2/sloth/sloth_model.py)
LANES, ROUNDS, READS = 4224, 600, 16
PROBE_B = 128
N_PROBES = LANES * ROUNDS * READS            # 40,550,400
T_H = 1.863e-3                               # 1.863 ms
HONEST_NS_PER_PROBE = (T_H / N_PROBES) * 1e9 # 0.0459428 ns = 45.94 ps
M_IMAGE_BYTES = 94304 * (2 ** 20)            # 94,304 MiB = 98,884,976,640 B (COST_MODEL.md T0)
M_94P3_GIB    = int(94.3 * (2 ** 30))        # 94.3 GiB = 101,253,855,641 B
RHO = (N_PROBES * PROBE_B) / M_IMAGE_BYTES   # 0.052490
SCRATCH_BYTES = 80e6                         # 80 MB unchallenged scratch (sloth_model.py)


def poisson_max(mu, n):
    if mu <= 0.0:
        return 0
    k, p, cdf = 0, math.exp(-mu), math.exp(-mu)
    while cdf ** n < 0.5:
        k += 1
        p *= mu / k
        cdf += p
    return k


def cheater_answer_time(s_net, D_kib, hit_s_whole_gpu, full_gap_s_whole_gpu, lat_s, phi, kappa, use_cache=True):
    """Exact sloth_model.py answer-time equation adapted for SRP-128K checkpointed sparse cheater.
    s_net: net saved fraction of challenged image M.
    D_kib: dropped gap size in KiB (cycle = 64 KiB kept + 64 KiB ckpt + D_kib dropped; net saved = D_kib - 64 KiB).
    amp = D_kib / (D_kib - 64): dropped image fraction s_drop = amp * s_net.
    """
    amp = D_kib / (D_kib - 64.0)
    s_drop = min(1.0, amp * s_net)
    hits = N_PROBES * s_drop
    # Expected hits per D_kib dropped gap across the 600 rounds
    lines_per_gap = (D_kib * 1024) / PROBE_B
    gap_hits = lines_per_gap * RHO  # e.g., 1024 * 0.05249 = 53.75 hits/gap for D=128 KiB!
    if use_cache and s_drop > 0.0:
        n_dropped_gaps = (s_drop * M_IMAGE_BYTES) / (D_kib * 1024.0)
        # Rebuilt gaps needed to cache all hit gaps:
        need_bytes = n_dropped_gaps * (1.0 - math.exp(-gap_hits)) * (D_kib * 1024.0)
        frac_cached = min(1.0, SCRATCH_BYTES / need_bytes) if need_bytes > 0 else 1.0
        # Cached gaps pay 1 full-gap rebuild (D steps) once instead of `gap_hits` half-gap rebuilds!
        work_cached = n_dropped_gaps * frac_cached * (1.0 - math.exp(-gap_hits)) * full_gap_s_whole_gpu
        work_uncached = hits * (1.0 - frac_cached) * hit_s_whole_gpu
        work = work_cached + work_uncached
        # Stalls: only first hit on a cached gap stalls, all hits on uncached gaps stall
        eff_hit_prob = s_drop * ((1.0 - frac_cached) + frac_cached * (1.0 - math.exp(-gap_hits)) / gap_hits)
    else:
        work = hits * hit_s_whole_gpu
        eff_hit_prob = s_drop

    work_added = max(0.0, work - phi * T_H)
    p_round = 1.0 - (1.0 - eff_hit_prob) ** READS
    mu = ROUNDS * p_round
    kmax = poisson_max(mu, LANES)
    stall = kappa * kmax * lat_s
    return T_H + work_added + stall, work, work_added, stall, kmax


def solve_max_undetected_s(target_mult, D_kib, hit_s, full_gap_s, lat_s, phi, kappa, use_cache):
    """Binary search maximum net saved fraction s_net of M with answer_time <= target_mult * T_H."""
    tgt = target_mult * T_H
    lo, hi = 0.0, (D_kib - 64.0) / (D_kib + 64.0)  # max physically possible net saving fraction in attacked region
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        t, _, _, _, _ = cheater_answer_time(mid, D_kib, hit_s, full_gap_s, lat_s, phi, kappa, use_cache)
        if t <= tgt:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    pre = gpu_guard.check_gpu_idle_before_run()
    print("GPU pre-check:", pre, flush=True)
    import torch
    assert torch.cuda.device_count() == 1
    lib = load_lib()
    stream = torch.cuda.current_stream().cuda_stream
    rng = np.random.default_rng(2026)

    report = {
        "gpu_pre": pre,
        "protocol_constants": {
            "N_PROBES": N_PROBES,
            "T_H_ms": T_H * 1e3,
            "honest_ps_per_probe": round(HONEST_NS_PER_PROBE * 1e3, 3),
            "M_image_bytes": M_IMAGE_BYTES,
            "M_94p3_GiB_bytes": M_94P3_GIB,
            "slack_1p10_ms": round(0.10 * T_H * 1e3, 4),
            "slack_1p31_ms": round(0.31 * T_H * 1e3, 4),
        },
        "sparse_probe_cheater": {},
        "sparse_latency_chain": {},
        "persistent_undetected_saving": {},
        "bulk_rebuild_cheater": {},
    }

    # =========================================================================
    # 3A. Optimal Checkpointed Sparse 128-B Probe Cheater
    # =========================================================================
    print("\n=== 3A. Optimal Checkpointed Sparse 128-B Probe Cheater ===", flush=True)
    # Allocate 1.5 GiB cold-HBM checkpoint pool: 12,288 checkpoints x (64 KiB R_hi + 64 KiB kept pad)
    n_ckpts_cold = 12288  # 12288 * 128 KiB = 1.5 GiB (30x H100's 50 MB L2!)
    d_rhi  = torch.empty((n_ckpts_cold, 16, 256, 4), dtype=torch.int32, device="cuda")
    d_cpad = torch.empty((n_ckpts_cold, 16, 256, 4), dtype=torch.int32, device="cuda")
    d_rhi.random_()
    d_cpad.random_()

    n_probes_batch = 32768  # 32,768 probes per launch (~248 probes/SM)
    d_out128 = torch.empty((n_probes_batch, 32), dtype=torch.int32, device="cuda")
    d_times = torch.empty((2 * 132,), dtype=torch.int64, device="cuda")

    # Measure D in {96, 128, 192, 256} KiB (cold HBM) + D=128 L2-hot + D=128 full-gap (fixed step=127 for cache model)
    sparse_configs = [
        ("cold_D96",  96,  n_ckpts_cold, False),
        ("cold_D128", 128, n_ckpts_cold, False),
        ("cold_D192", 192, n_ckpts_cold, False),
        ("cold_D256", 256, n_ckpts_cold, False),
        ("l2hot_D128", 128, 128,         False),  # 16 MiB pool -> 100% L2-resident (optimistic bound!)
        ("cold_D128_fullgap", 128, n_ckpts_cold, True),  # always step all 128 steps (for 1st-hit cache rebuild cost)
    ]

    for label, D_kib, pool_n, fixed_full in sparse_configs:
        p_ckpt = rng.integers(0, pool_n, size=n_probes_batch, dtype=np.uint32)
        if fixed_full:
            p_step = np.full(n_probes_batch, D_kib - 1, dtype=np.uint32)
        else:
            p_step = rng.integers(0, D_kib, size=n_probes_batch, dtype=np.uint32)
        p_warp = rng.integers(0, 8, size=n_probes_batch, dtype=np.uint32)
        p_t0   = ((p_ckpt & 255) * 128).astype(np.uint32)

        d_pckpt = torch.from_numpy(p_ckpt.view(np.int32)).cuda()
        d_pstep = torch.from_numpy(p_step.view(np.int32)).cuda()
        d_pwarp = torch.from_numpy(p_warp.view(np.int32)).cuda()
        d_pt0   = torch.from_numpy(p_t0.view(np.int32)).cuda()

        fn = lambda tp=0: lib.launch_cheater_sparse_throughput(
            d_rhi.data_ptr(), d_cpad.data_ptr(),
            d_pckpt.data_ptr(), d_pstep.data_ptr(), d_pwarp.data_ptr(), d_pt0.data_ptr(),
            d_out128.data_ptr(), 132, n_probes_batch, tp, stream)

        # Bytes per call = HBM read (128 KiB * n_probes) for pJ/B reference
        hbm_bytes_call = n_probes_batch * 128 * 1024
        s_res = measure_single(fn, d_times, 132, hbm_bytes_call, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        c_res = measure_steady_400w(lambda: fn(0), hbm_bytes_call, torch, warmup_s=0.9, meas_s=2.2, batch_sync=2)

        # Throughput in probes/s at 400 W cap
        probes_per_s_cap = n_probes_batch / (c_res["ms_per_call"] * 1e-3)
        probes_per_s_single = n_probes_batch / (s_res["median_ms"] * 1e-3)
        ns_per_hit_cap = 1e9 / probes_per_s_cap
        ns_per_hit_single = 1e9 / probes_per_s_single
        omega_hit_cap = ns_per_hit_cap / HONEST_NS_PER_PROBE
        omega_hit_single = ns_per_hit_single / HONEST_NS_PER_PROBE
        amp = D_kib / (D_kib - 64.0)
        omega_net_cap = amp * omega_hit_cap
        omega_net_single = amp * omega_hit_single

        entry = {
            "D_kib": D_kib,
            "avg_steps_per_hit": float(np.mean(p_step) + 1.0),
            "pool_ckpts": pool_n,
            "pool_mib": round(pool_n * 128 / 1024.0, 2),
            "hit_amplification": round(amp, 4),
            "single_launch": s_res,
            "steady_400w": c_res,
            "probes_per_s_single": round(probes_per_s_single, 1),
            "probes_per_s_cap": round(probes_per_s_cap, 1),
            "ns_per_hit_single": round(ns_per_hit_single, 3),
            "ns_per_hit_cap": round(ns_per_hit_cap, 3),
            "omega_per_hit_single": round(omega_hit_single, 2),
            "omega_per_hit_cap": round(omega_hit_cap, 2),
            "omega_net_saved_single": round(omega_net_single, 2),
            "omega_net_saved_cap": round(omega_net_cap, 2),
        }
        report["sparse_probe_cheater"][label] = entry
        print(f"  {label:18s} (avg {entry['avg_steps_per_hit']:5.1f} stp, amp={amp:.2f}x) | "
              f"cap={probes_per_s_cap/1e6:.3f} Mprobes/s ({ns_per_hit_cap:6.2f} ns/hit) | "
              f"Omega_hit={omega_hit_cap:6.1f} | Omega_net={omega_net_cap:7.1f} | "
              f"P={c_res.get('power_from_energy_w',0):5.1f}W SM={c_res.get('sm_mhz_median',0):4.0f}MHz", flush=True)

    # =========================================================================
    # 3A-ii. Dependent Single-Probe Latency Chain (unpipelinable!)
    # =========================================================================
    print("\n=== 3A-ii. Dependent Single-Probe Latency Chain (D=128 KiB, avg 64 steps) ===", flush=True)
    d_lsink = torch.empty((132,), dtype=torch.int32, device="cuda")
    for label, n_ctas, pool_n, n_chain in [
        ("1cta_cold_boost",    1,   n_ckpts_cold, 256),
        ("1cta_l2hot_boost",   1,   128,          256),
        ("132cta_cold_400w",   132, n_ckpts_cold, 256),
        ("132cta_l2hot_400w",  132, 128,          256),
    ]:
        fn = lambda tp=0, n_ctas=n_ctas, pool_n=pool_n, n_chain=n_chain: lib.launch_cheater_sparse_latency_chain(
            d_rhi.data_ptr(), d_cpad.data_ptr(), n_ctas, pool_n, 128, n_chain, 42, d_lsink.data_ptr(), tp, stream)
        hbm_b = n_ctas * n_chain * 128 * 1024
        s_res = measure_single(fn, d_times, n_ctas, hbm_b, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        us_single = (s_res["median_ms"] * 1e3) / n_chain
        entry = {"n_ctas": n_ctas, "n_chain": n_chain, "pool_ckpts": pool_n,
                 "single_launch": s_res, "us_per_probe_single": round(us_single, 3)}
        if n_ctas == 132:
            c_res = measure_steady_400w(lambda: fn(0), hbm_b, torch, warmup_s=0.9, meas_s=2.2, batch_sync=2)
            us_cap = (c_res["ms_per_call"] * 1e3) / n_chain
            entry["steady_400w"] = c_res
            entry["us_per_probe_cap"] = round(us_cap, 3)
            print(f"  {label:20s}: single={us_single:.3f} us/probe | cap={us_cap:.3f} us/probe "
                  f"(P={c_res.get('power_from_energy_w',0):.1f}W, SM={c_res.get('sm_mhz_median',0):.0f}MHz)", flush=True)
        else:
            print(f"  {label:20s}: single={us_single:.3f} us/probe (boost clock)", flush=True)
        report["sparse_latency_chain"][label] = entry

    # Compute Persistent Undetected Saving % at 1.10 T_h and 1.31 T_h!
    print("\n=== 3A-iii. Persistent Undetected Saving % (Accounting Chain Model, M=94,304 MiB) ===", flush=True)
    hit_s_cap = report["sparse_probe_cheater"]["cold_D128"]["ns_per_hit_cap"] * 1e-9
    full_gap_s_cap = report["sparse_probe_cheater"]["cold_D128_fullgap"]["ns_per_hit_cap"] * 1e-9
    lat_s_cap = report["sparse_latency_chain"]["132cta_cold_400w"]["us_per_probe_cap"] * 1e-6
    lat_s_boost = report["sparse_latency_chain"]["1cta_cold_boost"]["us_per_probe_single"] * 1e-6
    hit_s_l2 = report["sparse_probe_cheater"]["l2hot_D128"]["ns_per_hit_cap"] * 1e-9

    profiles = [
        ("measured_cold_no_cache_strict",   hit_s_cap, full_gap_s_cap, lat_s_cap,   0.00, 0.4, False),
        ("measured_cold_no_cache_central",  hit_s_cap, full_gap_s_cap, lat_s_cap,   0.07, 0.4, False),
        ("measured_cold_no_cache_strong",   hit_s_cap, full_gap_s_cap, lat_s_boost, 0.15, 0.2, False),
        ("measured_cold_with_80MB_cache_central", hit_s_cap, full_gap_s_cap, lat_s_cap,   0.07, 0.4, True),
        ("measured_cold_with_80MB_cache_strong",  hit_s_cap, full_gap_s_cap, lat_s_boost, 0.15, 0.2, True),
        ("optimistic_l2hot_with_80MB_cache_strong", hit_s_l2, full_gap_s_cap * 0.7, lat_s_boost, 0.15, 0.2, True),
    ]
    for pname, hs, fgs, ls, phi, kappa, uc in profiles:
        s110 = solve_max_undetected_s(1.10, 128, hs, fgs, ls, phi, kappa, uc)
        s131 = solve_max_undetected_s(1.31, 128, hs, fgs, ls, phi, kappa, uc)
        s3x  = solve_max_undetected_s(3.0 * 1.31, 128, hs, fgs, ls, phi, kappa, uc)
        report["persistent_undetected_saving"][pname] = {
            "phi": phi, "kappa": kappa, "cache_80MB": uc,
            "lat_us": round(ls * 1e6, 3),
            "undetected_pct_1p10_Th": round(100.0 * s110, 4),
            "undetected_pct_1p31_Th": round(100.0 * s131, 4),
            "undetected_pct_3x_1p31_Th": round(100.0 * s3x, 4),
            "undetected_MiB_1p10_Th": round(s110 * 94304.0, 1),
            "undetected_MiB_1p31_Th": round(s131 * 94304.0, 1),
        }
        print(f"  {pname:42s}: 1.10 T_h = {100*s110:.4f}% ({s110*94304:.1f} MiB) | "
              f"1.31 T_h = {100*s131:.4f}% ({s131*94304:.1f} MiB) | 3x1.31 = {100*s3x:.3f}%", flush=True)

    del d_rhi, d_cpad, d_out128
    torch.cuda.empty_cache()

    # =========================================================================
    # 3B. Bulk / Time-Shared Rebuild Cheater (8 GiB HBM write, S in {132, 64, 32, 16})
    # =========================================================================
    print("\n=== 3B. Bulk / Time-Shared Rebuild Cheater (~8 GiB HBM write, 400 W cap) ===", flush=True)
    base_bytes = 132 * 63744 * 1024  # 8,616,148,992 B
    d_dst = torch.empty((base_bytes // 4,), dtype=torch.int32, device="cuda")

    for S in (132, 64, 32, 16):
        steps_s = (base_bytes // (S * 1024)) & ~127
        blk4_s = steps_s // 4
        b_s = S * steps_s * 1024
        for lag in ((5, 9) if S == 132 else (5,)):
            label = f"S={S}_lag{lag}"
            fn = lambda tp=0, S=S, blk4_s=blk4_s, lag=lag: lib.launch_cheater_bulk_rebuild_u4(
                d_dst.data_ptr(), S, blk4_s, KEY0, KEY1, lag, tp, stream)
            s_res = measure_single(fn, d_times, S, b_s, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
            c_res = measure_steady_400w(lambda fn=fn: fn(0), b_s, torch, warmup_s=0.9, meas_s=2.2, batch_sync=4)

            gbs_cap = c_res["gb_per_s"]
            gbs_single = s_res["gb_per_s"]
            # MB regenerated in 1 ms = GB/s * 1.0 (in decimal MB; MiB = GB/s * 1e9 / 2^20 / 1e3)
            mb_per_ms_cap = gbs_cap
            mib_per_ms_cap = gbs_cap * 1e6 / (1024.0 * 1024.0)

            # Time-shared undetected % of challenged image at 1.10 T_h (0.1863 ms) and 1.31 T_h (0.5775 ms)
            # Check BOTH cap rate and single-launch burst rate (a burst of 0.186-0.577 ms runs at single-launch boost clock!)
            slack_110 = 0.10 * T_H  # 0.1863 ms
            slack_131 = 0.31 * T_H  # 0.57753 ms
            ts_110_cap_M    = 100.0 * (slack_110 * gbs_cap * 1e9) / M_IMAGE_BYTES
            ts_131_cap_M    = 100.0 * (slack_131 * gbs_cap * 1e9) / M_IMAGE_BYTES
            ts_110_single_M = 100.0 * (slack_110 * gbs_single * 1e9) / M_IMAGE_BYTES
            ts_131_single_M = 100.0 * (slack_131 * gbs_single * 1e9) / M_IMAGE_BYTES
            ts_110_cap_943  = 100.0 * (slack_110 * gbs_cap * 1e9) / M_94P3_GIB
            ts_131_cap_943  = 100.0 * (slack_131 * gbs_cap * 1e9) / M_94P3_GIB

            entry = {
                "n_streams": S,
                "lag": lag,
                "bytes": b_s,
                "single_launch": s_res,
                "steady_400w": c_res,
                "MB_in_1ms_cap": round(mb_per_ms_cap, 2),
                "MiB_in_1ms_cap": round(mib_per_ms_cap, 2),
                "MB_in_1ms_single": round(gbs_single, 2),
                "timeshared_pct_M94304MiB_1p10_cap": round(ts_110_cap_M, 4),
                "timeshared_pct_M94304MiB_1p31_cap": round(ts_131_cap_M, 4),
                "timeshared_pct_M94304MiB_1p10_single": round(ts_110_single_M, 4),
                "timeshared_pct_M94304MiB_1p31_single": round(ts_131_single_M, 4),
                "timeshared_pct_94p3GiB_1p10_cap": round(ts_110_cap_943, 4),
                "timeshared_pct_94p3GiB_1p31_cap": round(ts_131_cap_943, 4),
            }
            report["bulk_rebuild_cheater"][label] = entry
            print(f"  {label:12s} | single={gbs_single:7.1f} GB/s | cap={gbs_cap:7.1f} GB/s ({mb_per_ms_cap:6.1f} MB/ms) | "
                  f"P={c_res.get('power_from_energy_w',0):5.1f}W SM={c_res.get('sm_mhz_median',0):4.0f}MHz | "
                  f"1.10 T_h={ts_110_cap_M:.3f}% (burst {ts_110_single_M:.3f}%) | "
                  f"1.31 T_h={ts_131_cap_M:.3f}% (burst {ts_131_single_M:.3f}%)", flush=True)

    out_path = os.path.join(OUT_DIR, "bench_cheater.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
