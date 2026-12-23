#!/usr/bin/env python3
"""
Experiment 2: Publication-grade GPU evaluation of Honest SRP-128K kernels on H100 NVL (400 W cap).
Measures:
  2A. 8.0244 GiB Streaming Suite (read_only, srp128k readonly T/orig/u32/lag5/lag9, 192K, 256K Cluster DSMEM,
      copy_full, srp128k decode_full) — both single-launch (%globaltimer) and steady-state 400 W cap (>=2.8s, drop 0.8s).
  2B. Honest decode_readonly stream-count sweep (S in {132, 64, 32, 16}, ~8 GiB).
  2C. Fused SRP-128K-T + BF16 GEMV/GEMM on REAL Qwen3-32B gate_up [51200, 5120] (B = 1, 8, 64):
      matched plain kernel vs fused SRP-128K-T kernel vs cuBLAS torch.mm — single-launch & steady-state 400 W cap!
"""
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_guard
from verify_bitexact import load_lib, load_qwen3_gate_up, pack_W_for_gemv_b1, pack_W_for_mma, KEY0, KEY1

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def measure_single(launch_fn, d_times, n_ctas, total_bytes, torch, n_warmup=2, n_iters=9, sleep_s=0.015):
    """Measure single-launch GPU span via %globaltimer (min start across CTAs to max end across CTAs)."""
    for _ in range(n_warmup):
        assert launch_fn(d_times.data_ptr()) == 0
        torch.cuda.synchronize()
    spans_ms = []
    for _ in range(n_iters):
        time.sleep(sleep_s)
        assert launch_fn(d_times.data_ptr()) == 0
        torch.cuda.synchronize()
        t = d_times[:2 * n_ctas].cpu().numpy().view(np.uint64).reshape(n_ctas, 2)
        span_ns = int(t[:, 1].max() - t[:, 0].min())
        spans_ms.append(span_ns / 1e6)
    med_ms = float(np.median(spans_ms))
    gbs = total_bytes / (med_ms * 1e-3) / 1e9
    return dict(
        n=n_iters,
        median_ms=round(med_ms, 4),
        min_ms=round(float(np.min(spans_ms)), 4),
        max_ms=round(float(np.max(spans_ms)), 4),
        gb_per_s=round(gbs, 2),
    )


def measure_single_event(launch_fn, total_bytes, torch, n_warmup=3, n_iters=15, sleep_s=0.010):
    """Measure single-launch via CUDA events (for cuBLAS torch.mm which doesn't write %globaltimer)."""
    for _ in range(n_warmup):
        launch_fn()
        torch.cuda.synchronize()
    ms_list = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(n_iters):
        time.sleep(sleep_s)
        ev0.record()
        launch_fn()
        ev1.record()
        torch.cuda.synchronize()
        ms_list.append(ev0.elapsed_time(ev1))
    med_ms = float(np.median(ms_list))
    gbs = total_bytes / (med_ms * 1e-3) / 1e9
    return dict(
        n=n_iters,
        median_ms=round(med_ms, 4),
        min_ms=round(float(np.min(ms_list)), 4),
        max_ms=round(float(np.max(ms_list)), 4),
        gb_per_s=round(gbs, 2),
    )


def measure_steady_400w(launch_fn, bytes_per_call, torch, warmup_s=0.9, meas_s=2.2, batch_sync=4):
    """Run back-to-back launches for >= warmup_s + meas_s (~3.1 s total), dropping first warmup_s
    so GPU reaches steady-state 400 W power cap & settled SM clock. Logs NVML energy -> exact pJ/B."""
    sampler = gpu_guard.NVMLSampler(period=0.01)
    try:
        # Warm-up until >= warmup_s elapsed
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < warmup_s:
            for _ in range(batch_sync):
                launch_fn()
            torch.cuda.synchronize()

        # Measurement window
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_calls = 0
        while True:
            for _ in range(batch_sync):
                launch_fn()
            n_calls += batch_sync
            torch.cuda.synchronize()
            if time.perf_counter() - t0 >= meas_s:
                break
        t1 = time.perf_counter()
        dur = t1 - t0
        total_bytes = n_calls * bytes_per_call
        gbs = total_bytes / dur / 1e9
        ms_per_call = (dur / n_calls) * 1e3
        nv = sampler.window(t0, t1, total_bytes=total_bytes)
        nv["n_calls"] = n_calls
        nv["ms_per_call"] = round(ms_per_call, 4)
        nv["gb_per_s"] = round(gbs, 2)
        return nv
    finally:
        sampler.stop()


def main():
    pre = gpu_guard.check_gpu_idle_before_run()
    print("GPU pre-check:", pre, flush=True)
    import torch
    assert torch.cuda.device_count() == 1
    lib = load_lib()
    stream = torch.cuda.current_stream().cuda_stream

    report = {"gpu_pre": pre, "streaming_8GiB": {}, "stream_count_sweep": {}, "fused_gemv_qwen3_32b": {}}

    # =========================================================================
    # 2A. 8.0244 GiB Streaming Suite (132 streams x 63,744 steps = 8,616,148,992 B)
    # =========================================================================
    n_streams = 132
    n_steps = 63744  # lcm(128, 192, 256) * 83 -> exact multiple of 128, 192, 256!
    n_blocks4 = n_steps // 4  # 15936
    buf_bytes = n_streams * n_steps * 1024  # 8,616,148,992 B = 8.0244 GiB
    print(f"\n=== 2A. Streaming Suite ({buf_bytes / 2**30:.4f} GiB = {buf_bytes / 1e9:.4f} GB, {n_streams} streams) ===", flush=True)

    d_src = torch.empty((buf_bytes // 4,), dtype=torch.int32, device="cuda")
    d_src.fill_(0x5A5A5A5A)
    d_dst = torch.empty_like(d_src)
    d_sink = torch.empty((n_streams * 256,), dtype=torch.int32, device="cuda")
    d_times = torch.empty((2 * n_streams,), dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()

    # For copy_full and decode_full, follow COST_MODEL.md T11 convention:
    # report logical stream bytes (8.616 GB) AND note HBM traffic is 2x (read + write)
    stream_cases = [
        ("read_only_u4", 1,
         lambda tp: lib.launch_read_only_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, tp, stream)),
        ("read_only_u32", 1,
         lambda tp: lib.launch_read_only_u32(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_steps, tp, stream)),
        ("srp128k_decode_readonly_u4_T_lag5", 1,
         lambda tp: lib.launch_srp128k_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 0, 5, tp, stream)),
        ("srp128k_decode_readonly_u4_T_lag9", 1,
         lambda tp: lib.launch_srp128k_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 0, 9, tp, stream)),
        ("srp128k_decode_readonly_u4_orig4alu_lag5", 1,
         lambda tp: lib.launch_srp128k_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 1, 5, tp, stream)),
        ("srp128k_decode_readonly_u32_T_lag5", 1,
         lambda tp: lib.launch_srp128k_decode_readonly_u32(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_steps, KEY0, KEY1, tp, stream)),
        ("srp192k_decode_readonly_u4_T_lag5", 1,
         lambda tp: lib.launch_srp192k_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, tp, stream)),
        ("srp256k_cluster_decode_readonly_u4_lag5", 1,
         lambda tp: lib.launch_srp256k_cluster_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 5, tp, stream)),
        ("srp256k_cluster_decode_readonly_u4_lag9", 1,
         lambda tp: lib.launch_srp256k_cluster_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 9, tp, stream)),
        ("copy_full_u4", 2,
         lambda tp: lib.launch_copy_full_u4(d_src.data_ptr(), d_dst.data_ptr(), n_streams, n_blocks4, tp, stream)),
        ("srp128k_decode_full_u4_T_lag5", 2,
         lambda tp: lib.launch_srp128k_decode_full_u4(d_src.data_ptr(), d_dst.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 0, 5, tp, stream)),
        ("srp128k_decode_full_u4_T_lag9", 2,
         lambda tp: lib.launch_srp128k_decode_full_u4(d_src.data_ptr(), d_dst.data_ptr(), n_streams, n_blocks4, KEY0, KEY1, 0, 9, tp, stream)),
    ]

    for name, rw_mult, fn in stream_cases:
        s_res = measure_single(fn, d_times, n_streams, buf_bytes, torch, n_warmup=2, n_iters=9, sleep_s=0.015)
        c_res = measure_steady_400w(lambda: fn(0), buf_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=8)
        entry = {
            "logical_bytes": buf_bytes,
            "hbm_rw_multiplier": rw_mult,
            "single_launch": s_res,
            "steady_400w": c_res,
        }
        report["streaming_8GiB"][name] = entry
        print(f"  {name:42s} | single={s_res['gb_per_s']:7.1f} GB/s ({s_res['median_ms']:.3f} ms) | "
              f"cap={c_res['gb_per_s']:7.1f} GB/s | P={c_res.get('power_from_energy_w', 0):5.1f} W | "
              f"SM={c_res.get('sm_mhz_median', 0):4.0f} MHz | {c_res.get('pj_per_byte', 0):6.2f} pJ/B", flush=True)

    # Compute key ratios against read_only_u4 and copy_full_u4
    ro_cap = report["streaming_8GiB"]["read_only_u4"]["steady_400w"]["gb_per_s"]
    ro_pj  = report["streaming_8GiB"]["read_only_u4"]["steady_400w"]["pj_per_byte"]
    cp_cap = report["streaming_8GiB"]["copy_full_u4"]["steady_400w"]["gb_per_s"]
    print("\n  --- Honest Overhead Ratios at 400 W Cap (vs read_only_u4) ---")
    for name in (
        "srp128k_decode_readonly_u4_T_lag5",
        "srp128k_decode_readonly_u4_T_lag9",
        "srp128k_decode_readonly_u4_orig4alu_lag5",
        "srp128k_decode_readonly_u32_T_lag5",
        "srp192k_decode_readonly_u4_T_lag5",
        "srp256k_cluster_decode_readonly_u4_lag5",
        "srp256k_cluster_decode_readonly_u4_lag9",
    ):
        g = report["streaming_8GiB"][name]["steady_400w"]["gb_per_s"]
        pj = report["streaming_8GiB"][name]["steady_400w"]["pj_per_byte"]
        slowdown = ro_cap / g
        report["streaming_8GiB"][name]["cap_slowdown_vs_read_only_u4"] = round(slowdown, 4)
        report["streaming_8GiB"][name]["delta_pj_per_byte_vs_read_only_u4"] = round(pj - ro_pj, 3)
        print(f"    {name:42s}: x{slowdown:.4f} (r={g/ro_cap:.4f}), delta_E={pj - ro_pj:+.2f} pJ/B")
    for name in ("srp128k_decode_full_u4_T_lag5", "srp128k_decode_full_u4_T_lag9"):
        g = report["streaming_8GiB"][name]["steady_400w"]["gb_per_s"]
        slowdown_cp = cp_cap / g
        report["streaming_8GiB"][name]["cap_slowdown_vs_copy_full_u4"] = round(slowdown_cp, 4)
        print(f"    {name:42s} vs copy_full: x{slowdown_cp:.4f}")

    # =========================================================================
    # 2B. Honest decode_readonly Stream-Count Sweep (S in {132, 64, 32, 16}, ~8 GiB)
    # =========================================================================
    print("\n=== 2B. Honest decode_readonly Stream-Count Sweep (S in {132, 64, 32, 16}) ===", flush=True)
    for S in (132, 64, 32, 16):
        steps_s = (buf_bytes // (S * 1024)) & ~127
        blk4_s = steps_s // 4
        b_s = S * steps_s * 1024
        fn = lambda tp, S=S, blk4_s=blk4_s: lib.launch_srp128k_decode_readonly_u4(
            d_src.data_ptr(), d_sink.data_ptr(), S, blk4_s, KEY0, KEY1, 0, 5, tp, stream)
        s_res = measure_single(fn, d_times, S, b_s, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        c_res = measure_steady_400w(lambda fn=fn: fn(0), b_s, torch, warmup_s=0.8, meas_s=2.0, batch_sync=4)
        report["stream_count_sweep"][f"S={S}"] = {
            "n_streams": S,
            "steps_per_stream": steps_s,
            "bytes": b_s,
            "single_launch": s_res,
            "steady_400w": c_res,
        }
        print(f"  S={S:3d} ({b_s/2**30:.3f} GiB) | single={s_res['gb_per_s']:7.1f} GB/s | "
              f"cap={c_res['gb_per_s']:7.1f} GB/s | P={c_res.get('power_from_energy_w', 0):5.1f} W | "
              f"SM={c_res.get('sm_mhz_median', 0):4.0f} MHz | {c_res.get('pj_per_byte', 0):6.2f} pJ/B", flush=True)

    del d_src, d_dst, d_sink
    torch.cuda.empty_cache()

    # =========================================================================
    # 2C. Fused SRP-128K-T + BF16 GEMV/GEMM on REAL Qwen3-32B gate_up [51200, 5120]
    # =========================================================================
    print("\n=== 2C. Fused SRP-128K-T + BF16 GEMV/GEMM (Qwen3-32B gate_up [51200, 5120], B=1, 8, 64) ===", flush=True)
    W_cpu = load_qwen3_gate_up(torch)
    W_gpu = W_cpu.cuda()
    M, K = W_gpu.shape
    w_bytes = M * K * 2  # 524,288,000 B = 500.0 MiB (10x H100's 50 MB L2!)
    # Make 2 distinct weight buffer copies (1 GiB total) and alternate calls so L2 cache reuse is strictly 0%
    W_gpu_2 = W_gpu.clone()
    W_b1_0 = pack_W_for_gemv_b1(W_gpu, torch)
    W_b1_1 = W_b1_0.clone()
    W_mma_0 = pack_W_for_mma(W_gpu, torch)
    W_mma_1 = W_mma_0.clone()

    torch.manual_seed(42)
    X64 = torch.randn((64, K), dtype=torch.bfloat16, device="cuda") * 0.1
    Y64 = torch.empty((64, M), dtype=torch.bfloat16, device="cuda")
    Y1  = torch.empty((M,), dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()

    for B in (1, 8, 64):
        print(f"\n  --- Batch B = {B} (W = {w_bytes/1e6:.2f} MB, 2*M*K*B = {2*M*K*B/1e9:.3f} GFLOP) ---", flush=True)
        Xb = X64[:B].contiguous()
        Yb = Y64[:B].contiguous()
        # cuBLAS torch.mm(Xb, W.T) alternating 2 copies
        idx_c = [0]
        def run_cublas():
            w = W_gpu if (idx_c[0] & 1) == 0 else W_gpu_2
            idx_c[0] += 1
            torch.mm(Xb, w.T, out=Yb)
        cb_single = measure_single_event(run_cublas, w_bytes, torch, n_warmup=5, n_iters=15, sleep_s=0.010)
        cb_cap    = measure_steady_400w(run_cublas, w_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=16)

        if B == 1:
            idx_p, idx_f = [0], [0]
            def run_plain(tp=0):
                w = W_b1_0 if (idx_p[0] & 1) == 0 else W_b1_1
                idx_p[0] += 1
                return lib.launch_gemv_b1(w.data_ptr(), Xb.data_ptr(), Y1.data_ptr(), M, K, 132, 0, KEY0, KEY1, tp, stream)
            def run_fused(tp=0):
                w = W_b1_0 if (idx_f[0] & 1) == 0 else W_b1_1
                idx_f[0] += 1
                return lib.launch_gemv_b1(w.data_ptr(), Xb.data_ptr(), Y1.data_ptr(), M, K, 132, 1, KEY0, KEY1, tp, stream)
        else:
            idx_p, idx_f = [0], [0]
            def run_plain(tp=0, B=B):
                w = W_mma_0 if (idx_p[0] & 1) == 0 else W_mma_1
                idx_p[0] += 1
                return lib.launch_gemm_mma(w.data_ptr(), Xb.data_ptr(), Yb.data_ptr(), M, K, B, 132, 0, KEY0, KEY1, tp, stream)
            def run_fused(tp=0, B=B):
                w = W_mma_0 if (idx_f[0] & 1) == 0 else W_mma_1
                idx_f[0] += 1
                return lib.launch_gemm_mma(w.data_ptr(), Xb.data_ptr(), Yb.data_ptr(), M, K, B, 132, 1, KEY0, KEY1, tp, stream)

        pl_single = measure_single(run_plain, d_times, 132, w_bytes, torch, n_warmup=3, n_iters=15, sleep_s=0.010)
        pl_cap    = measure_steady_400w(lambda: run_plain(0), w_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=16)
        fu_single = measure_single(run_fused, d_times, 132, w_bytes, torch, n_warmup=3, n_iters=15, sleep_s=0.010)
        fu_cap    = measure_steady_400w(lambda: run_fused(0), w_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=16)

        ratio_vs_plain_single = fu_single["median_ms"] / pl_single["median_ms"]
        ratio_vs_plain_cap    = fu_cap["ms_per_call"] / pl_cap["ms_per_call"]
        ratio_vs_cublas_cap   = fu_cap["ms_per_call"] / cb_cap["ms_per_call"]
        plain_vs_cublas_cap   = pl_cap["ms_per_call"] / cb_cap["ms_per_call"]

        b_entry = {
            "batch": B,
            "weight_bytes": w_bytes,
            "cublas_torch_mm": {"single_launch": cb_single, "steady_400w": cb_cap},
            "plain_matched":   {"single_launch": pl_single, "steady_400w": pl_cap},
            "fused_srp128k":   {"single_launch": fu_single, "steady_400w": fu_cap},
            "overhead_fused_vs_plain_single": round(ratio_vs_plain_single, 4),
            "overhead_fused_vs_plain_cap":    round(ratio_vs_plain_cap, 4),
            "overhead_fused_vs_cublas_cap":   round(ratio_vs_cublas_cap, 4),
            "ratio_plain_vs_cublas_cap":      round(plain_vs_cublas_cap, 4),
        }
        report["fused_gemv_qwen3_32b"][f"B={B}"] = b_entry
        print(f"    cuBLAS torch.mm : single={cb_single['median_ms']:.4f} ms ({cb_single['gb_per_s']:6.1f} GB/s) | "
              f"cap={cb_cap['ms_per_call']:.4f} ms ({cb_cap['gb_per_s']:6.1f} GB/s, P={cb_cap.get('power_from_energy_w',0):.1f}W, SM={cb_cap.get('sm_mhz_median',0):.0f}MHz, {cb_cap.get('pj_per_byte',0):.1f} pJ/B)")
        print(f"    plain_matched   : single={pl_single['median_ms']:.4f} ms ({pl_single['gb_per_s']:6.1f} GB/s) | "
              f"cap={pl_cap['ms_per_call']:.4f} ms ({pl_cap['gb_per_s']:6.1f} GB/s, P={pl_cap.get('power_from_energy_w',0):.1f}W, SM={pl_cap.get('sm_mhz_median',0):.0f}MHz, {pl_cap.get('pj_per_byte',0):.1f} pJ/B)")
        print(f"    fused_srp128k   : single={fu_single['median_ms']:.4f} ms ({fu_single['gb_per_s']:6.1f} GB/s) | "
              f"cap={fu_cap['ms_per_call']:.4f} ms ({fu_cap['gb_per_s']:6.1f} GB/s, P={fu_cap.get('power_from_energy_w',0):.1f}W, SM={fu_cap.get('sm_mhz_median',0):.0f}MHz, {fu_cap.get('pj_per_byte',0):.1f} pJ/B)")
        print(f"    ==> Fused/Plain (cap): x{ratio_vs_plain_cap:.4f} (single: x{ratio_vs_plain_single:.4f}) | "
              f"Fused/cuBLAS (cap): x{ratio_vs_cublas_cap:.4f} | Plain/cuBLAS (cap): x{plain_vs_cublas_cap:.4f}", flush=True)

    out_path = os.path.join(OUT_DIR, "bench_honest.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
