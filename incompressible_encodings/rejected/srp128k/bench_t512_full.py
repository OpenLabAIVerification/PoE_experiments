#!/usr/bin/env python3
"""
Bit-exact verification + full 400 W cap GPU benchmarks for SRP-128K-T512 (512t, ILP=4, 128 KiB ring):
  - Bit-exact vs CPU reference for streaming, bulk rebuild, cheater sparse 128-B probes (256 random probes)
  - Bit-exact plain==fused and vs torch.mm on REAL Qwen3-32B gate_up [51200, 5120] for B = 1, 8, 64
  - 8.0244 GiB streaming: decode_readonly, decode_full, bulk_rebuild (S in {132, 64, 32, 16})
  - Fused SRP-128K-T512 + BF16 GEMV/GEMM (B = 1, 8, 64) vs matched Plain vs cuBLAS torch.mm (400 W cap!)
  - Optimal Checkpointed Sparse 128-B Probe Cheater (cold 1.5 GiB HBM + L2-hot, D in {128, 192, 256} KiB)
    & Dependent Latency Chain -> measured Omega_net and persistent undetected saving % for T512!
"""
import ctypes
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_guard
from cpu_cryptanalysis import init_ring, rotr32
from verify_bitexact import load_qwen3_gate_up, KEY0, KEY1
from bench_honest import measure_single, measure_single_event, measure_steady_400w
from bench_cheater import (
    HONEST_NS_PER_PROBE, T_H, M_IMAGE_BYTES, M_94P3_GIB,
    solve_max_undetected_s,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_t512_lib():
    lib = ctypes.CDLL(os.path.join(OUT_DIR, "libsrp_t512.so"))
    vp, u32, i32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32
    sigs = {
        "launch_t512_decode_readonly_u4": [vp, vp, u32, u32, u32, u32, vp, vp],
        "launch_t512_decode_full_u4": [vp, vp, u32, u32, u32, u32, vp, vp],
        "launch_t512_bulk_rebuild_u4": [vp, u32, u32, u32, u32, vp, vp],
        "launch_t512_generate_checkpoints_and_pad": [vp, vp, vp, u32, u32, u32, u32, u32, u32, vp],
        "launch_t512_cheater_sparse_throughput": [vp, vp, vp, vp, vp, vp, vp, u32, u32, vp, vp],
        "launch_t512_cheater_sparse_latency_chain": [vp, vp, u32, u32, u32, u32, u32, vp, vp, vp],
        "launch_t512_gemv_b1": [vp, vp, vp, u32, u32, u32, i32, u32, u32, vp, vp],
        "launch_t512_gemm_b8": [vp, vp, vp, u32, u32, u32, i32, u32, u32, vp, vp],
        "launch_t512_gemm_b64": [vp, vp, vp, u32, u32, u32, i32, u32, u32, vp, vp],
    }
    for k, v in sigs.items():
        fn = getattr(lib, k)
        fn.argtypes = v
        fn.restype = ctypes.c_int
    return lib


def run_t512_cpu(stream_id, n_steps):
    R = init_ring(stream_id, KEY0, KEY1, N=64, W=512)
    tids = np.arange(512)
    tap_idx = (tids * 139 + 114) % 512
    prev_idx = (tids // 32) * 32 + ((tids % 32 + 1) % 32)
    pad = np.empty((n_steps, 512), dtype=np.uint32)
    with np.errstate(over="ignore"):
        for t in range(n_steps):
            s = t & 63
            r_old = R[s]
            r_prev = R[(t - 4) & 63][prev_idx]
            r_tap = R[(t - 5) & 63][tap_idx]
            r_half = R[(t - 32) & 63]
            sc_odd = np.uint32((((t + 1) * 0x9E3779B9) & 0xFFFFFFFF) | 1)
            x = rotr32(r_old + r_prev + r_tap, 13)
            nw = x * (x + x + sc_odd) + r_old
            R[s] = nw
            pad[t] = nw ^ r_half
    return pad


def pack_W_t512_b1(W_bf16, torch):
    """Pack W [M=51200, K=5120] BF16 for k_t512_gemv_b1:
    [M/16=3200 groups, K/256=20 tiles, 16 warps, 32 lanes, 8 bf16]."""
    M, K = W_bf16.shape
    return W_bf16.view(M // 16, 16, K // 256, 32, 8).permute(0, 2, 1, 3, 4).contiguous().view(-1)


def pack_W_t512_mma(W_bf16, torch):
    """Pack W [M=51200, K=5120] BF16 for k_t512_gemm_b8 / b64 (8 M-warps x 2 K-warps = 16 warps):
    [M/128=400, K/32=160, 8 M-warps, 2 K-warps, 8 groupID, 4 t_in_g, 2 k_halves, 2 row_halves]."""
    M, K = W_bf16.shape
    W_u32 = W_bf16.view(torch.int32).view(M, K // 2)
    # [M/128, 8 M-warps, 2 row_halves, 8 groupID, K/32, 2 K-warps, 2 k_halves, 4 t_in_g]
    W_v = W_u32.view(M // 128, 8, 2, 8, K // 32, 2, 2, 4)
    # Output: [M/128, K/32, 8 M-warps, 2 K-warps, 8 groupID, 4 t_in_g, 2 k_halves, 2 row_halves]
    return W_v.permute(0, 4, 1, 5, 3, 7, 6, 2).contiguous().view(-1)


def main():
    pre = gpu_guard.check_gpu_idle_before_run()
    print("GPU pre-check:", pre, flush=True)
    import torch
    lib = load_t512_lib()
    stream = torch.cuda.current_stream().cuda_stream
    rng = np.random.default_rng(2026)

    report = {
        "gpu_pre": pre,
        "verify": {},
        "streaming_8GiB": {},
        "fused_gemv_t512": {},
        "cheater_sparse_t512": {},
        "cheater_latency_t512": {},
        "persistent_undetected_t512": {},
        "bulk_rebuild_t512": {},
    }

    # =========================================================================
    # 1. Bit-exact Verification
    # =========================================================================
    print("\n=== 1. Bit-exact Verification (SRP-128K-T512) ===", flush=True)
    n_s, n_steps = 4, 128
    n_blk4 = n_steps // 4
    src_np = rng.integers(0, 1 << 32, size=(n_s, n_blk4, 512, 4), dtype=np.uint32)
    cpu_pads = np.stack([run_t512_cpu(s, n_steps) for s in range(n_s)])
    cpu_pads_u4 = np.ascontiguousarray(cpu_pads.reshape(n_s, n_blk4, 4, 512).transpose(0, 1, 3, 2))

    d_src = torch.from_numpy(src_np.view(np.int32)).cuda()
    d_dst = torch.empty_like(d_src)
    d_sink = torch.empty((n_s, 512), dtype=torch.int32, device="cuda")

    assert lib.launch_t512_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), n_s, n_blk4, KEY0, KEY1, 0, stream) == 0
    torch.cuda.synchronize()
    exp_sink = np.bitwise_xor.reduce(np.bitwise_xor.reduce(src_np ^ cpu_pads_u4, axis=1), axis=2)
    assert np.array_equal(d_sink.cpu().numpy().view(np.uint32), exp_sink)
    print("  t512_decode_readonly_u4: BIT-EXACT PASS")

    assert lib.launch_t512_decode_full_u4(d_src.data_ptr(), d_dst.data_ptr(), n_s, n_blk4, KEY0, KEY1, 0, stream) == 0
    torch.cuda.synchronize()
    assert np.array_equal(d_dst.cpu().numpy().view(np.uint32), src_np ^ cpu_pads_u4)
    print("  t512_decode_full_u4    : BIT-EXACT PASS")

    assert lib.launch_t512_bulk_rebuild_u4(d_dst.data_ptr(), n_s, n_blk4, KEY0, KEY1, 0, stream) == 0
    torch.cuda.synchronize()
    assert np.array_equal(d_dst.cpu().numpy().view(np.uint32), cpu_pads_u4)
    print("  t512_bulk_rebuild_u4   : BIT-EXACT PASS")

    # Verify cheater sparse 128-B probe reconstruction (256 random probes)
    ch_blk4, ckpts_ps = 80, 2
    n_ckpts = n_s * ckpts_ps
    d_rhi  = torch.empty((n_ckpts, 8, 512, 4), dtype=torch.int32, device="cuda")
    d_cpad = torch.empty((n_ckpts, 8, 512, 4), dtype=torch.int32, device="cuda")
    d_full = torch.empty((n_s, ch_blk4, 512, 4), dtype=torch.int32, device="cuda")
    assert lib.launch_t512_generate_checkpoints_and_pad(d_rhi.data_ptr(), d_cpad.data_ptr(), d_full.data_ptr(),
                                                        n_s, ch_blk4, 24, ckpts_ps, KEY0, KEY1, stream) == 0
    torch.cuda.synchronize()
    full_sw = d_full.cpu().numpy().view(np.uint32).transpose(0, 1, 3, 2).reshape(n_s, ch_blk4 * 4, 512)
    n_p = 256
    p_ckpt = rng.integers(0, n_ckpts, size=n_p, dtype=np.uint32)
    p_step = rng.integers(0, 64, size=n_p, dtype=np.uint32)  # 64 steps x 2 KiB = 128 KiB gap!
    p_warp = rng.integers(0, 16, size=n_p, dtype=np.uint32)
    p_t0   = ((16 + (p_ckpt % ckpts_ps) * 24) * 4).astype(np.uint32)
    d_pc0 = torch.from_numpy(p_ckpt.view(np.int32)).cuda()
    d_ps0 = torch.from_numpy(p_step.view(np.int32)).cuda()
    d_pw0 = torch.from_numpy(p_warp.view(np.int32)).cuda()
    d_pt0 = torch.from_numpy(p_t0.view(np.int32)).cuda()
    d_out128 = torch.empty((n_p, 32), dtype=torch.int32, device="cuda")
    assert lib.launch_t512_cheater_sparse_throughput(
        d_rhi.data_ptr(), d_cpad.data_ptr(),
        d_pc0.data_ptr(), d_ps0.data_ptr(), d_pw0.data_ptr(), d_pt0.data_ptr(),
        d_out128.data_ptr(), 4, n_p, 0, stream) == 0
    torch.cuda.synchronize()
    got_p = d_out128.cpu().numpy().view(np.uint32)
    for i in range(n_p):
        sid = int(p_ckpt[i] // ckpts_ps)
        abs_t = int(p_t0[i] + p_step[i])
        w = int(p_warp[i])
        assert np.array_equal(got_p[i], full_sw[sid, abs_t, w * 32:(w + 1) * 32]), f"T512 probe {i} mismatch"
    print("  t512_cheater_sparse (256 random 128-B probes): BIT-EXACT PASS")
    report["verify"]["streaming_and_cheater"] = "PASS"
    del d_src, d_dst, d_sink, d_rhi, d_cpad, d_full, d_out128

    # =========================================================================
    # 2. 8.0244 GiB Streaming & Bulk Rebuild (T512)
    # =========================================================================
    print("\n=== 2. T512 8.0244 GiB Streaming & Bulk Rebuild (400 W cap) ===", flush=True)
    buf_bytes = 132 * 63744 * 1024  # 8,616,148,992 B
    blk4_132 = (63744 // 2) // 4    # 7968 (512t -> 2 KiB/step -> 8 KiB/blk4)
    d_src = torch.empty((buf_bytes // 4,), dtype=torch.int32, device="cuda")
    d_src.fill_(0x5A5A5A5A)
    d_dst = torch.empty_like(d_src)
    d_sink = torch.empty((132 * 512,), dtype=torch.int32, device="cuda")
    d_times = torch.empty((2 * 132,), dtype=torch.int64, device="cuda")

    for name, fn in [
        ("t512_decode_readonly_u4", lambda tp=0: lib.launch_t512_decode_readonly_u4(d_src.data_ptr(), d_sink.data_ptr(), 132, blk4_132, KEY0, KEY1, tp, stream)),
        ("t512_decode_full_u4",     lambda tp=0: lib.launch_t512_decode_full_u4(d_src.data_ptr(), d_dst.data_ptr(), 132, blk4_132, KEY0, KEY1, tp, stream)),
    ]:
        s_res = measure_single(fn, d_times, 132, buf_bytes, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        c_res = measure_steady_400w(lambda fn=fn: fn(0), buf_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=8)
        report["streaming_8GiB"][name] = {"single_launch": s_res, "steady_400w": c_res}
        print(f"  {name:28s} | single={s_res['gb_per_s']:7.1f} GB/s | cap={c_res['gb_per_s']:7.1f} GB/s | "
              f"P={c_res['power_from_energy_w']:5.1f}W SM={c_res['sm_mhz_median']:4.0f}MHz | {c_res['pj_per_byte']:6.2f} pJ/B", flush=True)

    for S in (132, 64, 32, 16):
        blk4_s = (buf_bytes // (S * 8192)) & ~3
        b_s = S * blk4_s * 8192
        fn = lambda tp=0, S=S, blk4_s=blk4_s: lib.launch_t512_bulk_rebuild_u4(d_dst.data_ptr(), S, blk4_s, KEY0, KEY1, tp, stream)
        s_res = measure_single(fn, d_times, S, b_s, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        c_res = measure_steady_400w(lambda fn=fn: fn(0), b_s, torch, warmup_s=0.9, meas_s=2.2, batch_sync=4)
        gbs_c, gbs_s = c_res["gb_per_s"], s_res["gb_per_s"]
        ts110 = 100.0 * (0.10 * T_H * gbs_c * 1e9) / M_IMAGE_BYTES
        ts131 = 100.0 * (0.31 * T_H * gbs_c * 1e9) / M_IMAGE_BYTES
        ts110_b = 100.0 * (0.10 * T_H * gbs_s * 1e9) / M_IMAGE_BYTES
        ts131_b = 100.0 * (0.31 * T_H * gbs_s * 1e9) / M_IMAGE_BYTES
        report["bulk_rebuild_t512"][f"S={S}"] = {
            "n_streams": S, "bytes": b_s, "single_launch": s_res, "steady_400w": c_res,
            "MB_in_1ms_cap": gbs_c, "timeshared_pct_1p10_cap": round(ts110, 4), "timeshared_pct_1p31_cap": round(ts131, 4),
            "timeshared_pct_1p10_burst": round(ts110_b, 4), "timeshared_pct_1p31_burst": round(ts131_b, 4),
        }
        print(f"  bulk_t512 S={S:3d} | single={gbs_s:7.1f} GB/s | cap={gbs_c:7.1f} GB/s | "
              f"P={c_res['power_from_energy_w']:5.1f}W SM={c_res['sm_mhz_median']:4.0f}MHz | "
              f"1.10={ts110:.3f}% (burst {ts110_b:.3f}%) | 1.31={ts131:.3f}% (burst {ts131_b:.3f}%)", flush=True)

    del d_src, d_dst, d_sink
    torch.cuda.empty_cache()

    # =========================================================================
    # 3. Fused SRP-128K-T512 + BF16 GEMV/GEMM (Qwen3-32B gate_up [51200, 5120])
    # =========================================================================
    print("\n=== 3. Fused SRP-128K-T512 + BF16 GEMV/GEMM (Qwen3-32B gate_up [51200, 5120], B=1, 8, 64) ===", flush=True)
    W_gpu = load_qwen3_gate_up(torch).cuda()
    W_gpu_2 = W_gpu.clone()
    M, K = W_gpu.shape
    w_bytes = M * K * 2
    torch.manual_seed(42)
    X64 = torch.randn((64, K), dtype=torch.bfloat16, device="cuda") * 0.1
    Y64 = torch.empty((64, M), dtype=torch.bfloat16, device="cuda")
    Y1  = torch.empty((M,), dtype=torch.bfloat16, device="cuda")

    # Pack & encrypt B=1 and MMA weights and verify bit-exact plain==fused and vs torch.mm!
    W_b1_plain = pack_W_t512_b1(W_gpu, torch)
    W_b1_enc   = W_b1_plain.clone()
    tot_g, k_tiles = M // 16, K // 256
    max_b1_blk4 = ((tot_g + 131) // 132) * k_tiles
    pad_tmp = torch.empty((132, max_b1_blk4, 512, 4), dtype=torch.int32, device="cuda")
    assert lib.launch_t512_bulk_rebuild_u4(pad_tmp.data_ptr(), 132, max_b1_blk4, KEY0, KEY1, 0, stream) == 0
    W_b1_u32 = W_b1_enc.view(torch.int32).view(tot_g * k_tiles, 512, 4)
    for bid in range(132):
        gs, ge = (bid * tot_g) // 132, ((bid + 1) * tot_g) // 132
        W_b1_u32[gs * k_tiles:ge * k_tiles] ^= pad_tmp[bid, :(ge - gs) * k_tiles]
    del pad_tmp

    # Verify B=1
    Y_ref_b1 = torch.mm(X64[:1], W_gpu.T).squeeze(0)
    Y_pl_b1 = torch.empty_like(Y1); Y_fu_b1 = torch.empty_like(Y1)
    assert lib.launch_t512_gemv_b1(W_b1_plain.data_ptr(), X64[:1].data_ptr(), Y_pl_b1.data_ptr(), M, K, 132, 0, KEY0, KEY1, 0, stream) == 0
    assert lib.launch_t512_gemv_b1(W_b1_enc.data_ptr(),   X64[:1].data_ptr(), Y_fu_b1.data_ptr(), M, K, 132, 1, KEY0, KEY1, 0, stream) == 0
    torch.cuda.synchronize()
    assert torch.equal(Y_pl_b1, Y_fu_b1)
    err_b1 = float((Y_fu_b1.float() - Y_ref_b1.float()).abs().max().item())
    print(f"  Verify T512 GEMV B=1: plain==fused BIT-EXACT=True, max_abs vs cuBLAS={err_b1:.5f}")
    W_b1_plain_2 = W_b1_plain.clone()
    W_b1_enc_2   = W_b1_enc.clone()

    # Pack & encrypt MMA weights (for B=8 and B=64)
    W_mma_plain = pack_W_t512_mma(W_gpu, torch)
    W_mma_enc   = W_mma_plain.clone()
    tot_mt, k_it = M // 128, K // 32
    max_m_blk4 = ((tot_mt + 131) // 132) * k_it
    pad_tmp = torch.empty((132, max_m_blk4, 512, 4), dtype=torch.int32, device="cuda")
    assert lib.launch_t512_bulk_rebuild_u4(pad_tmp.data_ptr(), 132, max_m_blk4, KEY0, KEY1, 0, stream) == 0
    W_mma_u32 = W_mma_enc.view(torch.int32).view(tot_mt * k_it, 512, 4)
    for bid in range(132):
        ms, me = (bid * tot_mt) // 132, ((bid + 1) * tot_mt) // 132
        W_mma_u32[ms * k_it:me * k_it] ^= pad_tmp[bid, :(me - ms) * k_it]
    del pad_tmp

    for B, lfn in ((8, lib.launch_t512_gemm_b8), (64, lib.launch_t512_gemm_b64)):
        Y_ref = torch.mm(X64[:B], W_gpu.T)
        Y_pl = torch.empty((B, M), dtype=torch.bfloat16, device="cuda")
        Y_fu = torch.empty((B, M), dtype=torch.bfloat16, device="cuda")
        assert lfn(W_mma_plain.data_ptr(), X64[:B].data_ptr(), Y_pl.data_ptr(), M, K, 132, 0, KEY0, KEY1, 0, stream) == 0
        assert lfn(W_mma_enc.data_ptr(),   X64[:B].data_ptr(), Y_fu.data_ptr(), M, K, 132, 1, KEY0, KEY1, 0, stream) == 0
        torch.cuda.synchronize()
        assert torch.equal(Y_pl, Y_fu), f"T512 GEMM B={B} plain != fused!"
        err = float((Y_fu.float() - Y_ref.float()).abs().max().item())
        print(f"  Verify T512 GEMM B={B:<2d}: plain==fused BIT-EXACT=True, max_abs vs cuBLAS={err:.5f}")
    report["verify"]["gemv_b1_b8_b64"] = "PASS"
    W_mma_plain_2 = W_mma_plain.clone()
    W_mma_enc_2   = W_mma_enc.clone()

    # Benchmark B = 1, 8, 64 (cycling 2 copies = 1 GiB so L2 hit rate = 0%)
    for B in (1, 8, 64):
        print(f"\n  --- T512 Batch B = {B} ---", flush=True)
        Xb = X64[:B].contiguous()
        Yb = Y64[:B].contiguous()
        ic = [0]
        def run_cb():
            w = W_gpu if (ic[0] & 1) == 0 else W_gpu_2
            ic[0] += 1
            torch.mm(Xb, w.T, out=Yb)
        cb_s = measure_single_event(run_cb, w_bytes, torch, n_warmup=5, n_iters=15, sleep_s=0.010)
        cb_c = measure_steady_400w(run_cb, w_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=16)

        ip, ifu = [0], [0]
        if B == 1:
            def run_pl(tp=0):
                w = W_b1_plain if (ip[0] & 1) == 0 else W_b1_plain_2
                ip[0] += 1
                return lib.launch_t512_gemv_b1(w.data_ptr(), Xb.data_ptr(), Y1.data_ptr(), M, K, 132, 0, KEY0, KEY1, tp, stream)
            def run_fu(tp=0):
                w = W_b1_enc if (ifu[0] & 1) == 0 else W_b1_enc_2
                ifu[0] += 1
                return lib.launch_t512_gemv_b1(w.data_ptr(), Xb.data_ptr(), Y1.data_ptr(), M, K, 132, 1, KEY0, KEY1, tp, stream)
        elif B == 8:
            def run_pl(tp=0):
                w = W_mma_plain if (ip[0] & 1) == 0 else W_mma_plain_2
                ip[0] += 1
                return lib.launch_t512_gemm_b8(w.data_ptr(), Xb.data_ptr(), Yb.data_ptr(), M, K, 132, 0, KEY0, KEY1, tp, stream)
            def run_fu(tp=0):
                w = W_mma_enc if (ifu[0] & 1) == 0 else W_mma_enc_2
                ifu[0] += 1
                return lib.launch_t512_gemm_b8(w.data_ptr(), Xb.data_ptr(), Yb.data_ptr(), M, K, 132, 1, KEY0, KEY1, tp, stream)
        else:
            def run_pl(tp=0):
                w = W_mma_plain if (ip[0] & 1) == 0 else W_mma_plain_2
                ip[0] += 1
                return lib.launch_t512_gemm_b64(w.data_ptr(), Xb.data_ptr(), Yb.data_ptr(), M, K, 132, 0, KEY0, KEY1, tp, stream)
            def run_fu(tp=0):
                w = W_mma_enc if (ifu[0] & 1) == 0 else W_mma_enc_2
                ifu[0] += 1
                return lib.launch_t512_gemm_b64(w.data_ptr(), Xb.data_ptr(), Yb.data_ptr(), M, K, 132, 1, KEY0, KEY1, tp, stream)

        pl_s = measure_single(run_pl, d_times, 132, w_bytes, torch, n_warmup=3, n_iters=15, sleep_s=0.010)
        pl_c = measure_steady_400w(lambda: run_pl(0), w_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=16)
        fu_s = measure_single(run_fu, d_times, 132, w_bytes, torch, n_warmup=3, n_iters=15, sleep_s=0.010)
        fu_c = measure_steady_400w(lambda: run_fu(0), w_bytes, torch, warmup_s=0.9, meas_s=2.2, batch_sync=16)

        fp_s = fu_s["median_ms"] / pl_s["median_ms"]
        fp_c = fu_c["ms_per_call"] / pl_c["ms_per_call"]
        fc_c = fu_c["ms_per_call"] / cb_c["ms_per_call"]
        pc_c = pl_c["ms_per_call"] / cb_c["ms_per_call"]
        report["fused_gemv_t512"][f"B={B}"] = {
            "cublas": {"single_launch": cb_s, "steady_400w": cb_c},
            "plain_matched": {"single_launch": pl_s, "steady_400w": pl_c},
            "fused_srp128k_t512": {"single_launch": fu_s, "steady_400w": fu_c},
            "overhead_fused_vs_plain_single": round(fp_s, 4),
            "overhead_fused_vs_plain_cap": round(fp_c, 4),
            "overhead_fused_vs_cublas_cap": round(fc_c, 4),
            "ratio_plain_vs_cublas_cap": round(pc_c, 4),
        }
        print(f"    cuBLAS torch.mm   : single={cb_s['median_ms']:.4f}ms ({cb_s['gb_per_s']:6.1f} GB/s) | "
              f"cap={cb_c['ms_per_call']:.4f}ms ({cb_c['gb_per_s']:6.1f} GB/s, P={cb_c['power_from_energy_w']:.1f}W, SM={cb_c['sm_mhz_median']:.0f}MHz, {cb_c['pj_per_byte']:.1f} pJ/B)")
        print(f"    plain_matched_t512: single={pl_s['median_ms']:.4f}ms ({pl_s['gb_per_s']:6.1f} GB/s) | "
              f"cap={pl_c['ms_per_call']:.4f}ms ({pl_c['gb_per_s']:6.1f} GB/s, P={pl_c['power_from_energy_w']:.1f}W, SM={pl_c['sm_mhz_median']:.0f}MHz, {pl_c['pj_per_byte']:.1f} pJ/B)")
        print(f"    fused_srp128k_t512: single={fu_s['median_ms']:.4f}ms ({fu_s['gb_per_s']:6.1f} GB/s) | "
              f"cap={fu_c['ms_per_call']:.4f}ms ({fu_c['gb_per_s']:6.1f} GB/s, P={fu_c['power_from_energy_w']:.1f}W, SM={fu_c['sm_mhz_median']:.0f}MHz, {fu_c['pj_per_byte']:.1f} pJ/B)")
        print(f"    ==> Fused/Plain (cap): x{fp_c:.4f} (single: x{fp_s:.4f}) | Fused/cuBLAS (cap): x{fc_c:.4f} | Plain/cuBLAS (cap): x{pc_c:.4f}", flush=True)

    del W_gpu, W_gpu_2, W_b1_plain, W_b1_plain_2, W_b1_enc, W_b1_enc_2, W_mma_plain, W_mma_plain_2, W_mma_enc, W_mma_enc_2
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. T512 Optimal Checkpointed Sparse 128-B Probe Cheater
    # =========================================================================
    print("\n=== 4. T512 Optimal Checkpointed Sparse 128-B Probe Cheater (400 W cap) ===", flush=True)
    n_ckpts_cold = 12288  # 1.5 GiB cold HBM (30x L2)
    d_rhi  = torch.empty((n_ckpts_cold, 8, 512, 4), dtype=torch.int32, device="cuda")
    d_cpad = torch.empty((n_ckpts_cold, 8, 512, 4), dtype=torch.int32, device="cuda")
    d_rhi.random_(); d_cpad.random_()
    n_pb = 32768
    d_out128 = torch.empty((n_pb, 32), dtype=torch.int32, device="cuda")

    # Note: in T512 each step is 2 KiB -> D_kib KiB = D_kib // 2 steps!
    for label, D_kib, pool_n, fixed_full in [
        ("t512_cold_D128", 128, n_ckpts_cold, False),
        ("t512_cold_D192", 192, n_ckpts_cold, False),
        ("t512_cold_D256", 256, n_ckpts_cold, False),
        ("t512_l2hot_D128", 128, 128, False),
        ("t512_cold_D128_fullgap", 128, n_ckpts_cold, True),
    ]:
        D_steps = D_kib // 2
        pc = rng.integers(0, pool_n, size=n_pb, dtype=np.uint32)
        ps = np.full(n_pb, D_steps - 1, dtype=np.uint32) if fixed_full else rng.integers(0, D_steps, size=n_pb, dtype=np.uint32)
        pw = rng.integers(0, 16, size=n_pb, dtype=np.uint32)
        pt = ((pc & 255) * 64).astype(np.uint32)
        d_pc = torch.from_numpy(pc.view(np.int32)).cuda()
        d_ps = torch.from_numpy(ps.view(np.int32)).cuda()
        d_pw = torch.from_numpy(pw.view(np.int32)).cuda()
        d_pt = torch.from_numpy(pt.view(np.int32)).cuda()
        fn = lambda tp=0: lib.launch_t512_cheater_sparse_throughput(
            d_rhi.data_ptr(), d_cpad.data_ptr(), d_pc.data_ptr(), d_ps.data_ptr(), d_pw.data_ptr(), d_pt.data_ptr(),
            d_out128.data_ptr(), 132, n_pb, tp, stream)
        hb = n_pb * 128 * 1024
        s_res = measure_single(fn, d_times, 132, hb, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        c_res = measure_steady_400w(lambda: fn(0), hb, torch, warmup_s=0.9, meas_s=2.2, batch_sync=2)
        pps_c = n_pb / (c_res["ms_per_call"] * 1e-3)
        ns_c = 1e9 / pps_c
        om_h = ns_c / HONEST_NS_PER_PROBE
        amp = D_kib / (D_kib - 64.0)
        om_n = amp * om_h
        report["cheater_sparse_t512"][label] = {
            "D_kib": D_kib, "D_steps_2KiB": D_steps, "amp": round(amp, 4),
            "single_launch": s_res, "steady_400w": c_res,
            "probes_per_s_cap": round(pps_c, 1), "ns_per_hit_cap": round(ns_c, 3),
            "omega_hit_cap": round(om_h, 2), "omega_net_cap": round(om_n, 2),
        }
        print(f"  {label:24s} (amp={amp:.2f}x) | cap={pps_c/1e6:.3f} Mprobes/s ({ns_c:6.2f} ns/hit) | "
              f"Omega_hit={om_h:6.1f} | Omega_net={om_n:7.1f} | P={c_res['power_from_energy_w']:5.1f}W SM={c_res['sm_mhz_median']:4.0f}MHz", flush=True)

    # Dependent latency chain (D = 64 steps of 2 KiB = 128 KiB gap!)
    d_ls = torch.empty((132,), dtype=torch.int32, device="cuda")
    for label, n_ctas, pool_n in [("1cta_cold_boost", 1, n_ckpts_cold), ("132cta_cold_400w", 132, n_ckpts_cold)]:
        fn = lambda tp=0, n_ctas=n_ctas, pool_n=pool_n: lib.launch_t512_cheater_sparse_latency_chain(
            d_rhi.data_ptr(), d_cpad.data_ptr(), n_ctas, pool_n, 64, 256, 42, d_ls.data_ptr(), tp, stream)
        s_res = measure_single(fn, d_times, n_ctas, n_ctas * 256 * 128 * 1024, torch, n_warmup=2, n_iters=7, sleep_s=0.015)
        us_s = (s_res["median_ms"] * 1e3) / 256.0
        entry = {"single_launch": s_res, "us_per_probe_single": round(us_s, 3)}
        if n_ctas == 132:
            c_res = measure_steady_400w(lambda: fn(0), n_ctas * 256 * 128 * 1024, torch, warmup_s=0.9, meas_s=2.2, batch_sync=2)
            us_c = (c_res["ms_per_call"] * 1e3) / 256.0
            entry["steady_400w"] = c_res
            entry["us_per_probe_cap"] = round(us_c, 3)
            print(f"  latency {label:18s}: single={us_s:.3f} us/probe | cap={us_c:.3f} us/probe", flush=True)
        else:
            print(f"  latency {label:18s}: single={us_s:.3f} us/probe", flush=True)
        report["cheater_latency_t512"][label] = entry

    hs = report["cheater_sparse_t512"]["t512_cold_D128"]["ns_per_hit_cap"] * 1e-9
    fgs = report["cheater_sparse_t512"]["t512_cold_D128_fullgap"]["ns_per_hit_cap"] * 1e-9
    ls_c = report["cheater_latency_t512"]["132cta_cold_400w"]["us_per_probe_cap"] * 1e-6
    ls_b = report["cheater_latency_t512"]["1cta_cold_boost"]["us_per_probe_single"] * 1e-6
    for pname, phi, kappa, uc, ls in [
        ("t512_cold_no_cache_central", 0.07, 0.4, False, ls_c),
        ("t512_cold_no_cache_strong",  0.15, 0.2, False, ls_b),
        ("t512_cold_80MB_cache_central", 0.07, 0.4, True, ls_c),
        ("t512_cold_80MB_cache_strong",  0.15, 0.2, True, ls_b),
    ]:
        s110 = solve_max_undetected_s(1.10, 128, hs, fgs, ls, phi, kappa, uc)
        s131 = solve_max_undetected_s(1.31, 128, hs, fgs, ls, phi, kappa, uc)
        report["persistent_undetected_t512"][pname] = {
            "undetected_pct_1p10_Th": round(100.0 * s110, 4),
            "undetected_pct_1p31_Th": round(100.0 * s131, 4),
            "undetected_MiB_1p10_Th": round(s110 * 94304.0, 1),
            "undetected_MiB_1p31_Th": round(s131 * 94304.0, 1),
        }
        print(f"  {pname:32s}: 1.10 T_h = {100*s110:.4f}% ({s110*94304:.1f} MiB) | "
              f"1.31 T_h = {100*s131:.4f}% ({s131*94304:.1f} MiB)", flush=True)

    out_path = os.path.join(OUT_DIR, "bench_t512_full.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
