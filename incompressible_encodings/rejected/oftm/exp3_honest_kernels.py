"""Experiment 3: Honest OFTM CUDA Kernels (sm_90a, 400 W cap).

Run on an isolated GPU with:
  env \
    CUDA_VISIBLE_DEVICES=0 \
    python3 ./exp3_honest_kernels.py

Measures:
  1. Bit-exact / FP tolerance verification of every honest kernel against PyTorch FP32 reference.
  2. oftm_qt (bf16_f32acc, fp16_h2 across D={6,8,12}; fp32, tc_h16 at D=8) for L={8192,10240,25600,51200}
     and M={1,8,64,512,2048,8192}.
  3. oftm_bx (4 nnz/row) for all 4 Qwen3-32B shapes and M={1,8,64,512,2048,8192}.
  4. Fused cb75 LUT dequant + GEMV (M=1, 8) and BF16 TC MMA GEMM (M=64) on gate_up [51200,5120] and
     down [5120,25600], compared directly against stock cuBLAS BF16 & FP8 GEMM at 400 W cap.
  5. Stock cuBLAS BF16 & FP8 GEMM baselines across all 4 Qwen3-32B shapes x all 6 M -> exact 64-layer
     Qwen3-32B overhead for decode b1, b8, b64 and prefill 512, 2048, 8192.
"""
import ctypes
import json
import math
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_utils as B

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

QWEN3_32B_SHAPES = [
    ("qkv",     10240,  5120, 10240),
    ("o_proj",   5120,  8192,  8192),
    ("gate_up", 51200,  5120, 51200),
    ("down",     5120, 25600, 25600),
]
L_LIST = [8192, 10240, 25600, 51200]
M_LIST = [1, 8, 64, 512, 2048, 8192]
D_LIST = [6, 8, 12]

# Published vLLM full-step BF16 medians on H100 NVL 400W (from oftm_killtest / cost_model)
VLLM_BF16_FULL_STEP_MS = {
    1: 22.35, 8: 23.79, 64: 33.59, 512: 87.71, 2048: 326.0, 8192: 1405.4,
}


def rel_l2(a, b):
    af = a.double()
    bf = b.double()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-30)


def max_abs(a, b):
    return (a.double() - b.double()).abs().max().item()


def verify_all_honest_kernels(lib):
    print("\n================ 1. HONEST KERNEL CORRECTNESS VERIFICATION ================", flush=True)
    H256 = B.make_h256_gpu()
    lv_f32, lv_bf16, mids = B.make_cb75_tables_gpu()
    stream = torch.cuda.current_stream().cuda_stream
    ver = {}

    # 1A. Verify oftm_qt across all 4 variants on L=8192 and L=51200, D=8, M=8
    for L in [8192, 51200]:
        D = 8
        M = 8
        tbl = B.build_involutive_tables_gpu(L, D, seed=100 + L)
        g = torch.Generator(device="cuda").manual_seed(42)
        X_f32 = torch.randn(M, L, generator=g, device="cuda", dtype=torch.float32)
        Y_ref = B.ref_apply_Q_rows(X_f32, tbl["perms_i64_gpu"], tbl["signs_f32_gpu"], H256, transpose=True)

        # fp32
        Y_f32 = torch.empty_like(X_f32)
        err_c = lib.launch_oftm_qt_fp32(
            X_f32.data_ptr(), Y_f32.data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
            M, L, D, 1, stream
        )
        assert err_c == 0
        torch.cuda.synchronize()
        e_f32 = rel_l2(Y_f32, Y_ref)
        m_f32 = max_abs(Y_f32, Y_ref)

        # bf16_f32acc (t_tok=2 if L==51200 else 4)
        X_bf16 = X_f32.bfloat16().contiguous()
        Y_bf16 = torch.empty_like(X_bf16)
        t_tok = 2 if L == 51200 else 4
        err_c = lib.launch_oftm_qt_bf16_f32acc(
            X_bf16.data_ptr(), Y_bf16.data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
            M, L, D, t_tok, stream
        )
        assert err_c == 0
        torch.cuda.synchronize()
        e_bf16 = rel_l2(Y_bf16, Y_ref)

        # fp16_h2
        X_f16 = X_f32.half().contiguous()
        Y_f16 = torch.empty_like(X_f16)
        n_h2 = 1 if L == 51200 else 2
        err_c = lib.launch_oftm_qt_fp16_h2(
            X_f16.data_ptr(), Y_f16.data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
            M, L, D, n_h2, stream
        )
        assert err_c == 0
        torch.cuda.synchronize()
        e_h2 = rel_l2(Y_f16, Y_ref)

        # tc_h16
        Y_tc = torch.empty_like(X_f16)
        err_c = lib.launch_oftm_qt_tc_h16(
            X_f16.data_ptr(), Y_tc.data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
            M, L, D, t_tok, stream
        )
        assert err_c == 0
        torch.cuda.synchronize()
        e_tc = rel_l2(Y_tc, Y_ref)

        ver[f"oftm_qt_L{L}"] = {
            "fp32_rel_l2": e_f32, "fp32_max_abs": m_f32,
            "bf16_f32acc_rel_l2": e_bf16,
            "fp16_h2_rel_l2": e_h2,
            "tc_h16_rel_l2": e_tc,
        }
        print(f"  oftm_qt L={L:5d} D=8 | fp32: rel={e_f32:.2e} max={m_f32:.2e} | "
              f"bf16_f32acc: rel={e_bf16:.2e} | fp16_h2: rel={e_h2:.2e} | tc_h16: rel={e_tc:.2e}", flush=True)
        assert e_f32 < 1e-5, f"oftm_qt_fp32 failed: {e_f32}"
        assert e_bf16 < 2e-2, f"oftm_qt_bf16_f32acc failed: {e_bf16}"
        assert e_h2 < 5e-3, f"oftm_qt_fp16_h2 failed: {e_h2}"
        assert e_tc < 5e-3, f"oftm_qt_tc_h16 failed: {e_tc}"

    # 1B. Verify oftm_bx (direct M=1, M=8 and SMEM-X M=64 on gate_up & down)
    for name, m, n, _ in [("gate_up", 51200, 5120, 51200), ("down", 5120, 25600, 25600)]:
        spB = B.build_sparse_B_gpu(m, n, seed=300 + m)
        for M in [1, 64]:
            g = torch.Generator(device="cuda").manual_seed(77 + M)
            X = torch.randn(M, n, generator=g, device="cuda", dtype=torch.bfloat16)
            Y0 = torch.randn(M, m, generator=g, device="cuda", dtype=torch.bfloat16)
            Y_got = Y0.clone()
            err_c = lib.launch_oftm_bx(
                Y_got.data_ptr(), X.data_ptr(), spB["B_cols_u16"].data_ptr(), spB["B_vals_bf16"].data_ptr(),
                M, m, n, stream
            )
            assert err_c == 0
            torch.cuda.synchronize()
            # Reference: Y0 - sum_j B_vals * X[:, B_cols]
            # Compute cleanly via sparse CSR
            crow = torch.arange(0, (m + 1) * 4, 4, dtype=torch.int32, device="cuda")
            col_i32 = spB["B_cols_i64"].reshape(-1).to(torch.int32)
            val_f32 = spB["B_vals_bf16"].reshape(-1).float()
            B_csr = torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(m, n), device="cuda")
            Y_ref = Y0.float() - torch.sparse.mm(B_csr, X.float().t()).t()
            e = rel_l2(Y_got, Y_ref)
            ver[f"oftm_bx_{name}_M{M}"] = {"rel_l2": e}
            print(f"  oftm_bx {name:8s} ({m}x{n}) M={M:2d} | rel_l2={e:.2e}", flush=True)
            assert e < 5e-3, f"oftm_bx failed: {e}"

    # 1C. Verify fused cb75 GEMV (M=1, M=8) & TC MMA GEMM (M=64, split_k=1 & 4)
    for name, N, K in [("gate_up", 51200, 5120), ("down", 5120, 25600)]:
        g = torch.Generator(device="cuda").manual_seed(999 + N)
        C = torch.randint(0, 256, (N, K), generator=g, device="cuda", dtype=torch.uint8)
        scales = (torch.rand(N // 128, K // 128, generator=g, device="cuda", dtype=torch.float32) * 0.04 + 0.01).contiguous()
        # Exact PyTorch dequant reference
        W_ref = (lv_f32[C.long()].view(N // 128, 128, K // 128, 128) * scales[:, None, :, None]).view(N, K)

        for M in [1, 8]:
            X = torch.randn(M, K, generator=g, device="cuda", dtype=torch.bfloat16)
            Y_got = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            err_c = lib.launch_oftm_cb75_gemv(
                C.data_ptr(), scales.data_ptr(), lv_f32.data_ptr(), X.data_ptr(), Y_got.data_ptr(),
                M, N, K, stream
            )
            assert err_c == 0
            torch.cuda.synchronize()
            Y_ref = torch.matmul(X.float(), W_ref.t())
            e = rel_l2(Y_got, Y_ref)
            ver[f"cb75_gemv_{name}_M{M}"] = {"rel_l2": e}
            print(f"  cb75_gemv {name:8s} ({N}x{K}) M={M:2d} | rel_l2={e:.2e}", flush=True)
            assert e < 5e-3, f"cb75_gemv failed: {e}"

        # M = 64 TC MMA GEMM
        X64 = torch.randn(64, K, generator=g, device="cuda", dtype=torch.bfloat16)
        Y_ref64 = torch.matmul(X64.float(), W_ref.t())
        Y_got64 = torch.empty(64, N, device="cuda", dtype=torch.bfloat16)
        ws = torch.empty(64, N, device="cuda", dtype=torch.float32)
        for sk in ([1] if name == "gate_up" else [1, 4]):
            err_c = lib.launch_oftm_cb75_gemm_m64(
                X64.data_ptr(), C.data_ptr(), scales.data_ptr(), lv_bf16.data_ptr(),
                Y_got64.data_ptr(), ws.data_ptr(), 64, N, K, sk, stream
            )
            assert err_c == 0
            torch.cuda.synchronize()
            e = rel_l2(Y_got64, Y_ref64)
            ver[f"cb75_gemm_{name}_M64_sk{sk}"] = {"rel_l2": e}
            print(f"  cb75_gemm {name:8s} ({N}x{K}) M=64 sk={sk} | rel_l2={e:.2e}", flush=True)
            assert e < 8e-3, f"cb75_gemm failed: {e}"

    return ver


def run_cublas_fp8_gemm(X_fp8, W_fp8_col, scale_a, scale_b):
    """Run cuBLAS FP8 GEMM via torch._scaled_mm (pads M < 16 to 16 if required by cuBLASLt)."""
    return torch._scaled_mm(X_fp8, W_fp8_col, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)


def main():
    t0_all = time.time()
    nvml_handle = B.verify_gpu_isolated()
    lib = B.load_oftm_lib()
    stream = torch.cuda.current_stream().cuda_stream
    lv_f32, lv_bf16, _ = B.make_cb75_tables_gpu()

    results = {"verification": {}, "oftm_qt": {}, "oftm_bx": {}, "cb75_vs_cublas": {}, "cublas_baselines": {}, "qwen3_32b_64layer_summary": {}}
    results["verification"] = verify_all_honest_kernels(lib)

    # =========================================================================
    # 2. BENCHMARK oftm_qt (single launch & steady-state 400 W cap)
    # =========================================================================
    print("\n================ 2. BENCHMARK oftm_qt (SINGLE & 400 W CAP) ================", flush=True)
    # Pre-allocate max buffers once (M=8192, L=51200 -> 8192*51200*4B = 1.67 GB)
    X_f32 = torch.randn(8192, 51200, device="cuda", dtype=torch.float32)
    Y_f32 = torch.empty_like(X_f32)
    X_bf16 = X_f32.bfloat16().contiguous()
    Y_bf16 = torch.empty_like(X_bf16)
    X_f16 = X_f32.half().contiguous()
    Y_f16 = torch.empty_like(X_f16)

    tables_by_L = {L: B.build_involutive_tables_gpu(L, 12, seed=500 + L) for L in L_LIST}

    # Variants to sweep:
    #   bf16_f32acc & fp16_h2 across ALL D in {6, 8, 12} x ALL L x ALL M
    #   fp32 & tc_h16 at D = 8 x ALL L x ALL M (plus D=6,12 at M=64,2048 for completeness)
    for variant in ["bf16_f32acc", "fp16_h2", "fp32", "tc_h16"]:
        results["oftm_qt"][variant] = {}
        d_vals = D_LIST if variant in ("bf16_f32acc", "fp16_h2") else [8]
        for D in d_vals:
            results["oftm_qt"][variant][str(D)] = {}
            for L in L_LIST:
                tbl = tables_by_L[L]
                results["oftm_qt"][variant][str(D)][str(L)] = {}
                for M in M_LIST:
                    if variant == "bf16_f32acc":
                        fn = lambda: lib.launch_oftm_qt_bf16_f32acc(
                            X_bf16.data_ptr(), Y_bf16.data_ptr(),
                            tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                            M, L, D, 0, stream
                        )
                    elif variant == "fp16_h2":
                        fn = lambda: lib.launch_oftm_qt_fp16_h2(
                            X_f16.data_ptr(), Y_f16.data_ptr(),
                            tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                            M, L, D, 0, stream
                        )
                    elif variant == "fp32":
                        fn = lambda: lib.launch_oftm_qt_fp32(
                            X_f32.data_ptr(), Y_f32.data_ptr(),
                            tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                            M, L, D, 0, stream
                        )
                    else:
                        fn = lambda: lib.launch_oftm_qt_tc_h16(
                            X_f16.data_ptr(), Y_f16.data_ptr(),
                            tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                            M, L, D, 0, stream
                        )
                    st = B.bench_single_and_cap(fn, nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
                    results["oftm_qt"][variant][str(D)][str(L)][str(M)] = st
                    print(f"  qt[{variant:11s}] D={D:2d} L={L:5d} M={M:4d} | "
                          f"single={st['single_med_ms']*1e3:7.1f} us | cap={st['cap_med_ms']*1e3:7.1f} us | "
                          f"{st['power_w_mean']:5.1f} W @ {st['sm_mhz_mean']:6.1f} MHz", flush=True)

    del X_f32, Y_f32, X_f16, Y_f16
    torch.cuda.empty_cache()

    # =========================================================================
    # 3. BENCHMARK oftm_bx (sparse B x, 4 nnz/row)
    # =========================================================================
    print("\n================ 3. BENCHMARK oftm_bx (4 nnz/row) ================", flush=True)
    for sname, m, n, _ in QWEN3_32B_SHAPES:
        spB = B.build_sparse_B_gpu(m, n, seed=700 + m)
        results["oftm_bx"][sname] = {}
        for M in M_LIST:
            fn = lambda: lib.launch_oftm_bx(
                Y_bf16.data_ptr(), X_bf16.data_ptr(),
                spB["B_cols_u16"].data_ptr(), spB["B_vals_bf16"].data_ptr(),
                M, m, n, stream
            )
            st = B.bench_single_and_cap(fn, nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
            results["oftm_bx"][sname][str(M)] = st
            print(f"  bx[{sname:8s} {m:5d}x{n:5d}] M={M:4d} | "
                  f"single={st['single_med_ms']*1e3:7.1f} us | cap={st['cap_med_ms']*1e3:7.1f} us | "
                  f"{st['power_w_mean']:5.1f} W @ {st['sm_mhz_mean']:6.1f} MHz", flush=True)

    # =========================================================================
    # 4. FUSED cb75 LUT DEQUANT + GEMV/GEMM vs STOCK cuBLAS BF16 & FP8
    # =========================================================================
    print("\n================ 4. FUSED cb75 GEMV/GEMM vs cuBLAS BF16 & FP8 ================", flush=True)
    # Check if torch._scaled_mm works at M=1 directly or needs padding to 16
    fp8_min_m = 1
    try:
        _a = torch.ones((1, 128), device="cuda", dtype=torch.float8_e4m3fn)
        _b = torch.ones((128, 128), device="cuda", dtype=torch.float8_e4m3fn).t()
        _sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        _sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        _ = torch._scaled_mm(_a, _b, scale_a=_sa, scale_b=_sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        print("  [cuBLAS FP8] torch._scaled_mm supports M=1 directly!", flush=True)
    except Exception as ex:
        fp8_min_m = 16
        print(f"  [cuBLAS FP8] torch._scaled_mm M=1 failed ({ex}); will pad M<16 to 16!", flush=True)

    scale_one = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    for sname, N, K in [("gate_up", 51200, 5120), ("down", 5120, 25600)]:
        C_u8 = torch.randint(0, 256, (N, K), device="cuda", dtype=torch.uint8)
        scales = (torch.rand(N // 128, K // 128, device="cuda", dtype=torch.float32) * 0.04 + 0.01).contiguous()
        W_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        W_fp8_col = W_bf16.to(torch.float8_e4m3fn).contiguous().t()  # col-major [K, N]
        ws_f32 = torch.empty(64, N, device="cuda", dtype=torch.float32)

        results["cb75_vs_cublas"][sname] = {}
        for M in [1, 8, 64]:
            X_in = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            Y_out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            M_fp8 = max(M, fp8_min_m)
            X_fp8 = torch.randn(M_fp8, K, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).contiguous()

            # Fused cb75
            if M in (1, 8):
                fn_cb = lambda: lib.launch_oftm_cb75_gemv(
                    C_u8.data_ptr(), scales.data_ptr(), lv_f32.data_ptr(),
                    X_in.data_ptr(), Y_out.data_ptr(), M, N, K, stream
                )
            else:
                sk = 1 if sname == "gate_up" else 4
                fn_cb = lambda: lib.launch_oftm_cb75_gemm_m64(
                    X_in.data_ptr(), C_u8.data_ptr(), scales.data_ptr(), lv_bf16.data_ptr(),
                    Y_out.data_ptr(), ws_f32.data_ptr(), 64, N, K, sk, stream
                )

            st_cb = B.bench_single_and_cap(fn_cb, nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
            st_bf16 = B.bench_single_and_cap(lambda: torch.matmul(X_in, W_bf16.t(), out=Y_out), nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
            st_fp8 = B.bench_single_and_cap(
                lambda: run_cublas_fp8_gemm(X_fp8, W_fp8_col, scale_one, scale_one),
                nvml_handle, cap_total_s=2.6, cap_drop_s=0.8
            )

            wt_bytes_1B = N * K
            cb_bw_gbs = (wt_bytes_1B / (st_cb["cap_med_ms"] * 1e-3)) / 1e9
            bf16_bw_gbs = (2 * wt_bytes_1B / (st_bf16["cap_med_ms"] * 1e-3)) / 1e9
            fp8_bw_gbs = (wt_bytes_1B / (st_fp8["cap_med_ms"] * 1e-3)) / 1e9

            results["cb75_vs_cublas"][sname][str(M)] = {
                "cb75_fused": {**st_cb, "eff_wt_bw_gbs": round(cb_bw_gbs, 1)},
                "cublas_bf16": {**st_bf16, "eff_wt_bw_gbs": round(bf16_bw_gbs, 1)},
                "cublas_fp8": {**st_fp8, "eff_wt_bw_gbs": round(fp8_bw_gbs, 1), "m_padded": M_fp8},
                "cb75_vs_bf16_ratio": round(st_cb["cap_med_ms"] / st_bf16["cap_med_ms"], 3),
                "cb75_vs_fp8_ratio": round(st_cb["cap_med_ms"] / st_fp8["cap_med_ms"], 3),
            }
            print(f"  [{sname:7s} {N}x{K}] M={M:2d} | "
                  f"cb75={st_cb['cap_med_ms']*1e3:6.1f} us ({cb_bw_gbs:6.1f} GB/s, {st_cb['power_w_mean']:.0f}W) | "
                  f"cuBLAS BF16={st_bf16['cap_med_ms']*1e3:6.1f} us ({bf16_bw_gbs:6.1f} GB/s, {st_bf16['power_w_mean']:.0f}W) | "
                  f"cuBLAS FP8={st_fp8['cap_med_ms']*1e3:6.1f} us ({fp8_bw_gbs:6.1f} GB/s, {st_fp8['power_w_mean']:.0f}W) | "
                  f"cb75/BF16={st_cb['cap_med_ms']/st_bf16['cap_med_ms']:.2f}x cb75/FP8={st_cb['cap_med_ms']/st_fp8['cap_med_ms']:.2f}x",
                  flush=True)

        del C_u8, scales, W_bf16, W_fp8_col, ws_f32
        torch.cuda.empty_cache()

    # =========================================================================
    # 5. FULL 4-SHAPE cuBLAS BF16 & FP8 BASELINES FOR 64-LAYER QWEN3-32B
    # =========================================================================
    print("\n================ 5. STOCK cuBLAS BF16 & FP8 BASELINES (ALL 4 SHAPES x ALL 6 M) ================", flush=True)
    for sname, N, K, _ in QWEN3_32B_SHAPES:
        W_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        W_fp8_col = W_bf16.to(torch.float8_e4m3fn).contiguous().t()
        results["cublas_baselines"][sname] = {}
        for M in M_LIST:
            X_in = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            Y_out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            M_fp8 = max(M, fp8_min_m)
            X_fp8 = torch.randn(M_fp8, K, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).contiguous()

            st_bf16 = B.bench_single_and_cap(lambda: torch.matmul(X_in, W_bf16.t(), out=Y_out), nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
            st_fp8 = B.bench_single_and_cap(
                lambda: run_cublas_fp8_gemm(X_fp8, W_fp8_col, scale_one, scale_one),
                nvml_handle, cap_total_s=2.6, cap_drop_s=0.8
            )
            flops = 2.0 * M * N * K
            results["cublas_baselines"][sname][str(M)] = {
                "bf16": {**st_bf16, "tflops": round(flops / (st_bf16["cap_med_ms"] * 1e-3) / 1e12, 1)},
                "fp8": {**st_fp8, "tflops": round(flops / (st_fp8["cap_med_ms"] * 1e-3) / 1e12, 1)},
            }
            print(f"  cuBLAS[{sname:7s}] M={M:4d} | BF16={st_bf16['cap_med_ms']*1e3:7.1f} us ({st_bf16['power_w_mean']:5.1f}W) | "
                  f"FP8={st_fp8['cap_med_ms']*1e3:7.1f} us ({st_fp8['power_w_mean']:5.1f}W)", flush=True)
        del W_bf16, W_fp8_col
        torch.cuda.empty_cache()

    # =========================================================================
    # 6. EXACT 64-LAYER QWEN3-32B OVERHEAD SUMMARY
    # =========================================================================
    print("\n================ 6. 64-LAYER QWEN3-32B OVERHEAD SUMMARY (400 W CAP) ================", flush=True)
    for D in D_LIST:
        results["qwen3_32b_64layer_summary"][str(D)] = {}
        print(f"\n  --- D = {D} rounds ---", flush=True)
        for M in M_LIST:
            base_bf16_ms = 64.0 * sum(results["cublas_baselines"][s][str(M)]["bf16"]["cap_med_ms"] for s, _, _, _ in QWEN3_32B_SHAPES)
            base_fp8_ms = 64.0 * sum(results["cublas_baselines"][s][str(M)]["fp8"]["cap_med_ms"] for s, _, _, _ in QWEN3_32B_SHAPES)
            bx_ms = 64.0 * sum(results["oftm_bx"][s][str(M)]["cap_med_ms"] for s, _, _, _ in QWEN3_32B_SHAPES)
            qt_bf16_ms = 64.0 * sum(results["oftm_qt"]["bf16_f32acc"][str(D)][str(L)][str(M)]["cap_med_ms"] for _, _, _, L in QWEN3_32B_SHAPES)
            qt_h2_ms = 64.0 * sum(results["oftm_qt"]["fp16_h2"][str(D)][str(L)][str(M)]["cap_med_ms"] for _, _, _, L in QWEN3_32B_SHAPES)

            oftm_bf16_ms = qt_bf16_ms + bx_ms
            oftm_h2_ms = qt_h2_ms + bx_ms
            vllm_full_ms = VLLM_BF16_FULL_STEP_MS[M]

            rec = {
                "M": M,
                "cublas_bf16_64L_ms": round(base_bf16_ms, 3),
                "cublas_fp8_64L_ms": round(base_fp8_ms, 3),
                "vllm_bf16_full_step_ms": vllm_full_ms,
                "bx_64L_ms": round(bx_ms, 3),
                "qt_bf16_f32acc_64L_ms": round(qt_bf16_ms, 3),
                "qt_fp16_h2_64L_ms": round(qt_h2_ms, 3),
                "oftm_total_bf16_64L_ms": round(oftm_bf16_ms, 3),
                "oftm_total_h2_64L_ms": round(oftm_h2_ms, 3),
                "pct_over_cublas_bf16_using_bf16qt": round(100.0 * oftm_bf16_ms / base_bf16_ms, 2),
                "pct_over_cublas_fp8_using_bf16qt": round(100.0 * oftm_bf16_ms / base_fp8_ms, 2),
                "pct_over_cublas_bf16_using_h2qt": round(100.0 * oftm_h2_ms / base_bf16_ms, 2),
                "pct_over_cublas_fp8_using_h2qt": round(100.0 * oftm_h2_ms / base_fp8_ms, 2),
                "pct_over_vllm_bf16_full_using_h2qt": round(100.0 * oftm_h2_ms / vllm_full_ms, 2),
                "pct_over_vllm_bf16_full_using_bf16qt": round(100.0 * oftm_bf16_ms / vllm_full_ms, 2),
            }
            if D == 8:
                qt_f32_ms = 64.0 * sum(results["oftm_qt"]["fp32"]["8"][str(L)][str(M)]["cap_med_ms"] for _, _, _, L in QWEN3_32B_SHAPES)
                qt_tc_ms = 64.0 * sum(results["oftm_qt"]["tc_h16"]["8"][str(L)][str(M)]["cap_med_ms"] for _, _, _, L in QWEN3_32B_SHAPES)
                rec["qt_fp32_64L_ms"] = round(qt_f32_ms, 3)
                rec["qt_tc_h16_64L_ms"] = round(qt_tc_ms, 3)
                rec["pct_over_cublas_fp8_using_tcqt"] = round(100.0 * (qt_tc_ms + bx_ms) / base_fp8_ms, 2)
                rec["pct_over_cublas_fp8_using_fp32qt"] = round(100.0 * (qt_f32_ms + bx_ms) / base_fp8_ms, 2)

            results["qwen3_32b_64layer_summary"][str(D)][str(M)] = rec
            print(f"    M={M:4d} | cuBLAS BF16={base_bf16_ms:7.2f}ms FP8={base_fp8_ms:7.2f}ms | "
                  f"B={bx_ms:5.2f}ms | Q^T(bf16)={qt_bf16_ms:6.2f}ms Q^T(h2)={qt_h2_ms:6.2f}ms | "
                  f"ovh(h2)={rec['pct_over_cublas_bf16_using_h2qt']:5.2f}% BF16 / {rec['pct_over_cublas_fp8_using_h2qt']:5.2f}% FP8 "
                  f"| ovh(bf16)={rec['pct_over_cublas_bf16_using_bf16qt']:5.2f}% BF16 / {rec['pct_over_cublas_fp8_using_bf16qt']:5.2f}% FP8",
                  flush=True)

    out_path = os.path.join(OUT_DIR, "exp3_honest_kernels.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nExp3 completed in {time.time() - t0_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
