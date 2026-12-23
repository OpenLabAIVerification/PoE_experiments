"""Experiment 2 (OFTM-BCF): Honest CUDA Kernel Verification & Steady-State 400 W Cap Benchmarks .

Measures BOTH C=4 (uint2 16b / uint4 half2 & FP32) and C=8 (uint4 16b) across D={3, 4, 5},
L={8192, 10240, 25600, 51200}, M={1, 8, 64, 512, 2048, 8192}, plus slim B x (k_B=1 gate_up, k_B=2 qkv,
k_col=2 o_proj [3.2/row], k_col=1 down [5/row]).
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_utils as B
import exp1_bcf_security as E1

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BCF_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "liboftm_bcf.so")

QWEN3_32B_SHAPES = [
    ("qkv",     10240,  5120, 10240, "left",  2),
    ("o_proj",   5120,  8192,  8192, "right", 2),
    ("gate_up", 51200,  5120, 51200, "left",  1),
    ("down",     5120, 25600, 25600, "right", 1),
]
L_LIST = [8192, 10240, 25600, 51200]
M_LIST = [1, 8, 64, 512, 2048, 8192]
D_LIST = [3, 4, 5]
VLLM_BF16 = {1: 22.35, 8: 23.79, 64: 33.59, 512: 87.71, 2048: 326.0, 8192: 1405.4}


def load_bcf_lib():
    lib = ctypes.CDLL(BCF_LIB_PATH)
    lib.launch_bcf_qt_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_bcf_qt_fp16_h2.argtypes = lib.launch_bcf_qt_bf16.argtypes
    lib.launch_bcf_qt_fp32.argtypes = lib.launch_bcf_qt_bf16.argtypes
    lib.launch_bcf_qt_l2_coop.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_bcf_bx_direct.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_bcf_bx_tok_coal.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    return lib


def build_bcf_tables_gpu(L, D, chunk_size, seed=42):
    rng = np.random.default_rng(seed)
    n_chunks = L // chunk_size
    n_pairs = n_chunks // 2
    chunk_pairs_u32 = np.empty((D, n_pairs), dtype=np.uint32)
    chunk_perms_u16 = np.empty((D, n_chunks), dtype=np.uint16)
    elem_perms_i64 = np.empty((D, L), dtype=np.int64)
    signs_f32 = np.empty((D, L), dtype=np.float32)
    signs_bits = np.zeros((D, L // 32), dtype=np.uint32)

    for r in range(D):
        eperm, cpairs = E1.make_bcf_chunked_involution(L, chunk_size, rng, bank_preserving=True)
        a = cpairs[:, 0].astype(np.uint32)
        b = cpairs[:, 1].astype(np.uint32)
        chunk_pairs_u32[r] = a | (b << 16)
        chunk_perms_u16[r, a] = b.astype(np.uint16)
        chunk_perms_u16[r, b] = a.astype(np.uint16)
        elem_perms_i64[r] = eperm

        s_neg = rng.integers(0, 2, size=L, dtype=np.uint32)
        signs_f32[r] = np.where(s_neg == 1, -1.0, 1.0).astype(np.float32)
        s_resh = s_neg.reshape(L // 32, 32)
        bits = np.zeros(L // 32, dtype=np.uint32)
        for bit in range(32):
            bits |= (s_resh[:, bit] << bit)
        signs_bits[r] = bits

    return {
        "chunk_pairs_gpu": torch.from_numpy(chunk_pairs_u32.view(np.int32)).cuda().contiguous(),
        "chunk_perms_u16_gpu": torch.from_numpy(chunk_perms_u16.view(np.int16)).cuda().contiguous(),
        "elem_perms_i64_gpu": torch.from_numpy(elem_perms_i64).cuda().contiguous(),
        "signs_bits_gpu": torch.from_numpy(signs_bits.view(np.int32)).cuda().contiguous(),
        "signs_f32_gpu": torch.from_numpy(signs_f32).cuda().contiguous(),
    }


def build_slim_B_csr_csc_gpu(m, n, side, k_large, beta=0.3, w_rms=0.0, seed=123):
    rng = np.random.default_rng(seed)
    rows, cols, vals, b_scale = E1.build_slim_B(m, n, side, k_large, beta=beta, w_rms=w_rms, rng=rng)
    # CSR (sorted by row)
    ord_r = np.argsort(rows, kind="mergesort")
    rs, cs, vs = rows[ord_r], cols[ord_r], vals[ord_r]
    rcnt = np.bincount(rs, minlength=m)
    rowptr = np.zeros(m + 1, dtype=np.int32)
    rowptr[1:] = np.cumsum(rcnt)

    # CSC (sorted by col)
    ord_c = np.argsort(cols, kind="mergesort")
    rc, cc, vc = rows[ord_c], cols[ord_c], vals[ord_c]
    ccnt = np.bincount(cc, minlength=n)
    colptr = np.zeros(n + 1, dtype=np.int32)
    colptr[1:] = np.cumsum(ccnt)

    return {
        "csr_rowptr": torch.from_numpy(rowptr).cuda().contiguous(),
        "csr_colidx": torch.from_numpy(cs.astype(np.uint16).view(np.int16)).cuda().contiguous(),
        "csr_colidx_i32": torch.from_numpy(cs.astype(np.int32)).cuda().contiguous(),
        "csr_vals_bf16": torch.from_numpy(vs).bfloat16().cuda().contiguous(),
        "csr_vals_f32": torch.from_numpy(vs).cuda().contiguous(),
        "csc_colptr": torch.from_numpy(colptr).cuda().contiguous(),
        "csc_rowidx": torch.from_numpy(rc.astype(np.uint16).view(np.int16)).cuda().contiguous(),
        "csc_vals_f32": torch.from_numpy(vc).cuda().contiguous(),
        "nnz": int(len(vals)),
        "avg_nnz_per_row": round(len(vals) / m, 2),
        "avg_nnz_per_col": round(len(vals) / n, 2),
        "is_k1": int((side == "left") and (k_large == 1)),
    }


def rel_l2(a, b):
    return (a.double() - b.double()).norm().item() / max(b.double().norm().item(), 1e-30)


def main():
    t0_all = time.time()
    nvml = B.verify_gpu_isolated()
    lib = load_bcf_lib()
    stream = torch.cuda.current_stream().cuda_stream
    H256 = B.make_h256_gpu()

    res = {"verification": {}, "bcf_qt": {}, "bcf_bx": {}, "summary_64L": {}}

    # 1. Verification
    print("\n================ 1. VERIFY ALL HONEST OFTM-BCF KERNELS ================", flush=True)
    for C in [4, 8]:
        for L in [8192, 51200]:
            tbl = build_bcf_tables_gpu(L, 4, C, seed=100 + L + C)
            X_f32 = torch.randn(8, L, device="cuda", dtype=torch.float32)
            Y_ref = B.ref_apply_Q_rows(X_f32, tbl["elem_perms_i64_gpu"], tbl["signs_f32_gpu"], H256, transpose=True)

            Y_f32 = torch.empty_like(X_f32)
            assert lib.launch_bcf_qt_fp32(X_f32.data_ptr(), Y_f32.data_ptr(), tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(), 8, L, 4, C, 1, stream) == 0
            X_bf16 = X_f32.bfloat16().contiguous(); Y_bf16 = torch.empty_like(X_bf16)
            assert lib.launch_bcf_qt_bf16(X_bf16.data_ptr(), Y_bf16.data_ptr(), tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(), 8, L, 4, C, 2 if L == 51200 else 4, stream) == 0
            X_f16 = X_f32.half().contiguous(); Y_f16 = torch.empty_like(X_f16)
            assert lib.launch_bcf_qt_fp16_h2(X_f16.data_ptr(), Y_f16.data_ptr(), tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(), 8, L, 4, C, 1 if L == 51200 else 2, stream) == 0
            Y_l2 = torch.empty_like(X_bf16); b0 = torch.empty_like(X_bf16); b1 = torch.empty_like(X_bf16)
            assert lib.launch_bcf_qt_l2_coop(X_bf16.data_ptr(), Y_l2.data_ptr(), b0.data_ptr(), b1.data_ptr(), tbl["chunk_perms_u16_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(), 8, L, 4, C, stream) == 0
            torch.cuda.synchronize()

            e_f32, e_bf16, e_h2, e_l2 = rel_l2(Y_f32, Y_ref), rel_l2(Y_bf16, Y_ref), rel_l2(Y_f16, Y_ref), rel_l2(Y_l2, Y_ref)
            res["verification"][f"qt_C{C}_L{L}"] = {"fp32": e_f32, "bf16": e_bf16, "fp16_h2": e_h2, "l2_coop": e_l2}
            print(f"  bcf_qt C={C} L={L:5d} D=4 | fp32={e_f32:.2e} bf16={e_bf16:.2e} fp16_h2={e_h2:.2e} l2_coop={e_l2:.2e}", flush=True)
            assert e_f32 < 1e-5 and e_bf16 < 1e-2 and e_h2 < 5e-3 and e_l2 < 1e-2

    for sname, m, n, _, side, kl in QWEN3_32B_SHAPES:
        spB = build_slim_B_csr_csc_gpu(m, n, side, kl, seed=300 + m)
        B_csr = torch.sparse_csr_tensor(spB["csr_rowptr"], spB["csr_colidx_i32"], spB["csr_vals_bf16"].float(), size=(m, n), device="cuda")
        # Direct M=8
        X = torch.randn(8, n, device="cuda", dtype=torch.bfloat16)
        Y0 = torch.randn(8, m, device="cuda", dtype=torch.bfloat16); Yg = Y0.clone()
        assert lib.launch_bcf_bx_direct(Yg.data_ptr(), X.data_ptr(), spB["csr_rowptr"].data_ptr(), spB["csr_colidx"].data_ptr(), spB["csr_vals_bf16"].data_ptr(), 8, m, n, stream) == 0
        # Tok-coal M=512
        XT = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
        Y0T = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16); YgT = Y0T.clone()
        assert lib.launch_bcf_bx_tok_coal(YgT.data_ptr(), XT.data_ptr(), spB["csr_rowptr"].data_ptr(), spB["csr_colidx"].data_ptr(), spB["csr_vals_bf16"].data_ptr(), 512, m, spB["is_k1"], stream) == 0
        torch.cuda.synchronize()
        e_dir = rel_l2(Yg, Y0.float() - torch.sparse.mm(B_csr, X.float().t()).t())
        e_tc = rel_l2(YgT, Y0T.float() - torch.sparse.mm(B_csr, XT.float()))
        res["verification"][f"bx_{sname}"] = {"direct_M8": e_dir, "tokcoal_M512": e_tc, "nnz_row": spB["avg_nnz_per_row"], "nnz_col": spB["avg_nnz_per_col"]}
        print(f"  bcf_bx {sname:7s} ({spB['avg_nnz_per_row']}/row, {spB['avg_nnz_per_col']}/col) | dir={e_dir:.2e} tokcoal={e_tc:.2e}", flush=True)
        assert e_dir < 5e-3 and e_tc < 5e-3

    # 2. Benchmark BCF Q^T (C=4 and C=8, D={3, 4, 5}, L={8192,10240,25600,51200}, M={1,8,64,512,2048,8192})
    print("\n================ 2. BENCHMARK OFTM-BCF Q^T (400 W CAP) ================", flush=True)
    X_bf16 = torch.randn(8192, 51200, device="cuda", dtype=torch.bfloat16)
    Y_bf16 = torch.empty_like(X_bf16)
    X_f16 = X_bf16.half().contiguous()
    Y_f16 = torch.empty_like(X_f16)
    buf0 = torch.empty(64, 51200, device="cuda", dtype=torch.bfloat16)
    buf1 = torch.empty(64, 51200, device="cuda", dtype=torch.bfloat16)

    for C in [4, 8]:
        tables = {L: build_bcf_tables_gpu(L, 5, C, seed=500 + L + C) for L in L_LIST}
        res["bcf_qt"][f"C{C}"] = {}
        for variant in ["bf16_smem", "fp16_h2_smem", "l2_coop"]:
            res["bcf_qt"][f"C{C}"][variant] = {}
            m_vals = [1, 8, 64] if variant == "l2_coop" else M_LIST
            for D in D_LIST:
                res["bcf_qt"][f"C{C}"][variant][str(D)] = {}
                for L in L_LIST:
                    tbl = tables[L]
                    res["bcf_qt"][f"C{C}"][variant][str(D)][str(L)] = {}
                    for M in m_vals:
                        if variant == "bf16_smem":
                            fn = lambda: lib.launch_bcf_qt_bf16(
                                X_bf16.data_ptr(), Y_bf16.data_ptr(),
                                tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                                M, L, D, C, 0, stream)
                        elif variant == "fp16_h2_smem":
                            fn = lambda: lib.launch_bcf_qt_fp16_h2(
                                X_f16.data_ptr(), Y_f16.data_ptr(),
                                tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                                M, L, D, C, 0, stream)
                        else:
                            fn = lambda: lib.launch_bcf_qt_l2_coop(
                                X_bf16.data_ptr(), Y_bf16.data_ptr(), buf0.data_ptr(), buf1.data_ptr(),
                                tbl["chunk_perms_u16_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                                M, L, D, C, stream)
                        st = B.bench_single_and_cap(fn, nvml, cap_total_s=2.5, cap_drop_s=0.8)
                        res["bcf_qt"][f"C{C}"][variant][str(D)][str(L)][str(M)] = st
                        print(f"  bcf_qt[C{C} {variant:12s}] D={D} L={L:5d} M={M:4d} | single={st['single_med_ms']*1e3:6.1f} us | "
                              f"cap={st['cap_med_ms']*1e3:6.1f} us | {st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

    # Also benchmark FP32 SMEM BCF at D=4 for completeness
    del X_f16, Y_f16, buf0, buf1
    torch.cuda.empty_cache()
    X_f32 = torch.randn(8192, 51200, device="cuda", dtype=torch.float32)
    Y_f32 = torch.empty_like(X_f32)
    res["bcf_qt"]["C4"]["fp32_smem_D4"] = {}
    tbl_c4 = {L: build_bcf_tables_gpu(L, 5, 4, seed=500 + L + 4) for L in L_LIST}
    for L in L_LIST:
        res["bcf_qt"]["C4"]["fp32_smem_D4"][str(L)] = {}
        for M in M_LIST:
            fn = lambda: lib.launch_bcf_qt_fp32(
                X_f32.data_ptr(), Y_f32.data_ptr(),
                tbl_c4[L]["chunk_pairs_gpu"].data_ptr(), tbl_c4[L]["signs_bits_gpu"].data_ptr(),
                M, L, 4, 4, 0, stream)
            st = B.bench_single_and_cap(fn, nvml, cap_total_s=2.5, cap_drop_s=0.8)
            res["bcf_qt"]["C4"]["fp32_smem_D4"][str(L)][str(M)] = st
            print(f"  bcf_qt[C4 fp32_smem   ] D=4 L={L:5d} M={M:4d} | cap={st['cap_med_ms']*1e3:6.1f} us | {st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)
    del X_f32, Y_f32
    torch.cuda.empty_cache()

    # 3. Benchmark Slim B x across all 4 shapes x all 6 M
    print("\n================ 3. BENCHMARK SLIM B x (400 W CAP) ================", flush=True)
    for sname, m, n, _, side, kl in QWEN3_32B_SHAPES:
        spB = build_slim_B_csr_csc_gpu(m, n, side, kl, seed=700 + m)
        res["bcf_bx"][sname] = {"avg_nnz_row": spB["avg_nnz_per_row"], "avg_nnz_col": spB["avg_nnz_per_col"], "M": {}}
        for M in M_LIST:
            if M <= 8:
                fn = lambda: lib.launch_bcf_bx_direct(
                    Y_bf16.data_ptr(), X_bf16.data_ptr(),
                    spB["csr_rowptr"].data_ptr(), spB["csr_colidx"].data_ptr(), spB["csr_vals_bf16"].data_ptr(),
                    M, m, n, stream)
            else:
                fn = lambda: lib.launch_bcf_bx_tok_coal(
                    Y_bf16.data_ptr(), X_bf16.data_ptr(),
                    spB["csr_rowptr"].data_ptr(), spB["csr_colidx"].data_ptr(), spB["csr_vals_bf16"].data_ptr(),
                    M, m, spB["is_k1"], stream)
            st = B.bench_single_and_cap(fn, nvml, cap_total_s=2.5, cap_drop_s=0.8)
            res["bcf_bx"][sname]["M"][str(M)] = st
            print(f"  slim_bx[{sname:7s} {spB['avg_nnz_per_row']:.1f}/r] M={M:4d} | single={st['single_med_ms']*1e3:6.1f} us | "
                  f"cap={st['cap_med_ms']*1e3:6.1f} us | {st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

    # 4. 64-Layer Qwen3-32B Summary vs cuBLAS BF16 / FP8 / vLLM BF16 (+ cb75 LUT at M=1, 64!)
    prev3 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp3_honest_kernels.json")))
    prev3b = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp3b_opt_kernels.json")))
    # Estimate 64L cb75 decode GEMV/GEMM delta from measured gate_up & down ratios (scaled across 4 projections by weight bytes)
    # Specifically: gate_up+down are 80.7% of decoder weights; for exactness compute cb75_est_ms using measured eff_wt_bw on gate_up/down!
    cb75_bw_m1 = 0.5 * (prev3b["cb75_opt"]["gate_up"]["1"]["eff_wt_bw_gbs"] + prev3b["cb75_opt"]["down"]["1"]["eff_wt_bw_gbs"])
    cb75_bw_m64 = 0.5 * (prev3b["cb75_opt"]["gate_up"]["64"]["eff_wt_bw_gbs"] + prev3b["cb75_opt"]["down"]["64"]["eff_wt_bw_gbs"])
    # Exact measured for gate_up + down (80.7%), plus BW-scaled for qkv + o_proj (19.3%)
    cb75_64L_m1_ms = 64.0 * (
        prev3b["cb75_opt"]["gate_up"]["1"]["cap_med_ms"]
        + prev3b["cb75_opt"]["down"]["1"]["cap_med_ms"]
        + (10240 * 5120 / (cb75_bw_m1 * 1e9)) * 1e3
        + (5120 * 8192 / (cb75_bw_m1 * 1e9)) * 1e3
    )
    cb75_64L_m64_ms = 64.0 * (
        prev3b["cb75_opt"]["gate_up"]["64"]["cap_med_ms"]
        + prev3b["cb75_opt"]["down"]["64"]["cap_med_ms"]
        + (10240 * 5120 / (cb75_bw_m64 * 1e9)) * 1e3
        + (5120 * 8192 / (cb75_bw_m64 * 1e9)) * 1e3
    )

    print("\n================ 4. 64-LAYER QWEN3-32B OFTM-BCF OVERHEAD SUMMARY ================", flush=True)
    for C in [4, 8]:
        res["summary_64L"][f"C{C}"] = {}
        for D in D_LIST:
            res["summary_64L"][f"C{C}"][str(D)] = {}
            print(f"\n  --- OFTM-BCF C={C}, D={D} ---", flush=True)
            for M in M_LIST:
                base_bf16 = 64.0 * sum(prev3["cublas_baselines"][s][str(M)]["bf16"]["cap_med_ms"] for s, _, _, _, _, _ in QWEN3_32B_SHAPES)
                base_fp8 = 64.0 * sum(prev3["cublas_baselines"][s][str(M)]["fp8"]["cap_med_ms"] for s, _, _, _, _, _ in QWEN3_32B_SHAPES)
                bx_ms = 64.0 * sum(res["bcf_bx"][s]["M"][str(M)]["cap_med_ms"] for s, _, _, _, _, _ in QWEN3_32B_SHAPES)

                qt_best = 0.0
                winners = {}
                for s, _, _, L, _, _ in QWEN3_32B_SHAPES:
                    cands = {
                        "bf16_smem": res["bcf_qt"][f"C{C}"]["bf16_smem"][str(D)][str(L)][str(M)]["cap_med_ms"],
                        "fp16_h2_smem": res["bcf_qt"][f"C{C}"]["fp16_h2_smem"][str(D)][str(L)][str(M)]["cap_med_ms"],
                    }
                    if M in (1, 8, 64):
                        cands["l2_coop"] = res["bcf_qt"][f"C{C}"]["l2_coop"][str(D)][str(L)][str(M)]["cap_med_ms"]
                    w = min(cands, key=cands.get)
                    qt_best += 64.0 * cands[w]
                    winners[s] = w

                qt_bf16 = 64.0 * sum(res["bcf_qt"][f"C{C}"]["bf16_smem"][str(D)][str(L)][str(M)]["cap_med_ms"] for _, _, _, L, _, _ in QWEN3_32B_SHAPES)
                qt_h2 = 64.0 * sum(res["bcf_qt"][f"C{C}"]["fp16_h2_smem"][str(D)][str(L)][str(M)]["cap_med_ms"] for _, _, _, L, _, _ in QWEN3_32B_SHAPES)
                tot_ms = qt_best + bx_ms
                vllm_ms = VLLM_BF16[M]

                rec = {
                    "M": M,
                    "cublas_bf16_ms": round(base_bf16, 3),
                    "cublas_fp8_ms": round(base_fp8, 3),
                    "vllm_bf16_ms": vllm_ms,
                    "qt_bf16_smem_ms": round(qt_bf16, 3),
                    "qt_h2_smem_ms": round(qt_h2, 3),
                    "qt_best_ms": round(qt_best, 3),
                    "qt_winners": winners,
                    "slim_bx_ms": round(bx_ms, 3),
                    "oftm_bcf_ms": round(tot_ms, 3),
                    "mult_vs_cublas_bf16": round(1.0 + tot_ms / base_bf16, 4),
                    "ovh_vs_cublas_bf16_pct": round(100.0 * tot_ms / base_bf16, 2),
                    "mult_vs_cublas_fp8": round(1.0 + tot_ms / base_fp8, 4),
                    "ovh_vs_cublas_fp8_pct": round(100.0 * tot_ms / base_fp8, 2),
                    "mult_vs_vllm_bf16": round(1.0 + tot_ms / vllm_ms, 4),
                    "ovh_vs_vllm_bf16_pct": round(100.0 * tot_ms / vllm_ms, 2),
                }
                if M == 1:
                    rec["cb75_gemv_64L_ms"] = round(cb75_64L_m1_ms, 2)
                    rec["cb75_plus_bcf_total_ms"] = round(cb75_64L_m1_ms + tot_ms, 2)
                    rec["cb75_plus_bcf_vs_bf16_mult"] = round((cb75_64L_m1_ms + tot_ms) / base_bf16, 3)
                elif M == 64:
                    rec["cb75_gemm_64L_ms"] = round(cb75_64L_m64_ms, 2)
                    rec["cb75_plus_bcf_total_ms"] = round(cb75_64L_m64_ms + tot_ms, 2)
                    rec["cb75_plus_bcf_vs_bf16_mult"] = round((cb75_64L_m64_ms + tot_ms) / base_bf16, 3)

                res["summary_64L"][f"C{C}"][str(D)][str(M)] = rec
                print(f"    M={M:4d} | BF16={base_bf16:7.2f} FP8={base_fp8:7.2f} | "
                      f"Q^T={qt_best:6.2f} ({winners['gate_up']}) + B={bx_ms:5.2f} = {tot_ms:6.2f} ms | "
                      f"{rec['mult_vs_cublas_bf16']:.3f}x BF16 (+{rec['ovh_vs_cublas_bf16_pct']:4.1f}%) | "
                      f"{rec['mult_vs_cublas_fp8']:.3f}x FP8 (+{rec['ovh_vs_cublas_fp8_pct']:5.1f}%) | "
                      f"{rec['mult_vs_vllm_bf16']:.3f}x vLLM", flush=True)

    out_path = os.path.join(OUT_DIR, "exp2_bcf_honest.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nExp2-BCF completed in {time.time() - t0_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
