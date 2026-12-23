"""Experiment 3b (OFTM-BCF Red-Team): Strongest Possible Bulk Cheater & D=5 Probe Verification.

Tests EVERY possible adversarial speedup (400 W cap):
  1. SMEM-resident Sparse-R0 (O(nnz*256)) + zero-bank-conflict LDS.128 bulk cheater with:
       - cb75_1cmp_lut (1 KiB SMEM coarse LUT + 1 compare -> 100% bit-exact cb75!)
       - e4m3_hw (Hopper native cvt.rn.satfinite.e4m3x2.f32 for OFTM-BCF-E4M3!)
       - noquant_roofline (0-cost quant ceiling!)
     in BOTH exact FP32 AND inexact FP16 half2 (verifying 128-B sector match for cb75 AND e4m3!).
  2. HBM-batched Tensor-Core FP16 H_256 bulk cheater (cublas FP16 GEMM + chunk swap) on gate_up.
  3. Probe exactness check at D=5 (does probe_fp16_h2 finally lose exactness at D=5?).
"""
import ctypes
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_utils as B
import exp2_bcf_honest as E2H
import exp3_bcf_cheaters as E3

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RT_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "liboftm_bcf_rt.so")


def build_cb75_cell_lut_gpu():
    _, _, mids = B.make_cb75_tables_gpu()
    mids_cpu = mids[:255].cpu().numpy().astype(np.float32)
    edges = np.linspace(-4.0, 4.0, 1025, dtype=np.float32)
    cell_base = np.searchsorted(mids_cpu, edges[:-1], side="left").astype(np.uint8)
    mids_pad = torch.cat([mids[:255], torch.tensor([1e30], device="cuda", dtype=torch.float32)])
    cell_gpu = torch.from_numpy(cell_base).to("cuda").contiguous()
    return mids_pad, cell_gpu


def load_rt_lib():
    lib = ctypes.CDLL(RT_LIB_PATH)
    args = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_rt_bulk_fp32.argtypes = args
    lib.launch_rt_bulk_fp16_h2.argtypes = args
    return lib


def main():
    t0 = time.time()
    nvml = B.verify_gpu_isolated()
    rt = load_rt_lib()
    ch = E3.load_bcf_cheater_lib()
    stream = torch.cuda.current_stream().cuda_stream
    H256 = B.make_h256_gpu()
    mids_pad, cell_gpu = build_cb75_cell_lut_gpu()

    res = {"verification": {}, "d5_probe_verify": {}, "redteam_bulk": {}, "tc_hbm_bulk": {}}

    # 1. Verify exactness of Sparse-R0 + cb75_1cmp_lut AND e4m3_hw (FP32 vs FP16_h2) on C=4, L=51200, D={3,4}
    print("\n================ 1. VERIFY RED-TEAM BULK (cb75_1cmp & e4m3_hw) + D=5 PROBE ================", flush=True)
    for D in [3, 4, 5]:
        L, n, kl, C = 51200, 5120, 1, 4
        tbl = E2H.build_bcf_tables_gpu(L, D, C, seed=5000 + D)
        spB = E2H.build_slim_B_csr_csc_gpu(L, n, "left", kl, w_rms=0.0, seed=6000 + D)
        B_dense = torch.zeros(L, n, device="cuda", dtype=torch.float32)
        B_dense[torch.arange(L, device="cuda"), spB["csr_colidx_i32"].long()] = spB["csr_vals_f32"]
        M_ref = B.ref_apply_Q_rows(B_dense.t().contiguous(), tbl["elem_perms_i64_gpu"], tbl["signs_f32_gpu"], H256, transpose=False).t().contiguous()
        del B_dense

        # cb75 reference
        Mt = M_ref.view(L // 128, 128, n // 128, 128)
        sc_rms = Mt.pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-30).contiguous()
        Se = sc_rms[:, None, :, None].expand_as(Mt).reshape(L, n)
        C_cb75 = torch.bucketize((M_ref / Se).reshape(-1), mids_pad[:255]).to(torch.uint8).view(L, n)
        C_cb75_col = C_cb75.t().contiguous()

        # e4m3 reference (amax / 448)
        sc_e4 = (Mt.abs().amax(dim=(1, 3)).clamp_min(1e-30) / 448.0).contiguous()
        Se4 = sc_e4[:, None, :, None].expand_as(Mt).reshape(L, n)
        C_e4 = (M_ref / Se4).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        C_e4_col = C_e4.t().contiguous()
        del M_ref, Mt, Se, Se4

        if D == 5:
            # Verify D=5 probe exactness (does FP16_h2 lose precision at D=5?)
            N_p = 256
            g = torch.Generator(device="cuda").manual_seed(77)
            prows = torch.randint(0, L, (N_p,), generator=g, device="cuda", dtype=torch.int32)
            pctiles = torch.randint(0, n // 128, (N_p,), generator=g, device="cuda", dtype=torch.int32)
            ref_sec = torch.stack([C_cb75[int(prows[i]), int(pctiles[i])*128:int(pctiles[i])*128+128] for i in range(N_p)])
            out_p = torch.empty(N_p, 128, device="cuda", dtype=torch.uint8)
            for pname, fn in [("probe_fp32", ch.launch_bcf_probe_fp32), ("probe_fp16_h2", ch.launch_bcf_probe_fp16_h2)]:
                out_p.zero_()
                assert fn(prows.data_ptr(), pctiles.data_ptr(), tbl["chunk_pairs_gpu"].data_ptr(),
                          tbl["chunk_perms_u16_gpu"][D - 1].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                          spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals_f32"].data_ptr(),
                          sc_rms.data_ptr(), mids_pad.data_ptr(), out_p.data_ptr(), N_p, L, n, D, C, 0, stream) == 0
                torch.cuda.synchronize()
                ba = 100.0 * (out_p == ref_sec).float().mean().item()
                sa = 100.0 * (out_p == ref_sec).all(1).float().mean().item()
                res["d5_probe_verify"][pname] = {"byte_exact_pct": round(ba, 4), "sector128_exact_pct": round(sa, 2)}
                print(f"  [Verify Probe C=4 D=5 L=51200] {pname:15s} | byte={ba:7.3f}% | 128B_sec={sa:6.2f}%", flush=True)

        if D in (3, 4):
            C_out = torch.empty_like(C_cb75_col)
            cperm0_ptr = tbl["chunk_perms_u16_gpu"][0].data_ptr()
            vD = {}
            for qname, qmode, sc, ref_col, ref_row in [
                ("cb75_1cmp", 2, sc_rms, C_cb75_col, C_cb75),
                ("e4m3_hw",   1, sc_e4,  C_e4_col,   C_e4),
            ]:
                for kname, fn in [("rt_fp32", rt.launch_rt_bulk_fp32), ("rt_fp16_h2", rt.launch_rt_bulk_fp16_h2)]:
                    C_out.zero_()
                    assert fn(spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals_f32"].data_ptr(),
                              tbl["chunk_pairs_gpu"].data_ptr(), cperm0_ptr, tbl["signs_bits_gpu"].data_ptr(),
                              sc.data_ptr(), mids_pad.data_ptr(), cell_gpu.data_ptr(), C_out.data_ptr(),
                              L, n, D, C, qmode, stream) == 0
                    torch.cuda.synchronize()
                    ba = 100.0 * (C_out == ref_col).float().mean().item()
                    sa = 100.0 * (C_out.t().contiguous().view(-1, 128) == ref_row.view(-1, 128)).all(1).float().mean().item()
                    vD[f"{kname}_{qname}"] = {"byte_exact_pct": round(ba, 4), "sector128_exact_pct": round(sa, 2)}
                    print(f"  [Verify RT-Bulk C=4 D={D}] {kname:10s} {qname:10s} | byte={ba:7.3f}% | 128B_sec={sa:6.2f}%", flush=True)
            res["verification"][f"C4_D{D}"] = vD
        del C_cb75, C_cb75_col, C_e4, C_e4_col, sc_rms, sc_e4
        torch.cuda.empty_cache()

    # 2. Benchmark Red-Team Sparse-R0 Bulk Cheater at 400 W cap on C=4 across all 4 shapes & D={3,4,5}
    print("\n================ 2. RED-TEAM SPARSE-R0 BULK CHEATER (C=4, 400 W CAP) ================", flush=True)
    C_out_buf = torch.empty(5120, 51200, device="cuda", dtype=torch.uint8)
    for sname, L, n, kl in E3.CHEATER_SHAPES:
        tbl = E2H.build_bcf_tables_gpu(L, 5, 4, seed=7000 + L)
        spB = E2H.build_slim_B_csr_csc_gpu(L, n, "left", kl, w_rms=0.0, seed=8000 + L)
        scales = (torch.rand(L // 128, n // 128, device="cuda", dtype=torch.float32) * 0.04 + 0.01).contiguous()
        cperm0_ptr = tbl["chunk_perms_u16_gpu"][0].data_ptr()
        out_bytes = float(L * n)
        res["redteam_bulk"][sname] = {}
        for D in [3, 4, 5]:
            res["redteam_bulk"][sname][str(D)] = {}
            for kname, launcher in [("rt_fp32", rt.launch_rt_bulk_fp32), ("rt_fp16_h2", rt.launch_rt_bulk_fp16_h2)]:
                for qname, qmode in [("cb75_1cmp", 2), ("e4m3_hw", 1), ("noquant", 0)]:
                    fn = lambda: launcher(
                        spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals_f32"].data_ptr(),
                        tbl["chunk_pairs_gpu"].data_ptr(), cperm0_ptr, tbl["signs_bits_gpu"].data_ptr(),
                        scales.data_ptr(), mids_pad.data_ptr(), cell_gpu.data_ptr(), C_out_buf.data_ptr(),
                        L, n, D, 4, qmode, stream)
                    st = B.bench_single_and_cap(fn, nvml, cap_total_s=2.5, cap_drop_s=0.8)
                    gbs = (out_bytes / (st["cap_med_ms"] * 1e-3)) / 1e9
                    ts = E3.timeshared_metrics(gbs)
                    key = f"{kname}_{qname}"
                    res["redteam_bulk"][sname][str(D)][key] = {**st, **ts}
                    print(f"  rt_bulk[C4 {sname:7s} D={D}] {key:20s} | cap={gbs:6.1f} GB/s | "
                          f"ts@1.10/1.31={ts['ts_110_pct']:.3f}%/{ts['ts_131_pct']:.3f}% (vs0.54:{ts['vs_host_floor_131']:.2f}x) | "
                          f"{st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)
        del scales
        torch.cuda.empty_cache()

    # 3. HBM-batched Tensor-Core FP16 H_256 roofline check on gate_up (L=51200, n=5120, D=3, 4)
    print("\n================ 3. HBM-BATCHED TENSOR-CORE FP16 H_256 CHECK (gate_up) ================", flush=True)
    L, n = 51200, 5120
    H256_f16 = H256.half().contiguous()
    Y_in = torch.randn(n, L, device="cuda", dtype=torch.float16)
    Y_out = torch.empty_like(Y_in)
    # Time just D-1 dense rounds of H_256 matmul + chunk gather (optimistic lower bound ignoring R0 & quant!)
    tbl = E2H.build_bcf_tables_gpu(L, 5, 4, seed=9999)
    perms = [p.to(torch.int64) for p in tbl["elem_perms_i64_gpu"]]
    for D in [3, 4]:
        def tc_step():
            # Optimistic: skip R0, only run D-1 rounds of (H256 TC GEMM + permute)
            X = Y_in
            for r in range(1, D):
                X = X[:, perms[r]]
                X = torch.matmul(X.view(n * (L // 256), 256), H256_f16).view(n, L)
            return X
        st = B.bench_single_and_cap(tc_step, nvml, cap_total_s=2.5, cap_drop_s=0.8)
        gbs = (float(L * n) / (st["cap_med_ms"] * 1e-3)) / 1e9
        ts = E3.timeshared_metrics(gbs)
        res["tc_hbm_bulk"][f"gate_up_D{D}_noR0_noQuant"] = {**st, **ts}
        print(f"  tc_hbm[gate_up D={D} (D-1 rounds, noR0, noQuant, inexact FP16)] | cap={gbs:6.1f} GB/s | "
              f"ts@1.31={ts['ts_131_pct']:.3f}% | {st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

    out_path = os.path.join(OUT_DIR, "exp3b_bulk_redteam.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nExp3b Red-Team completed in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
