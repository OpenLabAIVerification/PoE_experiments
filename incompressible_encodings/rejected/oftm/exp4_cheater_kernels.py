"""Experiment 4: Adversarial Cheater CUDA Kernels (sm_90a, 400 W cap).

Run on an isolated GPU with:
  env \
    CUDA_VISIBLE_DEVICES=0 \
    python3 ./exp4_cheater_kernels.py

Measures:
  1. Bit-exactness & 128-B sector match rate of FP32 vs FP16 half2 vs TC-H16 vs L2 cheaters
     against exact PyTorch FP32 reference C = cb75(Q B) (W=0 cheater best case!).
  2. Sparse 128-B probe cheaters (probe_fp32, probe_fp16_h2, probe_tc_h16) across
     L in {8192, 10240, 25600, 51200} and D in {6, 8, 12}:
       - Single launch & steady-state 400 W cap ns/probe, NVML W & SM clock
       - Measured Omega vs honest probe time (45.94 ps = 1.863 ms / 40.5504M)
       - Persistent undetected saving % at 1.10 T_h and 1.31 T_h (both sequential and phi=0.15 overlap!)
  3. Bulk / time-shared regeneration cheaters (SMEM FP32, SMEM FP16 half2, SMEM TC-H16, L2 FP16, L2 FP32;
     testing both W=0 zero-read upper bound and W_read 1B/wt!) across Qwen3-32B shapes and D in {6, 8, 12}:
       - Measured GB/s at 400 W cap (output 1B/wt cb75 codes/sec)
       - MB regenerated in 1 ms
       - Time-shared undetected % of 94.3 GiB (94,304 MiB = 98.885 GB) at 1.10 T_h (0.1863 ms slack)
         and 1.31 T_h (0.5775 ms slack) vs 0.54% PCIe host-offload floor!
"""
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

# Accounting protocol constants (matching inputs.json / oftm_killtest / prompt)
T_H_MS = 1.863
N_PROBES_CHAL = 40_550_400
T_PROBE_HONEST_NS = (T_H_MS * 1e6) / N_PROBES_CHAL  # 45.9428 ps = 0.0459428 ns
M_IMG_BYTES = 94304.0 * (2 ** 20)                   # 98,884,911,104 bytes (94.3 GiB)
HOST_OFFLOAD_FLOOR_PCT = 0.54

# Shapes mapped to (name, L=larger_side, n_other=smaller_side)
# Note: for right-side down (5120x25600), column-major (25600x5120) is cheater best case!
CHEATER_SHAPES = [
    ("o_proj",   8192, 5120),
    ("qkv",     10240, 5120),
    ("down",    25600, 5120),
    ("gate_up", 51200, 5120),
]
D_LIST = [6, 8, 12]


def persistent_saving_metrics(omega):
    """Compute persistent undetected saving % at 1.10 T_h and 1.31 T_h:
      - seq:   (alpha - 1) / (Omega - 1)       [no free overlap]
      - phi15: (alpha - 1 + 0.15) / Omega      [with generous 15% idle-pipe overlap]
      - ceil:  alpha / Omega                   [absolute full-overlap ceiling]
    """
    return {
        "omega": round(omega, 2),
        "save_110_seq_pct": round(100.0 * 0.10 / max(omega - 1.0, 1e-9), 4),
        "save_131_seq_pct": round(100.0 * 0.31 / max(omega - 1.0, 1e-9), 4),
        "save_110_phi15_pct": round(100.0 * (0.10 + 0.15) / omega, 4),
        "save_131_phi15_pct": round(100.0 * (0.31 + 0.15) / omega, 4),
        "save_131_fulloverlap_ceil_pct": round(100.0 * 1.31 / omega, 4),
    }


def timeshared_saving_metrics(gbs):
    """Compute MB/ms and time-shared undetected % of 94.3 GiB at 1.10 T_h and 1.31 T_h."""
    rate_bps = gbs * 1e9
    mb_per_ms = rate_bps * 1e-3 / 1e6   # decimal MB per ms (= gbs!)
    mib_per_ms = rate_bps * 1e-3 / (2 ** 20)
    slack_110_s = 0.10 * T_H_MS * 1e-3  # 0.1863 ms
    slack_131_s = 0.31 * T_H_MS * 1e-3  # 0.57753 ms
    save_110_pct = 100.0 * (rate_bps * slack_110_s) / M_IMG_BYTES
    save_131_pct = 100.0 * (rate_bps * slack_131_s) / M_IMG_BYTES
    return {
        "gbs": round(gbs, 2),
        "mb_per_ms": round(mb_per_ms, 2),
        "mib_per_ms": round(mib_per_ms, 2),
        "timeshared_110_pct": round(save_110_pct, 4),
        "timeshared_131_pct": round(save_131_pct, 4),
        "vs_host_floor_131": round(save_131_pct / HOST_OFFLOAD_FLOOR_PCT, 3),
    }


def verify_cheaters_exactness(lib):
    """Verify bit-exactness & exact 128-B sector match rate of EVERY cheater kernel vs PyTorch FP32 reference!"""
    print("\n================ 1. CHEATER EXACTNESS & 128-B SECTOR MATCH VERIFICATION ================", flush=True)
    H256 = B.make_h256_gpu()
    lv_f32, _, mids = B.make_cb75_tables_gpu()
    stream = torch.cuda.current_stream().cuda_stream
    ver = {}

    for L, n, D in [(8192, 5120, 8), (51200, 5120, 8)]:
        # Wait: for L=51200, building full dense (51200, 5120) FP32 is 1.05 GB — fits effortlessly on 94 GB H100!
        tbl = B.build_involutive_tables_gpu(L, D, seed=1000 + L)
        spB = B.build_sparse_B_gpu(L, n, seed=2000 + L)

        # Build exact PyTorch FP32 reference M = Q @ B (shape [L, n])
        B_dense = torch.zeros(L, n, device="cuda", dtype=torch.float32)
        rows_i = torch.arange(L, device="cuda").unsqueeze(1).expand(-1, 4)
        B_dense[rows_i, spB["B_cols_i64"]] = spB["B_vals_f32"]
        # Q @ B = apply_Q_rows(B^T, transpose=False)^T
        M_ref = B.ref_apply_Q_rows(B_dense.t().contiguous(), tbl["perms_i64_gpu"], tbl["signs_f32_gpu"], H256, transpose=False).t().contiguous()
        del B_dense

        # Tile RMS scales [L/128, n/128]
        M_tiles = M_ref.view(L // 128, 128, n // 128, 128)
        scales = M_tiles.pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-30).contiguous()
        Se = scales[:, None, :, None].expand_as(M_tiles).reshape(L, n)
        C_ref = torch.bucketize((M_ref / Se).reshape(-1), mids[:255]).to(torch.uint8).view(L, n)
        del M_ref, M_tiles, Se
        torch.cuda.synchronize()

        # --- Test Sparse 128-B Probe Cheaters on 256 random probes ---
        N_p = 256
        g = torch.Generator(device="cuda").manual_seed(77)
        prows = torch.randint(0, L, (N_p,), generator=g, device="cuda", dtype=torch.int32)
        pctiles = torch.randint(0, n // 128, (N_p,), generator=g, device="cuda", dtype=torch.int32)
        # Extract ground-truth 128-B sectors
        ref_sectors = torch.empty(N_p, 128, device="cuda", dtype=torch.uint8)
        for i in range(N_p):
            r_i = int(prows[i].item())
            c0 = int(pctiles[i].item()) * 128
            ref_sectors[i] = C_ref[r_i, c0:c0 + 128]

        perm_last_ptr = tbl["perms_u16_gpu"][D - 1].data_ptr()
        out_p = torch.empty(N_p, 128, device="cuda", dtype=torch.uint8)
        probe_ver = {}
        for pname, launcher in [
            ("probe_fp32", lib.launch_cheater_probe_fp32),
            ("probe_fp16_h2", lib.launch_cheater_probe_fp16_h2),
            ("probe_tc_h16", lib.launch_cheater_probe_tc_h16),
        ]:
            out_p.zero_()
            ec = launcher(
                prows.data_ptr(), pctiles.data_ptr(),
                tbl["pairs_gpu"].data_ptr(), perm_last_ptr, tbl["signs_bits_gpu"].data_ptr(),
                spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals"].data_ptr(),
                scales.data_ptr(), mids.data_ptr(), out_p.data_ptr(),
                N_p, L, n, D, 0, stream
            )
            assert ec == 0
            torch.cuda.synchronize()
            byte_acc = (out_p == ref_sectors).float().mean().item()
            sec_acc = (out_p == ref_sectors).all(dim=1).float().mean().item()
            max_code_diff = (out_p.int() - ref_sectors.int()).abs().max().item()
            probe_ver[pname] = {
                "byte_exact_pct": round(100.0 * byte_acc, 4),
                "sector128_exact_pct": round(100.0 * sec_acc, 2),
                "max_code_diff": int(max_code_diff),
            }
            print(f"  [Verify Probe L={L:5d} D={D}] {pname:14s} | byte_exact={100*byte_acc:7.3f}% | "
                  f"128B_sector_exact={100*sec_acc:6.2f}% | max_code_diff={max_code_diff}", flush=True)
        assert probe_ver["probe_fp32"]["byte_exact_pct"] > 99.9, "probe_fp32 exactness bug!"

        # --- Test Bulk Regeneration Cheaters on full matrix [n, L] col-major ---
        C_ref_col = C_ref.t().contiguous()  # [n, L]
        C_out = torch.empty_like(C_ref_col)
        W_dummy = torch.zeros(1, device="cuda", dtype=torch.uint8)
        buf0 = torch.empty(64, L, device="cuda", dtype=torch.float32)
        buf1 = torch.empty(64, L, device="cuda", dtype=torch.float32)
        bulk_ver = {}
        for bname, fn in [
            ("bulk_smem_fp32", lambda: lib.launch_cheater_bulk_smem_fp32(
                W_dummy.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                scales.data_ptr(), mids.data_ptr(), C_out.data_ptr(), L, n, D, 0, stream)),
            ("bulk_smem_fp16_h2", lambda: lib.launch_cheater_bulk_smem_fp16_h2(
                W_dummy.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                scales.data_ptr(), mids.data_ptr(), C_out.data_ptr(), L, n, D, 0, stream)),
            ("bulk_smem_tc_h16", lambda: lib.launch_cheater_bulk_smem_tc_h16(
                W_dummy.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                scales.data_ptr(), mids.data_ptr(), C_out.data_ptr(), L, n, D, 0, stream)),
            ("bulk_l2_fp32", lambda: lib.launch_cheater_bulk_l2(
                buf0.data_ptr(), buf1.data_ptr(), 1, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                spB["csc_vals"].data_ptr(), tbl["perms_u16_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                scales.data_ptr(), mids.data_ptr(), C_out.data_ptr(), L, n, D, 64, stream)),
            ("bulk_l2_fp16", lambda: lib.launch_cheater_bulk_l2(
                buf0.data_ptr(), buf1.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                spB["csc_vals"].data_ptr(), tbl["perms_u16_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                scales.data_ptr(), mids.data_ptr(), C_out.data_ptr(), L, n, D, 64, stream)),
        ]:
            C_out.zero_()
            ec = fn()
            assert ec == 0
            torch.cuda.synchronize()
            byte_acc = (C_out == C_ref_col).float().mean().item()
            # 128-B sector match along rows (transpose back to [L, n] and check 128-byte aligned chunks)
            sec_acc = (C_out.t().contiguous().view(-1, 128) == C_ref.view(-1, 128)).all(dim=1).float().mean().item()
            bulk_ver[bname] = {
                "byte_exact_pct": round(100.0 * byte_acc, 4),
                "sector128_exact_pct": round(100.0 * sec_acc, 2),
            }
            print(f"  [Verify Bulk  L={L:5d} D={D}] {bname:18s} | byte_exact={100*byte_acc:7.3f}% | "
                  f"128B_sector_exact={100*sec_acc:6.2f}%", flush=True)
        assert bulk_ver["bulk_smem_fp32"]["byte_exact_pct"] > 99.9, "bulk_smem_fp32 exactness bug!"
        assert bulk_ver["bulk_l2_fp32"]["byte_exact_pct"] > 99.9, "bulk_l2_fp32 exactness bug!"

        ver[f"L{L}_D{D}"] = {"probe": probe_ver, "bulk": bulk_ver}
        del C_ref, C_ref_col, C_out, buf0, buf1, scales
        torch.cuda.empty_cache()

    return ver


def main():
    t0_all = time.time()
    nvml_handle = B.verify_gpu_isolated()
    lib = B.load_oftm_lib()
    stream = torch.cuda.current_stream().cuda_stream
    _, _, mids = B.make_cb75_tables_gpu()

    results = {
        "constants": {
            "T_h_ms": T_H_MS,
            "N_probes": N_PROBES_CHAL,
            "honest_probe_ps": round(T_PROBE_HONEST_NS * 1e3, 3),
            "M_img_mib": 94304,
            "host_offload_floor_pct": HOST_OFFLOAD_FLOOR_PCT,
        },
        "verification": {},
        "sparse_probe_cheater": {},
        "bulk_regen_cheater": {},
    }

    results["verification"] = verify_cheaters_exactness(lib)

    # =========================================================================
    # 2. SPARSE 128-B PROBE CHEATERS (400 W CAP, L in {8192,10240,25600,51200}, D in {6,8,12})
    # =========================================================================
    print("\n================ 2. SPARSE 128-B PROBE CHEATER BENCHMARKS (400 W CAP) ================", flush=True)
    N_PROBES_BENCH = 8192  # Large batch saturating all 132 SMs with many waves!
    g = torch.Generator(device="cuda").manual_seed(1234)
    out_codes = torch.empty(N_PROBES_BENCH, 128, device="cuda", dtype=torch.uint8)

    for sname, L, n in CHEATER_SHAPES:
        tbl = B.build_involutive_tables_gpu(L, 12, seed=3000 + L)
        spB = B.build_sparse_B_gpu(L, n, seed=4000 + L)
        scales = (torch.rand(L // 128, n // 128, device="cuda", dtype=torch.float32) * 0.04 + 0.01).contiguous()
        prows = torch.randint(0, L, (N_PROBES_BENCH,), generator=g, device="cuda", dtype=torch.int32)
        pctiles = torch.randint(0, n // 128, (N_PROBES_BENCH,), generator=g, device="cuda", dtype=torch.int32)

        results["sparse_probe_cheater"][sname] = {"L": L, "n": n, "D": {}}
        for D in D_LIST:
            perm_last_ptr = tbl["perms_u16_gpu"][D - 1].data_ptr()
            results["sparse_probe_cheater"][sname]["D"][str(D)] = {}
            for pname, launcher in [
                ("probe_fp32", lib.launch_cheater_probe_fp32),
                ("probe_fp16_h2", lib.launch_cheater_probe_fp16_h2),
                ("probe_tc_h16", lib.launch_cheater_probe_tc_h16),
            ]:
                fn = lambda: launcher(
                    prows.data_ptr(), pctiles.data_ptr(),
                    tbl["pairs_gpu"].data_ptr(), perm_last_ptr, tbl["signs_bits_gpu"].data_ptr(),
                    spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), out_codes.data_ptr(),
                    N_PROBES_BENCH, L, n, D, 0, stream
                )
                st = B.bench_single_and_cap(fn, nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
                ns_per_probe_single = (st["single_med_ms"] * 1e6) / N_PROBES_BENCH
                ns_per_probe_cap = (st["cap_med_ms"] * 1e6) / N_PROBES_BENCH
                omega_cap = ns_per_probe_cap / T_PROBE_HONEST_NS
                omega_single = ns_per_probe_single / T_PROBE_HONEST_NS
                pm = persistent_saving_metrics(omega_cap)
                rec = {
                    **st,
                    "n_probes_batch": N_PROBES_BENCH,
                    "ns_per_probe_single": round(ns_per_probe_single, 2),
                    "ns_per_probe_cap": round(ns_per_probe_cap, 2),
                    "omega_single": round(omega_single, 2),
                    **pm,
                }
                results["sparse_probe_cheater"][sname]["D"][str(D)][pname] = rec
                print(f"  probe[{sname:7s} L={L:5d} D={D:2d}] {pname:13s} | "
                      f"single={ns_per_probe_single:6.1f} ns | cap={ns_per_probe_cap:6.1f} ns | "
                      f"Omega={omega_cap:6.1f} | save@1.10/1.31={pm['save_110_seq_pct']:.3f}%/{pm['save_131_seq_pct']:.3f}% "
                      f"(phi=.15: {pm['save_110_phi15_pct']:.3f}%/{pm['save_131_phi15_pct']:.3f}%) | "
                      f"{st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

        del scales
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. BULK / TIME-SHARED REGENERATION CHEATERS (400 W CAP)
    # =========================================================================
    print("\n================ 3. BULK / TIME-SHARED REGENERATION CHEATER BENCHMARKS (400 W CAP) ================", flush=True)
    # Pre-allocate buffers for max matrix 51200 x 5120 = 262.144 MB
    C_out_buf = torch.empty(5120, 51200, device="cuda", dtype=torch.uint8)
    W_in_buf = torch.randint(0, 256, (5120, 51200), device="cuda", dtype=torch.uint8)
    l2_buf0 = torch.empty(64, 51200, device="cuda", dtype=torch.float32)
    l2_buf1 = torch.empty(64, 51200, device="cuda", dtype=torch.float32)

    for sname, L, n in CHEATER_SHAPES:
        tbl = B.build_involutive_tables_gpu(L, 12, seed=5000 + L)
        spB = B.build_sparse_B_gpu(L, n, seed=6000 + L)
        scales = (torch.rand(L // 128, n // 128, device="cuda", dtype=torch.float32) * 0.04 + 0.01).contiguous()
        out_bytes = float(L * n)  # 1 B/wt cb75 output table

        results["bulk_regen_cheater"][sname] = {"L": L, "n": n, "bytes_1B": int(out_bytes), "D": {}}
        for D in D_LIST:
            results["bulk_regen_cheater"][sname]["D"][str(D)] = {}
            # Test ALL 5 bulk strategies for gate_up & down (and all D=8 shapes; at D=6,12 test main SMEM + L2!)
            bulk_variants = [
                ("smem_fp32_W0", lambda: lib.launch_cheater_bulk_smem_fp32(
                    W_in_buf.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 0, stream)),
                ("smem_fp32_Wread", lambda: lib.launch_cheater_bulk_smem_fp32(
                    W_in_buf.data_ptr(), 1, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 0, stream)),
                ("smem_fp16_h2_W0", lambda: lib.launch_cheater_bulk_smem_fp16_h2(
                    W_in_buf.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 0, stream)),
                ("smem_fp16_h2_Wread", lambda: lib.launch_cheater_bulk_smem_fp16_h2(
                    W_in_buf.data_ptr(), 1, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 0, stream)),
                ("smem_tc_h16_W0", lambda: lib.launch_cheater_bulk_smem_tc_h16(
                    W_in_buf.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 0, stream)),
                ("l2_fp16_W0", lambda: lib.launch_cheater_bulk_l2(
                    l2_buf0.data_ptr(), l2_buf1.data_ptr(), 0, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["perms_u16_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 64, stream)),
                ("l2_fp32_W0", lambda: lib.launch_cheater_bulk_l2(
                    l2_buf0.data_ptr(), l2_buf1.data_ptr(), 1, spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                    spB["csc_vals"].data_ptr(), tbl["perms_u16_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                    scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(), L, n, D, 64, stream)),
            ]
            # For non-D8 on smaller shapes (o_proj, qkv), run the 4 core variants to keep runtime sleek
            if D != 8 and sname in ("o_proj", "qkv"):
                bulk_variants = [v for v in bulk_variants if v[0] in ("smem_fp32_W0", "smem_fp16_h2_W0", "l2_fp16_W0", "l2_fp32_W0")]

            for bname, fn in bulk_variants:
                st = B.bench_single_and_cap(fn, nvml_handle, cap_total_s=2.6, cap_drop_s=0.8)
                gbs_single = (out_bytes / (st["single_med_ms"] * 1e-3)) / 1e9
                gbs_cap = (out_bytes / (st["cap_med_ms"] * 1e-3)) / 1e9
                ts = timeshared_saving_metrics(gbs_cap)
                rec = {
                    **st,
                    "gbs_single": round(gbs_single, 2),
                    **ts,
                }
                results["bulk_regen_cheater"][sname]["D"][str(D)][bname] = rec
                print(f"  bulk[{sname:7s} L={L:5d} D={D:2d}] {bname:18s} | "
                      f"single={gbs_single:6.1f} GB/s | cap={gbs_cap:6.1f} GB/s ({ts['mb_per_ms']:5.2f} MB/ms) | "
                      f"ts@1.10/1.31={ts['timeshared_110_pct']:.3f}%/{ts['timeshared_131_pct']:.3f}% (floor=0.54%) | "
                      f"{st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

        del scales
        torch.cuda.empty_cache()

    out_path = os.path.join(OUT_DIR, "exp4_cheater_kernels.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nExp4 completed in {time.time() - t0_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
