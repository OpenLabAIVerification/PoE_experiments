"""Experiment 3 (OFTM-BCF): Strongest BCF-Aware Cheater CUDA Kernels (400 W Cap).

Measures BOTH C=4 and C=8 across D={3, 4, 5} and all 4 Qwen3-32B shapes (o_proj, qkv, down, gate_up)
with slim B (W=0 best case for cheater, exact R0 O(256) scatter, R1 active-block pruning, zero-bank-conflict LDS.128!):
  1. Byte-exact & 128-B sector-exact verification (FP32 vs FP16 half2 vs FP16-f32acc at D=3, 4).
  2. Sparse 128-B probe cheaters -> ns/probe, Omega (vs 45.943 ps), persistent undetected saving @ 1.10/1.31 T_h.
  3. Bulk / time-shared regeneration cheaters -> GB/s, MB/ms, time-shared undetected % of 94.3 GiB @ 1.10/1.31 T_h
     vs 0.54% PCIe host-offload floor!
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
import exp2_bcf_honest as E2H

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BCF_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "liboftm_bcf.so")

T_H_MS = 1.863
N_PROBES_CHAL = 40_550_400
T_PROBE_HONEST_NS = (T_H_MS * 1e6) / N_PROBES_CHAL  # 45.9428 ps
M_IMG_BYTES = 94304.0 * (2 ** 20)
HOST_FLOOR_PCT = 0.54

# Shapes mapped to cheater best case (L = large side, n = small side, k_large = slim B nnz/large-side)
CHEATER_SHAPES = [
    ("o_proj",   8192, 5120, 2),  # 3.2 nnz/row
    ("qkv",     10240, 5120, 2),  # 4 nnz/col
    ("down",    25600, 5120, 1),  # 5 nnz/row (col-major best case for cheater!)
    ("gate_up", 51200, 5120, 1),  # 10 nnz/col
]
D_LIST = [3, 4, 5]


def load_bcf_cheater_lib():
    lib = ctypes.CDLL(BCF_LIB_PATH)
    p_args = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_bcf_probe_fp32.argtypes = p_args
    lib.launch_bcf_probe_fp16_h2.argtypes = p_args
    lib.launch_bcf_probe_fp16_f32acc.argtypes = p_args

    b_args = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_bcf_bulk_fp32.argtypes = b_args
    lib.launch_bcf_bulk_fp16_h2.argtypes = b_args
    lib.launch_bcf_bulk_fp16_f32acc.argtypes = b_args
    return lib


def persistent_metrics(omega):
    return {
        "omega": round(omega, 2),
        "save_110_seq_pct": round(100.0 * 0.10 / max(omega - 1.0, 1e-9), 4),
        "save_131_seq_pct": round(100.0 * 0.31 / max(omega - 1.0, 1e-9), 4),
        "save_110_phi15_pct": round(100.0 * 0.25 / omega, 4),
        "save_131_phi15_pct": round(100.0 * 0.46 / omega, 4),
    }


def timeshared_metrics(gbs):
    rate_bps = gbs * 1e9
    s110 = 100.0 * rate_bps * (0.10 * T_H_MS * 1e-3) / M_IMG_BYTES
    s131 = 100.0 * rate_bps * (0.31 * T_H_MS * 1e-3) / M_IMG_BYTES
    return {
        "gbs": round(gbs, 2),
        "mb_per_ms": round(gbs, 2),
        "ts_110_pct": round(s110, 4),
        "ts_131_pct": round(s131, 4),
        "vs_host_floor_131": round(s131 / HOST_FLOOR_PCT, 3),
    }


def verify_bcf_cheaters(lib):
    print("\n================ 1. VERIFY BCF CHEATER EXACTNESS & 128-B SECTOR MATCH ================", flush=True)
    H256 = B.make_h256_gpu()
    _, _, mids = B.make_cb75_tables_gpu()
    stream = torch.cuda.current_stream().cuda_stream
    ver = {}

    for C in [4, 8]:
        for D in [3, 4]:
            L, n, kl = 51200, 5120, 1
            tbl = E2H.build_bcf_tables_gpu(L, D, C, seed=1000 + C * 100 + D)
            spB = E2H.build_slim_B_csr_csc_gpu(L, n, "left", kl, w_rms=0.0, seed=2000 + C * 100 + D)

            # Build exact PyTorch FP32 reference M = Q @ B
            B_dense = torch.zeros(L, n, device="cuda", dtype=torch.float32)
            rows_i = torch.arange(L, device="cuda")
            B_dense[rows_i, spB["csr_colidx_i32"].long()] = spB["csr_vals_f32"]
            M_ref = B.ref_apply_Q_rows(B_dense.t().contiguous(), tbl["elem_perms_i64_gpu"], tbl["signs_f32_gpu"], H256, transpose=False).t().contiguous()
            del B_dense

            Mt = M_ref.view(L // 128, 128, n // 128, 128)
            scales = Mt.pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-30).contiguous()
            Se = scales[:, None, :, None].expand_as(Mt).reshape(L, n)
            C_ref = torch.bucketize((M_ref / Se).reshape(-1), mids[:255]).to(torch.uint8).view(L, n)
            del M_ref, Mt, Se

            # Probe verification on 256 random probes
            N_p = 256
            g = torch.Generator(device="cuda").manual_seed(77)
            prows = torch.randint(0, L, (N_p,), generator=g, device="cuda", dtype=torch.int32)
            pctiles = torch.randint(0, n // 128, (N_p,), generator=g, device="cuda", dtype=torch.int32)
            ref_sec = torch.stack([C_ref[int(prows[i]), int(pctiles[i])*128:int(pctiles[i])*128+128] for i in range(N_p)])
            cperm_last_ptr = tbl["chunk_perms_u16_gpu"][D - 1].data_ptr()
            out_p = torch.empty(N_p, 128, device="cuda", dtype=torch.uint8)

            p_ver = {}
            for pname, fn in [
                ("probe_fp32", lib.launch_bcf_probe_fp32),
                ("probe_fp16_h2", lib.launch_bcf_probe_fp16_h2),
                ("probe_fp16_f32acc", lib.launch_bcf_probe_fp16_f32acc),
            ]:
                out_p.zero_()
                assert fn(prows.data_ptr(), pctiles.data_ptr(), tbl["chunk_pairs_gpu"].data_ptr(), cperm_last_ptr,
                          tbl["signs_bits_gpu"].data_ptr(), spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                          spB["csc_vals_f32"].data_ptr(), scales.data_ptr(), mids.data_ptr(), out_p.data_ptr(),
                          N_p, L, n, D, C, 0, stream) == 0
                torch.cuda.synchronize()
                ba = (out_p == ref_sec).float().mean().item()
                sa = (out_p == ref_sec).all(1).float().mean().item()
                p_ver[pname] = {"byte_exact_pct": round(100.0 * ba, 4), "sector128_exact_pct": round(100.0 * sa, 2)}
                print(f"  [Verify Probe C={C} D={D} L=51200] {pname:17s} | byte={100*ba:7.3f}% | 128B_sec={100*sa:6.2f}%", flush=True)
            assert p_ver["probe_fp32"]["byte_exact_pct"] > 99.9

            # Bulk verification
            C_ref_col = C_ref.t().contiguous()
            C_out = torch.empty_like(C_ref_col)
            b_ver = {}
            for bname, fn in [
                ("bulk_fp32", lib.launch_bcf_bulk_fp32),
                ("bulk_fp16_h2", lib.launch_bcf_bulk_fp16_h2),
                ("bulk_fp16_f32acc", lib.launch_bcf_bulk_fp16_f32acc),
            ]:
                C_out.zero_()
                assert fn(spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals_f32"].data_ptr(),
                          tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                          scales.data_ptr(), mids.data_ptr(), C_out.data_ptr(), L, n, D, C, 0, stream) == 0
                torch.cuda.synchronize()
                ba = (C_out == C_ref_col).float().mean().item()
                sa = (C_out.t().contiguous().view(-1, 128) == C_ref.view(-1, 128)).all(1).float().mean().item()
                b_ver[bname] = {"byte_exact_pct": round(100.0 * ba, 4), "sector128_exact_pct": round(100.0 * sa, 2)}
                print(f"  [Verify Bulk  C={C} D={D} L=51200] {bname:17s} | byte={100*ba:7.3f}% | 128B_sec={100*sa:6.2f}%", flush=True)
            assert b_ver["bulk_fp32"]["byte_exact_pct"] > 99.9

            ver[f"C{C}_D{D}"] = {"probe": p_ver, "bulk": b_ver}
            del C_ref, C_ref_col, C_out, scales
            torch.cuda.empty_cache()

    return ver


def main():
    t0_all = time.time()
    nvml = B.verify_gpu_isolated()
    lib = load_bcf_cheater_lib()
    stream = torch.cuda.current_stream().cuda_stream
    _, _, mids = B.make_cb75_tables_gpu()

    res = {
        "constants": {"T_h_ms": T_H_MS, "honest_probe_ps": round(T_PROBE_HONEST_NS * 1e3, 3), "host_floor_pct": HOST_FLOOR_PCT},
        "verification": verify_bcf_cheaters(lib),
        "sparse_probe": {},
        "bulk_regen": {},
    }

    N_PROBES = 16384  # Large batch saturating all 132 SMs across many waves!
    g = torch.Generator(device="cuda").manual_seed(4242)
    out_p = torch.empty(N_PROBES, 128, device="cuda", dtype=torch.uint8)
    C_out_buf = torch.empty(5120, 51200, device="cuda", dtype=torch.uint8)

    for C in [4, 8]:
        res["sparse_probe"][f"C{C}"] = {}
        res["bulk_regen"][f"C{C}"] = {}

        print(f"\n================ 2. BCF SPARSE 128-B PROBE CHEATER (C={C}, 400 W CAP) ================", flush=True)
        for sname, L, n, kl in CHEATER_SHAPES:
            tbl = E2H.build_bcf_tables_gpu(L, 5, C, seed=3000 + L + C)
            spB = E2H.build_slim_B_csr_csc_gpu(L, n, "left", kl, w_rms=0.0, seed=4000 + L)
            scales = (torch.rand(L // 128, n // 128, device="cuda", dtype=torch.float32) * 0.04 + 0.01).contiguous()
            prows = torch.randint(0, L, (N_PROBES,), generator=g, device="cuda", dtype=torch.int32)
            pctiles = torch.randint(0, n // 128, (N_PROBES,), generator=g, device="cuda", dtype=torch.int32)

            res["sparse_probe"][f"C{C}"][sname] = {}
            res["bulk_regen"][f"C{C}"][sname] = {}

            for D in D_LIST:
                cperm_last_ptr = tbl["chunk_perms_u16_gpu"][D - 1].data_ptr()
                res["sparse_probe"][f"C{C}"][sname][str(D)] = {}
                for pname, launcher in [
                    ("probe_fp32", lib.launch_bcf_probe_fp32),
                    ("probe_fp16_h2", lib.launch_bcf_probe_fp16_h2),
                    ("probe_fp16_f32acc", lib.launch_bcf_probe_fp16_f32acc),
                ]:
                    fn = lambda: launcher(
                        prows.data_ptr(), pctiles.data_ptr(), tbl["chunk_pairs_gpu"].data_ptr(), cperm_last_ptr,
                        tbl["signs_bits_gpu"].data_ptr(), spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(),
                        spB["csc_vals_f32"].data_ptr(), scales.data_ptr(), mids.data_ptr(), out_p.data_ptr(),
                        N_PROBES, L, n, D, C, 0, stream)
                    st = B.bench_single_and_cap(fn, nvml, cap_total_s=2.5, cap_drop_s=0.8)
                    ns_cap = (st["cap_med_ms"] * 1e6) / N_PROBES
                    ns_sng = (st["single_med_ms"] * 1e6) / N_PROBES
                    om = ns_cap / T_PROBE_HONEST_NS
                    pm = persistent_metrics(om)
                    res["sparse_probe"][f"C{C}"][sname][str(D)][pname] = {
                        **st, "ns_per_probe_single": round(ns_sng, 2), "ns_per_probe_cap": round(ns_cap, 2), **pm
                    }
                    print(f"  probe[C{C} {sname:7s} L={L:5d} D={D}] {pname:17s} | cap={ns_cap:6.1f} ns | "
                          f"Omega={om:6.1f} | save@1.10/1.31={pm['save_110_seq_pct']:.3f}%/{pm['save_131_seq_pct']:.3f}% "
                          f"(phi.15:{pm['save_131_phi15_pct']:.3f}%) | {st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

                # Bulk regen for this shape & D
                out_bytes = float(L * n)
                res["bulk_regen"][f"C{C}"][sname][str(D)] = {}
                for bname, launcher in [
                    ("bulk_fp32", lib.launch_bcf_bulk_fp32),
                    ("bulk_fp16_h2", lib.launch_bcf_bulk_fp16_h2),
                    ("bulk_fp16_f32acc", lib.launch_bcf_bulk_fp16_f32acc),
                ]:
                    fn = lambda: launcher(
                        spB["csc_colptr"].data_ptr(), spB["csc_rowidx"].data_ptr(), spB["csc_vals_f32"].data_ptr(),
                        tbl["chunk_pairs_gpu"].data_ptr(), tbl["signs_bits_gpu"].data_ptr(),
                        scales.data_ptr(), mids.data_ptr(), C_out_buf.data_ptr(),
                        L, n, D, C, 0, stream)
                    st = B.bench_single_and_cap(fn, nvml, cap_total_s=2.5, cap_drop_s=0.8)
                    gbs_cap = (out_bytes / (st["cap_med_ms"] * 1e-3)) / 1e9
                    gbs_sng = (out_bytes / (st["single_med_ms"] * 1e-3)) / 1e9
                    ts = timeshared_metrics(gbs_cap)
                    res["bulk_regen"][f"C{C}"][sname][str(D)][bname] = {**st, "gbs_single": round(gbs_sng, 2), **ts}
                    print(f"  bulk [C{C} {sname:7s} L={L:5d} D={D}] {bname:17s} | cap={gbs_cap:6.1f} GB/s ({ts['mb_per_ms']:5.1f} MB/ms) | "
                          f"ts@1.10/1.31={ts['ts_110_pct']:.3f}%/{ts['ts_131_pct']:.3f}% (floor=0.54%) | "
                          f"{st['power_w_mean']:5.1f}W @ {st['sm_mhz_mean']:6.1f}MHz", flush=True)

            del scales
            torch.cuda.empty_cache()

    out_path = os.path.join(OUT_DIR, "exp3_bcf_cheaters.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nExp3-BCF completed in {time.time() - t0_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
