#!/usr/bin/env python3
"""Print all tables for incompressible_encodings/rejected/README.md from shipped JSON records.

CPU only, standard library. Run from the repository root:
    python incompressible_encodings/rejected/tables.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_json(rel):
    return json.loads((HERE / rel).read_text())


def print_srp128k():
    srp = load_json("srp128k/results/srp128k.json")
    t5 = srp["gpu_t512_full"]
    print("## 1. SRP-128K-T512 (128 KiB SMEM ring NLFSR, H100 NVL, 400 W cap — Rejected on bulk rebuild)")
    ro = t5["streaming_8GiB"]["t512_decode_readonly_u4"]
    df = t5["streaming_8GiB"]["t512_decode_full_u4"]
    ro_cap = ro["steady_400w"]
    peak_ro = 3697.1
    sass_ro = srp["sass_static"]["kernels_t512"]["_Z25k_t512_decode_readonly_u4PK5uint4PjjjjPm"]
    print(
        f"Streaming (8.02 GiB): read-only single={ro['single_launch']['gb_per_s']:.1f} GB/s, "
        f"cap={ro_cap['gb_per_s']:.1f} GB/s (x{peak_ro/ro_cap['gb_per_s']:.3f} vs {peak_ro:.1f} GB/s peak read, "
        f"{ro_cap['power_from_energy_w']:.1f} W @ {ro_cap['sm_mhz_median']:.0f} MHz, {ro_cap['pj_per_byte']:.2f} pJ/B, "
        f"dE=+{ro_cap['pj_per_byte']-104.20:.2f} pJ/B); decode_full cap={df['steady_400w']['gb_per_s']:.1f} GB/s."
    )
    print(
        f"Static SASS/B (t512_decode_readonly_u4): total={sass_ro['total_per_B']:.3f}, "
        f"non-UDP={sass_ro['non_udp_per_B']:.3f}, ALU={sass_ro['alu_per_B']:.3f}."
    )
    print(
        f"Raw NLFSR spec flaws found and fixed before timing: {len(srp['headline_summary']['red_team_bugs_found_in_raw_spec'])} "
        f"(mod-4 quadratic-residue LSB bias, bipartite 64 KiB split, 3.81x dead-warp pruning, single-lane backward invertibility)."
    )
    for b in ("B=1", "B=8", "B=64"):
        g = t5["fused_gemv_t512"][b]
        print(
            f"  Fused BF16 gate_up {b:4s}: plain={g['plain_matched']['steady_400w']['ms_per_call']:.4f} ms | "
            f"fused={g['fused_srp128k_t512']['steady_400w']['ms_per_call']:.4f} ms "
            f"(x{g['overhead_fused_vs_plain_cap']:.3f} vs plain, x{g['overhead_fused_vs_cublas_cap']:.3f} vs cuBLAS)"
        )
    sp = t5["cheater_sparse_t512"]
    pu = t5["persistent_undetected_t512"]["t512_cold_80MB_cache_strong"]
    print(
        f"Sparse probes: D*=128 KiB {sp['t512_cold_D128']['probes_per_s_cap']/1e6:.3f} Mp/s "
        f"(Omega_net={sp['t512_cold_D128']['omega_net_cap']:.0f}); D=256 KiB min Omega_net={sp['t512_cold_D256']['omega_net_cap']:.0f}; "
        f"persistent hole w/ 80 MB cache (strong): {pu['undetected_pct_1p10_Th']:.3f}% (1.10 T_h) / "
        f"{pu['undetected_pct_1p31_Th']:.3f}% (1.31 T_h)."
    )
    print("Bulk rebuild stream-count sweep (T512):")
    for sk in ("S=132", "S=64", "S=32", "S=16"):
        r = t5["bulk_rebuild_t512"][sk]
        print(
            f"  {sk:5s}: cap={r['steady_400w']['gb_per_s']:6.1f} GB/s ({r['timeshared_pct_1p10_cap']:.3f}% / {r['timeshared_pct_1p31_cap']:.3f}%) | "
            f"burst={r['single_launch']['gb_per_s']:6.1f} GB/s ({r['timeshared_pct_1p10_burst']:.3f}% / {r['timeshared_pct_1p31_burst']:.3f}%)"
        )


def print_oftm():
    o1 = load_json("oftm/results/oftm.json")
    o2 = load_json("oftm/results/oftm_bcf.json")
    fu = load_json("oftm/results/oftm_followup.json")
    print("\n## 2. OFTM and OFTM-BCF (Orthogonal Fast-Transform Masking — Rejected)")

    print("### 2a. 64-layer Qwen3-32B honest transform overhead (Q^T + B x, excl. codebook LUT; 400 W cap)")
    print(f"{'Variant':18s} {'M':>5s} {'Q^T ms':>8s} {'Bx ms':>7s} {'Tot ms':>8s} {'vs BF16':>8s} {'vs FP8':>8s} {'vs vLLM':>8s}")
    u8 = o1["unified_qwen3_32b_64L_overhead"]["8"]
    for key in ("1", "64", "512", "8192"):
        r = u8[key]
        print(
            f"{'Elem-wise D=8':18s} {int(key):5d} {r['qt_best_ms']:8.2f} {r['bx_best_ms']:7.2f} {r['oftm_best_ms']:8.2f} "
            f"{1+r['ovh_best_vs_cublas_bf16_pct']/100:7.3f}x {1+r['ovh_best_vs_cublas_fp8_pct']/100:7.3f}x "
            f"{1+r['ovh_best_vs_vllm_bf16_pct']/100:7.3f}x"
        )
    for D in ("3", "4", "5"):
        s = o2["exp2_bcf_honest"]["summary_64L"]["C4"][D]
        for M in ("1", "64", "512", "8192"):
            r = s[M]
            print(
                f"{'BCF C=4 D='+D:18s} {int(M):5d} {r['qt_best_ms']:8.2f} {r['slim_bx_ms']:7.2f} {r['oftm_bcf_ms']:8.2f} "
                f"{r['mult_vs_cublas_bf16']:7.3f}x {r['mult_vs_cublas_fp8']:7.3f}x {r['mult_vs_vllm_bf16']:7.3f}x"
            )

    print("\n### 2b. OFTM-BCF cheaters (C=4, W=0, 400 W cap) & unthrottled burst Tensor-Core H_256")
    cs = o2["cheater_summary"]
    for D in ("D3", "D4", "D5"):
        sp = cs["sparse_probe_weighted"]["C4"][D]["probe_fp16_h2"]
        print(
            f"  Sparse probe_fp16_h2 (exact dyadic) C4 {D}: weighted Omega={sp['weighted_omega']:6.1f} "
            f"(o_proj={sp['worst_shape_o_proj_omega']:5.1f}, save@1.31={sp['worst_shape_save_131_pct']:.3f}%)"
        )
    bm = cs["bulk_max_and_weighted"]
    for cfg in ("C4_D3", "C4_D4", "C4_D5"):
        for k in ("rt_fp32_cb75_1cmp", "rt_fp32_e4m3_hw", "rt_fp16_h2_cb75_1cmp", "rt_fp16_h2_e4m3_hw"):
            if k in bm[cfg]:
                r = bm[cfg][k]
                print(
                    f"  Bulk {cfg} {k:20s}: max={r['max_shape_gbs']:5.1f} GB/s "
                    f"(1.10/1.31={r['max_ts_110_pct']:.3f}% / {r['max_ts_131_pct']:.3f}%)"
                )
    for r in fu["burst_tc_h256_single_launch"]["rows"]:
        print(f"  Burst TC H_256 {r['dtype']:4s} ({r['rounds']} rounds, no swap/quant): {r['median_ms']:.3f} ms -> {r['gbps']:.1f} GB/s")

    print("\n  Exact forward-backward active-block pruning (W=0, C=4, 64 chunks/block, 1 probed output block):")
    for D in (3, 4, 5):
        parts = []
        for sname, L, k_nz in (("gate_up", 51200, 10.0), ("down", 25600, 5.0), ("qkv", 10240, 4.0), ("o_proj", 8192, 3.2)):
            G = L // 256
            fwd = [G * (1.0 - (1.0 - 1.0 / G) ** k_nz)]
            for _ in range(1, D):
                fwd.append(G * (1.0 - (1.0 - 1.0 / G) ** (fwd[-1] * 64.0)))
            bwd = [None] * D
            bwd[D - 1] = 1.0
            for r in range(D - 2, -1, -1):
                bwd[r] = G * (1.0 - (1.0 - 1.0 / G) ** (bwd[r + 1] * 64.0))
            act = [G * (fwd[r] / G) * (bwd[r] / G) for r in range(D)]
            act[D - 1] = 1.0
            parts.append(f"{sname}={(D * G) / sum(act):.2f}x")
        print(f"    D={D}: " + ", ".join(parts))

    e_e4 = o1["exp1_involutive_security"]["entropy"]["involutive_D8"]["real_L17_gate"]["e4m3"]
    e_cb = o1["exp1_involutive_security"]["entropy"]["involutive_D8"]["real_L17_gate"]["cb75"]
    print(
        f"\n  Order-0 byte entropy on real Qwen3-8B L17 gate (OFTM D=8): "
        f"E4M3 H0={e_e4['H0']:.4f} b/B ({e_e4['saving_H0_pct']:.2f}% order-0 saving); "
        f"cb75 H0={e_cb['H0']:.4f} b/B ({e_cb['saving_H0_pct']:.2f}% order-0 saving)."
    )

    print("\n### 2c. Qwen3-8B WikiText-2 quality (all 36 layers, 146w OFTM/OFTM-BCF + 32w coarse-code check)")
    for r in o1["exp2_qwen3_8b_quality"]["results"]:
        if r["variant"] in {"plain_e4m3_w8a16", "oftm_e4m3_w8a16", "oftm_cb75_noQres_w8a16", "oftm_cb75_Qres_w8a16"}:
            print(f"  146w {r['variant']:42s}: PPL={r['ppl_all']:7.4f} | KL={r['kl_all']:.5f}")
    keep = {
        "bf16_master",
        "bcf_C4_D3_cb75_qkv50_Qres_w8a16",
        "bcf_C4_D4_cb75_qkv50_Qres_w8a16",
        "bcf_C8_D4_cb75_qkv50_Qres_w8a16",
    }
    for r in o2["exp4_bcf_quality"]["results"]:
        if r["variant"] in keep:
            print(f"  146w {r['variant']:42s}: PPL={r['ppl_all']:7.4f} | KL={r['kl_all']:.5f}")
    print("  32w coarse-code check (OFTM-BCF C=4 D=4, BF16 PPL=9.7927):")
    for r in fu["coarse_code_qwen3_8b_32w"]["rows"]:
        print(f"  32w  {r['variant']:50s}: PPL={r['ppl']:7.4f} | KL={r['kl']:.5f} | freed={r['freed_of_target_w_pct']:.1f}% of target W")

    s2 = load_json("../s2_32mp/results/s2_32mp.json")
    om_s1_meas = s2["cheater"]["sparse"]["throughput"]["sparse_s2_hyb_c5"]["omega_burst"] / 2.0
    om_s1_ceil = 47.0 / 8.0
    s_honest = e_e4["saving_H0_pct"] / 100.0
    s_7bit = (8.0 - (e_e4["H0"] - 1.0)) / 8.0
    print("\n## 3. One-layer S1-32-MP(OFTM-E4M3) hybrid bounds (1.31 T_h, slack=0.31, before 0.543% host floor)")
    print(
        f"  Direct 32-root rebuild (Omega_S1 = {om_s1_meas:.2f} measured burst .. {om_s1_ceil:.2f} issue ceiling, phi=0..0.15): "
        f"honest E4M3 ({s_honest*100:.2f}% saving) frees {s_honest*0.31/om_s1_meas*100:.2f}%-{s_honest*(0.31+0.15)/om_s1_ceil*100:.2f}%; "
        f"7-bit coarse ({s_7bit*100:.2f}% saving) frees {s_7bit*0.31/om_s1_meas*100:.2f}%-{s_7bit*(0.31+0.15)/om_s1_ceil*100:.2f}%."
    )
    amodo_modmuls = 16 * 3 - 3 + 37 + 19
    direct_modmuls = 32 * 37
    ratio_amodo = direct_modmuls / amodo_modmuls
    print(
        f"  Amodo pair-sum (unchecked plaintext, 16 pairs/128-B line via Montgomery batch inv): "
        f"~{amodo_modmuls} vs {direct_modmuls} modmuls/line ({ratio_amodo:.1f}x faster -> "
        f"Omega_S1,pair = {om_s1_ceil/ratio_amodo:.2f}-{om_s1_meas/ratio_amodo:.2f})."
    )


if __name__ == "__main__":
    print_srp128k()
    print_oftm()
