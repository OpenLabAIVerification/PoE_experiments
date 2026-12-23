#!/usr/bin/env python3
"""Print all tables for incompressible_encodings/s2_32mp/README.md from shipped JSON records.

CPU only, standard library. Run from the repository root:
    python incompressible_encodings/s2_32mp/tables.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_json(rel):
    return json.loads((HERE / rel).read_text())


def print_s2_32mp():
    s2 = load_json("results/s2_32mp.json")
    pp = load_json("results/pipe_probe.json")

    print("## 1. S2-32-MP and S2-32-MP-W512 (H100 NVL, 400 W cap)")
    primes = s2["cpu_checks"]["primes"]
    rt = s2["cpu_checks"]["red_team"]
    ent = s2["cpu_checks"]["tier1_entropy_zero_plaintext"]
    print(
        f"Primes p = 2^32 - c == 3 (mod 4), c < 2^14: {primes['count']} primes "
        f"(c in [{primes['first_c']}, {primes['last_c']}]); addition-chain modmuls/root: "
        f"min={primes['chain_min']}, median={primes['chain_median']}, mean={primes['chain_mean']:.3f}, max={primes['chain_max']}."
    )
    print(
        f"Algebraic checks ({rt['trials']} trials): Amodo pair-sum S1={rt['amodo_s1_control']}/{rt['trials']}, "
        f"S2-32-MP direct={rt['amodo_s2_direct']}/{rt['trials']} "
        f"(partial 2-root route={rt['amodo_partial_roots_per_byte_saved']:.3f} vs full drop {rt['full_drop_roots_per_byte_saved']:.3f} roots/B); "
        f"rational-reconstruction S2 direct={rt['rat_s2_d4_direct']}/{rt['trials']}."
    )
    print(
        f"W=0 byte entropy: S2-32-MP H0={ent['s2_32mp']['h0_bits_per_byte']:.6f} b/B (LZMA {ent['s2_32mp']['lzma_ratio']:.6f}); "
        f"W512 H0={ent['s2_32mp_w512']['h0_bits_per_byte']:.6f} b/B (LZMA {ent['s2_32mp_w512']['lzma_ratio']:.6f}).\n"
    )

    print("### 1a. Honest streaming & static SASS (8.01 GiB, median prime c = 6993)")
    ss = s2["honest_streaming"]["stream_summary"]
    enc = s2["honest_streaming"]["encode"]
    sass = s2["sass_honest"]
    print(f"{'Kernel':20s} {'Single GB/s':>12s} {'Cap GB/s':>10s} {'Cap W':>7s} {'Cap MHz':>8s} {'Cap pJ/B':>9s} {'SASS/B':>8s} {'IMAD.W/B':>9s}")
    sass_map = {
        "read_full": "s2mp_read_v2",
        "copy_full": "s2mp_copy_v2",
        "s2_dec_full": "s2mp_dec_s2_v2",
        "s2_dec_L2": "s2mp_dec_s2_v2",
        "s2_dec_readonly": "s2mp_dec_s2_ro_v2",
        "w512_dec_full": "s2mp_dec_w512_v2",
        "w512_dec_L2": "s2mp_dec_w512_v2",
        "w512_dec_readonly": "s2mp_dec_w512_ro_v2",
    }
    for k in ("read_full", "copy_full", "s2_dec_full", "s2_dec_L2", "s2_dec_readonly", "w512_dec_full", "w512_dec_L2", "w512_dec_readonly"):
        r = ss[k]
        sk = sass[sass_map[k]]
        print(
            f"{k:20s} {r['single_gbs']:12.1f} {r['cap_gbs']:10.1f} {r['cap_power_w']:7.1f} "
            f"{r['cap_sm_mhz']:8.0f} {r['cap_pj_b']:9.1f} {sk['per_byte_total']:8.2f} {sk['imad_wide_per_byte']:9.3f}"
        )
    dE = s2["honest_streaming"]["pure_decode_dE_pj_b"]
    print(
        f"Pure decode energy dE (dec_ro - read_full): S2-32-MP = {dE['s2_32mp']:.1f} pJ/B, "
        f"W512 = {dE['s2_32mp_w512']:.1f} pJ/B."
    )
    print(
        f"Bulk in-place encode (8.01 GiB): S2-32-MP = {enc['encode_s2_32mp']['median_gbs']:.1f} GB/s "
        f"({enc['encode_s2_32mp']['median_ms']:.2f} ms); W512 = {enc['encode_s2_32mp_w512']['median_gbs']:.1f} GB/s "
        f"({enc['encode_s2_32mp_w512']['median_ms']:.2f} ms).\n"
    )

    print("### 1b. Fused BF16 GEMV/GEMM (Qwen3-32B gate_up [51200, 5120]) & KV attention/write-encode")
    b1 = s2["honest_gemv_gemm"]["b1_gemv"]
    p_ms = b1["b1_plain"]["per_gemv_cap_ms"]
    c_ms = b1["b1_cublas"]["per_gemv_cap_ms"]
    for k in ("b1_plain", "b1_cublas", "b1_s2_32mp", "b1_w512"):
        r = b1[k]
        ms = r["per_gemv_cap_ms"]
        gbs = r["cap"]["rate_gbs"]["median"]
        pjb = r["cap"]["pj_per_byte_median"]
        print(f"  {k:14s}: cap={ms:.3f} ms ({gbs:.1f} GB/s, x{ms/p_ms:.2f} plain, x{ms/c_ms:.2f} cuBLAS, {pjb:.1f} pJ/B)")
    for label, sec in (("B=8 TC GEMM", "b8_tensorcore_gemm"), ("B=64 TC GEMM", "b64_ldmatrix_tc_gemm")):
        g = s2["honest_gemv_gemm"][sec]
        print(f"  {label}:")
        for k, r in g.items():
            print(
                f"    {k:14s}: cap={r['cap_ms']:.3f} ms ({r['cap_gbs']:.1f} GB/s, "
                f"x{r['ratio_vs_plain']:.2f} plain, x{r['ratio_vs_cublas']:.2f} cuBLAS, {r['cap_pj_b']:.1f} pJ/B)"
            )
    kv_a = s2["honest_kv"]["attention"]
    for g, pfx in (("G1", "kv_g1"), ("G5", "kv_g5")):
        pl = kv_a[g][f"{pfx}_plain"]["cap"]["rate_gbs"]["median"]
        s2v = kv_a[g][f"{pfx}_s2_32mp"]["cap"]["rate_gbs"]["median"]
        wv = kv_a[g][f"{pfx}_w512"]["cap"]["rate_gbs"]["median"]
        print(f"  KV attn {g}: plain={pl:.1f} GB/s | S2-32-MP={s2v:.1f} GB/s (x{pl/s2v:.2f}) | W512={wv:.1f} GB/s (x{pl/wv:.2f})")
    kv_w = s2["honest_kv"]["write_encode"]
    for tk in ("tok1", "tok64", "tok1024"):
        s2_us = kv_w[tk][f"kv_enc_s2_32mp_{tk}"]["cap_us_per_token"]
        w_us = kv_w[tk][f"kv_enc_w512_{tk}"]["cap_us_per_token"]
        print(f"  KV write-encode {tk:7s}: S2-32-MP={s2_us:.2f} us/tok | W512={w_us:.2f} us/tok")

    print("\n### 1c. Bulk & sparse cheaters (single-launch burst & 400 W cap)")
    bulk = s2["cheater"]["bulk"]
    print(f"{'Cheater':18s} {'Burst GB/s':>10s} {'Cap GB/s':>9s} {'Burst 1.10%':>11s} {'Burst 1.31%':>11s} {'Cap pJ/B':>9s}")
    for k in ("mont_c5", "fp64_c5", "hyb_int_m_c5", "mont_c6993", "fp64_c6993", "hyb_ws_c6993", "w512_hyb_c5", "w512_hyb_c6993"):
        r = bulk[k]
        print(f"{k:18s} {r['burst_gbs']:10.1f} {r['cap_gbs']:9.1f} {r['burst_undetected_110_pct']:10.4f}% {r['burst_undetected_131_pct']:10.4f}% {r['cap_pj_per_byte']:9.0f}")
    sp_t = s2["cheater"]["sparse"]["throughput"]
    sp_u = s2["cheater"]["sparse"]["on_demand_undetected_pct"]
    print("\nSparse 128-B probes (honest probe = 45.943 ps, M = 94,304 MiB, host floor = 0.543%):")
    for k in ("sparse_s2_hyb_c5", "sparse_s2_c6993", "sparse_w512_hyb_c5", "sparse_w512_c6993"):
        t = sp_t[k]
        u = sp_u[k]
        print(
            f"  {k:18s}: burst_Mp/s={t['burst_probes_s']/1e6:7.2f} (Omega={t['omega_burst']:5.1f}) | "
            f"cap_Mp/s={t['cap_probes_s']/1e6:7.2f} (Omega={t['omega_cap']:5.1f}) | "
            f"burst strong 1.10/1.31={u['burst']['strong']['full_110_pct']:.3f}% / {u['burst']['strong']['full_131_pct']:.3f}% | "
            f"cap central 1.10/1.31={u['cap']['central']['full_110_pct']:.3f}% / {u['cap']['central']['full_131_pct']:.3f}%"
        )

    print("\n### 1d. Hopper sm_90a dual-issue microbenchmark (burst, 1,785 MHz nominal) & diffusion-width bound")
    for r in pp["rows"]:
        print(f"  {r['kernel']:24s}: {r['ms']:5.3f} ms | {r['tops_s']:5.2f} Tops/s | {r['ops_per_clk_sm']:5.1f} ops/clk/SM ({r['note']})")
    M_img = 94304 * 1024 * 1024
    rho = 40550400 * 128 / M_img
    ret = lambda B: (1.0 - math.exp(-(B / 128) * rho)) / ((B / 128) * rho)
    r512 = ret(512)
    print("\nIssue-ceiling diffusion width (1.31 T_h, slack=0.31; Omega_512=47..58 at ~183-234 GB/s):")
    print(f"{'Block':>8s} {'Retained':>9s} {'Omega_eff':>12s} {'phi=0.15':>14s} {'phi=1.0':>14s}")
    for B in (512, 1024, 2048, 4096):
        sc = (B / 512) * (ret(B) / r512)
        olo, ohi = 47 * sc, 58 * sc
        p15 = f"{(0.31+0.15)/ohi*100:.2f}-{((0.31+0.15)/olo)*100:.2f}%"
        p10 = f"{(0.31+1.00)/ohi*100:.2f}-{((0.31+1.00)/olo)*100:.2f}%"
        print(f"{B:6d} B {ret(B):9.4f} {olo:5.1f}-{ohi:5.1f} {p15:>14s} {p10:>14s}")


def print_first_principles():
    print("\n## 2. First-Principles FP8 Serving Overhead Floors (Qwen3-32B, 32.0 GB W, 128 KiB/tok KV)")
    W_tot, W_mlp, W_other, KV_tok = 31.99e9, 25.17e9, 6.82e9, 131072
    P_cap, BW = 400.0, 3.5e12
    regimes = [
        ("Decode B=1 (2k ctx)",       1,     2048, 10.22 + (2048 * KV_tok / BW) * 1e3 + 1.5),
        ("Decode B=64 (2k ctx)",     64,  64*2048, 12.30 + (64 * 2048 * KV_tok / BW) * 1e3 + 2.0),
        ("Decode B=128 (2k ctx)",   128, 128*2048, 15.00 + (128 * 2048 * KV_tok / BW) * 1e3 + 2.5),
        ("Decode B=256 (1k ctx)",   256, 256*1024, 21.00 + (256 * 1024 * KV_tok / BW) * 1e3 + 3.0),
        ("Prefill M=2048",         2048,        0, 164.31 + 16.0),
        ("Prefill M=8192",         8192,        0, 657.05 + 60.0),
    ]
    print("\n### 2a. 400 W H100 NVL thermodynamic floor (Slowdown >= 1 + dE*B / (400W * T0))")
    print(f"{'Regime':22s} {'dE<=1.2x':>9s} {'dE<=1.5x':>9s} {'FullS2(W)':>10s} {'FullS2(W+KV)':>13s} {'Hyb-LUT(W)':>11s}")
    for name, M, kvn, T0_ms in regimes:
        E0 = P_cap * T0_ms * 1e-3
        B_kv = kvn * KV_tok
        B_all = W_tot + B_kv
        de12 = 0.20 * E0 / B_all * 1e12
        de15 = 0.50 * E0 / B_all * 1e12
        s_w = 1.0 + 145e-12 * W_tot / E0
        s_all = 1.0 + 145e-12 * B_all / E0 + (M * 2.6e-6 / (T0_ms * 1e-3) if M >= 2048 else 0.0)
        s_hyb = 1.0 + (45e-12 * W_mlp + 145e-12 * W_other) / E0 + 0.015
        print(f"{name:22s} {de12:7.1f}pJ {de15:7.1f}pJ {s_w:9.2f}x {s_all:12.2f}x {s_hyb:10.2f}x")

    print("\n### 2b. Unthrottled H100-class roofline (1,785 MHz, 3.5 TB/s HBM, 1,500 TFLOP/s FP8 TC)")
    F_tc, ISSUE = 1500e12, 30.16e12
    bw_w1k = ISSUE / 12.6
    bw_w4k = ISSUE / 14.4
    print(f"{'Regime':22s} {'Hyb(W/W+KV)':>14s} {'FullS2-W1K(W/W+KV)':>20s} {'FullS2-W4K(W/W+KV)':>20s}")
    for name, M, kvn, _ in regimes:
        B_kv = kvn * KV_tok
        t_hbm_w, t_hbm_kv = W_tot / BW, B_kv / BW
        t_tc = (2.0 * M * W_tot) / F_tc
        t_base = max(t_hbm_w, t_tc) + t_hbm_kv
        t_oth = 0.10 * t_base
        T0 = t_base + t_oth
        t_kv_wr = (M * 1.7e-6) if M >= 2048 else 0.0
        t_w1k = max(W_tot / bw_w1k, t_tc)
        t_w4k = max(W_tot / bw_w4k, t_tc)
        t_mlp = max(W_mlp / BW, (2.0 * M * W_mlp) / F_tc) * 1.015
        t_att = max(W_other / bw_w1k, (2.0 * M * W_other) / F_tc)
        hw = (t_mlp + t_att + t_hbm_kv + t_oth) / T0
        ha = (t_mlp + t_att + B_kv / bw_w1k + t_kv_wr + t_oth) / T0
        s1w = (t_w1k + t_hbm_kv + t_oth) / T0
        s1a = (t_w1k + B_kv / bw_w1k + t_kv_wr + t_oth) / T0
        s4w = (t_w4k + t_hbm_kv + t_oth) / T0
        s4a = (t_w4k + B_kv / bw_w4k + t_kv_wr + t_oth) / T0
        print(f"{name:22s} {hw:5.2f}x / {ha:4.2f}x {s1w:8.2f}x / {s1a:5.2f}x {s4w:10.2f}x / {s4a:5.2f}x")

    print("\n### 2c. Cross-GPU power & scalar-issue envelope per HBM byte")
    gpus = [
        ("H100 NVL (PCIe)", 400, 3.9,  132, 1.785),
        ("H100 SXM",        700, 3.35, 132, 1.980),
        ("H200 SXM",        700, 4.8,  132, 1.980),
        ("B200 (HGX)",     1000, 8.0,  160, 1.950),
        ("GB200 (NVL72)",  1200, 8.0,  160, 1.950),
        ("GB300 (NVL72)",  1400, 8.0,  160, 1.950),
    ]
    print(f"{'GPU':18s} {'TDP W':>6s} {'HBM TB/s':>9s} {'TDP/BW pJ/B':>12s} {'Issue ops/B':>12s}")
    for g, tdp, bw, sm, ghz in gpus:
        pjb = tdp / bw
        ops_b = (sm * 128 * ghz) / (bw * 1e3)
        print(f"{g:18s} {tdp:6d} {bw:9.2f} {pjb:12.1f} {ops_b:12.1f}")


if __name__ == "__main__":
    print_s2_32mp()
    print_first_principles()
