#!/usr/bin/env python3
"""Generate publication figures for incompressible_encodings/s2_32mp/README.md.

CPU only; reads shipped JSON records from s2_32mp/results/ and ../rejected/.
Run from the repository root:
    python incompressible_encodings/s2_32mp/plots.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Shared PoE_experiments palette (matches common/plotstyle.py)
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GREY = "#8a8984"
MUTED = "#52514e"
INK = "#1f2428"
GRID = "#ebeae6"
RED = "#c93b2b"


def setup_rc():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#c8c6c0",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_json(path: Path):
    return json.loads(path.read_text())


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / name, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def plot_candidate_pareto():
    """Fig 1: Honest decode cost vs. worst-case undetected HBM at 1.31 T_h (H100 NVL, 400 W cap)."""
    s2 = load_json(HERE / "results/s2_32mp.json")
    srp = load_json(HERE / "../rejected/srp128k/results/srp128k.json")
    o1 = load_json(HERE / "../rejected/oftm/results/oftm.json")
    o2 = load_json(HERE / "../rejected/oftm/results/oftm_bcf.json")

    b1 = s2["honest_gemv_gemm"]["b1_gemv"]
    p_ms = b1["b1_plain"]["per_gemv_cap_ms"]
    s2_x = b1["b1_s2_32mp"]["per_gemv_cap_ms"] / p_ms
    w512_x = b1["b1_w512"]["per_gemv_cap_ms"] / p_ms

    sp_u = s2["cheater"]["sparse"]["on_demand_undetected_pct"]
    s2_y = sp_u["sparse_s2_hyb_c5"]["burst"]["strong"]["full_131_pct"]
    w512_y_meas = sp_u["sparse_w512_hyb_c5"]["burst"]["strong"]["full_131_pct"]
    w512_y_ceil = (0.31 + 0.15) / 47.0 * 100.0  # dual-issue ceiling (phi=0.15, Omega_512=47)

    t5 = srp["gpu_t512_full"]
    srp_x = t5["fused_gemv_t512"]["B=1"]["overhead_fused_vs_plain_cap"]
    srp_x_ro = 3697.1 / t5["streaming_8GiB"]["t512_decode_readonly_u4"]["steady_400w"]["gb_per_s"]
    srp_y_bulk = t5["bulk_rebuild_t512"]["S=132"]["timeshared_pct_1p31_burst"]
    srp_y_sparse = t5["persistent_undetected_t512"]["t512_cold_80MB_cache_strong"]["undetected_pct_1p31_Th"]

    oftm_d4_m1_fp8 = o2["exp2_bcf_honest"]["summary_64L"]["C4"]["4"]["1"]["mult_vs_cublas_fp8"]
    oftm_d4_m64_fp8 = o2["exp2_bcf_honest"]["summary_64L"]["C4"]["4"]["64"]["mult_vs_cublas_fp8"]
    e4m3_ent_pct = o1["exp1_involutive_security"]["entropy"]["involutive_D8"]["real_L17_gate"]["e4m3"]["saving_H0_pct"]
    oftm_cb75_bulk = o2["cheater_summary"]["bulk_max_and_weighted"]["C4_D4"]["rt_fp16_h2_cb75_1cmp"]["max_ts_131_pct"]

    # S1-32-MP(OFTM-E4M3) issue-ceiling direct 32-root bound (phi=0.15)
    om_s1_ceil = 47.0 / 8.0
    s1_y = (e4m3_ent_pct / 100.0) * (0.31 + 0.15) / om_s1_ceil * 100.0
    s1_x = 1.52  # estimated ~half S2-32-MP + OFTM B=1

    host_floor = 0.543

    fig, ax = plt.subplots(figsize=(8.6, 5.1))
    ax.set_axisbelow(True)

    # Shaded target zone: <1.2x AND <= host floor
    ax.add_patch(
        mpatches.Rectangle(
            (0.95, 0.03),
            0.25,
            host_floor - 0.03,
            facecolor="#e6f5ee",
            edgecolor="none",
            zorder=0,
        )
    )
    ax.text(1.075, 0.058, "Target zone\n(empty on\n400 W NVL)", ha="center", va="center", fontsize=8, color="#157a55", weight="bold")

    # Reference thresholds
    ax.axhline(host_floor, color=MUTED, ls=":", lw=1.3, zorder=2)
    ax.text(2.38, host_floor * 0.88, "PCIe host-offload floor (0.543%)", ha="right", va="top", fontsize=8, color=MUTED)
    ax.axvline(1.2, color=AQUA, ls="--", lw=1.0, alpha=0.85, zorder=2)
    ax.axvline(1.5, color=GREY, ls="--", lw=1.0, alpha=0.85, zorder=2)
    ax.text(1.215, 32.0, "1.2×", fontsize=8, color="#157a55", va="top")
    ax.text(1.515, 32.0, "1.5×", fontsize=8, color=MUTED, va="top")

    # Surviving S2-32-MP family
    ax.scatter([s2_x], [s2_y], s=78, color=BLUE, edgecolor="white", lw=0.8, zorder=5, label="Surviving candidate (measured)")
    ax.scatter([w512_x], [w512_y_meas], s=84, color=AQUA, edgecolor="white", lw=0.8, zorder=5)
    ax.scatter([w512_x], [w512_y_ceil], s=66, facecolors="white", edgecolor=AQUA, lw=1.7, marker="D", zorder=5, label="Bounded / issue-ceiling estimate")
    ax.annotate(
        "",
        xy=(w512_x, w512_y_meas),
        xytext=(s2_x, s2_y),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2, ls="-", shrinkA=6, shrinkB=6),
        zorder=4,
    )
    ax.plot([w512_x, w512_x], [w512_y_meas, w512_y_ceil], color=AQUA, lw=1.3, ls=":", zorder=4)
    ax.text(s2_x + 0.04, s2_y * 1.18, f"S2-32-MP (128 B)\n{s2_x:.2f}×, {s2_y:.2f}% sparse", fontsize=8.3, color=BLUE, weight="bold")
    ax.text(w512_x + 0.03, w512_y_meas * 0.62, f"S2-32-MP-W512\n{w512_x:.2f}×, {w512_y_meas:.2f}% meas.", fontsize=8.3, color="#127d58", weight="bold", ha="right")
    ax.text(w512_x + 0.04, w512_y_ceil * 1.24, f"W512 dual-issue ceiling\n({w512_y_ceil:.2f}%, φ=0.15)", fontsize=7.8, color="#127d58", ha="right", va="bottom")

    # Rejected: SRP-128K-T512 (sparse vs bulk jump)
    ax.scatter([srp_x], [srp_y_sparse], s=44, facecolors="white", edgecolor=ORANGE, lw=1.3, zorder=5)
    ax.scatter([srp_x], [srp_y_bulk], s=86, color=ORANGE, marker="X", edgecolor="white", lw=0.6, zorder=6, label="Rejected candidate (measured worst route)")
    ax.annotate(
        "",
        xy=(srp_x, srp_y_bulk * 0.90),
        xytext=(srp_x, srp_y_sparse * 1.18),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4),
        zorder=4,
    )
    ax.text(srp_x + 0.04, srp_y_bulk * 1.10, f"SRP-128K-T512\n{srp_x:.2f}× (stream {srp_x_ro:.2f}×)\nfails bulk rebuild ({srp_y_bulk:.2f}%)", fontsize=8.0, color="#b84315", va="bottom", bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.82))
    ax.text(srp_x - 0.035, srp_y_sparse * 0.98, f"SRP sparse\n({srp_y_sparse:.2f}%)", fontsize=7.5, color=MUTED, ha="right", va="center")

    # Rejected: OFTM-BCF (E4M3)
    ax.scatter([oftm_d4_m1_fp8], [e4m3_ent_pct], s=86, color=ORANGE, marker="X", edgecolor="white", lw=0.6, zorder=6)
    ax.scatter([oftm_d4_m1_fp8], [12.5], s=42, facecolors="white", edgecolor=ORANGE, lw=1.2, zorder=5)
    ax.text(oftm_d4_m1_fp8 + 0.04, e4m3_ent_pct * 0.88, f"OFTM-BCF D=4 (E4M3)\n{e4m3_ent_pct:.1f}% order-0 entropy;\n12.5% 7-bit coarse bypass", fontsize=8.0, color="#b84315", va="center", bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.82))

    # Rejected: OFTM-BCF (cb75, excl. LUT/lm_head/KV)
    ax.scatter([oftm_d4_m64_fp8], [oftm_cb75_bulk], s=86, color=ORANGE, marker="X", edgecolor="white", lw=0.6, zorder=6)
    ax.annotate(
        "",
        xy=(oftm_d4_m64_fp8 + 0.34, oftm_cb75_bulk),
        xytext=(oftm_d4_m64_fp8 + 0.04, oftm_cb75_bulk),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2, ls="--"),
        zorder=4,
    )
    ax.text(
        oftm_d4_m64_fp8 + 0.37,
        oftm_cb75_bulk,
        f"OFTM-BCF D=4 (cb75)\n{oftm_d4_m64_fp8:.2f}× excl. LUT (+cb8f → >2×)\nlm_head & KV uncovered",
        fontsize=7.9,
        color="#b84315",
        va="center",
        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.82),
    )

    # Rejected: S1-32-MP(OFTM-E4M3) bounded
    ax.scatter([s1_x], [s1_y], s=68, facecolors="white", edgecolor=RED, lw=1.6, marker="D", zorder=6)
    ax.text(
        s1_x + 0.04,
        s1_y * 0.88,
        f"S1-32-MP(OFTM-E4M3)\n{s1_y:.2f}% direct 32-root (φ=0.15);\nAmodo pair-sum Ω=0.50–0.85",
        fontsize=7.8,
        color=RED,
        va="top",
        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.82),
    )

    ax.set_yscale("log")
    ax.set_xlim(0.95, 3.00)
    ax.set_ylim(0.03, 38.0)
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    ax.set_yticklabels(["0.05%", "0.1%", "0.2%", "0.5%", "1%", "2%", "5%", "10%", "20%"])
    ax.set_xlabel("Honest decode slowdown on 400 W H100 NVL (× vs. baseline; fused B=1 GEMV or M=1/64 FP8)")
    ax.set_ylabel("Worst-case undetected HBM freed at 1.31 T_h (%)")
    ax.set_title("Candidate encodings on 400 W H100 NVL: decode cost vs. undetected HBM", fontsize=11, weight="bold", loc="left", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=8)
    save_fig(fig, "candidate_pareto.png")


def plot_serving_regimes():
    """Fig 2: Two-panel FP8 serving overhead across decode batches and prefill lengths."""
    o2 = load_json(HERE / "../rejected/oftm/results/oftm_bcf.json")

    W_tot, W_mlp, W_other, KV_tok = 31.99e9, 25.17e9, 6.82e9, 131072
    P_cap, BW, F_tc, ISSUE = 400.0, 3.5e12, 1500e12, 30.16e12
    bw_w1k, bw_w4k = ISSUE / 12.6, ISSUE / 14.4

    regimes = [
        ("Dec\nB=1", 1, 2048, 10.22 + (2048 * KV_tok / BW) * 1e3 + 1.5),
        ("Dec\nB=64", 64, 64 * 2048, 12.30 + (64 * 2048 * KV_tok / BW) * 1e3 + 2.0),
        ("Dec\nB=128", 128, 128 * 2048, 15.00 + (128 * 2048 * KV_tok / BW) * 1e3 + 2.5),
        ("Dec\nB=256", 256, 256 * 1024, 21.00 + (256 * 1024 * KV_tok / BW) * 1e3 + 3.0),
        ("Prefill\nM=2048", 2048, 0, 164.31 + 16.0),
        ("Prefill\nM=8192", 8192, 0, 657.05 + 60.0),
    ]
    xs = np.arange(len(regimes))
    labels = [r[0] for r in regimes]

    nvl_s2_w, nvl_s2_all, nvl_hyb = [], [], []
    unth_hyb_w, unth_hyb_all, unth_w1k_w, unth_w1k_all, unth_w4k_all = [], [], [], [], []
    for _, M, kvn, T0_ms in regimes:
        E0 = P_cap * T0_ms * 1e-3
        B_kv = kvn * KV_tok
        B_all = W_tot + B_kv
        nvl_s2_w.append(1.0 + 145e-12 * W_tot / E0)
        nvl_s2_all.append(1.0 + 145e-12 * B_all / E0 + (M * 2.6e-6 / (T0_ms * 1e-3) if M >= 2048 else 0.0))
        nvl_hyb.append(1.0 + (45e-12 * W_mlp + 145e-12 * W_other) / E0 + 0.015)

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
        unth_hyb_w.append((t_mlp + t_att + t_hbm_kv + t_oth) / T0)
        unth_hyb_all.append((t_mlp + t_att + B_kv / bw_w1k + t_kv_wr + t_oth) / T0)
        unth_w1k_w.append((t_w1k + t_hbm_kv + t_oth) / T0)
        unth_w1k_all.append((t_w1k + B_kv / bw_w1k + t_kv_wr + t_oth) / T0)
        unth_w4k_all.append((t_w4k + B_kv / bw_w4k + t_kv_wr + t_oth) / T0)

    # Measured OFTM-BCF C=4 D=4 (vs FP8, excl. LUT) at M = 1, 64, 8192
    oftm_s = o2["exp2_bcf_honest"]["summary_64L"]["C4"]["4"]
    oftm_xs = [0, 1, 5]
    oftm_ys = [oftm_s["1"]["mult_vs_cublas_fp8"], oftm_s["64"]["mult_vs_cublas_fp8"], oftm_s["8192"]["mult_vs_cublas_fp8"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True)
    for ax in (ax1, ax2):
        ax.axhline(1.2, color=AQUA, ls="--", lw=1.0, alpha=0.8)
        ax.axhline(1.5, color=GREY, ls="--", lw=1.0, alpha=0.8)
        ax.axvline(3.5, color="#d6d5d0", ls="-", lw=1.0)
        ax.set_xticks(xs, labels, fontsize=8.5)
        ax.set_ylim(0.95, 2.34)
        ax.set_axisbelow(True)

    ax1.plot(xs, nvl_s2_all, color=BLUE, lw=2.1, marker="o", ms=5.5, label="Full S2-W1K (W + KV)")
    ax1.plot(xs, nvl_s2_w, color=BLUE, lw=1.7, ls="--", marker="o", ms=4.5, mfc="white", label="Full S2-W1K (W only)")
    ax1.plot(xs, nvl_hyb, color=AQUA, lw=2.1, marker="s", ms=5.5, label="Hybrid cb75→E4M3 + S2 (W)")
    ax1.plot(oftm_xs, oftm_ys, color=ORANGE, lw=1.8, ls=":", marker="X", ms=6.5, label="OFTM-BCF D=4 (meas. vs FP8, excl. LUT)")
    ax1.set_title("(a) 400 W H100 NVL thermodynamic floor (est.)", fontsize=10, weight="bold", loc="left")
    ax1.set_ylabel("Serving step slowdown (× vs. plain FP8)")
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor=GRID)
    ax1.text(4.65, 1.54, "Activation transform\ndoes not amortise", fontsize=7.6, color="#b84315", ha="center", va="bottom")
    ax1.annotate(
        "Weight decode\namortises in prefill",
        xy=(4.55, 1.07),
        xytext=(4.55, 1.26),
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
    )

    ax2.plot(xs, unth_w4k_all, color="#6d59a8", lw=1.9, marker="^", ms=5.2, label="Full S2-W4K (W + KV)")
    ax2.plot(xs, unth_w1k_all, color=BLUE, lw=2.1, marker="o", ms=5.5, label="Full S2-W1K (W + KV)")
    ax2.plot(xs, unth_w1k_w, color=BLUE, lw=1.7, ls="--", marker="o", ms=4.5, mfc="white", label="Full S2-W1K (W only)")
    ax2.plot(xs, unth_hyb_all, color=AQUA, lw=2.1, marker="s", ms=5.5, label="Hybrid cb75→E4M3 + S2 (W + KV)")
    ax2.plot(xs, unth_hyb_w, color=AQUA, lw=1.7, ls="--", marker="s", ms=4.5, mfc="white", label="Hybrid cb75→E4M3 + S2 (W only)")
    ax2.set_title("(b) Unthrottled H100-class roofline (1,785 MHz, est.)", fontsize=10, weight="bold", loc="left")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=GRID)
    ax2.text(0.15, 1.215, "1.2× bar", fontsize=7.5, color="#157a55")
    ax2.text(0.15, 1.515, "1.5× bar", fontsize=7.5, color=MUTED)

    fig.suptitle("Qwen3-32B FP8 serving overhead: power-capped H100 NVL vs. unthrottled roofline", fontsize=11.5, weight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "serving_regimes.png")


def plot_gpu_envelope():
    """Fig 3: Cross-GPU power/issue envelope & S2-32-MP diffusion width under dual-issue ceiling."""
    s2 = load_json(HERE / "results/s2_32mp.json")
    sp_u = s2["cheater"]["sparse"]["on_demand_undetected_pct"]
    w512_meas = sp_u["sparse_w512_hyb_c5"]["burst"]["strong"]["full_131_pct"]

    gpus = [
        ("H100 NVL\n(PCIe, 400 W)", 400, 3.90, 132, 1.785, ORANGE, (8, -6)),
        ("H100 SXM\n(700 W)", 700, 3.35, 132, 1.980, AQUA, (-12, -22)),
        ("H200 SXM\n(700 W)", 700, 4.80, 132, 1.980, BLUE, (8, 5)),
        ("B200\n(1,000 W)", 1000, 8.00, 160, 1.950, "#6d59a8", (-4, 10)),
        ("GB200\n(1,200 W)", 1200, 8.00, 160, 1.950, "#6d59a8", (-4, 10)),
        ("GB300\n(1,400 W)", 1400, 8.00, 160, 1.950, "#6d59a8", (-8, 10)),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))

    # Panel (a): Cross-GPU envelope
    ax1.axvspan(80, 120, color="#fdebe4", alpha=0.7, zorder=0)
    ax1.axhspan(3.6, 5.5, color="#eef0fa", alpha=0.7, zorder=0)
    ax1.text(84, 10.65, "Power-starved\n(<120 pJ/B)", fontsize=7.8, color="#b84315", weight="bold", va="top")
    ax1.text(222, 3.85, "Scalar-issue tight (≤5.5 ops/B):\nhigher scalar decode cost & higher cheater Ω", fontsize=7.5, color="#4e3d84", ha="right", va="bottom")

    for name, tdp, bw, sm, ghz, col, (dx, dy) in gpus:
        pjb = tdp / bw
        ops = (sm * 128 * ghz) / (bw * 1e3)
        ax1.scatter([pjb], [ops], s=82, color=col, edgecolor="white", lw=0.9, zorder=5)
        ax1.annotate(name, (pjb, ops), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, weight="bold" if "NVL" in name or "SXM" in name else "normal")

    ax1.set_xlim(80, 226)
    ax1.set_ylim(3.6, 11.2)
    ax1.set_xlabel("Power budget per HBM byte: TDP / HBM BW (pJ/B)")
    ax1.set_ylabel("Scalar issue slots per HBM byte (ops/B)")
    ax1.set_title("(a) Accelerator power & scalar-issue envelope (spec)", fontsize=10, weight="bold", loc="left")

    # Panel (b): Diffusion-width scaling under Hopper dual-issue ceiling
    M_img = 94304 * 1024 * 1024
    rho = 40550400 * 128 / M_img
    ret = lambda B: (1.0 - math.exp(-(B / 128) * rho)) / ((B / 128) * rho)
    r512 = ret(512)
    blocks = [512, 1024, 2048, 4096]
    b_labels = ["512 B", "1 KiB", "2 KiB", "4 KiB"]
    bx = np.arange(len(blocks))

    lo15, hi15, lo10, hi10 = [], [], [], []
    for B in blocks:
        sc = (B / 512) * (ret(B) / r512)
        olo, ohi = 47.0 * sc, 58.0 * sc
        lo15.append((0.31 + 0.15) / ohi * 100.0)
        hi15.append((0.31 + 0.15) / olo * 100.0)
        lo10.append((0.31 + 1.00) / ohi * 100.0)
        hi10.append((0.31 + 1.00) / olo * 100.0)

    ax2.fill_between(bx, lo10, hi10, color=ORANGE, alpha=0.22, label="Issue ceiling, φ = 1.0 (183–234 GB/s)")
    ax2.plot(bx, hi10, color=ORANGE, lw=1.8, marker="o", ms=5)
    ax2.fill_between(bx, lo15, hi15, color=AQUA, alpha=0.25, label="Issue ceiling, φ = 0.15 (183–234 GB/s)")
    ax2.plot(bx, hi15, color=AQUA, lw=1.8, marker="s", ms=5)
    ax2.scatter([0], [w512_meas], s=74, color=BLUE, edgecolor="white", lw=0.8, zorder=6, label=f"Measured W512 burst strong ({w512_meas:.2f}%)")
    ax2.axhline(0.543, color=MUTED, ls=":", lw=1.4, label="PCIe host-offload floor (0.543%)")

    for i in range(len(blocks)):
        ax2.text(bx[i], hi10[i] * 1.10, f"{hi10[i]:.2f}%", ha="center", va="bottom", fontsize=7.6, color="#b84315")
        if i == 0:
            ax2.text(bx[i] + 0.08, hi15[i] * 1.02, f"{lo15[i]:.2f}–{hi15[i]:.2f}%", ha="left", va="bottom", fontsize=7.4, color="#127d58")
        else:
            ax2.text(bx[i], lo15[i] * 0.85, f"{lo15[i]:.2f}–{hi15[i]:.2f}%", ha="center", va="top", fontsize=7.4, color="#127d58")

    ax2.set_yscale("log")
    ax2.set_xticks(bx, b_labels)
    ax2.set_ylim(0.11, 4.8)
    ax2.set_yticks([0.2, 0.5, 1.0, 2.0, 4.0])
    ax2.set_yticklabels(["0.2%", "0.5%", "1%", "2%", "4%"])
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel("Linear diffusion block size")
    ax2.set_ylabel("Undetected HBM freed at 1.31 T_h (%)")
    ax2.set_title("(b) S2-32-MP diffusion width at Hopper dual-issue ceiling", fontsize=10, weight="bold", loc="left")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", edgecolor=GRID)

    fig.tight_layout()
    save_fig(fig, "gpu_envelope.png")


if __name__ == "__main__":
    setup_rc()
    plot_candidate_pareto()
    plot_serving_regimes()
    plot_gpu_envelope()
    print(f"Wrote figures to {FIG_DIR}")
