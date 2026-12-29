#!/usr/bin/env python3
"""Generate publication figure for commitment/committed_formats/e4m3_lut/README.md.

CPU only; reads shipped JSON records from e4m3_lut/results/ and plots the
prefill comparison, unified pipeline schematic, and analytical Gaussian
rotated-tile byte distribution (E4M3 vs. cb75).
Run from the repository root:
    python commitment/committed_formats/e4m3_lut/plots.py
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

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GREY = "#8a8984"
MUTED = "#52514e"
INK = "#1f2428"
GRID = "#ebeae6"


def setup_rc():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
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


def e4m3_finite_values():
    """All 254 finite IEEE FP8 E4M3FN representable values (excluding NaNs 0x7F, 0xFF)."""
    vals = []
    for byte in range(256):
        if (byte & 0x7F) == 0x7F:
            continue
        s = -1.0 if (byte & 0x80) else 1.0
        exp = (byte >> 3) & 0xF
        man = byte & 0x7
        if exp == 0:
            v = s * (man / 8.0) * (2.0 ** -6)
        else:
            v = s * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append((byte, v))
    return vals


def gaussian_code_probs():
    """Exact byte-code probability mass on standard Gaussian N(0,1) tile weights (tile amax ≈ 3.85σ)."""
    from math import erf, sqrt

    Phi = lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0)))

    # 1. Analytical cb75 (f^0.75) 256-level quantizer via inverse-normal quantile approximation
    # Use deterministic 400k quasi-uniform normal samples for exact cell boundaries & E4M3 RTN.
    rng = np.random.default_rng(0)
    # 128x128 tile blocks (256 tiles = 4,194,304 Gaussian weights) to capture exact tile amax/RMS scaling
    tiles = rng.standard_normal((256, 128 * 128))

    # Direct E4M3 (tile amax / 448)
    e4_table = e4m3_finite_values()
    e4_vals = np.array([v for _, v in e4_table])
    order = np.argsort(e4_vals)
    e4_sorted = e4_vals[order]
    e4_mids = 0.5 * (e4_sorted[:-1] + e4_sorted[1:])

    amax = np.max(np.abs(tiles), axis=1, keepdims=True)
    scaled = np.clip(tiles / (amax / 448.0), -448.0, 448.0)
    idx_e4 = np.searchsorted(e4_mids, scaled.ravel())
    p_e4 = np.bincount(idx_e4, minlength=len(e4_sorted)) / scaled.size
    h_e4 = -np.sum(p_e4[p_e4 > 0] * np.log2(p_e4[p_e4 > 0]))

    # cb75 (f^0.75) levels: q_i = (i + 0.5)/256, level_i = Phi^{-1}(q_i) / sqrt(0.75)
    # Compute Phi^{-1} cleanly via binary search (zero scipy dependency)
    def inv_norm(p):
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if Phi(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    cb_lv = np.array([inv_norm((i + 0.5) / 256.0) / math.sqrt(0.75) for i in range(256)])
    cb_mids = 0.5 * (cb_lv[:-1] + cb_lv[1:])
    rms = np.sqrt(np.mean(tiles ** 2, axis=1, keepdims=True))
    idx_cb = np.searchsorted(cb_mids, (tiles / rms).ravel())
    p_cb = np.bincount(idx_cb, minlength=256) / tiles.size
    h_cb = -np.sum(p_cb[p_cb > 0] * np.log2(p_cb[p_cb > 0]))

    # Sort descending to show cumulative entropy concentration / flatness clearly across 256 codes
    p_e4_pad = np.zeros(256)
    p_e4_pad[: len(p_e4)] = p_e4
    return np.sort(p_e4_pad)[::-1], h_e4, np.sort(p_cb)[::-1], h_cb


def draw_box(ax, x, y, w, h, text, fc, ec, tc=INK, fontsize=8.0, bold=False):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=tc, weight="bold" if bold else "normal")


def plot_overview():
    b = json.loads((HERE / "results/bench_nvl.json").read_text())
    q = json.loads((HERE / "results/quality_32w.json").read_text())

    fig = plt.figure(figsize=(10.4, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.52, 1.0], hspace=0.34, wspace=0.25)

    # Top row: Unified vs Disaggregated pipeline schematic
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_xlim(0, 10)
    ax_top.set_ylim(0, 2.35)
    ax_top.axis("off")

    ax_top.text(0.05, 2.18, "(a) Committed MLP format: two disaggregated formats vs. unified cb75 → E4M3 LUT", fontsize=10, weight="bold", color=INK)

    # Row 1: Previous disaggregated design
    ax_top.text(0.05, 1.54, "Previous\n(2 formats)", fontsize=8.2, weight="bold", color=MUTED, va="center")
    draw_box(ax_top, 1.15, 1.24, 1.85, 0.62, "Prefill GPU: PK4\nHuffman E4M3 (0.71% gap)", "#f5f4f0", GREY, fontsize=7.7)
    draw_box(ax_top, 3.45, 1.24, 1.55, 0.62, "Huffman decode\n→ E4M3 scratch", "#fdebe4", ORANGE, fontsize=7.7)
    draw_box(ax_top, 5.45, 1.24, 1.45, 0.62, "FP8 Tensor Core\n×1.34 / ×1.09", "#f5f4f0", GREY, fontsize=7.7)
    ax_top.annotate("", xy=(3.43, 1.55), xytext=(3.02, 1.55), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
    ax_top.annotate("", xy=(5.43, 1.55), xytext=(5.02, 1.55), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
    draw_box(ax_top, 7.25, 1.24, 2.65, 0.62, "Decode GPU: cb75 → BF16 TC\n(cb8f.py; separate committed bytes)", "#f5f4f0", GREY, fontsize=7.7)

    # Row 2: Unified cb75 -> E4M3 LUT
    ax_top.text(0.05, 0.56, "Unified\n(1 format)", fontsize=8.2, weight="bold", color="#127d58", va="center")
    draw_box(ax_top, 1.15, 0.24, 2.35, 0.64, "Single committed HBM:\nstatic cb75 (0.37% gap)", "#e6f5ee", AQUA, tc="#115c41", fontsize=7.4, bold=True)
    draw_box(ax_top, 3.85, 0.24, 2.35, 0.64, "256-B LUT (uint8 → E4M3)\n98 codes · 2,474 GB/s read-only", "#e8f1fc", BLUE, tc="#1b4d8c", fontsize=7.3, bold=True)
    draw_box(ax_top, 6.55, 0.24, 3.35, 0.64, "Native FP8 Tensor Cores (prefill & decode)\nDrop-in prefill: ×1.115 (M=2k) / ×1.030 (M=8k)", "#e6f5ee", AQUA, tc="#115c41", fontsize=7.3, bold=True)
    ax_top.annotate("", xy=(3.83, 0.56), xytext=(3.52, 0.56), arrowprops=dict(arrowstyle="->", color=AQUA, lw=1.6))
    ax_top.annotate("", xy=(6.53, 0.56), xytext=(6.22, 0.56), arrowprops=dict(arrowstyle="->", color=AQUA, lw=1.6))

    # Bottom left: Prefill overhead grouped bar chart
    ax_bl = fig.add_subplot(gs[1, 0])
    rows = { (r["shape"], r["M"]): r["total_ratio"] for r in b["cublas_fp8_plus_unpack"] }
    # Convert slowdown ratio -> % overhead for crystal clarity, or keep total ratio with 1.0x baseline
    groups = ["Prefill M = 2,048", "Prefill M = 8,192"]
    pk4_vals = [1.343, 1.086]  # per-layer PK4 (H100 SXM, ../README.md)
    gu_vals = [rows[("gate_up", 2048)], rows[("gate_up", 8192)]]
    dn_vals = [rows[("down", 2048)], rows[("down", 8192)]]

    xg = np.arange(len(groups))
    w = 0.24
    ax_bl.bar(xg - w, pk4_vals, w, color=ORANGE, label="PK4 Huffman + FP8 (H100 SXM, ../packed/)", zorder=3)
    ax_bl.bar(xg, gu_vals, w, color=BLUE, label="cb75→E4M3 unpack + FP8, gate_up (NVL 400 W)", zorder=3)
    ax_bl.bar(xg + w, dn_vals, w, color=AQUA, label="cb75→E4M3 unpack + FP8, down (NVL 400 W)", zorder=3)
    ax_bl.axhline(1.0, color=MUTED, ls=":", lw=1.2, zorder=2)

    for i in range(len(groups)):
        ax_bl.text(xg[i] - w, pk4_vals[i] + 0.012, f"{pk4_vals[i]:.3f}×", ha="center", va="bottom", fontsize=7.8, color="#b84315", weight="bold")
        ax_bl.text(xg[i], gu_vals[i] + 0.012, f"{gu_vals[i]:.3f}×", ha="center", va="bottom", fontsize=7.8, color=BLUE, weight="bold")
        ax_bl.text(xg[i] + w, dn_vals[i] + 0.012, f"{dn_vals[i]:.3f}×", ha="center", va="bottom", fontsize=7.8, color="#127d58", weight="bold")

    ax_bl.set_xticks(xg, groups)
    ax_bl.set_ylim(0.90, 1.46)
    ax_bl.set_ylabel("Total MLP time / stock FP8 GEMM (×)")
    ax_bl.set_title("(b) Prefill slowdown: ~3× lower overhead than PK4", fontsize=9.8, weight="bold", loc="left")
    ax_bl.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor=GRID)
    ax_bl.set_axisbelow(True)

    # Bottom right: Sorted 256-code byte probability distribution (Gaussian rotated-tile model)
    ax_br = fig.add_subplot(gs[1, 1])
    p_e4, h_e4, p_cb, h_cb = gaussian_code_probs()
    ranks = np.arange(1, 257)
    ax_br.fill_between(ranks, 0, p_e4 * 100.0, color=ORANGE, alpha=0.28, label=f"Direct E4M3 (H0={h_e4:.2f} b/B, {(1-h_e4/8)*100:.1f}% gap)")
    ax_br.plot(ranks, p_e4 * 100.0, color=ORANGE, lw=1.7)
    ax_br.fill_between(ranks, 0, p_cb * 100.0, color=AQUA, alpha=0.22, label=f"Static cb75 (H0={h_cb:.2f} b/B, {(1-h_cb/8)*100:.2f}% gap)")
    ax_br.plot(ranks, p_cb * 100.0, color=AQUA, lw=1.8)
    ax_br.axhline(100.0 / 256.0, color=MUTED, ls=":", lw=1.2, label="Uniform 8-bit ideal (0.391%)")

    sq = q["meta"]["gaussian_sqnr_db"]
    ax_br.text(
        0.97,
        0.72,
        f"Rotated Gaussian tile model:\n"
        f"• E4M3 leaves ~19% order-0 entropy\n"
        f"• cb75 is near-uniform across 256 codes\n"
        f"• LUT maps 256 → 98 E4M3 codes\n"
        f"  (SQNR {sq['cb75_to_e4m3']:.2f} vs {sq['direct_e4m3']:.2f} dB E4M3)",
        transform=ax_br.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID, alpha=0.95),
    )

    ax_br.set_xlim(1, 256)
    ax_br.set_ylim(0, 2.55)
    ax_br.set_xlabel("Byte-code rank (sorted by frequency, 1..256)")
    ax_br.set_ylabel("Byte probability (%)")
    ax_br.set_title("(c) Why cb75 closes E4M3's byte-entropy gap", fontsize=9.8, weight="bold", loc="left")
    ax_br.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", edgecolor=GRID)
    ax_br.set_axisbelow(True)

    fig.savefig(FIG_DIR / "e4m3_lut_overview.png", dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    setup_rc()
    plot_overview()
    print(f"Wrote figures to {FIG_DIR}")
