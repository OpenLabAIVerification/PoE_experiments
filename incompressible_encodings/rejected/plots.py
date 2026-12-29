#!/usr/bin/env python3
"""Generate publication figure for incompressible_encodings/rejected/README.md.

CPU only; reads shipped JSON records from rejected/{srp128k,oftm}/results/.
Run from the repository root:
    python incompressible_encodings/rejected/plots.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def load_json(rel: str):
    return json.loads((HERE / rel).read_text())


def plot_rejected_failure_modes():
    srp = load_json("srp128k/results/srp128k.json")
    o2 = load_json("oftm/results/oftm_bcf.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))

    # Panel (a): SRP-128K-T512 bulk rebuild vs parallel streams S
    br = srp["gpu_t512_full"]["bulk_rebuild_t512"]
    streams = ["S=16", "S=32", "S=64", "S=132"]
    cap_pct = [br[s]["timeshared_pct_1p31_cap"] for s in streams]
    burst_pct = [br[s]["timeshared_pct_1p31_burst"] for s in streams]
    burst_gbs = [br[s]["single_launch"]["gb_per_s"] for s in streams]

    xs = np.arange(len(streams))
    w = 0.36
    ax1.bar(xs - w / 2, cap_pct, w, color=BLUE, label="400 W steady cap (measured)", zorder=3)
    ax1.bar(xs + w / 2, burst_pct, w, color=ORANGE, label="Single-launch burst (measured)", zorder=3)
    ax1.axhline(0.543, color=MUTED, ls=":", lw=1.4, zorder=4, label="PCIe host-offload floor (0.543%)")

    for i in range(len(streams)):
        ax1.text(xs[i] - w / 2 - 0.03, cap_pct[i] + 0.035, f"{cap_pct[i]:.2f}%", ha="center", va="bottom", fontsize=7.2, color=BLUE)
        ax1.text(xs[i] + w / 2 + 0.03, burst_pct[i] + 0.035, f"{burst_pct[i]:.2f}%\n({burst_gbs[i]/1e3:.2f} TB/s)", ha="center", va="bottom", fontsize=6.9, color="#b84315")

    ax1.set_xticks(xs, streams)
    ax1.set_ylim(0, 2.45)
    ax1.set_xlabel("Parallel keystream streams S")
    ax1.set_ylabel("Undetected HBM freed in bulk at 1.31 T_h (%)")
    ax1.set_title("(a) SRP-128K-T512: symmetric bulk rebuild", fontsize=10, weight="bold", loc="left")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor=GRID)
    ax1.set_axisbelow(True)

    # Panel (b): OFTM-BCF forward-backward active-block pruning speedup vs D
    shapes = [("gate_up", 51200, 10.0, BLUE), ("down", 25600, 5.0, AQUA), ("qkv", 10240, 4.0, ORANGE), ("o_proj", 8192, 3.2, GREY)]
    Ds = [3, 4, 5]
    ovh_fp8 = [o2["exp2_bcf_honest"]["summary_64L"]["C4"][str(D)]["8192"]["mult_vs_cublas_fp8"] for D in Ds]

    xd = np.arange(len(Ds))
    bw = 0.19
    for idx, (sname, L, k_nz, col) in enumerate(shapes):
        vals = []
        G = L // 256
        for D in Ds:
            fwd = [G * (1.0 - (1.0 - 1.0 / G) ** k_nz)]
            for _ in range(1, D):
                fwd.append(G * (1.0 - (1.0 - 1.0 / G) ** (fwd[-1] * 64.0)))
            bwd = [None] * D
            bwd[D - 1] = 1.0
            for r in range(D - 2, -1, -1):
                bwd[r] = G * (1.0 - (1.0 - 1.0 / G) ** (bwd[r + 1] * 64.0))
            act = [G * (fwd[r] / G) * (bwd[r] / G) for r in range(D)]
            act[D - 1] = 1.0
            vals.append((D * G) / sum(act))
        pos = xd + (idx - 1.5) * (bw + 0.015)
        ax2.bar(pos, vals, bw, color=col, label=sname, zorder=3)
        for p, v in zip(pos, vals):
            ax2.text(p, v + 0.15, f"{v:.1f}×", ha="center", va="bottom", fontsize=7.0, color=INK)

    ax2.axhline(1.0, color=MUTED, ls=":", lw=1.1, zorder=2)
    ax2.set_xticks(xd, [f"D={D}\n(prefill {ov:.2f}× FP8)" for D, ov in zip(Ds, ovh_fp8)], fontsize=8.3)
    ax2.set_ylim(0, 10.8)
    ax2.set_xlabel("OFTM-BCF rounds D (C=4; honest prefill excl. LUT)")
    ax2.set_ylabel("Exact forward–backward block pruning speedup (×)")
    ax2.set_title("(b) OFTM-BCF: W=0 block pruning vs. transform cost", fontsize=10, weight="bold", loc="left")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=GRID, ncol=2)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "rejected_failure_modes.png", dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    setup_rc()
    plot_rejected_failure_modes()
    print(f"Wrote figures to {FIG_DIR}")
