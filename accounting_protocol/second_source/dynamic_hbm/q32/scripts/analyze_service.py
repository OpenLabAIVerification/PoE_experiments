"""Audit matched outputs, receipts, sample timing and headroom measurements."""

import argparse
import json
from pathlib import Path

from hbm32.service import analyze

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--without-live", action="store_true")
    p.add_argument("--without-long", action="store_true")
    p.add_argument("--without-extended", action="store_true")
    a = p.parse_args()
    out = analyze(
        a.root,
        with_live=not a.without_live,
        with_long=not a.without_long,
        with_extended=not a.without_extended,
    )
    (a.root / "service_analysis.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for k, obj in out.items():
        if k != "service":
            print(k, obj["pairs"], obj["loss_pct"]["median"], obj["pooled_loss_pct"])
    print("short-run estimate including startup", out["pairs_expanded"]["estimate_loss_1800s_pct"])
    if "crossover" in out:
        print("long-run result including startup", out["crossover"]["including_per_leg_setup_pct"])
