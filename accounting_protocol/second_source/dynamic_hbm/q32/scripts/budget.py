"""Quantify the assumptions needed by the sub-gigabyte claim."""

import argparse
import json
from pathlib import Path

from hbm32.budget import build, temporal
from hbm32.service import read

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    name = "extended" if a.extended else "expanded"
    d = build(
        read(a.root / "map_analysis.json"),
        read(a.root / ("extended_limits.json" if a.extended else "serving_limits.json")),
        read(a.root / "service_analysis.json"),
        name=name,
    )
    d["empirical_opportunity"] = temporal(a.root / name / "witness.jsonl")
    (a.root / ("extended_budget.json" if a.extended else "budget.json")).write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    for k, item in d["scenarios"].items():
        print(k, item["residual_B"], item["target"]["decimal_gb"])
    for k, item in d["empirical_opportunity"].items():
        print(
            k,
            item["largest_scheduled_gap_s"],
            [
                (s["seconds"], round(s["measured"], 4))
                for s in item["scenarios"]
                if s["seconds"] in (1, 5, 10, 60)
            ],
        )
