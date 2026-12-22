"""Compare output tokens across bare, sync V1, schedule-only, and V3 runs to isolate any decode divergence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare_pair(label_a: str, dir_a: Path, label_b: str, dir_b: Path) -> dict:
    sa = json.loads((dir_a / "summary_v3.json").read_text())
    sb = json.loads((dir_b / "summary_v3.json").read_text())
    assert sa["work"]["inputs_digest"] == sb["work"]["inputs_digest"], "inputs_digest mismatch"
    ha, hb = sa["work"]["output_hashes"], sb["work"]["output_hashes"]
    matched = sum(x == y for x, y in zip(ha, hb, strict=True))
    first_diffs = []
    ta_path, tb_path = dir_a / "outputs_tokens.json", dir_b / "outputs_tokens.json"
    if ta_path.exists() and tb_path.exists():
        ta = json.loads(ta_path.read_text())
        tb = json.loads(tb_path.read_text())
        for q, (ra, rb) in enumerate(zip(ta, tb, strict=True)):
            pos = next((i for i, (x, y) in enumerate(zip(ra, rb, strict=True)) if x != y), None)
            if pos is not None:
                first_diffs.append(dict(q=q, first_diff_pos=pos, tok_a=ra[pos], tok_b=rb[pos], total=len(ra)))
    ratio = sb["work"]["seconds"] / sa["work"]["seconds"]
    return dict(
        pair=f"{label_a} vs {label_b}",
        steps_a=sa["work"]["steps"],
        steps_b=sb["work"]["steps"],
        async_a=sa.get("async_scheduling"),
        async_b=sb.get("async_scheduling"),
        seconds_a=sa["work"]["seconds"],
        seconds_b=sb["work"]["seconds"],
        tps_a=sa["work"]["tokens_per_second"],
        tps_b=sb["work"]["tokens_per_second"],
        elapsed_delta_pct=100.0 * (ratio - 1.0),
        matched_sequences=f"{matched}/{len(ha)}",
        first_diffs=first_diffs[:6],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", nargs="+", help="Pairs of label=dir to compare against the first entry")
    a = p.parse_args()
    parsed = [(item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in a.dirs]
    base_label, base_dir = parsed[0]
    out = [compare_pair(base_label, base_dir, lbl, d) for lbl, d in parsed[1:]]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
