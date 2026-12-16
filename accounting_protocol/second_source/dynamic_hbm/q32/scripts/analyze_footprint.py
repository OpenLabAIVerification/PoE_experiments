"""Cross-check and summarize untimed private sparse tracing without addresses."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from hbm32.analysis import desc
from hbm32.engine import RECIPES
from hbm32.kv_study import BYTES, KV_BYTES
from hbm32.service import read
from hbm32.targeting import BLOCKS, SCOPES, diagnostic_trials

ROOT = Path(__file__).resolve().parents[1] / "results"


def validate_piece(x, unit):
    for k in ("kv", "selected"):
        prefix = "" if k == "kv" else "selected_"
        if x[prefix + "active"] + x[prefix + "initial"] > x[k]:
            raise ValueError("inconsistent status")
    if (
        any(type(a) is not int or a < 0 or a % unit for a in x.values())
        or not x["selected"] <= x["kv"] <= x["scope"]
        or any(x["selected_" + k] > x[k] for k in ("active", "initial"))
        or x["selected"] - x["selected_active"] - x["selected_initial"]
        > x["kv"] - x["active"] - x["initial"]
    ):
        raise ValueError("disjoint byte accounting")


def analyze(root):
    raw = (root / "scope.jsonl").read_bytes()
    check = read(root / "scope_replay.json")
    data = read(root / "footprints.json")
    rows = [json.loads(v) for v in raw.splitlines()]
    meta = rows[0]
    moved = meta["source"]["displaced"]["500"]
    if (
        not hashlib.sha256(raw).hexdigest() == check["sha256"] == data["source"]
        or data["matched"] != check["selected_sha256"]
        or len(data["trials"]) != check["selected_count"]
        or data["selected_B"] != BYTES
        or sum(moved.values()) != BYTES
    ):
        raise ValueError("inconsistent validation digest or size")
    selected = diagnostic_trials(rows)
    timed = [t for t in rows if t["type"] == "trial"]
    trials = defaultdict(list)
    for i, t in zip(selected, data["trials"], strict=True):
        a = timed[i]
        key = a["scope"] + "/" + a["label"]
        if (
            i != t["trial"]
            or a["scope"] != t["scope"]
            or a["label"] != t["recipe"]
            or a["block"] != t["block"]
            or t["block"] != len(trials[key])
        ):
            raise ValueError("identity or block order")
        rec = RECIPES[t["recipe"]]
        size = meta["sizes"][t["scope"]]
        unit = 128 if rec.pattern == "scatter" else 1024
        raw_counts, unique = t["requested_B"], t["distinct_B"]
        for x in raw_counts, unique:
            validate_piece(x, unit)
        prior = trials[key][-1]["selected_covered_B"] if trials[key] else 0
        if (
            raw_counts["scope"] != rec.volume(size)
            or any(v > raw_counts[k] for k, v in unique.items())
            or unique["scope"] > size
            or unique["kv"] > KV_BYTES
            or unique["selected_active"] > moved["active"]
            or unique["selected_initial"] > moved["initial"]
            or unique["selected"] - unique["selected_active"] - unique["selected_initial"]
            > moved["stale"]
            or not max(unique["selected"], prior)
            <= t["selected_covered_B"]
            <= min(prior + unique["selected"], BYTES)
            or t["selected_covered_B"] % unit
            or len(t["lanes_by_slice"]) != rec.slices
            or any(not 0 <= n <= rec.lanes // rec.slices for n in t["lanes_by_slice"])
            or sum(t["lanes_by_slice"]) != t["lanes_with_hits"]
            or not t["lanes_with_hits"] <= t["rounds_with_hits"] <= t["lanes_with_hits"] * rec.steps
            or not unit * t["rounds_with_hits"]
            <= raw_counts["selected"]
            <= 128 * rec.width * t["rounds_with_hits"]
        ):
            raise ValueError("invalid sparse coverage")
        trials[key].append(t)
    out = {}
    for scope in SCOPES:
        size = meta["sizes"][scope]
        for label in ("scatter", "chunk_c2"):
            key = scope + "/" + label
            group = trials[key]
            if len(group) != BLOCKS:
                raise ValueError("missing trial block")
            rec = RECIPES[label]
            out[key] = dict(
                n=BLOCKS,
                volume_B=rec.volume(size),
                population_B=size,
                unit_B=128 if label == "scatter" else 1024,
                uniform_approx_B=rec.volume(size) * BYTES / size,
                requested_B={
                    k: desc([t["requested_B"][k] for t in group]) for k in group[0]["requested_B"]
                },
                distinct_B={
                    k: desc([t["distinct_B"][k] for t in group]) for k in group[0]["distinct_B"]
                },
                unique_fraction=desc([t["distinct_B"]["scope"] / rec.volume(size) for t in group]),
                affected_lane_fraction=desc([t["lanes_with_hits"] / rec.lanes for t in group]),
                affected_round_fraction=desc(
                    [t["rounds_with_hits"] / (rec.lanes * rec.steps) for t in group]
                ),
                mean_fraction_by_slice=[
                    sum(t["lanes_by_slice"][sl] for t in group) * rec.slices / (rec.lanes * BLOCKS)
                    for sl in range(rec.slices)
                ],
                selected_unique_fraction=desc([t["distinct_B"]["selected"] / BYTES for t in group]),
                selected_covered_fraction=[t["selected_covered_B"] / BYTES for t in group],
            )
    return dict(source=data["source"], replies=len(selected), selected_B=BYTES, recipes=out)


if __name__ == "__main__":
    d = analyze(ROOT)
    (ROOT / "footprint_analysis.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    for k, v in d["recipes"].items():
        print(
            k,
            v["distinct_B"]["selected"]["mean"],
            v["affected_lane_fraction"]["mean"],
            v["selected_covered_fraction"][-1],
        )
