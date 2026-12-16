"""Evaluate the fixed rank rule on the predeclared high-demand recordings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from hbm32.analysis import bounds, resample
from hbm32.kv_study import PAIRS, STEPS, phases
from hbm32.rank_windows import (
    Reference,
    decoded_score,
    distribution,
    flagged,
    percentile99,
    separation,
)
from hbm32.service import NS, check_log, read

ROOT = Path(__file__).resolve().parents[1] / "results"
LENGTHS = (5, 10, 20, 30)
REFERENCE = "extended"
CONTROLS = ("long_0_first/0", "long_2/0", "long_0/0")
SERVICE = "kv_service"


def queries(r):
    return [
        (q["scheduled_ns"], q["issued_ns"], q["done_ns"], q["label"])
        for g in r.receipts.values()
        for q in g
        if q["law"] == "random"
    ]


def train(rec):
    start = rec.cuts[0]["received_ns"]
    split, end = start + 900 * NS, start + 1800 * NS
    times = defaultdict(list)
    observations = queries(rec)
    for scheduled, issued, done, label in observations:
        if start <= scheduled <= done <= split:
            times[label].append(done - issued)
    if set(times) != {"bulk", "scatter", "chunk_c2"}:
        raise ValueError("incomplete reference")
    ref = Reference(times)
    controls = {}
    limits = {}
    for duration in LENGTHS:
        v = distribution((split, end), duration * NS, ref, observations)
        level = limits[duration] = percentile99(v)
        controls[str(duration)] = dict(
            cutoff=decoded_score(level),
            signed_square=str(level),
            flagged=flagged(v, level),
        )
    return (
        ref,
        limits,
        dict(
            training_counts={k: len(v) for k, v in times.items()},
            calibration_count=sum(split <= a <= c <= end for a, _, c, _ in observations),
            cutoffs=controls,
            receipt=rec.digest,
        ),
    )


def compare(rec, ref, limits):
    rows = []
    observed = queries(rec)
    plan = phases()
    for seconds in LENGTHS:
        keep = []
        order = []
        for j in range(PAIRS):
            windows = {}
            for after, tag in plan[2 * j : 2 * j + 2]:
                a = rec.cuts[after + 1]["received_ns"]
                b = rec.cuts[after + STEPS]["received_ns"]
                if b - a <= seconds * NS:
                    break
                windows[tag] = distribution((a, b), seconds * NS, ref, observed)
            if set(windows) != {"local", "host"}:
                continue
            order.append(plan[2 * j][1])
            local = flagged(windows["local"], limits[seconds])
            host = flagged(windows["host"], limits[seconds])
            keep.append([local, host, host - local, separation(windows["host"], windows["local"])])
        summary = dict(seconds=seconds, pairs=len(keep))
        rows.append(summary)
        if not keep:
            continue
        labels = ("local", "host", "delta", "auc")
        groups = [np.flatnonzero(np.asarray(order) == tag) for tag in labels[:2]]
        ix = np.concatenate(
            [g[resample(len(g), seed=47290 + i)] for i, g in enumerate(groups) if len(g)],
            axis=1,
        )
        for name, vec in zip(labels, np.asarray(keep).T, strict=True):
            summary[name] = dict(mean=float(vec.mean()), paired95=bounds(vec[ix].mean(axis=1)))
    return rows


def evaluate(root, stage="full"):
    meta = read(root / REFERENCE / "metadata.json")

    def get(name):
        folder = root / name
        evidence = read(folder / "record.json")["evidence"]
        r, stats = check_log(folder, evidence, meta["profile"], expect_image=meta["image"])
        if r.mode != "random" or stats["duration_s"] < 1800:
            raise ValueError("ineligible trace")
        return r

    calibration = get(REFERENCE)
    ref, limits, law = train(calibration)
    if law["receipt"] != read(root / "extended_limits.json")["source"]:
        raise ValueError("unapproved calibration trace")
    data = {"reference": law}
    if stage == "calibration":
        return data
    rec = get(SERVICE)
    placement = read(root / "kv_study.json")
    if placement["receipt"] != rec.digest:
        raise ValueError("placement source")
    data["placement"] = dict(receipt=rec.digest, windows=compare(rec, ref, limits))
    for a, b in zip(data["placement"]["windows"], placement["windows"][1:], strict=True):
        if (a["seconds"], a["pairs"]) != (b["seconds"], b["pairs"]):
            raise ValueError("changed eligibility")
    if stage == "placement":
        return data
    data["ordinary"] = {}
    for name in CONTROLS:
        r = get(name)
        start = r.cuts[0]["received_ns"]
        times = queries(r)
        data["ordinary"][name] = dict(
            receipt=r.digest,
            flagged={
                str(d): flagged(
                    distribution((start, start + 1800 * NS), d * NS, ref, times), limits[d]
                )
                for d in LENGTHS
            },
        )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--stage", choices=("calibration", "placement", "full"), default="full")
    args = p.parse_args()
    d = evaluate(args.root, args.stage)
    if args.stage == "full":
        (args.root / "rank_windows.json").write_text(
            json.dumps(d, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(d, allow_nan=False))
