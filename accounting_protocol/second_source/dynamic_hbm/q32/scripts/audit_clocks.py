"""Descriptive decomposition of timing portability. No adjusted clock decides acceptance."""

import json
from pathlib import Path
from statistics import median

from hbm32.analysis import desc
from hbm32.service import NS, check_log, read

ROOT = Path(__file__).resolve().parents[1] / "results"
REGULAR = ("extended", "kv_service", "long_2/0", "long_0_first/0", "long_0/0")
LABELS = ("bulk", "scatter", "chunk_c2")


def measurements(root, name):
    folder = root / name
    profile = read(root / "extended/metadata.json")
    record = read(folder / "record.json")
    rec, summary = check_log(
        folder, record["evidence"], profile["profile"], expect_image=profile["image"]
    )
    limits = read(root / "extended_limits.json")["limits"]
    if rec.mode != "random" or summary["duration_s"] < 1800:
        raise ValueError("unscorable interval")
    end = rec.cuts[0]["received_ns"] + 1800 * NS
    result = []
    prev = None
    for q, t in zip(
        (q for g in rec.receipts.values() for q in g),
        read(folder / "service_times.json"),
        strict=True,
    ):
        if q["scheduled_ns"] >= end or q["law"] != "random":
            continue
        label = q["label"]
        limit = limits[label + "/witness"]["deadline_ns"]
        clock = q["done_ns"] - q["issued_ns"]
        residual = t["elapsed_ns"] - t["gpu_ns"]
        if residual < 0 or t["elapsed_ns"] > clock:
            raise ValueError("misordered clocks")
        result.append(
            dict(
                label=label,
                limit=limit,
                late=clock > limit,
                witness=clock,
                main=t["main_ns"],
                final_gpu=t["gpu_ns"] - t["main_ns"],
                outside_gpu=residual,
                outside_call=clock - t["elapsed_ns"],
                previous_issue=None if prev is None else q["issued_ns"] - prev,
            )
        )
        prev = q["issued_ns"]
    return rec.digest, result


def describe(rows):
    if not rows:
        return None
    d = dict(n=len(rows), late=sum(x["late"] for x in rows))
    for k in ("witness", "main", "final_gpu", "outside_gpu", "outside_call"):
        d[k + "_ms"] = desc([x[k] for x in rows], 1e6)
    return d


def grade(rows, base):
    if not rows:
        raise ValueError("no measurements")
    for x in rows:
        if sum(x[k] for k in ("main", "final_gpu", "outside_gpu", "outside_call")) != x["witness"]:
            raise ValueError("incomplete clock partition")
    late = [x for x in rows if x["late"]]
    over = [x for x in rows if x["outside_gpu"] >= 10**6]
    bands = []
    for a, b in [(0, 250), (250, 1000), (1000, 3000), (3000, None)]:
        cohort = [
            x
            for x in rows
            if x["previous_issue"] is not None
            and x["previous_issue"] >= a * 10**6
            and (b is None or x["previous_issue"] < b * 10**6)
        ]
        bands.append(
            dict(
                lower_ms=a,
                upper_ms=b,
                n=len(cohort),
                outside_ge_1ms=sum(x["outside_gpu"] >= 10**6 for x in cohort),
                late=sum(x["late"] for x in cohort),
            )
        )
    if sum(t["n"] for t in bands) != sum(x["previous_issue"] is not None for x in rows):
        raise ValueError("incorrect arrival gaps")
    # Sensitivity only, preserving the original deadline. Host-provided timestamps
    # are not a basis for a witness to discount part of its own elapsed time.
    fixed = sum(x["witness"] - x["outside_gpu"] + base[x["label"]] > x["limit"] for x in rows)
    return dict(
        all=describe(rows),
        late=describe(late),
        timely=describe([x for x in rows if not x["late"]]),
        outside_ge_1ms=len(over),
        late_and_outside_ge_1ms=sum(x["late"] for x in over),
        descriptive_fixed_residual_late=fixed,
        previous_gap=bands,
    )


def evaluate(root, names=REGULAR):
    sha, sample = measurements(root, "extended")
    if sha != read(root / "extended_limits.json")["source"]:
        raise ValueError("unknown calibration")
    ref = {k: median([x["outside_gpu"] for x in sample if x["label"] == k]) for k in LABELS}
    studies = {}
    for name in names:
        receipt, rows = (sha, sample) if name == "extended" else measurements(root, name)
        studies[name] = dict(
            receipt=receipt,
            combined=grade(rows, ref),
            by_recipe={k: grade([x for x in rows if x["label"] == k], ref) for k in LABELS},
        )
    return dict(seconds=1800, reference_local_residual_ns=ref, studies=studies)


if __name__ == "__main__":
    d = evaluate(ROOT)
    (ROOT / "clock_analysis.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    for name, v in d["studies"].items():
        s = v["combined"]
        print(
            name,
            s["all"]["n"],
            s["all"]["late"],
            s["outside_ge_1ms"],
            s["late_and_outside_ge_1ms"],
            s["descriptive_fixed_residual_late"],
        )
