"""Audit the post-replay scope comparison from timing and placement records."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np
from hbm32.analysis import bounds, desc, rank, resample, score
from hbm32.kv_study import KV_BYTES
from hbm32.selection import original
from hbm32.service import read
from hbm32.targeting import (
    BLOCKS,
    CALIBRATION,
    GAP_MS,
    LABELS,
    LEVELS,
    MIB,
    RATE_N,
    REPEATS,
    SCOPES,
    SEED,
    diagnostic_trials,
    sources,
)
from hbm32.witness import Record
from thresholds import LAW

ROOT = Path(__file__).resolve().parents[1] / "results"


def design():
    """Reconstruct the original randomized order, including cache-fill draws."""
    rng = Random(SEED)
    parts = [(a, b) for a in SCOPES for b in LABELS]
    rates = [(a, b, c) for a, b in parts for c in (False, True)]

    def trial(scope, label, read, phase, block, size):
        rng.randrange(256)
        return dict(
            type="trial", scope=scope, label=label, read=read, phase=phase, block=block, mib=size
        )

    for i in range(-1, RATE_N):
        rng.shuffle(rates)
        for a, b, c in rates:
            yield trial(a, b, c, "pilot" if i < 0 else "rates", i, 0)
    order = [0, *LEVELS]
    for i in range(-1, BLOCKS):
        if i >= 0:
            rng.shuffle(order)
        for n in [0] if i < 0 else order:
            yield dict(type="placement", mib=n, block=i)
            for a, b in parts:
                yield trial(a, b, False, "warmup", i, n)
            recipes = list(parts)
            for _ in range(CALIBRATION if i < 0 else REPEATS):
                rng.shuffle(recipes)
                for a, b in recipes:
                    yield trial(a, b, False, "calibration" if i < 0 else "heldout", i, n)
        if i < 0:
            yield dict(type="deadlines")
    yield dict(type="complete")


def analyze(root):
    data = (root / "scope.jsonl").read_bytes()
    check = read(root / "scope_replay.json")
    rows = [json.loads(line) for line in data.splitlines()]
    meta = rows.pop(0)
    s = meta["source"]
    src = root / s["name"]
    rec = Record(src / "witness.jsonl")
    q = original(rec)
    im = read(src / "metadata.json")["image"]
    if (
        meta["type"] != "plan"
        or meta["files"] != sources()
        or rec.digest != s["receipt"]
        or s["query_id"] != q["id"]
        or s["recipe"] != q["label"]
        or q["i"] != s["step"]
        or read(src / "replay.json")["snapshot"] != s["step"]
        or s["checked_rows"] != im["slots"]
        or s["checked_rows"] != s["active"] + s["stale"] + s["unwritten"]
        or meta["sizes"] != {"joint": im["total"], "dynamic": im["kv"] + im["pad"]}
        or meta["kv_B"] != im["kv"]
        or im["kv"] != KV_BYTES
        or meta["gap_ms"] != GAP_MS
        or check["sha256"] != hashlib.sha256(data).hexdigest()
        or check["selected_count"] != len(diagnostic_trials(rows))
        or len(bytes.fromhex(check["selected_sha256"])) != 32
        or [meta[k] for k in ("rate_n", "calibration", "reps", "blocks", "seed")]
        != [RATE_N, CALIBRATION, REPEATS, BLOCKS, SEED]
    ):
        raise ValueError("unapproved source or changed schedule")
    for n in LEVELS:
        if sum(s["displaced"][str(n)].values()) != n * MIB:
            raise ValueError("unaudited displacement")
    for tag in SCOPES:
        if meta["volumes"][tag] != dict(
            bulk=meta["sizes"][tag], scatter=4224 * 600 * 2048, chunk_c2=4224 * 600 * 1024
        ):
            raise ValueError("incorrect response size")
    pre = defaultdict(list)
    rates = defaultdict(list)
    held = defaultdict(list)
    nonces = set()
    controls = prior = 0
    limits = None
    for r, expect in zip(rows, design(), strict=True):
        if any(r[k] != v for k, v in expect.items()):
            raise ValueError("trial order or design")
        if r["type"] == "placement":
            n = r["mib"] * MIB
            expected = {"local": KV_BYTES - n}
            if n:
                expected.update(host=n)
            if r["location"] != expected or r["free"] - r["free_reclaimed"] < n:
                raise ValueError("insufficient measured displacement")
        if r["type"] == "deadlines":
            limits = {k: rank(v) for k, v in pre.items()}
            if r["limits"] != limits or len(limits) != len(SCOPES) * len(LABELS):
                raise ValueError("incorrect calibration")
        if r["type"] != "trial":
            continue
        if (
            "answer" in r
            or len(bytes.fromhex(r["nonce"])) != 32
            or r["nonce"] in nonces
            or r["t_ns"] <= prior
            or r["elapsed_ns"] <= 0
            or not 0 < r["main_ns"] <= r["gpu_ns"]
        ):
            raise ValueError("invalid trial")
        prior = r["t_ns"]
        nonces.add(r["nonce"])
        controls += int(r["read"])
        k = r["scope"] + "/" + r["label"]
        if r["phase"] == "rates":
            rates[k, r["read"]].append(r)
        elif r["phase"] == "calibration":
            pre[k].append(r["elapsed_ns"])
        elif r["phase"] == "heldout":
            held[k, r["mib"], r["block"]].append(r["elapsed_ns"])
    if check["matches"] != len(nonces) or controls != check["read_controls"]:
        raise ValueError("unreplayed trials")
    report = dict(
        source=s,
        sizes=meta["sizes"],
        replay=check,
        info=meta["info"],
        deadlines_ns=limits,
        rates={},
        samples={},
        treatment_effects={},
    )

    def summarize(group, volume):
        d = desc([r["elapsed_ns"] for r in group], 1e6)
        return dict(
            ms=d,
            peak_pct=100 * volume / (3.9e9 * d["median"]),
            sm_mhz=desc([r["pre"][0] for r in group]),
            watts=desc([r["pre"][2] for r in group], 1000),
        )

    def blocks(k, n):
        return np.asarray([held[k, n, i] for i in range(BLOCKS)])

    picks = resample(BLOCKS, seed=77301)

    def report_delta(arr):
        return dict(mean=float(arr.mean()), paired_block95=bounds(arr[picks].mean(axis=1)))

    mixed = {}
    for tag in SCOPES:
        for label in LABELS:
            k = tag + "/" + label
            report["rates"][k] = {
                "read" if read else "answer": summarize(rates[k, read], meta["volumes"][tag][label])
                for read in (False, True)
            }
        for n in (0, *LEVELS):
            density = np.zeros(BLOCKS)
            report["samples"][tag + "/" + str(n)] = d = {}
            for label, weight in LAW.items():
                k = tag + "/" + label
                sample = blocks(k, n)
                d[label] = score(sample, blocks(k, 0), limits[k])
                density += weight * (sample > limits[k]).mean(axis=1)
            mixed[tag, n] = density
            d["mix_fraction"] = float(density.mean())
    for n in LEVELS:
        excess = {tag: mixed[tag, n] - mixed[tag, 0] for tag in SCOPES}
        effects = report["treatment_effects"][str(n)] = {
            tag: report_delta(v) for tag, v in excess.items()
        }
        effects["dynamic_minus_joint"] = report_delta(excess["dynamic"] - excess["joint"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    d = analyze(args.root)
    (args.root / "scope_analysis.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    for tag, x in d["rates"].items():
        print(tag, *[round(x[k]["peak_pct"], 2) for k in ("read", "answer")])
    for key, v in d["treatment_effects"].items():
        print(key, v)
