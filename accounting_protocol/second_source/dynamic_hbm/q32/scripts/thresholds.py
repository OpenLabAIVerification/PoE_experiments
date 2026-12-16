"""Descriptive timing sensitivity to the honest calibration and dependence assumptions."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from hbm32.analysis import binomial_tail, bounds, count_threshold, resample
from hbm32.service import read

ROOT = Path(__file__).resolve().parents[1] / "results"
LAW = {"bulk": 1 / 30, "scatter": 10 / 30, "chunk_c2": 19 / 30}


def table(root, name):
    raw = (root / (name + ".jsonl")).read_bytes()
    analysis = read(root / (name + "_analysis.json"))
    if hashlib.sha256(raw).hexdigest() != analysis["data_sha256"]:
        raise ValueError("unscored timing data")
    limits = read(root / "serving_limits.json")
    sets = []
    for group in analysis["comparisons"]:
        mode = group["baseline"]
        data = defaultdict(list)
        for line in raw.splitlines():
            r = json.loads(line)
            if (
                r["type"] != "trial"
                or r["phase"] != "heldout"
                or (r["target"] == "local" and r.get("mode", "direct") != mode)
            ):
                continue
            data[r["target"], r["mib"], r["label"], r["block"]].append(r["elapsed_ns"])
        blocks = len({b for _, _, _, b in data})
        picks = resample(blocks, seed=98599)

        def compare(target, amount, data=data, group=group, blocks=blocks):
            excess = np.zeros(blocks)
            serving = {}
            for label, weight in LAW.items():
                samples = np.array([data[target, amount, label, i] for i in range(blocks)])
                if samples.ndim != 2 or samples.shape[1] == 0:
                    raise ValueError("incomplete block")
                ln = group["calibration"][label]["deadline_ns"]
                excess += weight * (samples > ln).mean(axis=1)
                bound = limits["limits"][label + "/work"]["deadline_ns"]
                serving[label] = dict(n=int(samples.size), late=int((samples > bound).sum()))
            return excess, serving

        baseline, _ = compare("local", 0)
        q0 = float(baseline.mean())
        cells = []
        for cell in group["independent_model"]:
            x, transfer = compare(cell["target"], cell["mib"])
            q = float(x.mean())
            if not np.isclose(q, cell["iid_late"]):
                raise ValueError("recipe-mix mismatch")
            diff = x - baseline
            forecasts = []
            for n in (10, 30, 60, 300, 1800):
                k = count_threshold(n, p0=q0)
                forecasts.append(
                    dict(
                        n=n,
                        threshold=k,
                        local=binomial_tail(n, q0, k),
                        treatment=binomial_tail(n, q, k),
                    )
                )
            cells.append(
                dict(
                    target=cell["target"],
                    mib=cell["mib"],
                    mix=q,
                    block_range=[float(x.min()), float(x.max())],
                    mix_block95=bounds(x[picks].mean(axis=1)),
                    delta=q - q0,
                    paired_delta_block95=bounds(diff[picks].mean(axis=1)),
                    service_limit_on_isolated_work=transfer,
                    descriptive_iid=forecasts,
                )
            )
        sets.append(dict(mode=mode, local=q0, blocks=blocks, cells=cells))
    return sets


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    out = {name: table(args.root, name) for name in ("real_host", "real_peer", "tail", "dispersed")}
    (args.root / "thresholds.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for key, v in out.items():
        for group in v:
            for c in group["cells"]:
                if c["mib"] == 500:
                    print(
                        key,
                        group["mode"],
                        c["target"],
                        round(group["local"], 4),
                        round(c["mix"], 4),
                        [round(d, 4) for d in c["paired_delta_block95"]],
                        [round(d["treatment"], 4) for d in c["descriptive_iid"]],
                    )
