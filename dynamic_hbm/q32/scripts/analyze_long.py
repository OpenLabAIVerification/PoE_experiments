"""Audit the ordinary long-context service against its own bare baseline."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from hbm32.service import read, regular
from transfer import calibrated, collect, report

ROOT = Path(__file__).resolve().parents[1] / "results"


def analyze(root, names, sha):
    ref = root / "extended"
    path = root / "extended_limits.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha or read(path) != calibrated(
        root, "extended"
    ):
        raise ValueError("unapproved calibration")
    limits = read(path)["limits"]
    if len(set(names)) != len(names) or not 1 <= len(names) <= 2:
        raise ValueError("expect one or two complete pairs")
    out = regular(root, names, long=True, extended=True)
    by_name = {}
    clocks = defaultdict(list)
    for name in names:
        folder = root / name
        d = read(folder / "pairs.json")
        pair = d["pairs"][0]
        if (
            pair["order"][0] != d["order"]
            or pair["base"] != read(folder / "base_time.json")
            or pair["online"] != read(folder / "online_time.json")
            or not pair["outputs_match"]
        ):
            raise ValueError("inconsistent leg")
        f = folder / "0"
        run = read(f / "record.json")
        v = read(f / "coverage.json")
        a = read(f / "age.json")
        w = v["windows"]["evaluation"]
        if (
            run["info"] != d["info"]
            or run["evidence"] != pair["online"]["evidence"]
            or run["run"]["preemptions"]
            or run["run"]["resumes"]
            or v["evidence"] != run["evidence"]
            or a["seconds"] != w["duration_s"]
            or w["duration_s"] != 1800
            or abs(a["active_mean"] - w["fraction_of_nonweight"]["active"]) > 1e-10
        ):
            raise ValueError("ineligible service or unmatched demand accounting")
        data = collect(f, run["evidence"], ref)
        for k, values in data.items():
            clocks[k].extend(values)
        by_name[name] = dict(
            receipt=run["evidence"]["receipt"],
            board=d["info"]["device_index"],
            order=pair["order"],
            base_rate=pair["base"]["rate"],
            online_rate=pair["online"]["rate"],
            loss_pct=pair["loss_pct"],
            active=a["active_mean"],
            time_at_least_70=a["fraction_time_at_least_70"],
            transfer=report(data, limits),
        )
    out.update(
        orders_balanced=len(names) == 2,
        comparisons=by_name,
        calibration=sha,
        transfer=report(clocks, limits),
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--sha", required=True)
    p.add_argument("studies", nargs="+")
    a = p.parse_args()
    d = analyze(a.root, a.studies, a.sha)
    (a.root / "long_comparison.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(
        "loss",
        d["losses"],
        "pooled",
        d["pooled_loss_pct"],
        "with setup",
        d["including_per_leg_setup_pct"],
    )
    print("generated/s", d["base_tokens_s"], d["online_tokens_s"], "late", d["transfer"]["witness"])
