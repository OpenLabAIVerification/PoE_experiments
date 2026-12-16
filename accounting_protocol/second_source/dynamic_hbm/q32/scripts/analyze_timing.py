"""Score immutable raw trials against the frozen thresholds in each run."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from hbm32.analysis import binomial_tail, count_threshold, desc, rank, score
from hbm32.engine import RECIPES

ROOT = Path(__file__).resolve().parents[1] / "results"
PEAK = 3.9
MIB = 1 << 20
LAW = {"bulk": 1 / 30, "scatter": 10 / 30, "chunk_c2": 19 / 30}


def tell(rows):
    x = np.array([r["pre"] for r in rows] + [r["post"] for r in rows])
    return dict(
        sm_mhz=desc(x[:, 0]), mem_mhz=desc(x[:, 1]), watts=desc(x[:, 2], 1000), temp_c=desc(x[:, 3])
    )


def speed(rows, n, label):
    med = desc([r["elapsed_ns"] for r in rows], 1e6)
    count = RECIPES[label].volume(n)
    rate = count / med["median"] / 1e9
    return dict(
        bytes=count,
        time_ms=med,
        tbps=rate,
        peak_pct=rate / PEAK * 100,
        gpu_ms=desc([r["gpu_ns"] for r in rows], 1e6),
        main_ms=desc([r["main_ns"] for r in rows], 1e6),
        telemetry=tell(rows),
    )


def validate(rows, sha, replay):
    plan = rows[0]
    controls = [x for x in rows if x["type"] == "trial"]
    projection = plan.get("projection")
    if projection and (
        "packet" not in plan or projection["withheld_read_sinks"] != replay["gpu"]["read_controls"]
    ):
        raise ValueError("incorrect control count in projection")
    recorded = sha if not projection else projection["source_sha256"]
    if (
        rows[-1]["type"] != "complete"
        or recorded != replay["sha256"]
        or len(controls) != replay["trials"]
        or replay["gpu"]["matches"] != len(controls)
        or replay["gpu"]["read_controls"] != sum(r["read"] for r in controls)
    ):
        raise ValueError("unmatched raw evidence")
    if any(controls[x["trial_index"]]["answer"] != x["answer"] for x in replay.get("cpu", [])):
        raise ValueError("CPU disagreement")
    known = {k: RECIPES[k].header(plan["nbytes"]).hex() for k in plan["header"]}
    if plan["header"] != known:
        raise ValueError("challenge header")
    physical = plan.get("physical", plan["nbytes"])
    seen = set()
    position = None
    frozen = False
    placement = []
    for r in rows[1:]:
        kind = r["type"]
        if kind == "deadlines":
            if frozen:
                raise ValueError("second calibration")
            frozen = True
        if kind == "placement":
            off = r["mib"] * MIB
            expected = {"local": physical - off}
            if off:
                expected[r["target"]] = off
            if (
                r["location"] != expected
                or (off and off not in plan["levels"])
                or ("free_reclaimed" in r and r["free"] - r["free_reclaimed"] < off)
            ):
                raise ValueError("inconsistent allocation record")
            position = (r["target"], r["mib"], r["block"], r.get("mode", "direct"))
            placement.append(r)
        if kind != "trial":
            continue
        if projection and r["read"]:
            if "answer" in r:
                raise ValueError("unsealed read sink in public projection")
        elif len(bytes.fromhex(r["answer"])) != 32:
            raise ValueError("missing reply")
        if r["nonce"] in seen or len(bytes.fromhex(r["nonce"])) != 32:
            raise ValueError("invalid or reused nonce")
        seen.add(r["nonce"])
        if r["phase"] in ("heldout", "calibration", "warmup"):
            if (
                position != (r["target"], r["mib"], r["block"], r.get("mode", "direct"))
                or r["read"]
            ):
                raise ValueError("placement and response disagree")
            if r["phase"] != "warmup" and (r["phase"] == "heldout") != frozen:
                raise ValueError("calibration order")
    return controls, placement


def forecasts(cells):
    result = []
    # Law from the witness worker. The forecast assumes a fixed missing set,
    # independent observations and transfer of the controlled delay distribution.
    for target, mib in sorted(set((r["target"], r["mib"]) for r in cells)):
        per = {r["label"]: r["fraction"] for r in cells if (r["target"], r["mib"]) == (target, mib)}
        mix = sum(per[k] * w for k, w in LAW.items())
        tests = []
        for n in (10, 30, 60, 300, 1800):
            k = count_threshold(n)
            tests.append(
                dict(
                    probes=n,
                    minimum_late=k,
                    nominal=binomial_tail(n, 0.01, k),
                    model=binomial_tail(n, mix, k),
                )
            )
        result.append(dict(target=target, mib=mib, iid_late=mix, count_tests=tests))
    return result


def summarize(root, name):
    f = root / f"{name}.jsonl"
    raw = f.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines()]
    replay = json.loads((root / f"{name}_replay.json").read_bytes())
    controls, positions = validate(rows, sha, replay)
    p = rows[0]
    a = p["args"]
    n = p["nbytes"]
    actual = "packet" in p
    out = dict(
        data_sha256=sha,
        backing_bytes=p.get("physical", n),
        logical_bytes=n,
        device=p["info"],
        trials=len(controls),
        replay=replay["gpu"],
        cpu_controls=len(replay.get("cpu", [])),
        rates=[],
        start=p["time"],
        end=rows[-1]["time"],
    )
    rate_groups = defaultdict(list)
    for r in controls:
        if r["phase"] == "rates":
            rate_groups[(r["gap_ms"], r.get("mode", "direct"), r["label"], r["read"])].append(r)
    for (gap, mode, label, read), v in sorted(rate_groups.items()):
        if len(v) != a.get("rate_reps", a["reps"]):
            raise ValueError("missing speed trial")
        out["rates"].append(
            dict(gap_ms=gap, mode=mode, label=label, read=read, **speed(v, n, label))
        )
    if not positions:
        if not out["rates"] or len(out["rates"]) != 16:
            raise ValueError("missing rate groups")
        return out
    out["placement_groups"] = len(positions)
    out["base_free_mib"] = desc([r["free"] - MIB * r["mib"] for r in positions], MIB)
    if actual:
        if "projection" in p:
            out["projection"] = p["projection"]
        out["with_reclaimed_buffer_free_mib"] = desc([r["free_reclaimed"] for r in positions], MIB)
        out["original_replies"] = p["validated"]["original_replies"]
    cal = defaultdict(list)
    cells = defaultdict(lambda: defaultdict(list))
    for r in controls:
        mode = r.get("mode", "direct")
        label = r["label"]
        if r["phase"] == "calibration":
            cal[mode, label].append(r)
        if r["phase"] == "heldout":
            cells[mode, label, r["target"], r["mib"]][r["block"]].append(r)
    d = next(x["deadlines"] for x in rows if x["type"] == "deadlines")
    if not actual:
        d = {"direct": d}
    sets = []
    for mode, frozen in d.items():
        scores = []
        calibration = {}
        for label, limit in frozen.items():
            vals = [r["elapsed_ns"] for r in cal[mode, label]]
            if limit != rank(vals) or len(vals) != a["calibration"]:
                raise ValueError("bad deadline")
            calibration[label] = dict(
                time_ms=desc(vals, 1e6), deadline_ns=limit, telemetry=tell(cal[mode, label])
            )

            def matrix(m, t, v, label=label):
                x = cells[m, label, t, v]
                expected = a["reps"] * (2 if t == "local" and not actual else 1)
                if set(x) != set(range(a["blocks"])) or any(len(r) != expected for r in x.values()):
                    raise ValueError("incomplete block")
                return [[j["elapsed_ns"] for j in x[i]] for i in range(a["blocks"])]

            reference = matrix(mode, "local", 0)
            for m, recipe, t, v in sorted(cells):
                if recipe != label or (t == "local" and m != mode):
                    continue
                x = matrix(m, t, v)
                trials = [r for rset in cells[m, label, t, v].values() for r in rset]
                scores.append(
                    dict(
                        mode=m,
                        label=label,
                        target=t,
                        mib=v,
                        telemetry=tell(trials),
                        **score(x, reference, limit),
                    )
                )
        if len(scores) != 3 * (1 + len(p["levels"]) * (1 if actual else 2)):
            raise ValueError("missing displacement cells")
        sets.append(
            dict(
                baseline=mode,
                calibration=calibration,
                cells=scores,
                independent_model=forecasts(scores),
            )
        )
    out["comparisons"] = sets
    out["telemetry"] = tell([x for x in controls if x["phase"] == "heldout"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["rates", "tail", "dispersed"])
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    for name in args.names:
        report = summarize(args.root, name)
        (args.root / (name + "_analysis.json")).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(name, report["trials"], "replayed")
        for study in report.get("comparisons", []):
            print(
                study["baseline"],
                [
                    (v["target"], v["mib"], round(v["iid_late"], 4))
                    for v in study["independent_model"]
                ],
            )
