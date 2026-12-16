"""Retrospective timing overlap with hindsight. This does not choose service deadlines."""

import argparse
import json
from pathlib import Path

from hbm32.kv_study import PAIRS, STEPS, phases
from hbm32.overlap import describe
from hbm32.routing import LABELS, LAW, SCOPES, route, schedule
from hbm32.service import check_log, read

ROOT = Path(__file__).resolve().parents[1] / "results"
TAGS = ("local", "host")
CLOCKS = ("issued_ns", "scheduled_ns")


def audit(root, routed):
    folder = root / ("routed_placement" if routed else "kv_service")
    summary = read(root / ("live_scope.json" if routed else "kv_study.json"))
    record = read(folder / "record.json")
    evidence = record["evidence"]
    source = read(root / "extended/metadata.json")
    if routed:
        source["image"]["scope_law"] = LAW
    rec, totals = check_log(folder, evidence, source["profile"], expect_image=source["image"])
    observed = read(folder / "observed.json")
    plan = schedule(False) if routed else phases()
    if (
        rec.mode != "random"
        or rec.digest != summary["placement" if routed else "receipt"]
        or totals["random"] != rec.count
        or read(folder / "replay.json")["evidence"] != evidence
        or [(p["after_cut"], p["condition"]) for p in observed] != plan
    ):
        raise ValueError("unmatched study or replay")
    if routed:
        expected = {k: v for k, v in summary["cells"].items() if k.split("/")[1] in LABELS}
    else:
        expected = {"joint/" + s: summary["timing"][s + "/witness"] for s in LABELS}
    scopes = SCOPES if routed else ("joint",)
    if set(expected) != {f"{s}/{k}" for s in scopes for k in LABELS}:
        raise ValueError("unknown recipe or scope")
    cells = {c: {k: {t: [] for t in TAGS} for k in expected} for c in CLOCKS}
    for group in rec.receipts.values():
        for q in group:
            slot = (q["i"] - 1) // STEPS - 1
            if not 0 <= slot < 2 * PAIRS:
                continue
            tag = observed[slot]["condition"]
            scope = route(bytes.fromhex(q["nonce"])) if routed else "joint"
            k = scope + "/" + q["label"]
            for field in CLOCKS:
                cells[field][k][tag].append(q["done_ns"] - q[field])
    scored = 0
    for key, result in expected.items():
        if result is None:
            raise ValueError("missing observed group")
        for t in TAGS:
            times = cells["issued_ns"][key][t]
            late = sum(x > round(result["deadline_ms"] * 1e6) for x in times)
            if (len(times), late) != (result[t]["n"], result[t]["late"]):
                raise ValueError("incorrect receipt counts")
            scored += len(times)
    if scored != summary["scored"]:
        raise ValueError("incorrect sample size")

    def combine(clock, selected):
        return describe([(x["local"], x["host"]) for k, x in cells[clock].items() if k in selected])

    result = dict(receipt=rec.digest, scored=scored)
    for clock, name in zip(CLOCKS, ("nonce", "timer"), strict=True):
        result[name] = dict(
            overall=combine(clock, expected),
            by_recipe={k: combine(clock, [k]) for k in expected},
        )
        if routed:
            result[name]["by_scope"] = {
                s: combine(clock, [k for k in expected if k.startswith(s + "/")]) for s in scopes
            }
    return result


def evaluate(root):
    return {"whole_image": audit(root, False), "random_scope": audit(root, True)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original-only", action="store_true", help="print the first study only")
    if p.parse_args().original_only:
        print(json.dumps(audit(ROOT, False), indent=2))
    else:
        out = evaluate(ROOT)
        (ROOT / "deadline_overlap.json").write_text(json.dumps(out, indent=2) + "\n")
        for name, result in out.items():
            print(name, result["nonce"]["overall"])
