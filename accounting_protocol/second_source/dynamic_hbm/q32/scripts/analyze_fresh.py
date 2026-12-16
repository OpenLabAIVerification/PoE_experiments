"""Audit output equality, occupancy, step receipts and origins on high-demand replicas."""

import hashlib
import json
from pathlib import Path

import numpy as np
from hbm32.kv_study import KV_BYTES
from hbm32.service import NS, check_log, compare, pooled, read, receipts
from hbm32.spot import Fresh, select
from hbm32.witness import INDEX_MODE

from kvproof.ledger import encode

ROOT = Path(__file__).resolve().parents[1] / "results"


def validate(root, tag):
    folder = root / tag
    pair = read(folder / "pair.json")
    live = read(folder / "record.json")
    meta = read(folder / "metadata.json")
    evidence = live["evidence"]
    plan = read(root / "extended/record.json")
    order = ["online", "base"] if tag == "fresh" else ["base", "online"]
    if (
        pair["order"] != order
        or pair["seed"] != 8350
        or pair["reps"] != 32
        or pair["info"] != live["info"]
        or pair["profile"] != meta["profile"]
        or not pair["outputs_match"]
        or pair["online"]["evidence"] != evidence
        or live["run"]["outputs"] != plan["run"]["outputs"]
        or live["run"]["events"] != plan["run"]["events"]
        or evidence["writes"] != plan["evidence"]["writes"]
        or meta["image"]["kv"] != KV_BYTES
        or meta["image"]["destination_index"] != Fresh.destinations
        or live["destinations"]["steps"] != evidence["steps"]
        or live["destinations"]["commitment_B"] != 32 * evidence["steps"]
        or pair["online"]["preallocated_B"] <= pair["base"]["preallocated_B"]
    ):
        raise ValueError("unmatched demand or mismatched journal")
    for leg in order:
        d = read(folder / (leg + "_time.json"))
        if (
            d != pair[leg]
            or d["outputs"] != live["run"]["outputs"]
            or abs(d["outputs"] / d["rate"] - d["seconds"]) > 1e-8
        ):
            raise ValueError("unmatched leg")
    rec, stats = check_log(folder, evidence, meta["profile"])
    if (
        rec.mode != INDEX_MODE
        or rec.forced
        or rec.count != stats["random"]
        or stats["duration_s"] < 1800
    ):
        raise ValueError("ineligible schedule")
    x = live["retention"]
    if "failed" not in x:
        path = folder / "packet.json"
        if path.read_bytes() != encode(select(folder, fresh=True)):
            raise ValueError("selection")
        p = Fresh(path, hashlib.sha256(path.read_bytes()).hexdigest())
        if (
            p.query()["id"] != x["receipt_id"]
            or p.end != x["step"]
            or x["retained_bytes"] != 275648 + 4096 * 528
        ):
            raise ValueError("incorrect opening")
    end = rec.cuts[0]["received_ns"] + 1800 * NS
    data = receipts(rec, read(folder / "service_times.json"), end)
    a = live["evaluation"]
    if (
        a["seconds"] != 1800
        or not 0 <= a["active_B"] <= KV_BYTES
        or abs(a["active_B"] / a["nonweight_B"] - a["fraction_active"]) > 1e-9
    ):
        raise ValueError("unmatched byte time")
    return pair, dict(
        steps=evidence["steps"],
        replies=rec.count,
        first=order[0],
        stats=data,
        occupancy=a,
        retention=x,
        index=live["destinations"],
        device=live["info"]["device_index"],
        restarted=pair.get("separate_processes", False),
    )


def analyze(root):
    tags = ["fresh", "fresh_reverse"]
    runs = [validate(root, k) for k in tags]
    rows = [p for p, _ in runs]
    out = compare(rows, ("base", "online"), "seconds", bootstrap=False)

    def total(k, post=False):
        return np.array(
            [
                row[k]["seconds"]
                + row[k]["initialize_s"]
                + (row[k].get("final_check_s", 0) if post else 0)
                for row in rows
            ]
        )

    out.update(
        including_per_leg_setup_pct=pooled(total("base"), total("online")),
        including_final_check_pct=pooled(total("base"), total("online", True)),
        studies={k: x for k, (_, x) in zip(tags, runs, strict=True)},
    )
    return out


if __name__ == "__main__":
    d = analyze(ROOT)
    (ROOT / "fresh_analysis.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(
        "losses",
        d["losses"],
        "pooled",
        d["pooled_loss_pct"],
        "with setup",
        d["including_per_leg_setup_pct"],
    )
    for k, item in d["studies"].items():
        print(k, item["occupancy"], item["index"], item["retention"])
