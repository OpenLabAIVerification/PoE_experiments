"""Measure complete unassigned KV blocks over serving windows using the private journal."""

import json
from pathlib import Path

from hbm32.idle import BLOCK, ROW, Unassigned, summarize, time_distribution
from hbm32.image import PRIVATE, RESULTS
from hbm32.online import load_log
from hbm32.service import NS, read
from hbm32.witness import Record

PERIOD = 1800 * NS
DURATIONS = (0, 1, 5, 10, 20, 30, 60, 120, 300, 600)
NAMES = ("extended", "expanded")
GROUPS = (1, 32)


def one(root, private, name):
    folder = root / name
    meta = read(folder / "metadata.json")
    ledger = Record(folder / "witness.jsonl")
    coverage = read(folder / "coverage.json")
    run = read(folder / "record.json")
    blocks = meta["profile"]["blocks"]
    if (
        run["evidence"] != coverage["evidence"]
        or ledger.digest != run["evidence"]["receipt"]
        or run["run"]["preemptions"]
        or run["run"]["resumes"]
        or meta["image"]["kv"] != blocks * BLOCK
        or blocks != 7968
    ):
        raise ValueError("require a complete, unpreempted reference")
    trackers = {g: Unassigned(blocks, g) for g in GROUPS}
    # This vLLM build reserves block zero as a placeholder for absent mappings.
    for tracker in trackers.values():
        tracker.update(0, [], [0])
    start = ledger.cuts[0]["received_ns"]
    by_request = {}
    bound = set()
    live = computed = previous = active_time = conservative = total_binds = 0
    history = load_log(private / name / "updates.bin")
    for step, cut in enumerate(ledger.cuts[1:], 1):
        event, _, writes = next(history)
        if event["clear"] or event["restore"] or event["step"] != step:
            raise ValueError("unsupported transitions")
        end = min(cut["received_ns"] - start, PERIOD)
        active_time += live * (end - previous)
        released = []
        assigned = []
        for rid in event["release"]:
            req, n = by_request.pop(rid)
            bound.difference_update(req)
            released.extend(req)
            live -= n
        for rid, logical, k in event["bind"]:
            req, _ = by_request.setdefault(rid, [[], 0])
            if not 0 < k < blocks or logical != len(req) or k in bound:
                raise ValueError("shared or invalid block")
            req.append(k)
            bound.add(k)
            assigned.append(k)
        cursor = 0
        batch = writes["slot"].tolist()
        for rid, pos, n in event["write"]:
            req, used = by_request[rid]
            if pos != used or pos + n > len(req) * 16:
                raise ValueError("invalid token position")
            for j in range(pos, pos + n):
                if batch[cursor] != req[j // 16] * 16 + j % 16:
                    raise ValueError("write outside assigned blocks")
                cursor += 1
            by_request[rid][1] += n
            live += n
        if cursor != len(batch) or not 0 <= live <= len(bound) * 16:
            raise ValueError("invalid active slots")
        computed += cursor
        total_binds += len(assigned)
        # Charge union of the sets before and after the step.
        conservative += (len(bound) + len(set(released) - set(assigned))) * (end - previous)
        previous = end
        for tracker in trackers.values():
            tracker.update(end, released, assigned)
        if end == PERIOD:
            break
    history.close()
    active = active_time * ROW / PERIOD
    reported = coverage["windows"]["evaluation"]
    if (
        previous != PERIOD
        or abs(active - reported["mean_bytes"]["active"]) > 0.01
        or not active <= conservative * BLOCK / PERIOD <= blocks * BLOCK
        or reported["duration_s"] != 1800
    ):
        raise ValueError("mismatch with independent demand")
    values = {}
    for skip in [0, 180]:
        values[str(skip)] = data = {}
        for g, tracker in trackers.items():
            periods = tracker.intervals()
            series = data[str(g)] = {}
            for d in DURATIONS:
                times = time_distribution(periods, skip * NS, PERIOD, d * NS)
                idle = sum(n * dt for n, dt in times.items())
                if not skip and not d and g == 1 and idle + conservative != (blocks - 1) * PERIOD:
                    raise ValueError("incorrect block integral")
                series[str(d)] = summarize(times, g)
    return dict(
        source=ledger.digest,
        active_mean_B=active,
        kv_B=blocks * BLOCK,
        reserved_placeholder_B=BLOCK,
        bindings_through_covering_step=total_binds,
        writes_through_covering_step=computed,
        assigned_upper_mean_B=conservative * BLOCK / PERIOD,
        skipped_seconds=values,
    )


def measure(root=RESULTS, private=PRIVATE):
    return {name: one(root, private, name) for name in NAMES}


def validate(root, data):
    if set(data) != set(NAMES):
        raise ValueError("missing profile")
    for name in NAMES:
        study = data[name]
        ref = read(Path(root) / name / "coverage.json")
        mean = ref["windows"]["evaluation"]["mean_bytes"]["active"]
        full = study["skipped_seconds"]["0"]["1"]["0"]
        if (
            study["source"] != ref["evidence"]["receipt"]
            or mean != study["active_mean_B"]
            or not mean <= study["assigned_upper_mean_B"] <= study["kv_B"]
            or study["kv_B"] != 7968 * BLOCK
            or study["reserved_placeholder_B"] != BLOCK
            or abs(full["mean_B"] + study["assigned_upper_mean_B"] + BLOCK - study["kv_B"]) > 0.01
        ):
            raise ValueError("coverage mismatch")
        for skip in (0, 180):
            group = study["skipped_seconds"][str(skip)]
            for d in DURATIONS:
                for g in GROUPS:
                    r = group[str(g)][str(d)]
                    if (
                        r["eligible_ns"] != (1800 - skip - d) * NS
                        or not 0 <= r["at_least_500_mib"] <= 1
                        or not 0
                        <= r["min_B"]
                        <= r["p05_B"]
                        <= r["median_B"]
                        <= r["p95_B"]
                        <= r["max_B"]
                        <= study["kv_B"]
                        or not r["min_B"] <= r["mean_B"] <= r["max_B"]
                        or any(
                            r[k] % (BLOCK * g)
                            for k in ("min_B", "p05_B", "median_B", "p95_B", "max_B")
                        )
                        or r["mean_B"] > group["1"][str(d)]["mean_B"]
                        or r["at_least_500_mib"] > group["1"][str(d)]["at_least_500_mib"]
                    ):
                        raise ValueError("unmatched grouped occupancy")
    return True


if __name__ == "__main__":
    d = measure()
    validate(RESULTS, d)
    (RESULTS / "idle.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    for name, row in d.items():
        print(
            name,
            [
                (k, int(v["mean_B"]), round(v["at_least_500_mib"], 3))
                for k, v in row["skipped_seconds"]["0"]["1"].items()
            ],
        )
