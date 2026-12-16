"""Cross-check live demand from accepted outputs alone. No allocator or KV reads."""

import argparse
import json
from pathlib import Path

from hbm32.image import PRIVATE, RESULTS
from hbm32.online import load_log, request_stream
from hbm32.service import NS, read
from hbm32.witness import Record

PERIOD = 32
WINDOW = 1800 * NS
ROW = 262144


def scores(requests, times, events, capacity, horizon=WINDOW, period=PERIOD):
    """Integer row-time on the truncated trace. Omit prefill and both incomplete ends."""
    if len(times) < 2 or times[0] != 0 or times[-1] < horizon or period <= 0:
        raise ValueError("short or misaligned trace")
    req = {r.rid: r for r in requests}
    if len(req) != len(requests):
        raise ValueError("duplicate request")
    counts = {k: 0 for k in req}
    marks = {k: [] for k in req}
    pending = {}
    prefixes = outputs = mean = above = live = 0
    for i, accepted in enumerate(events, 1):
        a, b = min(horizon, times[i - 1]), min(horizon, times[i])
        if a > b or live != sum(pending.values()):
            raise ValueError("time or count error")
        mean += live * (b - a)
        if live * ROW * 10 >= capacity * 7:
            above += b - a
        if len(accepted) != len({k for k, _ in accepted}):
            raise ValueError("multiple outputs in one step")
        for k, _ in accepted:
            r = req[k]
            counts[k] += 1
            n = counts[k]
            if n > r.limit or r.limit < 2:
                raise ValueError("invalid generation length")
            if n == 1:
                pending[k] = len(r.prompt)
                live += len(r.prompt)
                prefixes += (horizon - b) * len(r.prompt)
            elif n == r.limit:
                live -= pending.pop(k)
                prefixes -= (horizon - b) * len(r.prompt)
                outputs -= (horizon - b) * (n - 2)
            else:
                pending[k] += 1
                live += 1
                outputs += horizon - b
            # At most seven timestamps per request on this workload.
            if n in (1, 257, 513, 769, 1025, 1281, r.limit):
                high = ((i + period - 1) // period) * period
                if high < len(times) and times[high] <= horizon:
                    marks[k].append((times[high - period], times[high], n))
    if live or pending or i != len(times) - 1 or any(counts[k] != r.limit for k, r in req.items()):
        raise ValueError("incomplete service")
    if prefixes + outputs != mean:
        raise ValueError("independent integral disagrees")
    floor = 0
    for k, observed in marks.items():
        if not observed:
            continue
        stop = observed[-1][0]
        before = 0
        for _, end, n in observed[:-1]:
            current = len(req[k].prompt) + n - 1
            floor += (current - before) * max(0, stop - end)
            before = current
    if not 0 <= floor <= mean:
        raise ValueError("overstated coarse credit")
    return dict(
        seconds=horizon / NS,
        nonweight_B=capacity,
        after_first_until_last=mean * ROW / (capacity * horizon),
        above_70=above / horizon,
        prompt_only=prefixes * ROW / (capacity * horizon),
        generated_input_only=outputs * ROW / (capacity * horizon),
        rounded_inward=floor * ROW / (capacity * horizon),
        max_milestones=max(map(len, marks.values())),
        milestones=sum(map(len, marks.values())),
        period=period,
    )


def audit(name, public=RESULTS, private=PRIVATE):
    folder = public / name
    log = private / name
    plan = read(log / "plan.json")
    if plan != {"name": "extended", "seed": 8350, "reps": 32}:
        raise ValueError("unexpected workload")
    record = Record(folder / "witness.jsonl")
    coverage = read(folder / "coverage.json")
    if record.digest != coverage["evidence"]["receipt"]:
        raise ValueError("unmatched coverage")
    w = coverage["windows"]["evaluation"]
    times = [x["received_ns"] - record.cuts[0]["received_ns"] for x in record.cuts]
    data = scores(
        request_stream(**plan),
        times,
        (a for _, a, _ in load_log(log / "updates.bin")),
        w["nonweight"],
    )
    measured = w["fraction_of_nonweight"]["active"]
    if data["after_first_until_last"] > measured + 1e-12:
        raise ValueError("more active rows than allocated")
    data.update(measured_active=measured, source=record.digest)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", type=Path)
    a = p.parse_args()
    for name in a.names:
        data = audit(name)
        (RESULTS / name / "outputs.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        print(name, data)
