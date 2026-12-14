"""Direct time-window evidence without an independent-probe model."""

from collections import Counter

import numpy as np

from .analysis import bounds, resample
from .service import NS


def at_least(bounds_ns, queries, window_ns, how_many=1):
    """Exact continuous start-time fraction with k complete probes in the interval."""
    a, b = bounds_ns
    span = b - a - window_ns
    if span <= 0 or window_ns <= 0 or how_many < 1:
        raise ValueError("unscorable interval")
    deltas = Counter()
    for scheduled, done in queries:
        if scheduled > done:
            raise ValueError("inverted time")
        lo = max(a, done - window_ns)
        hi = min(b - window_ns, scheduled)
        if lo < hi:
            deltas[lo] += 1
            deltas[hi] -= 1
    time = count = 0
    prev = a
    for t, delta in sorted(deltas.items()):
        if count >= how_many:
            time += t - prev
        count += delta
        prev = t
    if count or not 0 <= time <= span:
        raise ValueError("bad interval measure")
    return time / span


def phase_windows(rec, after, steps, limits, duration):
    start = rec.cuts[after + 1]["received_ns"]
    end = rec.cuts[after + steps]["received_ns"]
    if end - start <= duration:
        return None
    data = {"completed": [], "late": [], "bulk": []}
    for i in range(after + 1, after + steps + 1):
        for q in rec.receipts.get(i, []):
            if q["law"] != "random":
                raise ValueError("nonrandom trial")
            extent = (q["scheduled_ns"], q["done_ns"])
            data["completed"].append(extent)
            if q["label"] == "bulk":
                data["bulk"].append(extent)
            if q["done_ns"] - q["issued_ns"] > limits[q["label"] + "/witness"]["deadline_ns"]:
                data["late"].append(extent)
    result = {k: at_least((start, end), v, duration) for k, v in data.items()}
    result["late_twice"] = at_least((start, end), data["late"], duration, 2)
    if not 0 <= result["late_twice"] <= result["late"] <= result["completed"] <= 1:
        raise ValueError("incoherent late intervals")
    return result


def compare_windows(rec, pairs, steps, limits):
    rows = []
    tags = ("local", "host")
    for seconds in (1, 5, 10, 20, 30):
        observations = []
        order = []
        for pair in pairs:
            values = [
                phase_windows(rec, pair[k]["observed"]["after_cut"], steps, limits, seconds * NS)
                for k in tags
            ]
            if None in values:
                continue
            observations.append(values)
            order.append(pair["first"])
        groups = [np.flatnonzero(np.asarray(order) == tag) for tag in tags]
        item = dict(seconds=seconds, pairs=len(observations), local_first=len(groups[0]))
        if observations:
            picks = np.concatenate(
                [g[resample(len(g), seed=47290 + j)] for j, g in enumerate(groups) if len(g)],
                axis=1,
            )
            for field in ("completed", "bulk", "late", "late_twice"):
                scores = np.asarray([[q[field] for q in values] for values in observations])
                delta = scores[:, 1] - scores[:, 0]
                item[field] = dict(
                    local=float(scores[:, 0].mean()),
                    host=float(scores[:, 1].mean()),
                    delta=float(delta.mean()),
                    paired_delta_block95=bounds(delta[picks].mean(axis=1)),
                )
        rows.append(item)
    return rows
