"""Separate opportunity to observe, sampled arithmetic and conditional byte budgets."""

import math
from fractions import Fraction

from .witness import Record

NS = 10**9
GIB = 1 << 30
MIB = 1 << 20
TARGETS = {"decimal_gb": 10**9, "sequence_2000": 2000 * (1 << 18), "stretch": 250_000_000}


def observation_fraction(queries, horizon, duration):
    """Fraction of uniform starts with both scheduled and issued times inside."""
    if not 0 < duration < horizon:
        raise ValueError("need a strictly shorter positive interval")
    total = last = 0
    prev = -1
    for scheduled, issued in queries:
        if not prev <= scheduled <= issued or scheduled < 0:
            raise ValueError("unordered timers")
        prev = scheduled
        lo = max(0, issued - duration)
        hi = min(horizon - duration, scheduled)
        total += max(0, hi - max(lo, last))
        last = max(hi, last)
    return total / (horizon - duration)


def temporal(file, horizon=1800 * NS):
    r = Record(file)
    start = r.cuts[0]["received_ns"]
    if r.cuts[-1]["received_ns"] - start < horizon:
        raise ValueError("too short")
    entries = [
        q
        for values in r.receipts.values()
        for q in values
        if q["law"] == "random" and q["scheduled_ns"] < start + horizon
    ]
    out = {}
    for mode, rate in [("all", 1.0), ("bulk", 1 / 30), ("chunk_c2", 19 / 30), ("scatter", 10 / 30)]:
        queries = [
            (q["scheduled_ns"] - start, q["issued_ns"] - start)
            for q in entries
            if mode == "all" or q["label"] == mode
        ]
        edges = [0] + [s for s, _ in queries] + [horizon]
        out[mode] = dict(
            n=len(queries),
            largest_scheduled_gap_s=max(b - a for a, b in zip(edges, edges[1:], strict=False)) / NS,
            scenarios=[
                dict(
                    seconds=t,
                    measured=observation_fraction(queries, horizon, int(t * NS)),
                    ideal_poisson=-math.expm1(-rate * t),
                )
                for t in (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120)
            ],
        )
    return out


def miss(n, bad, k):
    """Exact finite-population sampling law, evaluated using log1p."""
    if not 0 <= bad <= n or not 0 <= k <= n or n < 1:
        raise ValueError("sample size")
    if k > n - bad:
        return 0.0
    # Symmetry keeps the product short when the faulty subset is small.
    b, k = max(k, bad), min(k, bad)
    return math.exp(math.fsum(math.log1p(-b / (n - i)) for i in range(k)))


def need(n, bad, alpha=0.01):
    if not 0 < alpha < 1 or bad <= 0:
        raise ValueError("positive sample and soundness required")
    if bad == 1:
        return math.ceil(n * (1 - Fraction(str(alpha))))
    lo, hi = 0, n
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if miss(n, bad, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def margins(residual, window_s):
    if window_s <= 0 or residual < 0:
        raise ValueError("invalid instant")
    return {
        k: dict(
            headroom_B=limit - residual, max_link_Bps_strict=max(0, limit - residual) / window_s
        )
        for k, limit in TARGETS.items()
    }


def build(device, limits, service, *, name="expanded"):
    account = device["accounts"][name]
    d = limits["limits"]["bulk/witness"]["deadline_ns"] / NS
    base = device["contexts"]["context_B"]["low"]
    r = account["cuda_gap_B"]
    w = account["activity_adjusted_max_gap_B"]
    costs = {
        "settled_cuda": r,
        "writing_cuda": w,
        "settled_board": account["nvml_gap_B"],
        "conditional_cuda_settled_less_context": r - base,
        "conditional_cuda_writing_less_context": w - base,
    }
    scenarios = {
        name: dict(residual_B=value, target=margins(value, d)) for name, value in costs.items()
    }
    tests = []
    for n in [528 * 300, 4224 * 300]:
        for b in (1, math.ceil(0.001 * n), math.ceil(0.01 * n), math.ceil(0.05 * n)):
            samples = need(n, b)
            tests.append(
                dict(
                    eligible=n,
                    incorrect=b,
                    miss_one=miss(n, b, 1),
                    samples_99=samples,
                    attained_miss=miss(n, b, samples),
                )
            )
    t = service["service"][name]["evaluation"]
    return dict(
        observed_bulk_witness_deadline_s=d,
        targets_B=TARGETS,
        context_assumption_B=base,
        scenarios=scenarios,
        observation=temporal_table(t),
        arithmetic=tests,
        scalar_single_miss=miss(256, 1, 8),
    )


def temporal_table(t):
    # The observed maximum is descriptive. It cannot be used as a guarantee.
    delay = t["random_only"]["all"]["wait_ms"]["high"] / 1000
    return [
        dict(
            seconds=duration,
            conditional_per_arrival=p,
            lag_s=lag,
            fixed_miss_upper=math.exp(-p * max(0, duration - lag)),
            any_interval_upper=min(1.0, 1801 * math.exp(-p * max(0, duration - lag - 1))),
        )
        for lag in (0.0, delay)
        for p in (1.0, 0.5, 0.1)
        for duration in (5, 10, 15, 30, 60)
    ]
