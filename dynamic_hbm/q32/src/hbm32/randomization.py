"""Exact balanced-pair assignment tails for aggregate late rates and ranks."""

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np


@lru_cache(maxsize=2)
def allocations(n):
    if not 2 <= n <= 20 or n % 2:
        raise ValueError("need an even number of pairs between 2 and 20")
    k = n // 2
    m = comb(n, k)
    # A one selects the first interval as the host condition.
    indices = np.fromiter(
        (i for group in combinations(range(n), k) for i in group), dtype=np.int16, count=m * k
    ).reshape(m, k)
    choice = np.zeros((m, n), dtype=np.int8)
    np.put_along_axis(choice, indices, 1, axis=1)
    choice.flags.writeable = False
    return choice


def compare_assignments(pairs, key, deadline):
    n = len(pairs)
    choice = allocations(n)
    actual = np.asarray([p["first"] == "host" for p in pairs])
    if actual.sum() * 2 != n:
        raise ValueError("unbalanced assignment")
    rows = []
    for p, first in zip(pairs, actual, strict=True):
        if p["first"] not in ("host", "local"):
            raise ValueError("unknown placement")
        tags = ("host", "local") if first else ("local", "host")
        rows.extend(np.asarray(p[k]["times"].get(key, []), dtype=np.int64) for k in tags)
    ordered = np.sort(np.concatenate(rows))
    count = len(ordered)
    if not 2 <= count <= 40000:
        raise ValueError("too few samples or unsafe integer products")

    def interval(x):
        # Double average rank, with ranks starting at 1.
        rank2 = (
            np.searchsorted(ordered, x, side="left") + np.searchsorted(ordered, x, side="right") + 1
        )
        return len(x), np.count_nonzero(x > deadline), rank2.sum()

    a = np.asarray([interval(x) for x in rows], dtype=np.int64).reshape(n, 2, 3)
    difference = a[:, 0] - a[:, 1]
    second = a[:, 1].sum(axis=0)
    actual_totals = actual @ difference + second
    candidates = choice @ difference + second
    target = np.vstack([actual_totals, candidates])
    size, late, rank2 = target.T
    valid = (size > 0) & (size < count)
    if not valid[0]:
        raise ValueError("empty observed arm")
    denom = size * (count - size)

    # Use integer cross-multiplication. Some permutations of small examples
    # can have an empty arm. Condition on positive arm sizes in that case.
    def tail(x):
        at_least = np.abs(x) * denom[0] >= abs(x[0]) * denom
        return int((at_least & valid)[1:].sum()) / int(valid[1:].sum())

    excess = late * count - size * np.count_nonzero(ordered > deadline)
    centered_rank2 = rank2 - size * (count + 1)
    return dict(
        assignments=len(choice),
        eligible=int(valid[1:].sum()),
        delta=float(excess[0] / denom[0]),
        auc=float(0.5 + centered_rank2[0] / (2 * denom[0])),
        p_late=tail(excess),
        p_rank=tail(centered_rank2),
    )


def assignment_family(pairs, limits, labels):
    out = {}
    pending = []
    for label in labels:
        key = label + "/witness"
        data = compare_assignments(pairs, key, limits[key]["deadline_ns"])
        out[key] = data
        pending.extend((data[k], key, k) for k in ("p_late", "p_rank"))
    bound = 0.0
    for i, (p, key, metric) in enumerate(sorted(pending)):
        bound = max(bound, min(1.0, p * (len(pending) - i)))
        out[key][metric + "_holm"] = bound
    return out
