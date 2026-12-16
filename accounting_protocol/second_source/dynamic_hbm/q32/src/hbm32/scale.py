"""A balanced live comparison with nested amounts of host-backed KV.

All reported sizes are in MiB. Each tuple names the cut *after* which
the allocation changes. The final tuple returns all pages to local backing.
"""

from collections import Counter
from itertools import pairwise
from random import Random

import numpy as np

from .analysis import resample
from .intervals import at_least
from .paired_clocks import describe, divide, timing
from .service import NS

SIZES = (0, 100, 250, 500, 1024, 2048)
MIB = 1 << 20
LEVELS = tuple(n * MIB for n in SIZES[1:])
WARMUP = 4096
WIDTH = 640
CYCLES = 2
BLOCKS = CYCLES * len(SIZES)
SEED = 184092
WINDOWS = (5, 10, 20)


def order():
    rng = Random(SEED)
    result = []
    for _ in range(CYCLES):
        labels = list(SIZES)
        rng.shuffle(labels)
        rows = [
            [labels[(p + i) % len(SIZES)] for p in (0, 1, 5, 2, 4, 3)] for i in range(len(SIZES))
        ]
        rng.shuffle(rows)
        expected = Counter((a, b) for a in SIZES for b in SIZES if b != a)
        seen = Counter(p for row in rows for p in pairwise(row))
        if seen != expected or any(
            sorted(v) != list(SIZES) for v in [*rows, *zip(*rows, strict=True)]
        ):
            raise ValueError("unbalanced live sizes")
        result.extend(rows)
    return result


def schedule(pilot=False):
    if pilot:
        # Exercise every mapping and one decreasing nonzero transition.
        return list(zip(range(64, 288, 32), (0, 100, 500, 2048, 1024, 250, 0), strict=True))
    values = [v for row in order() for v in row]
    return [(WARMUP + i * WIDTH, v) for i, v in enumerate([*values, 0])]


def repeats(indices):
    """Resample all selected blocks as units, separately within each cycle."""
    selected = np.asarray(indices)
    if (
        selected.ndim != 1
        or not len(selected)
        or len(selected) != len(set(indices))
        or not np.isin(selected, np.arange(BLOCKS)).all()
    ):
        raise ValueError("invalid blocks")
    parts = []
    for cycle in range(CYCLES):
        s = np.flatnonzero(selected // len(SIZES) == cycle)
        if len(s):
            parts.append(s[resample(len(s), seed=58837 + cycle)])
    draws = np.concatenate(parts, axis=1)
    counts = np.zeros_like(draws)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    return counts


def summarize(arms, limits, counts):
    """Use observed mix for the primary fraction and separate ranks for each recipe."""
    n = counts.shape[1]
    result = {}
    samples = {}
    for size in SIZES:
        group = arms[size]
        if len(group) != n or any(not set(obs) <= set(limits) for obs in group):
            raise ValueError("incomplete or unknown block")
        total = np.zeros(n, dtype=np.int64)
        late = np.zeros(n, dtype=np.int64)
        timing_by_cell = {}
        for label, limit in limits.items():
            local = [g.get(label, []) for g in arms[0]]
            mixed = [g.get(label, []) for g in group]
            target = limit["deadline_ns"]
            hits = np.asarray([sum(t > target for t in obs) for obs in mixed])
            volumes = np.asarray([len(g) for g in mixed])
            total += volumes
            late += hits
            counts_by_name = dict(n=int(volumes.sum()), late=int(hits.sum()))
            if size:
                comparison, _ = timing(local, mixed, target, counts)
                counts_by_name["comparison"] = comparison
            timing_by_cell[label] = counts_by_name
        if not total.sum():
            raise ValueError("unobserved placement")
        rate = float(late.sum() / total.sum())
        sample = divide(counts @ late, counts @ total)
        samples[size] = sample
        result[str(size)] = dict(
            n=int(total.sum()),
            late=int(late.sum()),
            blocks_measured=int((total != 0).sum()),
            fraction=rate,
            cells=timing_by_cell,
        )
        result[str(size)]["excess"] = describe(rate - result["0"]["fraction"], sample - samples[0])
    return result


def intervals(blocks, seconds):
    """Equal weight for each eligible block, then uniform over stable start times."""
    duration = seconds * NS
    ok = [
        i
        for i, block in enumerate(blocks)
        if all(block[n]["end"] - block[n]["start"] > duration for n in SIZES)
    ]
    if not ok:
        return dict(blocks=0)
    weights = repeats(ok)
    data = {}
    ref = {}
    for n in SIZES:
        rows = [blocks[i][n] for i in ok]
        stats = {}
        for name, key, required in (
            ("question", "eligible", 1),
            ("late", "late", 1),
            ("twice", "late", 2),
        ):
            v = np.asarray(
                [at_least((r["start"], r["end"]), r[key], duration, required) for r in rows]
            )
            if n == 0:
                ref[name] = v
            change = v - ref[name]
            stats[name] = dict(
                mean=float(v.mean()),
                excess=describe(change.mean(), weights @ change / len(ok)),
            )
        data[str(n)] = stats
    return dict(blocks=len(ok), by_mib=data)


def matched_times(observations, weights):
    """Ratio of total times at corresponding cuts, normalized by local intervals."""
    result = {}
    for n in SIZES:
        a, b = np.asarray(observations[n], dtype=float).T
        if len(a) != weights.shape[1] or np.any(a <= 0) or np.any(b <= 0):
            raise ValueError("unusable matched times")
        mean = a.sum() / b.sum()
        ratios = (weights @ a) / (weights @ b)
        if n == 0:
            baseline, ref = mean, ratios
        result[str(n)] = dict(
            service_s=float(a.sum() / NS),
            reference_s=float(b.sum() / NS),
            relative_change=describe(mean / baseline - 1, ratios / ref - 1),
        )
    return result
