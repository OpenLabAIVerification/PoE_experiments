"""Finite-population *intersection* probabilities for persistent discrepancies.

Intersection is necessary for detection by readback. It is not sufficient if
the responder can reconstruct an answer or substitute the memory being read.
"""

from __future__ import annotations

import math


def log_miss(capacity: int, changed: int, samples: int) -> float:
    """log(C(N-d,k)/C(N,k)), without replacement within one snapshot."""
    if any(type(x) is not int for x in (capacity, changed, samples)):
        raise ValueError("integer counts only")
    if capacity < 1 or not 0 <= changed <= capacity or not 0 <= samples <= capacity:
        raise ValueError("invalid population or sample sizes")
    if samples + changed > capacity:
        return -math.inf
    small, large = sorted((changed, samples))
    return math.fsum(math.log1p(-large / (capacity - j)) for j in range(small))


def intersect(capacity: int, changed: int, samples: int, opportunities: int = 1) -> float:
    """Probability of at least one intersection over independent eligible probes."""
    if type(opportunities) is not int or opportunities < 0:
        raise ValueError("opportunities must be a nonnegative integer")
    lp = log_miss(capacity, changed, samples)
    if opportunities == 0:
        return 0.0
    return -math.expm1(opportunities * lp)


def block_intersection_range(capacity: int, changed: int, opportunities: int = 1, size: int = 16):
    """Extrema for one uniform whole block per independent observation."""
    if type(size) is not int or size < 1:
        raise ValueError("positive block size required")
    log_miss(capacity, changed, 0)
    if capacity % size:
        raise ValueError("whole blocks must partition the population")
    blocks = capacity // size
    smallest = (changed + size - 1) // size
    largest = min(changed, blocks)
    return (
        intersect(blocks, smallest, 1, opportunities),
        intersect(blocks, largest, 1, opportunities),
    )


def probes_for(capacity: int, changed: int, samples: int, target: float = 0.95):
    if not 0 < target < 1:
        raise ValueError("target must be strictly between zero and one")
    lp = log_miss(capacity, changed, samples)
    if lp == 0:
        return None
    if lp == -math.inf:
        return 1
    # Round-off near an exact integer power should not add an extra probe.
    estimate = max(1, math.ceil(math.log1p(-target) / lp))
    if estimate > 1 and intersect(capacity, changed, samples, estimate - 1) >= target:
        return estimate - 1
    return estimate


def table(capacity: int, samples: int, opportunities: int):
    rows = []
    for changed in [1, 16, 128, 512, 2048, 8192]:
        if changed > capacity:
            continue
        rows.append(
            dict(
                changed=changed,
                one=intersect(capacity, changed, samples),
                window=intersect(capacity, changed, samples, opportunities),
                probes_95=probes_for(capacity, changed, samples),
                probes_99=probes_for(capacity, changed, samples, 0.99),
            )
        )
    return dict(capacity=capacity, samples=samples, opportunities=opportunities, rows=rows)


def empirical_exposure(capacity, clock, window, probes):
    """Exact mean coverage of a fixed slot over a finite experiment.

    Pick one start uniformly from ticks 1 through clock-window+1, and one
    slot uniformly from the pool. At each tick in [start,start+window) a
    probe sees a set of slots or the full pool (None). The sets are those
    actually drawn. No independence or repeat-free assumption is needed.
    """
    if any(type(n) is not int for n in (capacity, clock, window)) or not (
        capacity > 0 and 1 <= window <= clock
    ):
        raise ValueError("invalid experiment dimensions")
    starts = clock - window + 1
    changes = []
    for tick, selection in probes:
        if type(tick) is not int or not 1 <= tick <= clock:
            raise ValueError("probe outside the clock")
        slots = tuple(selection) if selection is not None else None
        if slots is not None and (
            len(set(slots)) != len(slots)
            or any(type(s) is not int or not 0 <= s < capacity for s in slots)
        ):
            raise ValueError("invalid selection")
        # A probe at tick t belongs to precisely these windows.
        changes.append((max(tick - window + 1, 1), 1, slots))
        changes.append((min(tick, starts) + 1, -1, slots))
    counts = {}
    previous = 1
    sparse = combined = bulk = bulk_count = 0
    for boundary, direction, slots in sorted(changes, key=lambda x: x[0]):
        elapsed = boundary - previous
        sparse += elapsed * len(counts)
        combined += elapsed * (capacity if bulk_count else len(counts))
        bulk += elapsed if bulk_count else 0
        if slots is None:
            bulk_count += direction
        else:
            for slot in slots:
                count = counts.get(slot, 0) + direction
                if count:
                    counts[slot] = count
                else:
                    del counts[slot]
        previous = boundary
    if counts or bulk_count:
        raise ValueError("unfinished exposure calculation")
    return dict(
        duration=window,
        starts=starts,
        sparse=sparse / (capacity * starts),
        bulk=bulk / starts,
        combined=combined / (capacity * starts),
    )
