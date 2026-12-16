"""Time-integrated occupancy bounds using the witness clock alone."""

from itertools import pairwise


def occupancy_bounds(capacity, states, probes, window_us=1_800_000_000):
    """Bound each fraction when the timing of unobserved steps is unknown.

    states[i-1] gives (live, stale) at step i.  Assume the state named by a
    probe is current when that nonce is issued, steps advance in order, and
    the settled-state convention holds between consecutive changes. Either
    end state and any intervening state can occupy a whole interval in the
    limit. Compute bounds for their sum separately from its two components.
    """
    if type(capacity) is not int or capacity < 1 or type(window_us) is not int or window_us < 1:
        raise ValueError("positive capacity and window required")
    for live, stale in states:
        if (
            type(live) is not int
            or type(stale) is not int
            or min(live, stale) < 0
            or live + stale > capacity
        ):
            raise ValueError("invalid state")
    if len(probes) < 2:
        raise ValueError("need two witness times")
    ticks = [(q["step"], q["issued_us"]) for q in probes]
    for step, tick in ticks:
        if (
            type(step) is not int
            or type(tick) is not int
            or not 1 <= step <= len(states)
            or tick < 0
        ):
            raise ValueError("invalid witness time or step")
    if any(a >= b or s >= t for (a, s), (b, t) in pairwise(ticks)):
        raise ValueError("witness records are not strictly ordered")
    first, start = ticks[0]
    end = min(start + window_us, ticks[-1][1])
    groups = ("active", "stale", "fill", "active_plus_stale")
    low, high = [0] * len(groups), [0] * len(groups)
    count = widest = 0
    for (a, s), (b, t) in pairwise(ticks):
        dt = min(t, end) - s
        count += 1
        widest = max(widest, dt)
        candidates = [
            (live, stale, capacity - live - stale, live + stale)
            for live, stale in states[a - 1 : b]
        ]
        for i, series in enumerate(zip(*candidates, strict=True)):
            low[i] += dt * min(series)
            high[i] += dt * max(series)
        if t >= end:
            break
    total = capacity * (end - start)
    return dict(
        slots=capacity,
        start_step=first,
        final_bracketing_step=ticks[count][0],
        duration_us=end - start,
        intervals=count,
        max_interval_us=widest,
        fractions={
            name: dict(low=low[i] / total, high=high[i] / total) for i, name in enumerate(groups)
        },
    )
