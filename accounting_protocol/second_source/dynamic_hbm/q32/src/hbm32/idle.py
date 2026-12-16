"""Time for which the same KV blocks remain unbound to any request."""

from collections import Counter
from dataclasses import dataclass

ROW = 1 << 18
BLOCK = ROW * 16


@dataclass
class Unassigned:
    """Track complete groups. Times may be clamped to the reporting horizon."""

    blocks: int
    group: int

    def __post_init__(self):
        if self.group <= 0 or self.blocks <= 0 or self.blocks % self.group:
            raise ValueError("invalid group size")
        self.starts = [0] * (self.blocks // self.group)
        self.counts = [0] * len(self.starts)
        self.spans = Counter()
        self.until = 0

    def update(self, end, released, assigned):
        if end < self.until:
            raise ValueError("time reversal")
        change = Counter(k // self.group for k in assigned)
        change.subtract(k // self.group for k in released)
        for k, delta in change.items():
            if k < 0 or k >= len(self.starts):
                raise ValueError("group outside arena")
            before = self.counts[k]
            now = before + delta
            if not 0 <= now <= self.group:
                raise ValueError("bad group occupancy")
            if before and not now:
                self.starts[k] = end
            elif not before and now and self.until > self.starts[k]:
                self.spans[self.starts[k], self.until] += 1
            self.counts[k] = now
        self.until = end

    def intervals(self):
        periods = self.spans.copy()
        for start, n in zip(self.starts, self.counts, strict=True):
            if not n and start < self.until:
                periods[start, self.until] += 1
        return periods


def time_distribution(periods, first, last, width):
    """Integer time at each simultaneous count, for all possible window starts."""
    if first < 0 or width < 0 or width >= last - first:
        raise ValueError("require a nonempty interval of starts")
    delta = Counter({last - width: 0})
    for (a, b), multiplicity in periods.items():
        if not 0 <= a < b or multiplicity < 1:
            raise ValueError("invalid unassigned interval")
        lo = max(a, first)
        hi = min(b, last) - width
        if lo < hi:
            delta[lo] += multiplicity
            delta[hi] -= multiplicity
    time = Counter()
    prev, current = first, 0
    for t, d in sorted(delta.items()):
        if t > prev:
            time[current] += t - prev
        current += d
        prev = t
    if current or sum(time.values()) != last - first - width or min(time) < 0:
        raise ValueError("invalid time integral")
    return time


def summarize(times, group):
    duration = sum(times.values())
    size = BLOCK * group
    total = sum(dt * n for n, dt in times.items())

    def p(value):
        s = 0
        for n in sorted(times):
            s += times[n]
            if s * 100 >= duration * value:
                return n * size
        raise ValueError("empty distribution")

    return dict(
        eligible_ns=duration,
        mean_B=total * size / duration,
        min_B=min(times) * size,
        p05_B=p(5),
        median_B=p(50),
        p95_B=p(95),
        max_B=max(times) * size,
        at_least_500_mib=sum(dt for n, dt in times.items() if n * size >= 500 << 20) / duration,
    )
