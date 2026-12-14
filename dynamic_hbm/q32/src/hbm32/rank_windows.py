"""Descriptive timing flags with exact time weighting and no independent-probe model."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from math import copysign, lcm, sqrt


class Reference:
    """Centered midranks on a common integer scale so entries and exits cancel."""

    def __init__(self, times):
        if not times or not all(times.values()):
            raise ValueError("need a local sample for each recipe")
        self.v = {key: sorted(t) for key, t in times.items()}
        self.scale = 2 * lcm(*(len(t) for t in self.v.values()))

    def weight(self, label, value):
        t = self.v[label]
        x = bisect_left(t, value) + bisect_right(t, value) - len(t)
        return x * (self.scale // (2 * len(t)))


def decoded_score(key):
    """The stored value is signed squared score for exact comparisons and ties."""
    return copysign(sqrt(abs(key)), key)


def distribution(bounds, seconds_ns, reference, observations):
    """Return duration by score for starts that keep the whole window in bounds."""
    start, stop = bounds
    last = stop - seconds_ns
    if not start < last or seconds_ns <= 0:
        raise ValueError("duration must allow a nonempty interval of starts")
    changes = defaultdict(list)
    for scheduled, issued, done, label in observations:
        if not scheduled <= issued <= done:
            raise ValueError("reversed timestamps")
        lo = max(start, done - seconds_ns)
        hi = min(last, scheduled)
        if lo < hi:
            weight = reference.weight(label, done - issued)
            changes[lo].append((1, weight))
            changes[hi].append((-1, -weight))
    changes[last]
    result = Counter()
    count = total = 0
    prev = start
    for t, updates in sorted(changes.items()):
        if t > prev:
            key = Fraction(total * abs(total), max(1, count) * reference.scale**2)
            result[key] += t - prev
        for sign, value in updates:
            count += sign
            total += value
        if count < 0 or (not count and total):
            raise ValueError("incoherent interval")
        prev = t
    if count or total or sum(result.values()) != last - start:
        raise ValueError("incomplete coverage")
    return result


def percentile99(weights):
    """Nearest weighted rank at 99% of eligible duration."""
    total = sum(weights.values())
    if not total or min(weights.values()) <= 0:
        raise ValueError("empty or negative measure")
    acc = 0
    for key in sorted(weights):
        acc += weights[key]
        if acc * 100 >= 99 * total:
            return key
    raise AssertionError("invalid weighted CDF")


def flagged(weights, limit):
    return sum(v for k, v in weights.items() if k > limit) / sum(weights.values())


def separation(host, local):
    """Probability that host score is larger, splitting exact ties equally."""
    lower = units = 0
    for k in sorted(host.keys() | local.keys()):
        units += host.get(k, 0) * (2 * lower + local.get(k, 0))
        lower += local.get(k, 0)
    return units / (2 * sum(host.values()) * lower)
