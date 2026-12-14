"""Descriptive analysis helpers. None of the probabilities certify a prover."""

import math
from statistics import NormalDist

import numpy as np


def rank(x, p=0.99):
    if not 0 < p <= 1 or len(x) == 0:
        raise ValueError("invalid nearest-rank quantile")
    return sorted(x)[math.ceil(len(x) * p) - 1]


def desc(x, scale=1):
    values = np.asarray(x, dtype=float) / scale
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid data")
    return dict(
        n=len(values),
        low=float(np.min(values)),
        p05=rank(values, 0.05),
        median=float(np.median(values)),
        p95=rank(values, 0.95),
        p99=rank(values),
        high=float(np.max(values)),
        mean=float(np.mean(values)),
    )


def wilson(k, n, confidence=0.95):
    if not 0 <= k <= n or n < 1:
        raise ValueError("invalid counts")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = k / n
    scale = 1 + z * z / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (mid - half) / scale), min(1.0, (mid + half) / scale)]


def auc(x, reference):
    y = np.sort(reference)
    return float(
        (np.searchsorted(y, x, side="left") + np.searchsorted(y, x, side="right")).mean()
        / (2 * len(y))
    )


def resample(k, reps=20000, seed=575256):
    return np.random.default_rng(seed).integers(0, k, (reps, k))


def bounds(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def score(blocks, baseline, limit):
    x = np.asarray(blocks)
    ref = np.asarray(baseline)
    if x.ndim != 2 or ref.ndim != 2 or len(x) != len(ref):
        raise ValueError("block design")
    late = x > limit
    m = late.mean(axis=1)
    k, n = int(late.sum()), int(late.size)
    picks = resample(len(x))
    med = np.median(x, axis=1) - np.median(ref, axis=1)
    delay = med / 1e6
    block_auc = [auc(u, v) for u, v in zip(x, ref, strict=True)]
    return dict(
        n=n,
        late=k,
        fraction=k / n,
        wilson95=wilson(k, n),
        cluster95=bounds(m[picks].mean(axis=1)),
        range=[float(np.min(m)), float(np.max(m))],
        auc=auc(x.ravel(), ref.ravel()),
        paired_auc=float(np.mean(block_auc)),
        block_delay_ms=desc(delay),
        paired_delay_mean95_ms=bounds(delay[picks].mean(axis=1)),
        slower_blocks=int((med > 0).sum()),
        blocks=len(x),
        time_ms=desc(x.ravel(), 1e6),
    )


def binomial_tail(n, q, k):
    """Pr[X >= k]. Used only for labeled independent-trial illustrations."""
    if not (0 <= q <= 1 and n >= 0):
        raise ValueError("bad binomial")
    if k <= 0:
        return 1.0
    if n < k or q == 0:
        return 0.0
    if q == 1:
        return 1.0
    base = math.lgamma(n + 1)
    p = math.log(q)
    r = math.log1p(-q)

    def mass(i):
        return math.exp(base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * p + (n - i) * r)

    if k <= n * q:
        return max(0.0, 1.0 - math.fsum(map(mass, range(k))))
    return min(1.0, math.fsum(map(mass, range(k, n + 1))))


def count_threshold(n, p0=0.01, alpha=0.01):
    lo, hi = 0, n + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if binomial_tail(n, p0, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi
