"""Offline sensitivity calculations. No deadline or acceptance policy in the worker.

Use the whole board as the cost of a failed opportunity. Statistical columns
are conditional on a fixed sample size and independent Bernoulli observations.
"""
from math import ceil, exp, expm1, fsum, log, log1p

# Same "yes" categories as live/filler_tables.py. These are potential savings.
REUSABLE = ("allocator_reserve", "allowance", "margin", "pad_rounding")
DEADLINES_NS = (3_000_000, 3_500_000, 4_000_000, 5_000_000)
SHARE = 0.1
ALPHA = 0.05


def exposure_rate(total, reference, share=SHARE, sensitivity=1.0):
    """p target if the probability of a miss is at least sensitivity * excess board fraction."""
    if not (0 < reference < total and 0 < share < 1 and 0 < sensitivity <= 1):
        raise ValueError("invalid exposure assumptions")
    return sensitivity * share * reference / total


def tail(n, k, p):
    """Pr[Binomial(n, p) <= k]. Sum in log space for small counts and large n."""
    if n < 1 or not 0 <= p <= 1:
        raise ValueError("invalid trial count or rate")
    if k < 0:
        return 0.0
    if k >= n or p == 0:
        return 1.0
    if p == 1:
        return 0.0
    terms = [n * log1p(-p)]
    odds = log(p) - log1p(-p)
    for i in range(1, k+1):
        terms.append(terms[-1] + log((n-i+1)/i) + odds)
    return min(1.0, fsum(exp(t) for t in terms))


def upper_rate(n, k, alpha=ALPHA):
    """One-sided Clopper-Pearson upper limit."""
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("invalid counts or significance")
    if k == n:
        return 1.0
    if k == 0:
        return -expm1(log(alpha)/n)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo+hi)/2
        if tail(n, k, p) > alpha:
            lo = p
        else:
            hi = p
    return hi


def zero_miss_size(p, alpha=ALPHA):
    """Smallest fixed sample whose zero-miss upper limit is at most p."""
    if not (0 < p < 1 and 0 < alpha < 1):
        raise ValueError("invalid target or significance")
    return ceil(log(alpha) / log1p(-p))


def count_limit(n, p, alpha=ALPHA):
    """Largest k whose upper limit fits the target, or None if even zero fails."""
    if not (n > 0 and 0 < p < 1 and 0 < alpha < 1):
        raise ValueError("invalid trial count, target or significance")
    lo, hi = -1, n
    while lo+1 < hi:
        mid = (lo+hi)//2
        if tail(n, mid, p) <= alpha:
            lo = mid
        else:
            hi = mid
    return None if lo < 0 else lo


def schedule(challenges):
    """Issue lag and time already overdue at the preceding reply, on the witness clock.

    A scheduled arrival can precede multiple prior closures. The age already
    accrued at the previous closure includes any gap between exchanges.
    Never subtract it from a nonce-to-reply interval.
    """
    last = previous_due = 0
    lag, backlog, elapsed = [], [], []
    for i, c in enumerate(challenges):
        due, issued, received = c["scheduled_ns"], c["time_issue"], c["time_reply"]
        if (c["cid"] != i or c["missed"] or received is None or
                not (previous_due <= due <= issued <= received and last <= issued)):
            raise ValueError("incomplete or inconsistent witness exchange")
        lag.append(issued - due)
        backlog.append(max(0, last - due))
        elapsed.append(received - issued)
        last, previous_due = received, due
    if not elapsed:
        raise ValueError("empty witness sample")
    return dict(issue_lag=lag, backlog=backlog, witness=elapsed)
