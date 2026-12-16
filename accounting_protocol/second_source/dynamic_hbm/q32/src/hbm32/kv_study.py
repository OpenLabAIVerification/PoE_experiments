"""Predeclared KV placement schedule, plus compact statistics for paired blocks."""

from random import Random

STEPS = 1024
PAIRS = 20
BYTES = 500 << 20
BLOCKS = 7968
KV_BYTES = BLOCKS * 16 * 262144
SEED = 987123


def phases(pilot=False):
    """Apply a new condition after the designated cut has been answered."""
    if pilot:
        return [(64, "host"), (192, "local")]
    orders = ["host"] * (PAIRS // 2) + ["local"] * (PAIRS // 2)
    Random(SEED).shuffle(orders)
    plan = []
    for i, first in enumerate(orders):
        for j, where in enumerate([first, "local" if first == "host" else "host"]):
            plan.append(((1 + 2 * i + j) * STEPS, where))
    plan.append(((1 + 2 * PAIRS) * STEPS, "local"))
    return plan
