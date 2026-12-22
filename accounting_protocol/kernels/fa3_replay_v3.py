"""Repeat only unfinished FA3 query groups during eager prefill (standalone V3 copy)."""
from __future__ import annotations

import numpy as np

MAX_GROUPS = 799
TILES = 128
WORDS = 131
STRIDE = 132


def active(parts):
    q = np.fromiter((p[1] for p in parts), dtype=np.int32, count=len(parts))
    if not 0 < len(q) <= MAX_GROUPS or q.min() < 1 or q.max() > 256:
        raise ValueError("unsupported FA3 group")
    return 8 * ((q + 15) // 16)


def unfinished(status, counts, pending):
    if status.shape != (len(counts), STRIDE) or status.dtype != np.int32:
        raise ValueError("wrong FA3 work layout")
    if not np.array_equal(status[:, TILES], counts) or status[:, TILES + 2].any():
        raise RuntimeError("FA3 relay timed out or producers did not finish")
    if not np.any(status[:, :TILES] < 0):
        return []
    return [i for i in pending if (status[i, :counts[i]] < 0).any()]


def run(counts, submit, read):
    pending = range(len(counts))
    passes = groups = 0
    while pending:
        for i in pending:
            submit(i, i + 1 if not passes else len(counts))
        groups += len(pending)
        passes += 1
        pending = unfinished(read(), counts, pending)
    return passes, groups
