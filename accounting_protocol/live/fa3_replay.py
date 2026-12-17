"""Repeat only unfinished query groups, using the existing one-wave entry point.

The whole layer's KV is already visible at every gate. O and LSE are private.
The host reads a compact status array once per wave, before any projection
can consume O. Only eager prefill has such a host decision point.
"""
import numpy as np

MAX_GROUPS = 799
TILES = 128
WORDS = 131
STRIDE = 132  # align each work pointer on a 16-byte boundary


def active(parts):
    q = np.fromiter((p[1] for p in parts), dtype=np.int32, count=len(parts))
    if not 0 < len(q) <= MAX_GROUPS or q.min() < 1 or q.max() > 256:
        raise ValueError("unsupported FA3 group")
    return 8*((q+15)//16)


def unfinished(status, counts, pending):
    # The kernel owns only the prefix belonging to this group's tiles. Words
    # beyond that can hold stale negative cursors from an earlier batch.
    if status.shape != (len(counts), STRIDE) or status.dtype != np.int32:
        raise ValueError("wrong FA3 work layout")
    if not np.array_equal(status[:, TILES], counts) or status[:, TILES+2].any():
        raise RuntimeError("FA3 relay timed out or producers did not finish")
    if not np.any(status[:, :TILES] < 0):
        return []
    return [i for i in pending if (status[i, :counts[i]] < 0).any()]


def run(counts, submit, read):
    pending = range(len(counts))
    passes = groups = 0
    while pending:
        for i in pending:
            # Keep the gate number nondecreasing. All additional checks see
            # the same entire layer KV and the same precommit metadata.
            submit(i, i+1 if not passes else len(counts))
        groups += len(pending)
        passes += 1
        pending = unfinished(read(), counts, pending)
    return passes, groups
