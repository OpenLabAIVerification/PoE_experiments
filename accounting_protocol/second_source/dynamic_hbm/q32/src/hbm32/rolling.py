"""Private accounting restarts. A checkpoint binds hashes and ownership, never raw KV."""

import msgspec
import numpy as np

from .state import ENTRY, ZERO, Session


def serialize(state):
    if state.step % state.meta["window"]:
        raise ValueError("not a restart boundary")
    return msgspec.msgpack.encode(
        [state.previous, state.context(), memoryview(state.table).cast("B")]
    )


def resume(blob, meta, blind, requests, at, record):
    """The verifier supplies the expected step and trusted witness log."""
    previous, (step, active), raw = msgspec.msgpack.decode(blob)
    if (
        type(step) is not int
        or step != at
        or not isinstance(previous, bytes)
        or len(previous) != 32
    ):
        raise ValueError("unexpected checkpoint position")
    if not at and previous != ZERO:
        raise ValueError("invalid initial step")
    if not isinstance(raw, bytes) or len(raw) != meta["image"]["slots"] * ENTRY.itemsize:
        raise ValueError("incorrect checkpoint geometry")
    state = Session(
        meta,
        blind,
        requests,
        np.frombuffer(raw, ENTRY).copy(),
        previous=previous,
        step=step,
        active=active,
    )
    record.check(at, previous if at else state.setup, state.root)
    if serialize(state) != blob:
        raise ValueError("noncanonical or duplicate checkpoint state")
    return state


def sizes(batches):
    """Cost of sealed input for one working window or a one-window retirement lag.

    Two windows need only the earlier anchor when the intervening journal
    remains available, since its closing state authenticates the next start.
    """
    if not batches:
        raise ValueError("empty history")
    totals = []
    for lag in (0, 1, 3, 7, 31):
        high = rows = 0
        for i, b in enumerate(batches):
            first = max(0, i - lag)
            retained = batches[first]["anchor"] + sum(x["journal"] for x in batches[first : i + 1])
            high = max(high, retained)
            rows = max(rows, b["end"] - batches[first]["start"])
        totals.append(dict(windows=lag + 1, steps=rows, peak_bytes=high))
    return totals


def preservation(slots, k, successors):
    """Bytes to shadow for one unanswered draw after the paused step resumes.

    slots are the writes of the interrupted step, whose prefix has already
    executed. successive complete steps may touch those slots again. Save
    each at-risk layer of the original snapshot at most once.
    """
    current = set(slots)
    if not 0 <= k <= 64 or len(current) != len(slots):
        raise ValueError("ambiguous paused step")
    future = set()
    for batch in successors:
        future.update(batch)
    return 4096 * (64 * len(future) + (64 - k) * len(current - future))
