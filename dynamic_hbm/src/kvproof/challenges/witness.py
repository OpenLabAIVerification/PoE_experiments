"""Local witness state machine. Issues/verifies protocol order, never sees the private index."""

import secrets
from time import perf_counter_ns

from .history import Receipt
from .spec import Recipe


class Witness:
    """One outstanding challenge. The keeper must enforce liveness externally."""

    def __init__(self, slots):
        Recipe("bulk").payload(slots)
        self.slots = slots
        self.sequence = 0
        self.pending = self.current = None
        self.receipts = []
        self.failed = False

    def commit(self, step, checkpoint):
        if (
            self.failed
            or self.pending is not None
            or type(step) is not int
            or step != self.sequence + 1
        ):
            raise ValueError("late, skipped or premature checkpoint")
        if type(checkpoint) is not bytes or len(checkpoint) != 32:
            raise ValueError("invalid commitment")
        self.sequence, self.current = step, checkpoint

    def issue(self, recipe):
        if self.failed or self.current is None or self.pending is not None:
            raise ValueError("need a checkpoint and no outstanding challenge")
        if type(recipe) is not Recipe:
            raise TypeError("expected an immutable challenge recipe")
        recipe.payload(self.slots)
        nonce = secrets.token_bytes(32)
        self.pending = (self.current, recipe, nonce, perf_counter_ns())
        return nonce

    def accept(self, digest, *, deadline_ns=None):
        now = perf_counter_ns()
        if self.failed or self.pending is None:
            raise ValueError("no open challenge")
        checkpoint, recipe, nonce, sent = self.pending
        if (
            type(digest) is not bytes
            or len(digest) != 32
            or (
                deadline_ns is not None
                and (type(deadline_ns) is not int or now - sent > deadline_ns)
            )
        ):
            self.failed = True
            raise ValueError("invalid or late reply")
        receipt = Receipt(checkpoint, self.slots, recipe, nonce, digest)
        self.receipts.append((receipt, now - sent))
        self.pending = None
        return receipt

    def finish(self):
        if self.failed or self.pending is not None:
            raise ValueError("missing or failed challenge")
        return tuple(self.receipts)
