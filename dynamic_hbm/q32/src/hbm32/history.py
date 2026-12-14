"""Private, bounded record of written row digests referenced by the directory."""

import struct
from collections import OrderedDict

import numpy as np
from blake3 import blake3

from kvproof.challenges.paths import Tree
from kvproof.ledger import derive

from .proving import opening
from .spot import HISTORY_KEY, SPAN
from .state import ENTRY, fixed


class Recent:
    """At most SPAN write batches, without past tensors. One record per step."""

    def __init__(self):
        self.rows = OrderedDict()
        self.head = 0
        self.bytes = 0
        self.max_bytes = 0

    def append(self, step, prior, root, batch, aux):
        if (
            step != self.head + 1
            or batch.dtype != ENTRY
            or len(batch) % 16
            or not 16 <= len(batch) <= 128
            or any(len(v) != 32 for v in (prior, root, aux))
        ):
            raise ValueError("unrecognized historical write batch")
        if len(self.rows) == SPAN:
            _, old = self.rows.popitem(last=False)
            self.bytes -= 96 + len(old[2])
        self.rows[step] = (prior + root, aux, batch.tobytes())
        self.head = step
        self.bytes += batch.nbytes + 96
        self.max_bytes = max(self.bytes, self.max_bytes)

    def witness(self, state, locations):
        if self.head != state.step or len(locations) != 2:
            raise ValueError("history not aligned")
        raw = bytes((SPAN - len(self.rows)) * 64) + b"".join(v[0] for v in self.rows.values())
        root = blake3(raw, key=HISTORY_KEY).digest()
        history = Tree(raw, HISTORY_KEY, root)
        key = derive("q32/v1/entries", state.blind)
        parts = []
        for _, slot, _ in locations:
            row = state.table[slot]
            step = int(row["step"])
            if step not in self.rows or not step:
                raise ValueError("no retained source for this sample")
            i = SPAN - 1 - (state.step - step)
            pair, aux, entries = self.rows[step]
            data = np.frombuffer(entries, dtype=ENTRY)
            indexes = np.flatnonzero(data["slot"] == slot)
            if (
                len(indexes) != 1
                or data[indexes[0]].tobytes() != row.tobytes()
                or raw[64 * i : 64 * (i + 1)] != pair
            ):
                raise ValueError("missing, repeated or changed origin")
            pos = int(indexes[0])
            digest = blake3(entries, key=key).digest()
            if fixed("step", pair[:32], digest, aux, state.blind) != pair[32:]:
                raise ValueError("the earlier batch disagrees with the settled commitment")
            n = len(entries) // 1024
            path = (
                opening(Tree(entries, key, digest), pos // 16, 3)
                if n > 1
                else entries + bytes(3 * 32)
            )
            parts.extend([opening(history, i // 16, 8), aux, struct.pack("<II", n, pos), path])
        witness = b"".join(parts)
        if len(witness) != 4880:
            raise ValueError("wrong proof size")
        return root, witness
