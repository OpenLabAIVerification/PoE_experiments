"""Diagnostic commitment while an ordered, single-stream KV update is in progress.

The previous directory remains canonical beyond the completed layer prefix.
Restriction for this prototype: no simultaneous clearing, restoring or DMA.
"""

from dataclasses import dataclass
from functools import cached_property
from struct import pack

import numpy as np
from blake3 import blake3

from ..ledger import derive
from .history import Index, Packet
from .paths import Tree


@dataclass(frozen=True)
class Frontier(Index):
    step: int
    cut: int
    locations: bytes
    prefix_digest: bytes

    @classmethod
    def from_prefix(cls, previous, step, cut, slots, prefix):
        n = len(previous.entries)
        if (
            type(previous) is not Index
            or type(step) is not int
            or not 1 <= step < 2**32
            or type(cut) is not int
            or not 1 <= cut < 36
            or not slots
            or len(set(slots)) != len(slots)
            or any(type(i) is not int or not 0 <= i < n for i in slots)
            or len(prefix) != len(slots) * cut * 4096
            or np.any(previous.entries["meta"][:, 1] >= step)
        ):
            raise ValueError("invalid in-flight frontier")
        return cls(
            previous.log,
            previous.key,
            previous.blind,
            previous.data,
            step,
            cut,
            np.asarray(slots, "<u4").tobytes(),
            blake3(prefix, key=previous.key).digest(),
        )

    @cached_property
    def checkpoint(self):
        old = Index(self.log, self.key, self.blind, self.data)
        return derive(
            "arena/v1/frontier",
            old.checkpoint,
            pack("<II", self.step, self.cut),
            self.locations,
            self.prefix_digest,
            self.blind,
        )

    @cached_property
    def relative(self):
        slots = np.frombuffer(self.locations, "<u4")
        rel = np.full(len(self.entries), -1, np.int32)
        rel[slots] = np.arange(len(slots))
        return rel

    def coordinates(self, layer, slot):
        step, offset = super().coordinates(layer, slot)
        loc = self.relative[slot]
        changed = (loc >= 0) & (layer < self.cut)
        step[changed] = self.step
        offset[changed] = loc[changed] * self.cut * 4 + layer[changed] * 4
        return step, offset

    def source(self, step, slot):
        if step == self.step:
            return len(self.locations) * self.cut, self.prefix_digest
        return super().source(step, slot)

    def packet(self, history, receipt, route, prefix):
        tree = Tree(prefix, self.key, self.prefix_digest)
        src = {}
        for step, _, ids, _, _, _ in self.plan(receipt, route):
            src[step] = (tree if step == self.step else history.tree(step)).open(ids)
        return Packet(route, src)
