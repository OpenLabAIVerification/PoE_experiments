"""One-time initialization and optional last-release refill for a nonsharing pool."""

import torch

from .kvfill import KVFiller
from .ledger import derive, start


class Padding:
    def __init__(self, layers, manifest, corpus=None):
        config = manifest["config"]
        self.policy = manifest["padding"]
        if self.policy not in ("start", "reset", "tails"):
            raise ValueError("unrecognized padding policy")
        if self.policy == "reset" and (config["prefix"] or config.get("offload_gib")):
            raise ValueError("reset requires prefix reuse and offload to be disabled")
        if self.policy == "tails" and config.get("offload_gib"):
            raise ValueError("tail refill does not support connector reservations")
        self.key = derive("initial padding", start(manifest))
        self.corpus = corpus
        if corpus is None:
            if manifest.get("fill") == "host":
                raise ValueError("missing private filler reference")
            self.filler = KVFiller(layers, self.key)
        else:
            from .hostfill import HostFiller

            if manifest.get("fill") != "host" or manifest["corpus_hash"] != corpus.digest:
                raise ValueError("incorrect host filler")
            self.filler = HostFiller(layers, corpus)
        self.flag = torch.zeros((), device="cuda", dtype=torch.int32)
        self.blocks = manifest["header"]["blocks"]
        self.tables, self.ends = {}, {}
        self.cleared = self.calls = 0

    def close(self):
        if self.corpus is not None:
            self.filler.close()

    def initialize(self):
        self.filler.fill(torch.arange(self.blocks, device="cuda", dtype=torch.long))

    def record_writes(self, writes):
        if self.policy == "tails":
            for rid, pos, count in writes:
                self.ends[rid] = pos + count

    def advance(self, release, bind):
        """Clear vacated blocks before any part of the next forward executes."""
        if self.policy == "start":
            return []
        cleared = []
        for rid in release:
            pages = self.tables.pop(rid)
            if self.policy == "tails":
                end = self.ends.pop(rid, 0)
                # Full completed pages may be shared or reused even after
                # release. Partial pages in this profile are always private.
                if end % 16:
                    cleared.append(pages[end // 16])
            else:
                cleared.extend(pages)
        for rid, logical, pb in bind:
            table = self.tables.setdefault(rid, [])
            if logical != len(table):
                raise ValueError("expected dense block assignments")
            table.append(pb)
        if cleared:
            if len(set(cleared)) != len(cleared):
                raise ValueError("multiple references to a released block")
            blocks = torch.tensor(cleared, dtype=torch.long, pin_memory=True)
            self.filler.fill(blocks.to("cuda", non_blocking=True), status=self.flag)
            self.cleared += len(cleared)
            self.calls += 1
        return cleared

    def validate(self):
        if self.tables or self.ends or self.flag.item():
            raise ValueError("unfinished or invalid reset")
