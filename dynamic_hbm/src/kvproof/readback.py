"""Plan sampled historical reads, retaining only requested logical values."""

import json
from collections import Counter
from pathlib import Path

from blake3 import blake3

from .ledger import Selector, derive, start, step_root
from .probes import load_blind, reply_key
from .replay import Replay
from .witness import FRAME, check_arrivals


class Readback:
    """Consumes a separately recorded root stream and fresh-process KV values.

    Verify the underlying transcript first. No original plaintext KV is needed.
    The values passed to capture come from re-execution of the synthetic prompts.
    """

    def __init__(self, path, manifest, records, *, allow_bulk_receipts=False):
        path = Path(path)
        root = start(manifest)
        self.fill_key = derive("initial padding", root)
        if manifest.get("padding") not in {"start", "reset", "tails"}:
            raise ValueError("need a reproducible padding convention")
        rp = Replay(manifest["header"])
        width = manifest["probe"]["width"]
        self.profile = manifest["probe"].copy()
        selector = Selector.from_manifest(manifest)
        with (path / "probes.jsonl").open() as f:
            probes = [json.loads(line) for line in f]
        check_arrivals(path, self.profile, probes)
        self.classes = Counter()
        self.plan = []
        self.bulk_steps = []
        nonces = set()
        self.wanted = {}
        self.values = {}
        self.matched = 0
        self.failed = []
        with (path / "roots.bin").open("rb") as roots:
            for event, accepted, digest in records:
                rp.apply(event)
                step = event["step"]
                root = step_root(root, event, accepted, bytes.fromhex(digest))
                if roots.read(FRAME.size) != FRAME.pack(step, root):
                    raise ValueError("witness and serving root streams diverge")
                seq = len(self.plan) + len(self.bulk_steps)
                if seq == len(probes) or probes[seq]["step"] != step:
                    continue
                q = probes[seq]
                nonce = bytes.fromhex(q["nonce"])
                if (
                    q["root"] != root.hex()
                    or len(bytes.fromhex(q["reply"])) != 32
                    or len(nonce) != 32
                    or nonce in nonces
                ):
                    raise ValueError("invalid receipt")
                nonces.add(nonce)
                if q.get("kind") == "bulk":
                    if not allow_bulk_receipts:
                        raise ValueError("full scans require exact-placement replay")
                    if (
                        not manifest["probe"].get("bulk_interval_ms")
                        or q["count"] != selector.capacity
                    ):
                        raise ValueError("bulk scope changed")
                    self.bulk_steps.append(step)
                    continue
                if q.get("kind", "sample") != "sample" or q["count"] != width:
                    raise ValueError("probe scope changed")
                key, slots = selector.draw(root, nonce)
                owners = [tuple(row) for row in rp.owners[slots].tolist()]
                for owner, slot in zip(owners, slots, strict=True):
                    self.classes[
                        "active" if rp.active[slot] else "stale" if owner[0] else "fill"
                    ] += 1
                    if owner[0]:
                        self.wanted.setdefault(owner[0], set()).add(owner)
                self.plan.append((step, key, owners, q["reply"]))
            if (
                roots.read(1)
                or len(probes) != len(self.plan) + len(self.bulk_steps)
                or not self.plan
                or self.plan[0][0] != 1
            ):
                raise ValueError("invalid probe ordering")

    def capture(self, event, raw):
        step = event["step"]
        wanted = self.wanted.get(step)
        if not wanted:
            return
        offset = 0
        for rid, pos, count in event["write"]:
            for j in range(pos, pos + count):
                owner = (step, rid, j)
                if owner in wanted:
                    self.values[owner] = raw[offset : offset + 147456]
                offset += 147456
        if offset != len(raw):
            raise ValueError("incorrect logical byte count")

    def verify(self):
        from .kvfill import reference_slot

        if self.bulk_steps:
            raise ValueError("full scans require exact-placement replay")
        blind = load_blind(self.profile)
        for step, key, owners, expected in self.plan:
            cpu = blake3(key=reply_key(key, blind))
            for owner in owners:
                if owner[0] == 0:
                    cpu.update(reference_slot(owner[2], self.fill_key))
                elif owner in self.values:
                    cpu.update(self.values[owner])
                else:
                    self.failed.append(step)
                    break
            else:
                if cpu.hexdigest() != expected:
                    self.failed.append(step)
                else:
                    self.matched += 1
        return dict(
            total=len(self.plan),
            matched=self.matched,
            disagreed_at=self.failed,
            sampled=dict(self.classes),
            unique_recomputed_rows=len(self.values),
        )
