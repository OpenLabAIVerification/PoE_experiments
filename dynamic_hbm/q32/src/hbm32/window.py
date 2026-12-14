"""Finite witness material. Extraction reads a session. Checking needs just the selected interval."""

import hashlib
from pathlib import Path

import numpy as np

from kvproof.ledger import encode

from .image import read
from .online import load_log
from .public import Pinned as Pinned
from .state import ENTRY, Session
from .witness import Record


def capsule(public, start):
    """Run on the witness side. In deployment authenticate this packet externally."""
    record = Record(public / "witness.jsonl")
    metadata = read(public / "metadata.json")
    end = start + metadata["window"]
    if start % metadata["window"] or not record.cuts[start]["end"] or not record.cuts[end]["end"]:
        raise ValueError("unbracketed window")
    rows = [
        dict(cut=record.cuts[i], observations=record.receipts.get(i, []))
        for i in range(start + 1, end + 1)
    ]
    return dict(meta=metadata, setup=record.cuts[0]["root"], start=record.cuts[start], rows=rows)


def extract(public, start, out):
    obj = capsule(public, start)
    data = encode(obj)
    with Path(out).open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


class PrivateWindow:
    def __init__(self, pinned, path):
        self.packet = pinned
        self.path = path
        d = read(path / "anchor.json")
        self.blind = bytes.fromhex(d["blind"])
        if (
            d["meta"] != pinned.meta
            or d["start"] != pinned.start
            or d["state"][0] != pinned.start
            or d["end"] != pinned.end
            or d["previous"] != pinned.prior.hex()
            or d["root"] != pinned.anchor.hex()
        ):
            raise ValueError("different predecessor")
        self.initial = np.fromfile(path / "directory.bin", dtype=ENTRY)
        self.state = Session(
            pinned.meta,
            self.blind,
            [],
            self.initial.copy(),
            previous=pinned.prior,
            step=pinned.start,
            active=d["state"][1],
        )
        if self.state.root != pinned.anchor or self.state.setup != pinned.setup:
            raise ValueError("untrusted initial state")
        self.updates = list(load_log(path / "updates.bin"))
        if len(self.updates) != pinned.meta["window"]:
            raise ValueError("wrong log length")
        self.check_active()

    def check_active(self):
        seen = set()
        for rid, req in self.state.active.items():
            n = req.computed
            if (
                not 0 < n < len(req.tokens) <= req.goal
                or len(req.blocks) != (n + 15) // 16
                or len(req.tokens) != n + 1
            ):
                raise ValueError("this resume profile requires ordinary unshared decode")
            for block in req.blocks:
                if block in seen or not 0 <= block < len(self.state.table) // 16:
                    raise ValueError("aliased active block")
                seen.add(block)
            indices = np.array([16 * req.blocks[j // 16] + j % 16 for j in range(n)])
            entries = self.state.table[indices]
            if (
                np.any(entries["rid"] != rid)
                or not np.array_equal(entries["pos"], np.arange(n))
                or not np.array_equal(entries["token"], req.tokens[:n])
                or np.any(entries["step"] == 0)
            ):
                raise ValueError("directory disagrees with active request")

    def validate(self):
        for event, accepted, batch in self.updates:
            if event["release"] or any(n != 1 for _, _, n in event["write"]):
                raise ValueError("not a supported decode transition")
            self.packet.check(event["step"], *self.state.advance(event, accepted, batch))
            self.check_active()
        return self.state
