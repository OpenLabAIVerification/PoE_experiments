"""A streaming checkpoint for the small ZK experiment without a trusted directory.

Every row's destination is recorded in the order hashed by the existing update
commitment. A release changes ownership but does not erase the old bytes. The
fixed-width pilot forbids clears, restores, offload and initialization changes.
"""

from dataclasses import dataclass
from struct import pack

import numpy as np
from blake3 import blake3

from ..history import SlotAudit
from ..ledger import start
from .history import History, Index
from .paths import Tree
from .spec import Recipe

JOURNAL_KEY = blake3(b"kvproof/arena/write-journal/v1").digest()
CHECKPOINTS_KEY = blake3(b"kvproof/arena/precommitted-history/v1").digest()
STREAM_KEY = blake3(b"kvproof/arena/anchored-journal/v1").digest()
MAX_ROWS = 128
SLOTS = 896
STEPS = 28


def sequence_digest(checkpoints):
    if len(checkpoints) != STEPS or any(type(c) is not bytes or len(c) != 32 for c in checkpoints):
        raise ValueError("the witness must supply all 28 observed checkpoints")
    return blake3(b"".join(checkpoints), key=CHECKPOINTS_KEY).digest()


def pack_entry(root, digest, destinations):
    if (
        len(root) != 32
        or len(digest) != 32
        or len(destinations) > MAX_ROWS
        or len(set(destinations)) != len(destinations)
        or any(type(x) is not int or not 0 <= x < SLOTS for x in destinations)
    ):
        raise ValueError("invalid write record")
    return (
        root
        + digest
        + pack(f"<{len(destinations)}H", *destinations)
        + b"\xff\xff" * (MAX_ROWS - len(destinations))
    )


@dataclass(frozen=True)
class JournalIndex(Index):
    head: bytes

    @property
    def checkpoint(self):
        # The private directory only speeds up the cleartext diagnostic.
        # The circuit derives the source directly from the journal.
        fields = (self.log, self.key, self.head, self.blind)
        if any(type(x) is not bytes or len(x) != 32 for x in fields):
            raise ValueError("invalid journal checkpoint inputs")
        return blake3(b"".join(fields), key=STREAM_KEY).digest()


class JournalHistory(History):
    def __init__(self, manifest, initial, blind):
        super().__init__(manifest, initial, blind)
        if self.slots != SLOTS or manifest["header"]["format"] != "kvtrace1":
            raise ValueError("unsupported journal profile")
        self.locator = SlotAudit(manifest["header"])
        self.initial = start(manifest) + self.hashes[0]
        self.head = blake3(self.initial, key=JOURNAL_KEY).digest()
        self.entries = []

    def add(self, event, accepted, update, expected_digest, expected_root):
        if event["clear"] or event["restore"] or event.get("load") or event.get("store"):
            raise ValueError("only ordinary writes and releases in this journal")
        super().add(event, accepted, update, expected_digest, expected_root)
        record = pack_entry(expected_root, expected_digest, self.locator.destinations(event))
        self.head = blake3(self.head + record, key=JOURNAL_KEY).digest()
        self.entries.append(record)

    def index(self):
        idx = super().index()
        return JournalIndex(idx.log, idx.key, idx.blind, idx.data, self.head)

    def circuit_input(self, receipt, route, *, checkpoints):
        idx = self.index()
        idx.bind(receipt)
        if (
            receipt.recipe not in (Recipe("chunk", 8, 2, 1), Recipe("chunk", 8, 2, 4))
            or len(self.entries) != STEPS
            or len(checkpoints) != STEPS
            or checkpoints[-1] != receipt.checkpoint
        ):
            raise ValueError("unsupported journal proof geometry")
        idx.check_packet(receipt, self.packet(idx, receipt, route))
        witness = bytearray(self.blind + self.initial + b"".join(self.entries))
        for addr in np.frombuffer(route, "<u4").reshape(2 * receipt.recipe.lanes, 8)[:, 0].tolist():
            layer, rem = divmod(addr, 32 * SLOTS)
            slot, head_sector = divmod(rem, 32)
            _, step, _, _, row, _, _, _ = idx.entries["meta"][slot].tolist()
            unit = 4 * layer + (head_sector // 2 % 2) * 2 + head_sector // 16
            source_idx = row * 144 + unit
            tree: Tree = self.tree(step)
            witness += pack("<2I", layer, slot)
            witness += tree.raw[source_idx].tobytes() + tree.branch(source_idx, 17)
        public = receipt.checkpoint + receipt.nonce + receipt.reply + sequence_digest(checkpoints)
        return public, bytes(witness)


class WideJournal:
    """Fixed-capacity, 32-bit physical destinations for the large trace.

    The ledger start binds the arena and the write limit. The record lengths
    are public. A witness keeps only a sequence of 32-byte commitments.
    This profile is an offline CPU cost experiment, outside the ZK pilot.
    """

    def __init__(self, manifest, initial, blind):
        from ..ledger import derive

        h = manifest["header"]
        if (
            h["format"] != "kvtrace1"
            or manifest["mode"] != "write"
            or manifest["padding"] != "start"
            or manifest["fill"] != "b3xof"
        ):
            raise ValueError("the wide journal requires every write, startup fill and no offload")
        self.slots = h["block_size"] * h["blocks"]
        self.limit = manifest["config"]["tokens"]
        if (
            not 0 < self.slots < 2**32
            or not 1 <= self.limit <= self.slots
            or type(initial) is not bytes
            or len(initial) != 32
            or type(blind) is not bytes
            or len(blind) != 32
        ):
            raise ValueError("invalid wide journal parameters")
        self.first = start(manifest)
        self.key = derive("update", self.first)
        self.blind = blind
        self.journal_key = blake3(b"kvproof/arena/write-journal-u32/v1").digest()
        self.stream_key = blake3(b"kvproof/arena/anchored-journal-u32/v1").digest()
        self.head = blake3(self.first + initial, key=self.journal_key).digest()
        self.step = 0
        self.locator = SlotAudit(h)

    def advance(self, event, digest, root):
        if (
            event["step"] != self.step + 1
            or event["clear"]
            or event["restore"]
            or event.get("load")
            or event.get("store")
            or len(digest) != 32
            or len(root) != 32
        ):
            raise ValueError("unsupported event or missed step")
        dst = self.locator.destinations(event)
        if (
            len(dst) > self.limit
            or len(set(dst)) != len(dst)
            or (dst and (min(dst) < 0 or max(dst) >= self.slots))
        ):
            raise ValueError("duplicate or invalid destination")
        data = root + digest + pack(f"<{len(dst)}I", *dst) + b"\xff" * 4 * (self.limit - len(dst))
        self.head = blake3(self.head + data, key=self.journal_key).digest()
        self.step += 1
        commitment = blake3(root + self.key + self.head + self.blind, key=self.stream_key).digest()
        return commitment, data
