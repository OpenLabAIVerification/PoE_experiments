"""Private history reconstruction and binding of a view before the witness nonce.

The directory is an accelerator for verification. The authoritative table is the
one reconstructed by Transcript. Its consistency with the directory is checked
here in clear inside the private replay process, outside the small ZK circuit.
"""

from dataclasses import dataclass
from functools import cached_property
from struct import pack

import numpy as np
from blake3 import blake3

from ..ledger import derive, start, step_root
from ..transcript import Transcript
from .paths import Opening, Tree
from .reference import interpret
from .response import seal
from .spec import ROW, Recipe

ANCHOR_KEY = blake3(b"kvproof/arena/anchored-directory/v1").digest()
ENTRY = np.dtype([("meta", "<u4", 8), ("update", "u1", 32)])
assert ENTRY.itemsize == 64


def anchor(log, key, directory, blind):
    fields = (log, key, directory, blind)
    if any(type(x) is not bytes or len(x) != 32 for x in fields):
        raise ValueError("invalid private checkpoint inputs")
    return blake3(b"".join(fields), key=ANCHOR_KEY).digest()


@dataclass(frozen=True)
class Receipt:
    checkpoint: bytes
    slots: int
    recipe: Recipe
    nonce: bytes
    reply: bytes

    def seed(self):
        return self.recipe.key(self.slots, self.checkpoint, self.nonce)


@dataclass(frozen=True)
class Packet:
    """Private prover data. Neither the route nor the openings go to the witness."""

    route: bytes
    sources: dict[int, Opening]


@dataclass(frozen=True)
class Index:
    log: bytes
    key: bytes
    blind: bytes
    data: bytes

    @cached_property
    def entries(self):
        return np.frombuffer(self.data, dtype=ENTRY)

    @cached_property
    def digest(self):
        return blake3(self.data, key=self.blind).digest()

    @cached_property
    def checkpoint(self):
        return anchor(self.log, self.key, self.digest, self.blind)

    def bind(self, receipt):
        if receipt.slots != len(self.entries) or receipt.checkpoint != self.checkpoint:
            raise ValueError("different capacity or checkpoint")
        return receipt.seed()

    def coordinates(self, layer, slot):
        """Return source update number and first chunk of the layer within it."""
        meta = self.entries["meta"]
        return meta[slot, 1], meta[slot, 4] * 144 + layer * 4

    def source(self, step, slot):
        entry = self.entries[slot]
        if entry["meta"][1] != step:
            raise ValueError("different source step")
        return int(entry["meta"][5]) * 144, entry["update"].tobytes()

    def plan(self, receipt, route):
        """Map physical sectors back into original BLAKE3 update coordinates."""
        self.bind(receipt)
        if receipt.recipe.pattern == "bulk":
            raise ValueError("bulk verification takes the full image")
        if len(route) != receipt.recipe.payload(receipt.slots) // 128 * 4:
            raise ValueError("wrong number of sector reads")
        addresses = np.frombuffer(route, "<u4")
        if addresses.max() >= receipt.slots * 36 * 32:
            raise ValueError("sector outside the KV arena")
        flat, within = np.divmod(addresses, 32)
        layer, slot = np.divmod(flat, receipt.slots)
        step, offset = self.coordinates(layer, slot)
        head, kv, half = within // 4, (within // 2) % 2, within % 2
        chunk = offset + kv * 2 + head // 4
        part = (head % 4) * 2 + half
        # The proof groups repeated reads. Execution order remains unchanged.
        order = np.argsort(step, kind="stable")
        changes = np.flatnonzero(np.diff(step[order])) + 1
        for positions in np.split(order, changes):
            ix = positions[0]
            size, digest = self.source(step[ix], slot[ix])
            ids, inverse = np.unique(chunk[positions], return_inverse=True)
            yield (int(step[ix]), size, ids, digest, positions, inverse * 8 + part[positions])

    def check_packet(self, receipt, packet):
        """Full private CPU check. No chain subsampling or externally chosen addresses."""
        seed = self.bind(receipt)
        tape = np.empty((receipt.recipe.payload(receipt.slots) // 128, 128), np.uint8)
        seen = set()
        for step, size, ids, expected, rows, offsets in self.plan(receipt, packet.route):
            seen.add(step)
            op = packet.sources.get(step)
            if not isinstance(op, Opening):
                raise ValueError("missing write opening")
            op.verify(self.key, size, ids, expected)
            tape[rows] = np.frombuffer(op.payload, np.uint8).reshape(-1, 128)[offsets]
        if seen != packet.sources.keys():
            raise ValueError("unexpected extra source")
        records, required, _ = interpret(tape, receipt.slots, receipt.recipe, seed, gathered=True)
        if required.tobytes() != packet.route:
            raise ValueError("addresses inconsistent with the committed lane computation")
        if seal(seed, self.blind, records) != receipt.reply:
            raise ValueError("reply mismatch")


class History:
    """Reference builder. Retains raw writes for experiments on small, synthetic jobs."""

    def __init__(self, manifest, initial, blind):
        self.transcript = Transcript(manifest["header"], manifest["requests"])
        self.slots = len(self.transcript.replay.active)
        h = manifest["header"]
        if (
            tuple(h[k] for k in ("block_size", "layers", "kv_heads", "head_dim", "element_bytes"))
            != (16, 36, 8, 128, 2)
            or type(initial) is not bytes
            or len(initial) != self.slots * ROW
        ):
            raise ValueError("unsupported physical layout")
        Recipe("bulk").payload(self.slots)
        self.root = start(manifest)
        self.key = derive("update", self.root)
        self.blind = blind
        self.writes = [initial]
        self.hashes = [blake3(initial, key=self.key).digest()]
        self.locate = {(0, 0, i): i for i in range(self.slots)}
        self.trees = {}

    def add(self, event, accepted, update, expected_digest, expected_root):
        step = len(self.writes)
        if type(update) is not bytes or len(update) != sum(w[2] for w in event["write"]) * ROW:
            raise ValueError("unexpected number of update rows")
        digest = blake3(update, key=self.key).digest()
        root = step_root(self.root, event, accepted, digest)
        if digest != expected_digest or root != expected_root:
            raise ValueError("unanchored or inconsistent write")
        self.transcript.apply(event, accepted)
        i = 0
        for req, pos, count in event["write"]:
            for token in range(pos, pos + count):
                self.locate[step, req, token] = i
                i += 1
        self.writes.append(update)
        self.hashes.append(digest)
        self.root = root

    def index(self):
        replay = self.transcript.replay
        rows = np.zeros(self.slots, dtype=ENTRY)
        for slot, owner in enumerate(replay.owners.tolist()):
            step, req, pos = owner
            values = [
                slot,
                step,
                req,
                pos,
                self.locate[tuple(owner)],
                len(self.writes[step]) // ROW,
                int(replay.active[slot]),
                int(step != 0),
            ]
            if max(values) >= 2**32:
                raise ValueError("record exceeds the pilot's 32-bit fields")
            rows["meta"][slot] = values
            rows["update"][slot] = np.frombuffer(self.hashes[step], np.uint8)
        return Index(self.root, self.key, self.blind, rows.tobytes())

    def expected_image(self, idx):
        """Private dense reference from original writes, never from the challenged buffer."""
        if idx != self.index():
            raise ValueError("last writers disagree with the transcript")
        dest = np.empty((36, self.slots, 8, 2, 256), np.uint8)
        for slot, step, _, _, row, _, _, _ in idx.entries["meta"].tolist():
            source = np.frombuffer(self.writes[step], np.uint8, ROW, row * ROW)
            dest[:, slot] = source.reshape(36, 2, 8, 256).transpose(0, 2, 1, 3)
        return dest

    def tree(self, step):
        if step not in self.trees:
            self.trees[step] = Tree(self.writes[step], self.key, self.hashes[step])
        return self.trees[step]

    def packet(self, idx, receipt, route):
        if idx != self.index():
            raise ValueError("unexpected directory")
        sources = {
            step: self.tree(step).open(ids) for step, _, ids, _, _, _ in idx.plan(receipt, route)
        }
        return Packet(route, sources)

    def verify(self, receipt, packet=None):
        """Derive the directory from history rather than taking one from the answer."""
        idx = self.index()
        seed = idx.bind(receipt)
        if packet is not None:
            idx.check_packet(receipt, packet)
            return
        records, _, _ = interpret(
            self.expected_image(idx), receipt.slots, receipt.recipe, seed, route=False
        )
        if seal(seed, idx.blind, records) != receipt.reply:
            raise ValueError("wrong private replay digest")

    def circuit_input(self, receipt, route):
        """Two complete adaptive rounds over the 896-position churn arena."""
        idx = self.index()
        idx.bind(receipt)
        if receipt.recipe != Recipe("chunk", 8, 2, 1) or receipt.slots != 896:
            raise ValueError("unsupported proof geometry")
        idx.check_packet(receipt, self.packet(idx, receipt, route))
        table = Tree(idx.data, idx.blind, idx.digest)
        witness = bytearray(idx.log + idx.key + idx.blind)
        for addr in np.frombuffer(route, "<u4").reshape(2, 8)[:, 0].tolist():
            layer, rem = divmod(addr, 32 * self.slots)
            slot, head_sector = divmod(rem, 32)
            _, step, _, _, row, count, _, _ = idx.entries["meta"][slot].tolist()
            if count > 896:
                raise ValueError("update too large for pilot")
            unit = 4 * layer + (head_sector // 2 % 2) * 2 + head_sector // 16
            source_idx = row * 144 + unit
            tree = self.tree(step)
            witness += pack("<2I", layer, slot)
            witness += table.raw[slot // 16].tobytes() + table.branch(slot // 16, 6)
            witness += tree.raw[source_idx].tobytes() + tree.branch(source_idx, 17)
        public = receipt.checkpoint + receipt.nonce + receipt.reply
        return public, bytes(witness)
