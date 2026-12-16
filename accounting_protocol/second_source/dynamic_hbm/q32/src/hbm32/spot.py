"""One independently witnessed, timer-driven cut from the expanded run."""

import hashlib
import json
from pathlib import Path
from struct import pack

from blake3 import blake3

from kvproof.ledger import derive, encode

from .destinations import FORMAT as INDEX_FORMAT
from .destinations import witnessed_root
from .witness import INDEX_MODE, MODULUS, Record

SLOTS = 127488
BIG = 65522892800
TOTAL = 98994792448
BLOCKS = SLOTS // 16
FORMAT = "single-cut-v1"


def select(folder, *, live=False, history=False, fresh=False):
    record = Record(folder / "witness.jsonl")
    scheme = Fresh if fresh else History if history else Live if live else Spot
    if record.mode != (INDEX_MODE if fresh else "random"):
        raise ValueError("unexpected sampling mode")
    window = scheme.window
    start = record.cuts[0]["received_ns"]
    eligible = [
        q
        for i, rs in record.receipts.items()
        if not i % window and record.cuts[i]["end"]
        for q in rs
        if q["label"] == "chunk_c2"
        and q["law"] == "random"
        and scheme.warmup * 10**9 <= q["scheduled_ns"] - start < 1800 * 10**9
    ]
    if not eligible:
        raise ValueError("no qualifying observation")
    q = eligible[0]
    packet = dict(
        format=scheme.format,
        receipt=record.digest,
        meta=json.loads((folder / "metadata.json").read_bytes()),
        initial=record.cuts[0],
        cut=record.cuts[q["i"]],
        observation=q,
        qualifying=len(eligible),
    )
    if history or fresh:
        packet["history"] = history_root(record, q["i"]).hex()
    if fresh:
        packet["destinations"] = witnessed_root(record, q["i"]).hex()
    return packet


def pin(folder, dest, *, live=False, history=False, fresh=False):
    data = encode(select(folder, live=live, history=history, fresh=fresh))
    with dest.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


class Spot:
    format = FORMAT
    window = 128
    order = None
    warmup = 60
    context = 4096
    destinations = None

    def __init__(self, path, sha):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("changed timer-driven witness packet")
        obj = self.obj = json.loads(data)
        self.meta = m = obj["meta"]
        self.cut = c = obj["cut"]
        self.end = i = c["i"]
        self.setup = bytes.fromhex(obj["initial"]["root"])
        q = self.query()
        a = m["image"]
        if (
            obj["format"] != self.format
            or m["format"] != "hbm32-window-v1"
            or m["window"] != self.window
            or a.get("kv_layer_order") != self.order
            or a.get("destination_index") != self.destinations
            or m["profile"]
            != dict(
                blocks=BLOCKS, batch=16, tokens=128, context=self.context, graph=False, prefix=True
            )
            or (a["slots"], a["big"], a["kv"], a["small"], a["pad"], a["total"])
            != (SLOTS, BIG, SLOTS * 262144, 1353728, 48 << 20, TOTAL)
            or a["order"] != ["large_weights", "kv", "pad", "small_weights"]
            or not 0 < i < 2**31
            or i % self.window
            or i != q["i"]
            or q["law"] != "random"
            or q["label"] != "chunk_c2"
            or q["type"] != "reply"
            or not q["scheduled_ns"] <= c["received_ns"] <= q["issued_ns"] < q["done_ns"]
            or not self.warmup * 10**9
            <= q["scheduled_ns"] - obj["initial"]["received_ns"]
            < 1800 * 10**9
        ):
            raise ValueError("unsupported timed observation")
        self.fields = [
            blake3(encode(m)).digest(),
            self.setup,
            bytes.fromhex(c["root"]),
            bytes.fromhex(c["end"]),
            *(bytes.fromhex(q[k]) for k in ("nonce", "digest", "draw")),
        ]
        if any(len(x) != 32 for x in self.fields):
            raise ValueError("field length")

    def query(self):
        return self.obj["observation"]

    def statement(self):
        return b"".join(self.fields) + pack("<I", self.end)

    def selection(self):
        x = derive("q32/v1/audit", *self.fields[-3:])
        return (
            8 * ((int.from_bytes(x[:8], "little") * 528) >> 64) + 6,
            (int.from_bytes(x[8:16], "little") * 300) >> 64,
            x[16] % 16,
            x[17] % 4,
        )


def spot_statement(packet, roots):
    public = (
        b"".join(packet.fields)
        + bytes.fromhex(roots["R1"] + roots["R1key"])
        + pack("<I", packet.end)
    )
    if isinstance(packet, Live):
        lane, _, _, inner = packet.selection()
        public += pack("<II", lane, inner)
    if isinstance(packet, History):
        public += packet.history
    if isinstance(packet, Fresh):
        public += packet.last
    return public


def first_targets(root, nonce):
    """Public first addresses, without reading the data-dependent trace."""
    header = pack("<7I", 2, 8, 600, 4224, 8, 2, TOTAL // 128)
    seed = derive("q32/v1/seed", header, root, nonce)
    k = int.from_bytes(seed[:8], "little")
    mask = 2**64 - 1

    def mix(x):
        x &= mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    base = TOTAL // 1024 * 6 // 8
    width = TOTAL // 1024 * 7 // 8 - base
    out = []
    for lane in range(6, 4224, 8):
        x = mix(k + lane * 0xD6E8FEB86659FD93)
        i = base + ((mix(x + 0x9E3779B97F4A7C15) * width) >> 64) - BIG // 1024
        layer, r = divmod(i, 4 * SLOTS)
        if layer == 32:
            out.append((lane, r // 4, r % 4))
    if not out:
        raise ValueError("the issued query had no first-layer candidates")
    return out


class Live(Spot):
    format = "live-chunk-v1"
    window = 32
    order = [i ^ 32 if i in (0, 32) else i for i in range(64)]

    def target(self):
        x = derive("q32/v1/audit", *self.fields[-3:])
        pool = first_targets(self.fields[2], self.fields[4])
        lane, slot, inner = pool[(int.from_bytes(x[:8], "little") * len(pool)) >> 64]
        return lane, slot, inner, x[16] % 16

    def selection(self):
        lane, _, inner, position = self.target()
        return lane, 0, position, inner


SPAN = 4096
HISTORY_KEY = blake3(b"q32/v1/history-4096").digest()


def history_root(record, step):
    if not 0 < step < len(record.cuts):
        raise ValueError("history range")
    h = blake3(key=HISTORY_KEY)
    h.update(bytes(max(0, SPAN - step) * 64))
    for i in range(max(1, step - SPAN + 1), step + 1):
        prev, now = record.cuts[i - 1 : i + 1]
        h.update(bytes.fromhex(prev["end"] or prev["root"]))
        h.update(bytes.fromhex(now["root"]))
    return h.digest()


class History(Live):
    format = "live-history-v1"

    def __init__(self, path, sha):
        super().__init__(path, sha)
        self.history = bytes.fromhex(self.obj["history"])
        if len(self.history) != 32:
            raise ValueError("history commitment")

    def statement(self):
        return super().statement() + self.history


class Fresh(History):
    format = "live-destinations-v1"
    context = 8192
    warmup = 180
    destinations = INDEX_FORMAT

    def __init__(self, path, sha):
        super().__init__(path, sha)
        self.last = bytes.fromhex(self.obj["destinations"])
        if (
            len(self.last) != 32
            or int.from_bytes(self.last, "little") >= MODULUS
            or self.obj["initial"]["destinations"] != bytes(32).hex()
            or len(bytes.fromhex(self.cut["destinations"])) != 32
        ):
            raise ValueError("invalid authoritative destination commitment")

    def statement(self):
        return super().statement() + self.last
