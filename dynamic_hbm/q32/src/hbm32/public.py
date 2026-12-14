"""Public verification from a pinned, bounded packet. No torch or model imports."""

import hashlib
import json
import subprocess
from pathlib import Path

from blake3 import blake3

from kvproof.ledger import derive, encode

ZERO = bytes(32)


class Pinned:
    def __init__(self, path, sha):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("wrong witness packet")
        obj = json.loads(data)
        self.obj = obj
        self.meta = obj["meta"]
        self.setup = bytes.fromhex(obj["setup"])
        self.start = obj["start"]["i"]
        self.prior = bytes.fromhex(obj["start"]["root"]) if self.start else ZERO
        self.anchor = bytes.fromhex(obj["start"]["end"])
        self.end = self.start + self.meta["window"]
        self.cuts = {}
        self.receipts = {}
        expected = self.start + 1
        for row in obj["rows"]:
            i = row["cut"]["i"]
            if i != expected or bool(row["cut"]["end"]) != (i == self.end):
                raise ValueError("nonconsecutive or wrong boundary")
            self.cuts[i] = row["cut"]
            self.receipts[i] = row["observations"]
            if any(r["i"] != i for r in row["observations"]):
                raise ValueError("misplaced receipt")
            expected += 1
        if expected != self.end + 1:
            raise ValueError("incomplete window")

    def query(self):
        choices = [
            q for q in self.receipts[self.end] if q["label"] == "chunk_c2" and q["law"] == "fixed"
        ]
        if len(choices) != 1:
            raise ValueError("ambiguous target receipt")
        return choices[0]

    def check(self, i, root, boundary):
        if self.cuts[i]["root"] != root.hex() or self.cuts[i]["end"] != (
            boundary.hex() if boundary != ZERO else ""
        ):
            raise ValueError("changed cut")

    def require_profile(self):
        image = self.meta["image"]
        if (
            self.start != 1088
            or self.end != 1092
            or self.meta["format"] != "hbm32-window-v1"
            or image["slots"] != 114688
            or image["big"] != 65522892800
            or image["total"] != 98952849408
            or image["kv"] != 30064771072
            or image["order"] != ["large_weights", "kv", "pad", "small_weights"]
            or self.meta["profile"]
            not in [
                dict(blocks=7168, batch=16, tokens=128, context=4096, graph=True, prefix=option)
                for option in (False, True)
            ]
        ):
            raise ValueError("packet incompatible with this circuit")
        q = self.query()
        if not (self.cuts[self.end]["received_ns"] <= q["issued_ns"] <= q["done_ns"]):
            raise ValueError("inconsistent receipt timing")
        for value in (
            self.setup,
            self.prior,
            self.anchor,
            *(bytes.fromhex(c["root"]) for c in self.cuts.values()),
            *(bytes.fromhex(q[k]) for k in ("nonce", "digest", "draw")),
        ):
            if len(value) != 32:
                raise ValueError("commitment length")

    def statement(self):
        self.require_profile()
        q = self.query()
        return (
            blake3(encode(self.meta)).digest()
            + self.setup
            + self.prior
            + self.anchor
            + b"".join(bytes.fromhex(c["root"]) for c in self.cuts.values())
            + bytes.fromhex(q["nonce"] + q["digest"] + q["draw"])
        )

    def selection(self):
        q = self.query()
        rand = derive(
            "q32/v1/audit",
            bytes.fromhex(q["nonce"]),
            bytes.fromhex(q["digest"]),
            bytes.fromhex(q["draw"]),
        )
        # Slice 6 is wholly inside KV for this fixed layout. Its identity is public.
        lane = 8 * ((int.from_bytes(rand[:8], "little") * 528) >> 64) + 6
        segment = (int.from_bytes(rand[8:16], "little") * 300) >> 64
        return lane, segment, rand[16] % 16, rand[17] % 4


def verify_groth(exe, kind, proof, vk, statement, negative=False):
    mode = "verify-test" if negative else "verify"
    result = subprocess.run(
        [exe, mode, kind, proof, vk], input=statement, capture_output=True, check=True
    )
    stats = json.loads(result.stdout)
    if stats.get("verified") is not True or stats.get("circuit") != kind:
        raise ValueError("proof verification failed")
    return stats
