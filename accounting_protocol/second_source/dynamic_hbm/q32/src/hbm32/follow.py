"""Private cross-device reference replay while the original trace is growing.

Provisional rows are compared immediately. A result is accepted only after
both files have closed and every byte is checked against the final files.
The ordinary Record parser still validates the complete timing transcript.
"""

import hashlib
import json
from time import monotonic, sleep

import msgspec
import numpy as np

from .online import LEN, OUT
from .witness import ZERO


class Reader:
    def __init__(self, path):
        self.path = path
        self.f = path.open("rb")
        self.digest = hashlib.sha256()

    def get(self, n=None):
        deadline = monotonic() + 120
        buf = bytearray()
        while True:
            new = self.f.readline() if n is None else self.f.read(n - len(buf))
            buf.extend(new)
            if (n is None and buf.endswith(b"\n")) or len(buf) == n:
                self.digest.update(buf)
                return bytes(buf)
            if len(buf) > 32 << 20 or monotonic() >= deadline:
                raise TimeoutError("no complete record")
            sleep(0.02)

    def verify(self):
        self.f.close()
        with self.path.open("rb") as f:
            if self.digest.digest() != hashlib.file_digest(f, "sha256").digest():
                raise ValueError("the recording changed during reference replay")


class Follower:
    def __init__(self, public, private):
        self.rec = Reader(public)
        self.log = Reader(private)
        self.count = 0
        self.cuts = range(0)
        self.receipts = {}
        self.done = False
        if json.loads(self.rec.get())["type"] != "plan":
            raise ValueError("unrecognized run")
        self.head = json.loads(self.rec.get())

    def check(self, i, root, boundary):
        h = self.head
        if (
            h["type"] != "cut"
            or i != len(self.cuts)
            or h["i"] != i
            or h["root"] != root.hex()
            or h["end"] != (boundary.hex() if boundary != ZERO else "")
        ):
            raise ValueError("inconsistent streamed cut")
        self.cuts = range(i + 1)
        self.receipts = {i: []}
        while True:
            q = json.loads(self.rec.get())
            if q["type"] in ("close", "cut"):
                self.head = q
                self.done = q["type"] == "close"
                if self.done != h["last"]:
                    raise ValueError("premature end of streamed trace")
                break
            if q["type"] != "query" or q["i"] != i or q["id"] != self.count or not i:
                raise ValueError("mismatched streamed query")
            reply = json.loads(self.rec.get())
            if reply["type"] != "reply" or reply["i"] != i or reply["id"] != self.count:
                raise ValueError("mismatched streamed response")
            self.receipts[i].append(q | reply)
            self.count += 1

    def updates(self):
        while not self.done:
            (size,) = LEN.unpack(self.log.get(4))
            if not 0 < size <= 32 << 20:
                raise ValueError("incorrect log length")
            event, accepted, raw = msgspec.msgpack.decode(self.log.get(size))
            yield event, accepted, np.frombuffer(raw, OUT)
        self.log.verify()
        self.rec.verify()
