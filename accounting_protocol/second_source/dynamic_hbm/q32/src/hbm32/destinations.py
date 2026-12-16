"""An ordered, hiding commitment to every write destination at each receipt."""

import os
import struct
import subprocess
from collections import deque
from pathlib import Path
from time import perf_counter_ns

from .witness import INDEX_MODE, MODULUS, ZERO

BINARY = Path(__file__).resolve().parents[3] / "build/q32/zk"
WIDTH = 128
UNUSED = 131071
SPAN = 4096
FRAME = struct.Struct("<16s128I")
EMPTY = FRAME.pack(bytes(16), *([UNUSED] * WIDTH))
FORMAT = "poseidon2-bn254-128x17-v1"


def aggregate(commitments):
    """Fold only recorded digests. Native command pads a short prefix on the left."""
    raw = b"".join(commitments)
    if len(raw) > SPAN * 32 or len(raw) % 32:
        raise ValueError("wrong destination prefix")
    result = subprocess.run(
        [BINARY, "destinations-root"], input=raw, stdout=subprocess.PIPE, check=True
    )
    if len(result.stdout) != 32 or int.from_bytes(result.stdout, "little") >= MODULUS:
        raise ValueError("noncanonical result")
    return result.stdout


def witnessed_root(record, step):
    if record.mode != INDEX_MODE or not 1 <= step < len(record.cuts):
        raise ValueError("unindexed history")
    return aggregate(
        bytes.fromhex(c["destinations"]) for c in record.cuts[max(1, step - SPAN + 1) : step + 1]
    )


class Destinations:
    def __init__(self):
        self.items = deque(maxlen=SPAN)
        self.head = 0
        self.ns = 0
        self.maximum = 0
        self.root = ZERO
        self.p = subprocess.Popen(
            [BINARY, "destinations"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )

    def append(self, step, batch):
        begin = perf_counter_ns()
        if step != self.head + 1 or not 16 <= len(batch) <= WIDTH or len(batch) % 16:
            raise ValueError("missing or oversized index")
        ids = batch["slot"].tolist()
        try:
            n = ids.index(0xFFFFFFFF)
        except ValueError:
            n = len(ids)
        if (
            any(i >= 127488 for i in ids[:n])
            or any(i != 0xFFFFFFFF for i in ids[n:])
            or len(set(ids[:n])) != n
        ):
            raise ValueError("noncanonical destination row")
        buf = FRAME.pack(os.urandom(16), *ids[:n], *([UNUSED] * (WIDTH - n)))
        self.p.stdin.write(buf)
        self.p.stdin.flush()
        h = self.p.stdout.read(32)
        if len(h) != 32 or int.from_bytes(h, "little") >= MODULUS:
            raise ValueError("invalid destination digest")
        self.items.append((buf, h))
        self.head = step
        self.root = h
        elapsed = perf_counter_ns() - begin
        self.ns += elapsed
        self.maximum = max(self.maximum, elapsed)

    def get(self, i):
        if self.head != i:
            raise ValueError("misaligned destination history")
        return self.root

    def witness(self, step):
        self.get(step)
        root = aggregate(h for _, h in self.items)
        return root, EMPTY * (SPAN - len(self.items)) + b"".join(raw for raw, _ in self.items)

    def summary(self):
        return dict(
            steps=self.head,
            elapsed_s=self.ns * 1e-9,
            mean_us=self.ns * 1e-3 / self.head,
            maximum_us=self.maximum * 1e-3,
            max_payload_B=len(self.items) * (FRAME.size + 32),
            commitment_B=self.head * 32,
        )

    def close(self):
        self.p.stdin.close()
        self.p.stdout.close()
        if self.p.wait(timeout=10) != 0:
            raise RuntimeError("destination worker failed")
