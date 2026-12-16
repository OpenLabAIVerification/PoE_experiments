"""Deterministic history commitments and nonce-selected readback coordinates.

This module supplies a local protocol transcript. An independent witness must
actually receive each root before contributing the corresponding fresh nonce.
"""

import json
from struct import pack

from blake3 import blake3

from .probes import versioned


def encode(value):
    return json.dumps(
        value, separators=(",", ":"), ensure_ascii=True, sort_keys=True, allow_nan=False
    ).encode("ascii")


def framed(*values):
    return b"".join(pack("<Q", len(s)) + s for s in values)


def derive(domain, *fields):
    return blake3(framed(*fields), derive_key_context="kvproof v1 " + domain).digest()


def start(manifest):
    return derive("start", encode(manifest))


def step_root(previous, event, accepted, digest):
    if len(previous) != 32 or len(digest) != 32:
        raise ValueError("invalid digest length")
    return derive("step", previous, encode(event), encode(accepted), digest)


def challenge(root, nonce, capacity, count):
    """Derive a key and an ordered sample of distinct physical token slots."""
    if len(root) != 32 or len(nonce) != 32 or not 1 <= count <= capacity <= 2**63:
        raise ValueError("invalid challenge")
    seed = derive("selection", root, nonce, pack("<QQ", capacity, count))
    # Partial Fisher-Yates with unbiased rejection. O(count) random access.
    xof = blake3(seed)
    positions = {}
    chosen = []
    offset = 0
    for remaining in range(capacity, capacity - count, -1):
        cutoff = (1 << 64) // remaining * remaining
        while True:
            x = int.from_bytes(xof.digest(length=8, seek=offset), "little")
            offset += 8
            if x < cutoff:
                break
        j = x % remaining
        chosen.append(positions.get(j, j))
        positions[j] = positions.get(remaining - 1, remaining - 1)
    return derive("readback", seed), chosen


def bulk_key(root, nonce, capacity):
    if len(root) != 32 or len(nonce) != 32 or not 1 <= capacity <= 2**63:
        raise ValueError("invalid bulk challenge")
    return derive("full ordered readback", root, nonce, pack("<Q", capacity))


class Selector:
    """Derive sparse addresses from the verifier's ordered challenge transcript.

    Legacy sweeps take every draw from a permutation. For new sweeps the nonce
    selects an independent full-pool draw half the time, leaving the permutation
    untouched. The public key returned here must pass through reply_key for v2.
    """

    def __init__(self, capacity, width, sweep=False, whole_block=False, *, mixed=False):
        if type(capacity) is not int or type(width) is not int or type(sweep) is not bool:
            raise ValueError("invalid sampler parameters")
        if not 1 <= width <= capacity <= 2**63 or (sweep and capacity % width):
            raise ValueError("invalid sampler geometry")
        if type(whole_block) is not bool or (
            whole_block and (sweep or width != 16 or capacity % 16)
        ):
            raise ValueError("whole-block probes require 16-slot blocks and independent draws")
        if type(mixed) is not bool or (mixed and not sweep):
            raise ValueError("mixed sampling requires a sweep")
        self.capacity = capacity
        self.width = width
        self.sweep = sweep
        self.mixed = mixed
        self.advanced_pass = False
        self.whole_block = whole_block
        self.remaining = capacity
        self.completed = 0
        self.swaps = {}
        self.state = bytes(32)

    @classmethod
    def from_manifest(cls, manifest):
        h = manifest["header"]
        spec = manifest["probe"]
        block = spec.get("whole_block", False)
        if block and (h["block_size"] != 16 or spec.get("every_bulk")):
            raise ValueError("whole-block challenge incompatible with manifest")
        sweep = spec.get("sweep", False)
        return cls(
            h["blocks"] * h["block_size"],
            spec["width"],
            sweep,
            block,
            mixed=versioned(spec) and sweep,
        )

    def draw(self, root, nonce):
        self.advanced_pass = False
        if self.whole_block:
            # The first position is uniform over the declared arena. Every
            # block contains the same number of possible first positions.
            key, chosen = challenge(root, nonce, self.capacity, self.width)
            first = (chosen[0] // self.width) * self.width
            return derive("block readback", key), list(range(first, first + self.width))
        if not self.sweep:
            return challenge(root, nonce, self.capacity, self.width)
        if len(root) != 32 or len(nonce) != 32:
            raise ValueError("wrong challenge input size")
        if self.mixed and derive("independent sweep draw", root, nonce)[0] & 1:
            return challenge(root, nonce, self.capacity, self.width)
        seed = derive(
            "sweep selection",
            self.state,
            root,
            nonce,
            pack("<QQQQ", self.capacity, self.width, self.completed, self.remaining),
        )
        stream = blake3(seed)
        buf = stream.digest(length=8 * self.width)
        offset = 0
        slots = []
        for n in range(self.remaining, self.remaining - self.width, -1):
            bound = (1 << 64) // n * n
            while True:
                if offset + 8 > len(buf):
                    buf += stream.digest(length=64, seek=len(buf))
                word = int.from_bytes(buf[offset : offset + 8], "little")
                offset += 8
                if word < bound:
                    break
            j = word % n
            slots.append(self.swaps.get(j, j))
            final = self.swaps.pop(n - 1, n - 1)
            if j != n - 1:
                self.swaps[j] = final
        self.state = seed
        self.advanced_pass = True
        self.remaining -= self.width
        if not self.remaining:
            self.completed += 1
            self.remaining = self.capacity
            if self.swaps:
                raise RuntimeError("nonempty permutation after complete pass")
        return derive("sweep readback", seed), slots
