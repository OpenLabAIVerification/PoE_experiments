"""Form a private input for a challenge edge. No model or GPU is needed."""

import struct

import numpy as np
from blake3 import blake3

from kvproof.challenges.paths import Tree
from kvproof.ledger import derive

from .engine import AUDIT
from .state import entries, event_meta

MASK = (1 << 64) - 1
G = 0x9E3779B97F4A7C15
D = 0xD6E8FEB86659FD93
DIR_HEIGHT = 13
REPLY_HEIGHT = 15
ROW_HEIGHT = 8
SLOTS = 114688
LARGE = 65522892800
TOTAL = 98952849408


def mix(x):
    x &= MASK
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
    return x ^ (x >> 31)


def opening(tree, i, h):
    return tree.raw[i].tobytes() + tree.branch(i, h)


def window_prefix(window):
    s = window.state
    if (
        s.meta["image"]["slots"] != SLOTS
        or s.meta["image"]["big"] != LARGE
        or s.meta["image"]["total"] != TOTAL
        or s.meta["window"] != 4
        or s.step != window.packet.start
    ):
        raise ValueError("not the supported geometry or window")
    pieces = [s.blind, s.directory, s.state]
    for event, accepted, batch in window.updates:
        if len(batch) != 16:
            raise ValueError("fixed 16-row proof profile")
        data = entries(event, batch)
        pieces.extend((data.tobytes(), event_meta(event, accepted, batch, s.meta_key)))
    return b"".join(pieces)


def contents(window, slot):
    """Native 256 KiB row. Select by authenticated last writer."""
    s = window.state
    e = s.table[slot]
    step = int(e["step"])
    if step <= window.packet.start:
        raw = np.memmap(window.path / "kv.bin", mode="r", dtype=np.uint8, shape=(64, SLOTS, 4096))
        data = raw[:, slot].copy().tobytes()
    else:
        with np.load(window.path / f"{step}.npz") as update:
            (i,) = np.flatnonzero(update["slots"] == slot)
            data = update["kv"][i].tobytes()
    key = derive("q32/v1/row", s.blind)
    if blake3(data, key=key).digest() != bytes(e["kv"]):
        raise ValueError("private bytes disagree with the committed version")
    return data


def prepare_edge(window):
    prefix = window_prefix(window)
    pinned = window.packet
    d = Tree(
        window.initial.tobytes(), derive("q32/v1/directory", window.blind), window.state.directory
    )
    s = window.validate()
    q = pinned.query()
    nonce = bytes.fromhex(q["nonce"])
    records = (window.path / f"records_{nonce.hex()}.bin").read_bytes()
    return build_edge(
        pinned,
        prefix,
        records,
        d,
        s,
        bytes.fromhex(pinned.cuts[pinned.end]["root"]),
        lambda slot: contents(window, slot),
    )


def build_edge(pinned, prefix, records, d, s, root, fetch):
    """Build the same checked two-round opening from archived or still-live data."""
    total = pinned.meta["image"]["total"]
    slots = pinned.meta["image"]["slots"]
    q = pinned.query()
    nonce = bytes.fromhex(q["nonce"])
    seed = AUDIT.seed(total, root, nonce)
    seal = derive("q32/v1/reply", seed, s.blind)
    if len(records) != AUDIT.records * 16:
        raise ValueError("checkpoint coverage")
    tree = Tree(records, seal, bytes.fromhex(q["digest"]))
    lane, seg, _, _ = pinned.selection()
    prev = max(0, seg - 1)
    parts = [prefix]
    for j in (prev, seg):
        parts.append(opening(tree, 66 * j + lane // 64, REPLY_HEIGHT))
    k = struct.unpack("<4Q", seed)
    if seg:
        raw, f = struct.unpack_from("<QQ", records, 16 * (prev * 4224 + lane))
        x = mix(raw + ((f << 23 & MASK) | (f >> 41)))
    else:
        x = mix(k[0] + lane * D)
    lo = (total // 1024) * 6 // 8
    width = (total // 1024) * 7 // 8 - lo
    if not LARGE // 1024 <= lo < lo + width <= (LARGE // 1024 + 256 * slots):
        raise ValueError("slice crosses KV boundary")
    locations = []
    # Open only two authenticated chunks. The two-round CPU emulator
    # derives the next address independently of the GPU trace.
    # No CPU belief about an address is trusted. The proof constrains both.
    # A two-round CPU evaluator avoids materializing a ~99 GB contiguous image.
    from .engine import P, U, library

    edge = library("edge.cpp").edge32
    edge.argtypes = [P, P, P, U]
    edge.restype = None
    state = np.array(([raw, f] if seg else [x, mix(k[3] + lane * G)]), dtype="<u8")
    for j in (1, 2):
        chunk = lo + ((mix(x + G) * width) >> 64) - LARGE // 1024
        layer, rem = divmod(chunk, 4 * slots)
        layer = pinned.meta["image"].get("kv_layer_order", range(64))[layer]
        slot, inner = divmod(rem, 4)
        src = fetch(slot)
        t = Tree(src, derive("q32/v1/row", s.blind), bytes(s.table[slot]["kv"]))
        parts.extend(
            (
                struct.pack("<II", layer, slot),
                opening(d, slot // 16, DIR_HEIGHT),
                opening(t, 4 * layer + inner, ROW_HEIGHT),
            )
        )
        block = t.raw[4 * layer + inner]
        edge(seed, block.ctypes.data, state.ctypes.data, 2 * seg + j)
        a, b = map(int, state)
        x = mix(a + ((b << 23 & MASK) | (b >> 41)))
        locations.append((layer, slot, inner))
    if state.tobytes() != records[16 * (seg * 4224 + lane) : 16 * (seg * 4224 + lane + 1)]:
        raise ValueError("independent local edge does not match the stored lane record")
    return pinned.statement(), b"".join(parts), locations
