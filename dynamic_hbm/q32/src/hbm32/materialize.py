"""Private construction of one contiguous logical challenge image from the packet."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch
from blake3 import blake3

from kvproof.ledger import derive

from .engine import AUDIT, BIG, RECIPES, Engine
from .image import PRIVATE, digest
from .placement import cu, driver


def transfer(base, source):
    if not source.flags.c_contiguous:
        raise ValueError("contiguous transfer required")
    # Keep driver staging bounded for large pageable host inputs.
    stripe = 256 << 20
    for i in range(0, source.nbytes, stripe):
        driver(cu.cuMemcpyHtoD(base + i, source.ctypes.data + i, min(stripe, source.nbytes - i)))


def authenticate(kv, expected, key):
    if kv.shape != (64, len(expected), 4096):
        raise ValueError("wrong KV size")
    for start in range(0, len(expected), 64):
        group = kv[:, start : start + 64].transpose(1, 0, 2).copy()
        h = b"".join(blake3(row, key=key).digest() for row in group)
        if expected[start : start + 64].tobytes() != h:
            raise ValueError("boundary bytes are inconsistent with the committed directory")


def responder(mapped, profile, blind, indexed=False):
    engine = Engine(profile["total"], blind, direct=mapped, max_records=AUDIT.records)
    if indexed:
        # Page-table version. Same addresses, same page counts as vLLM.
        s = profile["total"] - profile["small"]
        if s % BIG or profile["small"] % 256:
            raise ValueError("page size")
        loc = np.concatenate(
            [
                np.arange(0, s, BIG, dtype=np.int64),
                np.arange(s, profile["total"], 256, dtype=np.int64),
            ]
        )
        engine.table = torch.from_numpy(loc + int(mapped.base)).cuda()
        engine.direct = None
        engine.image.direct = None
        engine.image.pages = engine.table.data_ptr()
        engine.image.large = s // 128
    return engine


def materialize(mapped, window, engine):
    packet = window.packet
    packet.require_profile()
    layout = packet.meta["image"]
    start = perf_counter()
    W = np.memmap(PRIVATE / "weights.bin", mode="r", dtype=np.uint8)
    pad = np.memmap(PRIVATE / "corpus.bin", mode="r", dtype=np.uint8)
    if (
        W.size != layout["big"] + layout["small"]
        or digest(W) != layout["weights"]
        or pad.size != layout["issuer_size"]
        or digest(pad) != layout["issuer"]
        or layout["kv"] + layout["pad"] > pad.size
    ):
        raise ValueError("unapproved static sources")
    print("static digests checked", round(perf_counter() - start, 2))
    kv = np.memmap(
        window.path / "kv.bin", mode="c", dtype=np.uint8, shape=(64, layout["slots"], 4096)
    )
    key = derive("q32/v1/row", window.blind)
    authenticate(kv, window.initial["kv"], key)
    state = window.validate()
    print("predecessor authenticated", round(perf_counter() - start, 2))
    base = mapped.base
    big = layout["big"]
    transfer(base, W[:big])
    transfer(base + big, kv)
    transfer(base + big + kv.nbytes, pad[layout["kv"] : layout["kv"] + layout["pad"]])
    transfer(base + layout["total"] - layout["small"], W[big:])
    # All updates and receipts are checked in order. Never modify kv.bin.
    answers = 0
    for event, _, batch in window.updates:
        i = event["step"]
        with np.load(window.path / f"{i}.npz") as f:
            rows = f["kv"]
            slots = f["slots"]
            if (
                not np.array_equal(batch["token"], f["tokens"])
                or not np.array_equal(batch["slot"], slots)
                or len(set(slots)) != len(slots)
            ):
                raise ValueError("wrong physical mapping")
            for row, entry in zip(rows, batch, strict=True):
                if blake3(row, key=key).digest() != bytes(entry["kv"]):
                    raise ValueError("uncommitted write")
                slot = int(entry["slot"])
                kv[:, slot] = row
                for layer, data in enumerate(row):
                    transfer(base + big + (layer * layout["slots"] + slot) * 4096, data)
        for q in packet.receipts[i]:
            a = engine.run(
                RECIPES[q["label"]],
                bytes.fromhex(packet.cuts[i]["root"]),
                bytes.fromhex(q["nonce"]),
            )
            if a["answer"] != q["digest"]:
                raise ValueError("different reply from original serving")
            answers += 1
    if not np.array_equal(state.table["kv"][slots], batch["kv"]):
        raise ValueError("final entry mismatch")
    return dict(
        predecessor_slots=len(window.initial),
        checked_writes=sum(len(x[2]) for x in window.updates),
        original_replies=answers,
        seconds=perf_counter() - start,
    )


@contextmanager
def reclaim(nbytes):
    """Actually consume and write the reclaimed space before the first nonce."""
    torch.cuda.synchronize()
    if not nbytes:
        yield
        return
    address = driver(cu.cuMemAlloc(nbytes))
    try:
        driver(cu.cuMemsetD8(address, 0x93, nbytes))
        torch.cuda.synchronize()
        yield
    finally:
        torch.cuda.synchronize()
        driver(cu.cuMemFree(address))
