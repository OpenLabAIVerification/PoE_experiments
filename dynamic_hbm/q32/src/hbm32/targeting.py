"""Two fixed challenge scopes over one authenticated native KV snapshot."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from kvproof.ledger import derive

from .engine import AUDIT, RECIPES, Engine
from .image import PRIVATE, RESULTS, digest, read
from .kv_study import KV_BYTES
from .materialize import authenticate, transfer
from .online import request_stream
from .placement import granules
from .selection import first_boundary, original
from .state import ENTRY, Session, setup
from .witness import Record

MIB = 1 << 20
LEVELS = (100, 250, 500, 1024, 2048)
SHORTFALLS = [n * MIB for n in LEVELS]
SCOPES = ("joint", "dynamic")
LABELS = ("bulk", "scatter", "chunk_c2")
BLOCKS = 20
REPEATS = 10
CALIBRATION = 400
RATE_N = 51
SEED = 635172
GAP_MS = 30


def diagnostic_trials(rows):
    """Positions among trial records for private, untimed sparse address tracing."""
    i = 0
    chosen = {}
    for r in rows:
        if r["type"] != "trial":
            continue
        if (
            r["phase"] == "heldout"
            and r["mib"] == 500
            and r["label"] in ("scatter", "chunk_c2")
            and not r["read"]
        ):
            key = (r["block"], r["scope"], r["label"])
            chosen.setdefault(key, i)
        i += 1
    expected = {(b, s, k) for b in range(BLOCKS) for s in SCOPES for k in ("scatter", "chunk_c2")}
    if set(chosen) != expected:
        raise ValueError("incomplete diagnostic trial set")
    return list(chosen.values())


def authorize(name):
    folder, private = RESULTS / name, PRIVATE / name
    log = folder / "witness.jsonl"
    record = Record(log)
    query = original(record)
    i = query["i"]
    meta = read(folder / "metadata.json")
    ev = read(folder / "record.json")["evidence"]
    again = read(folder / "replay.json")
    profile = read(RESULTS / "extended/metadata.json")
    if (
        first_boundary(log) != i
        or again.get("snapshot") != i
        or again["evidence"] != ev
        or record.digest != ev["receipt"]
        or meta["profile"] != profile["profile"]
        or meta["image"] != profile["image"]
        or meta["window"] != 128
        or read(folder / "coverage.json")["evidence"] != ev
    ):
        raise ValueError("the recorded source must pass both independent controls")
    snap = private / f"snapshot_{i}"
    d = read(snap / "anchor.json")
    image = meta["image"]
    blind = bytes.fromhex(d["blind"])
    requests = request_stream("extended", 8350, 32)
    expected, root = setup(meta["profile"], image, blind, requests, 128)
    table = np.fromfile(snap / "directory.bin", dtype=ENTRY)
    state = Session(
        meta,
        blind,
        requests,
        table,
        previous=bytes.fromhex(d["previous"]),
        step=i,
        active=d["state"][1],
    )
    record.check(i, state.previous, state.root)
    if (
        state.context() != d["state"]
        or meta != expected
        or d["meta"] != meta
        or state.root.hex() != d["root"]
        or root.hex() != record.cuts[0]["root"]
        or d["start"] != i
        or d["end"] != i
        or image["kv"] != KV_BYTES
        or image["slots"] != len(table)
    ):
        raise ValueError("changed snapshot")
    live = np.zeros(len(table), dtype=bool)
    for rid, v in state.active.items():
        pos = np.arange(v.computed)
        slots = 16 * np.asarray(v.blocks)[pos // 16] + pos % 16
        entries = table[slots]
        if (
            np.any(live[slots])
            or len(set(slots.tolist())) != len(pos)
            or not np.all(entries["rid"] == rid)
            or not np.all(entries["step"] > 0)
            or not np.array_equal(entries["pos"], pos)
            or not np.array_equal(entries["token"], v.tokens[: v.computed])
        ):
            raise ValueError("inconsistent active snapshot")
        live[slots] = True
    arrays = []
    for path in (PRIVATE / "weights.bin", snap / "kv.bin", PRIVATE / "corpus.bin"):
        arrays.append(np.memmap(path, mode="r", dtype=np.uint8))
    weights, kv, issuer = arrays
    if (
        weights.size != image["big"] + image["small"]
        or digest(weights) != image["weights"]
        or kv.size != image["kv"]
        or issuer.size != image["issuer_size"]
        or digest(issuer) != image["issuer"]
    ):
        raise ValueError("content size or digest")
    authenticate(kv.reshape(64, -1, 4096), table["kv"], derive("q32/v1/row", blind))
    untouched = table["step"] == 0
    if not np.array_equal(
        kv.reshape(64, -1, 4096)[:, untouched],
        issuer[: kv.size].reshape(64, -1, 4096)[:, untouched],
    ):
        raise ValueError("unexpected issuer data")
    status = dict(
        name=name,
        step=i,
        receipt=record.digest,
        query_id=query["id"],
        recipe=query["label"],
        scheduled_s=(query["scheduled_ns"] - record.cuts[0]["received_ns"]) / 1e9,
        checked_rows=len(live),
        active=int(live.sum()),
        unwritten=int(untouched.sum()),
        stale=int((~(untouched | live)).sum()),
        displaced={},
    )
    for size in LEVELS:
        by_row = np.zeros(64 * len(table), dtype=np.int64)
        for offset, n, level in granules(kv.size, SHORTFALLS, "dispersed"):
            if 0 < level <= size * MIB:
                by_row[offset // 4096 : (offset + n) // 4096] = 4096
        counts = by_row.reshape(64, -1).sum(axis=0)
        if int(counts.sum()) != size * MIB:
            raise ValueError("unscored displacement")
        status["displaced"][str(size)] = {
            key: int(counts[mask].sum())
            for key, mask in (
                ("active", live),
                ("initial", untouched),
                ("stale", ~(live | untouched)),
            )
        }
    return SimpleNamespace(
        status=status,
        image=image,
        w=weights,
        kv=kv,
        pad=issuer[kv.size : kv.size + image["pad"]],
        root=state.previous,
        blind=blind,
        original=query,
        live=live,
        untouched=untouched,
    )


def tensor(mapping, length):
    if not 0 < length <= mapping.nbytes:
        raise ValueError("size")
    iface = SimpleNamespace(
        __cuda_array_interface__={
            "shape": (length,),
            "typestr": "|u1",
            "data": (mapping.base, False),
            "version": 3,
            "strides": None,
            "stream": None,
        }
    )
    buf = torch.as_tensor(iface, device="cuda")
    if buf.data_ptr() != mapping.base or buf.nbytes != length or not buf.is_contiguous():
        raise ValueError("expected original contiguous allocation")
    return buf


def bind_snapshot(source, static, dynamic):
    im = source.image
    w = source.w
    transfer(static.base, w)
    transfer(static.base + w.nbytes, source.pad)
    transfer(dynamic.base, source.kv)
    wt = tensor(static, w.nbytes + source.pad.nbytes)
    kv = tensor(dynamic, im["kv"])
    large = wt[: im["big"]]
    small = wt[im["big"] : w.nbytes]
    pad = wt[w.nbytes :]

    def engine(total, big, tiny=()):
        return Engine(total, source.blind, large=big, small=tiny, max_records=AUDIT.records)

    engines = dict(
        joint=engine(im["total"], (large, kv, pad), (small,)),
        dynamic=engine(im["kv"] + im["pad"], (kv, pad)),
    )
    q = source.original
    out = engines["joint"].run(RECIPES[q["label"]], source.root, bytes.fromhex(q["nonce"]))
    if out["answer"] != q["digest"]:
        raise ValueError("the new layout did not reproduce the original live reply")
    return engines


def sources():
    base = Path(__file__).resolve().parents[2]
    return {
        p: hashlib.sha256((base / p).read_bytes()).hexdigest()
        for p in (
            "scripts/scope.py",
            "src/hbm32/targeting.py",
            "src/hbm32/engine.py",
            "src/hbm32/kernels.cu",
            "src/hbm32/placement.py",
            "src/hbm32/selection.py",
        )
    }
