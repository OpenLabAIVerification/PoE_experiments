"""Private CPU reconstruction of layer-boundary responses in one pinned interval.

No CUDA calls, live engine, unbounded log or earlier updates. This checks committed
contents and outputs of the memory algorithm. It does not execute the transformer.
"""

from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from blake3 import blake3

from kvproof.ledger import derive

from .engine import RECIPES
from .image import digest, read
from .layer_clock import LABELS, context, value
from .layer_packet import WIDTH, open_packet
from .layer_service import DEPTH, PIECE, ROW, announcement, check_rows
from .materialize import authenticate
from .online import load_log, request_stream
from .reference import emulate
from .runner import REVISION, WEIGHT_BYTES
from .state import ENTRY, ZERO, Session, setup


def restore(packet, path, plan):
    anchor = read(path / "anchor.json")
    meta = packet["meta"]
    start = packet["anchor"]["i"]
    key = value(anchor["blind"])
    requests = request_stream(**plan)
    if setup(meta["profile"], meta["image"], key, requests, WIDTH) != (
        meta,
        value(packet["setup"]),
    ):
        raise ValueError("unmatched plan, secret or metadata")
    previous = value(anchor["previous"])
    if (
        anchor["meta"] != meta
        or anchor["start"] != start
        or anchor["end"] != start + WIDTH
        or anchor["state"][0] != start
        or anchor["root"] != packet["anchor"]["end"]
        or (previous.hex() != packet["anchor"]["root"] if start else previous != ZERO)
    ):
        raise ValueError("wrong checkpoint")
    table = path / "directory.bin"
    if table.stat().st_size != meta["image"]["slots"] * ENTRY.itemsize:
        raise ValueError("directory length")
    state = Session(
        meta,
        key,
        requests,
        np.fromfile(table, dtype=ENTRY),
        previous=previous,
        step=start,
        active=anchor["state"][1],
    )
    if state.context() != anchor["state"] or state.root.hex() != packet["anchor"]["end"]:
        raise ValueError("mismatched directory or active state")
    return state


def memory_image(state, path, inputs):
    spec = state.meta["image"]
    big, small = spec["big"], spec["small"]
    slots, pad, total = spec["slots"], spec["pad"], spec["total"]
    if (
        spec["revision"] != REVISION
        or big + small != WEIGHT_BYTES
        or slots != 7968 * 16
        or pad != 48 << 20
        or spec["kv"] != slots * ROW
        or spec["order"] != ["large_weights", "kv", "pad", "small_weights"]
        or total != big + slots * ROW + pad + small
        or "kv_layer_order" in spec
    ):
        raise ValueError("unexpected image layout")
    w = np.memmap(inputs / "weights.bin", mode="r", dtype=np.uint8)
    pad_source = np.memmap(inputs / "corpus.bin", mode="r", dtype=np.uint8)
    if (
        len(w) != WEIGHT_BYTES
        or digest(w) != spec["weights"]
        or len(pad_source) != spec["issuer_size"]
        or digest(pad_source) != spec["issuer"]
    ):
        raise ValueError("invalid static inputs")
    img = np.empty(total, np.uint8)
    img[:big] = w[:big]
    img[-small:] = w[big:]
    off = big + slots * ROW
    img[off : off + pad] = pad_source[slots * ROW : slots * ROW + pad]
    kv = img[big:off].reshape(DEPTH, slots, PIECE)
    raw = np.memmap(path / "kv.bin", mode="r", dtype=np.uint8)
    kv[:] = raw.reshape(kv.shape)
    authenticate(kv, state.table["kv"], derive("q32/v1/row", state.blind))
    return img, kv


def opened_rows(file, batch, blind):
    with np.load(file, allow_pickle=False) as data:
        if set(data.files) != {"tokens", "slots", "kv", "hidden"}:
            raise ValueError("unexpected row opening")
        if not np.array_equal(data["slots"], batch["slot"]) or not np.array_equal(
            data["tokens"], batch["token"]
        ):
            raise ValueError("token or address mismatch")
        hidden = data["hidden"]
        key = derive("q32/v1/hidden", blind)
        if hidden.dtype != np.uint8 or hidden.shape != (len(batch), 10240):
            raise ValueError("hidden row dimensions")
        if any(
            blake3(row, key=key).digest() != bytes(d)
            for row, d in zip(hidden, batch["hidden"], strict=True)
        ):
            raise ValueError("unmatched hidden row")
        new = data["kv"]
        check_rows(new, batch["kv"], derive("q32/v1/row", blind))
    return new


def advance_memory(kv, slots, new, queries, compute):
    """Update just the prefix before each question. Complete the suffix on resumption."""
    k = 0
    for q in queries:
        end = q["k"]
        if not k <= end <= DEPTH:
            raise ValueError("gate out of order")
        kv[k:end, slots] = new[:, k:end].transpose(1, 0, 2)
        compute(q)
        k = end
    kv[k:, slots] = new[:, k:].transpose(1, 0, 2)


def verify(packet_bytes, pin, path, inputs):
    start_time = perf_counter()
    path, inputs = Path(path), Path(inputs)
    packet = open_packet(packet_bytes, pin)
    state = restore(packet, path, read(path / "plan.json"))
    start = state.step
    image, kv = memory_image(state, path, inputs)
    setup_s = perf_counter() - start_time
    updates = load_log(path / "updates.bin")
    answered, costs = [], Counter()
    writes = 0
    for row in packet["rows"]:
        cut = row["cut"]
        i = cut["i"]
        event, accepted, batch = next(updates)
        schedule, slots = announcement(state, {**event, "us": 0})
        if schedule.hex() != row["begin"]["schedule"] or slots != batch["slot"].tolist():
            raise ValueError("unmatched announcement")
        new = opened_rows(path / f"{i}.npz", batch, state.blind)
        prior = state.root
        root, boundary = state.advance(event, accepted, batch)
        if root.hex() != cut["root"] or cut["end"] != (boundary.hex() if boundary != ZERO else ""):
            raise ValueError("transition not committed")
        writes += len(batch)

        def answer(q, prior=prior, schedule=schedule, i=i):
            target = context(prior, schedule, i, q["k"])
            if q["i"] != i or q["target"] != target.hex() or q["label"] not in LABELS:
                raise ValueError("wrong response context")
            t = perf_counter()
            result = emulate(
                RECIPES[q["label"]],
                image.nbytes,
                target,
                value(q["nonce"]),
                state.blind,
                data=image,
            )
            if result["answer"] != q["digest"]:
                raise ValueError(f"unmatched CPU reply at step {i}, layer {q['k']}")
            costs[q["label"]] += perf_counter() - t
            answered.append(dict(id=q["id"], i=i, k=q["k"], label=q["label"]))

        advance_memory(kv, slots, new, row["replies"], answer)
    if next(updates, None) is not None or not answered:
        raise ValueError("extra updates or no replies in window")
    return dict(
        receipt=packet["receipt"],
        pin=pin,
        start=start,
        end=state.step,
        steps=WIDTH,
        writes=writes,
        answers=answered,
        setup_and_anchor_s=setup_s,
        cpu_reply_s=dict(costs),
        total_s=perf_counter() - start_time,
        image_bytes=image.nbytes,
        packet_bytes=len(packet_bytes),
        private_window_bytes=sum(p.stat().st_size for p in path.iterdir()),
        static_input_bytes=sum((inputs / p).stat().st_size for p in ("corpus.bin", "weights.bin")),
        terminal=state.root.hex(),
    )
