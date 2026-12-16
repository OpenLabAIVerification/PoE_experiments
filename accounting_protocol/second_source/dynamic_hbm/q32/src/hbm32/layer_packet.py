"""Export just one selected interval on the witness side, without tensor data."""

import hashlib
import json
from pathlib import Path

from .layer_clock import LAW, LayerLog, value

WIDTH = 128


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def export(public, start, *, receipt):
    """The witness validates its own log once. Keep the resulting pin independently."""
    public = Path(public)
    log = LayerLog(public / "witness.jsonl")
    if log.digest != receipt:
        raise ValueError("the witness receipt does not match the requested run")
    meta = json.loads((public / "metadata.json").read_bytes())
    if meta["window"] != WIDTH or meta["image"]["layer_law"] != LAW:
        raise ValueError("unexpected layer protocol")
    if type(start) is not int or start < 0 or start % WIDTH or start + WIDTH >= len(log.cuts) - 1:
        raise ValueError("choose a complete interval of 128 forwards")
    rows = []
    for i in range(start + 1, start + WIDTH + 1):
        rows.append(dict(cut=log.cuts[i], begin=log.begins[i], replies=log.receipts.get(i, [])))
    data = encode(
        dict(
            meta=meta, receipt=receipt, setup=log.cuts[0]["root"], anchor=log.cuts[start], rows=rows
        )
    )
    return data, hashlib.sha256(data).hexdigest()


def open_packet(data, pin):
    """A trusted packet hash is required. A self-declared seal is insufficient."""
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("unexpected witness interval")
    packet = json.loads(data)
    start = packet["anchor"]["i"]
    meta = packet["meta"]
    if (
        encode(packet) != data
        or type(start) is not int
        or start < 0
        or start % WIDTH
        or len(packet["rows"]) != WIDTH
        or meta["window"] != WIDTH
        or meta["image"]["layer_law"] != LAW
    ):
        raise ValueError("invalid interval")
    value(packet["anchor"]["end"])
    value(packet["setup"])
    for i, row in enumerate(packet["rows"], start + 1):
        if (
            row["begin"]["i"] != i
            or row["cut"]["i"] != i
            or row["cut"]["last"]
            or bool(row["cut"]["end"]) != (i % WIDTH == 0)
        ):
            raise ValueError("missing or reordered step")
    return packet
