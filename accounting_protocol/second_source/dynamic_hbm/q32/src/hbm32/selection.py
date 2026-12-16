"""Predeclared boundary selection for the controlled non-weight comparison."""

import json

from .service import NS


def first_boundary(path, period=128):
    """May read a growing trace. A sealed-record check is mandatory before scoring."""
    initial = None
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            v = json.loads(line)
            if v["type"] == "cut" and v["i"] == 0:
                initial = v["received_ns"]
            if v["type"] != "query" or v["law"] != "random":
                continue
            t = v["scheduled_ns"] - initial
            if t >= 1800 * NS:
                break
            if t >= 180 * NS and v["i"] % period == 0:
                return v["i"]
    raise ValueError("no eligible boundary observed")


def original(record, period=128):
    start = record.cuts[0]["received_ns"]
    for i, group in record.receipts.items():
        if i % period == 0 and record.cuts[i]["end"]:
            for q in group:
                if q["law"] == "random" and 180 * NS <= q["scheduled_ns"] - start < 1800 * NS:
                    return q
    raise ValueError("no scheduled boundary")
