"""Bound the two local endpoint delays from the raw monotonic clocks, without publishing timestamps.

Run from accounting_protocol with a new destination or new run names:
    python live/combined_endpoints.py DEST RUN [RUN ...]
The witness timestamps are relative to its process-local start. Its origin lies
in a common interval across the whole run by causality. No assumption of equal
request and reply delay or independent errors is needed.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import witness_log


def delays(native, entries):
    times = {}
    for entry in entries:
        kind = entry["type"]
        if kind in ("nonce", "reply"):
            key = (kind, entry["cid"])
            if key in times:
                raise ValueError("duplicate event")
            times[key] = entry["t_ns"]
    ids, t0, t4 = native[:, 0], native[:, 3], native[:, 7]
    if len(times) != 2 * len(ids) or set(ids) != set(range(len(ids))):
        raise ValueError("missing reply or invalid challenge numbering")
    issue = np.array([times["nonce", k] for k in ids], np.int64)
    received = np.array([times["reply", k] for k in ids], np.int64)
    # t0 follows recv of the complete request. t4 precedes send of the reply.
    # t5, AFTER send returned, is unsuitable because the witness could read first.
    start, end = t0 - issue, t4 - received
    high, low = start.min(), end.max()
    if low > high or np.any(t4 < t0):
        raise ValueError("no compatible local clock origin")
    before, after = start - high, low - end
    width = high - low
    if not np.array_equal(before + (t4 - t0) + after + width, received - issue):
        raise ValueError("duration mismatch")
    return dict(cid=ids.tolist(), width_ns=int(width), request_min_ns=before.tolist(), reply_min_ns=after.tolist())


def export(run, dest):
    summary = json.loads((run / "summary.json").read_bytes())
    receipt = summary["protocol"]["receipt"]
    entries = witness_log.read(run / "witness.log", receipt)
    out = delays(np.load(run / "reply_stages.npy"), entries)
    out.update(job_id=summary["meta"]["job_id"], receipt=receipt,
               derived_by=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (dest / (run.name + ".json")).open("x") as f:
        print(json.dumps(out, separators=(",", ":")), file=f)
    print(run.name, len(out["cid"]), "replies, endpoint uncertainty ns", out["width_ns"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for run in args.runs:
        export(run, args.dest)
