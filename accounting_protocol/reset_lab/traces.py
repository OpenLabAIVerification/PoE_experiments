"""Portable reset-only traces. No records, requests, transcripts, or keys."""
import json
import os
from pathlib import Path

import numpy as np

from filler import SLOTS

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results/reset_lab"
ROLES = ("prefill", "decode")
MATCHED = STUDY / "results/live/matched/1"


def source(role):
    return MATCHED / f"{role}-b-live.json"


def summary(role):
    return json.loads(source(role).read_text())


def read(role):
    """Expand each maximal run of adjacent physical slot IDs in the original order."""
    row = summary(role)
    with np.load(OUT / f"{role}.npz", allow_pickle=False) as data:
        counts, starts, lengths = (data[k] for k in ("counts", "starts", "lengths"))
        if str(data["source_job"]) != row["meta"]["job_id"]:
            raise ValueError("unexpected source job")
    if (len(counts) != row["work"]["steps"] or sum(map(int, counts)) != len(starts)
            or len(starts) != len(lengths) or np.any(lengths <= 0) or np.any(starts < 0)
            or np.any(starts.astype(np.int64) + lengths > SLOTS)
            or lengths.sum() != row["protocol"]["reset_slots"]):
        raise ValueError("invalid reset trace")
    arrays, cursor = [], 0
    for end in np.cumsum(counts).tolist():
        steps = [np.arange(a, a+n, dtype="<i4") for a, n in zip(starts[cursor:end], lengths[cursor:end])]
        rs = np.concatenate(steps) if steps else np.empty(0, "<i4")
        if np.any(np.diff(rs) <= 0):
            raise ValueError("invalid slot order")
        arrays.append(rs)
        cursor = end
    return arrays


def extract(role):
    """Optional only for producing a trace from the matching private evidence."""
    import engine
    from state import Step
    out = OUT / f"{role}.npz"
    folder = Path(os.environ["POE_SCRATCH"]) / "matched/1" / f"{role}-b-live"
    row = summary(role)
    if json.loads((folder / "summary.json").read_text())["meta"]["job_id"] != row["meta"]["job_id"]:
        raise ValueError("wrong evidence directory")
    steps, counts, starts, lengths = [], [], [], []
    offsets = np.fromfile(folder / "index.bin", dtype="<u8").tolist()
    with (folder / "steps.bin").open("rb") as f:
        for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:]), 1):
            if f.tell() != a:
                raise ValueError("bad index")
            rs = Step.decode(i, f.read(b-a)).rs.copy()
            steps.append(rs)
            before = len(starts)
            for _, first, n in engine.runs(rs):
                starts.append(first)
                lengths.append(n)
            counts.append(len(starts) - before)
    with out.open("xb") as f:
        np.savez_compressed(f, counts=np.array(counts, "<i4"), starts=np.array(starts, "<i4"),
                            lengths=np.array(lengths, "<i4"), source_job=row["meta"]["job_id"])
    if not all(np.array_equal(a, b) for a, b in zip(read(role), steps, strict=True)):
        raise ValueError("failed trace round trip")
    print(role, len(steps), sum(lengths), "slots", len(lengths), "runs")


if __name__ == "__main__":
    for role in ROLES:
        extract(role)
