"""Reproduce first-round lane128 reads that hit actual released or untouched filler."""
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np

import chal
from filler import SLOTS, SLOT_BYTES
from traces import OUT, ROLES, summary

PATTERNS = OUT / "masks.npz"


def extract():
    """Only for creating the published masks from the local, private run."""
    from state import LIFE, Step
    patch = {}
    geometry = None
    for role in ROLES:
        folder = Path(os.environ["POE_SCRATCH"]) / "matched/1" / f"{role}-b-live"
        if json.loads((folder / "summary.json").read_text())["meta"]["job_id"] != summary(role)["meta"]["job_id"]:
            raise ValueError("wrong evidence directory")
        public = json.loads((folder / "layout.json").read_text())
        region, = (r for r in public["regions"] if r["kind"] == "kv")
        fields = {k: public[k] for k in ("G", "S", "nlanes", "npages", "nslots")}
        fields.update(first=region["first"], pages=region["pages"])
        if geometry is not None and geometry != fields:
            raise ValueError("layout mismatch")
        geometry = fields
        offsets = np.fromfile(folder / "index.bin", dtype="<u8").tolist()
        coverage = np.fromfile(folder / "coverage.bin", dtype="<i8").reshape(-1, 5)
        times = np.arange(1, 8) * len(coverage)//8 + 1
        patch[role + "_steps"] = times
        masks = []
        with (folder / "steps.bin").open("rb") as f:
            for t in times:
                # The last writer of any still-unreset slot is within this window.
                start = max(1, t - LIFE[role] - public["replay"]["kv_age"] - 1)
                f.seek(offsets[start-1])
                mask = np.ones(SLOTS, np.bool_)
                for i in range(start, t+1):
                    s = Step.decode(i, f.read(offsets[i]-offsets[i-1]))
                    mask[s.rs] = True
                    mask[s.rows[:, 3]] = False
                if mask.sum() != SLOTS - sum(coverage[t-1, 1:3]):
                    raise ValueError("headroom disagrees with live occupancy")
                masks.append(np.packbits(mask))
        patch[role] = np.stack(masks)
    with PATTERNS.open("xb") as f:
        np.savez_compressed(f, **patch, **geometry)


def masks():
    with np.load(PATTERNS, allow_pickle=False) as data:
        g = {k: int(data[k]) for k in ("G", "S", "nlanes", "npages", "nslots", "first", "pages")}
        if (g["nslots"] != SLOTS or g["pages"] * chal.PAGE != SLOTS * SLOT_BYTES
                or g["npages"] * chal.PAGE != summary("prefill")["protocol"]["setup_memory"]["challenged"]):
            raise ValueError("inconsistent layout")
        for r in ROLES:
            for step, bits in zip(data[r+"_steps"], data[r], strict=True):
                yield g, r, int(step), np.unpackbits(bits).astype(bool)


def queries(g, nonce):
    """Same first-round physical lines across all generators. Ignore non-KV probes."""
    n0, _ = chal.nonce_words(nonce)
    ids = []
    for lane in range(g["nlanes"]):
        x = chal.lane_x0(n0, lane)
        for page, block in chal.round_addrs(x, lane % g["G"], g["G"], g["npages"], contig=1):
            p = page - g["first"]
            if 0 <= p < g["pages"]:
                ids.append(p * chal.PAGE_BLOCKS + block)
    return np.asarray(ids, np.int32)


def cases():
    """Select a nested, deterministic sample of missing whole slots before drawing probes."""
    cases = []
    for i, (g, role, step, mask) in enumerate(masks()):
        rng = np.random.default_rng(i)
        indices = rng.permutation(np.flatnonzero(mask))
        nonce = hashlib.sha256(b"reset-lab/round0/" + struct.pack("<I", i)).digest()
        lines = queries(g, nonce)
        slots = lines // 16 % SLOTS
        for frac in [1, 10, 100]:
            missing = np.zeros_like(mask)
            missing[indices[:len(indices)*frac//100]] = True
            hits = lines[missing[slots]]
            info = dict(role=role, step=step, pct=frac, filler=int(mask.sum()), omitted=int(missing.sum()),
                        probes=len(hits), kv_probes=len(lines))
            cases.append((info, hits))
        cases.append((dict(info, pct=None, probes=1, omitted=None), hits[:1]))
    return dict(g, lines_per_lane=chal.B, line_bytes=128, slot_bytes=SLOT_BYTES), cases


if __name__ == "__main__":
    extract()
    geometry, workload = cases()
    print(geometry)
    for info, ids in workload:
        print(info["role"], info["step"], info["pct"], len(ids))
