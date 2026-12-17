"""Pinned host-to-device KV microbenchmark on recorded placements and synthetic bytes."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

import b3k
import combined
import engine as e
from gates import GateBank
import rowmeta
from state import Step

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "pause_lab"))
from pause_host import Park

SEED, HOLD_US = 930571, 2000
STOCK, LIMIT, EXTRA = e.INGRESS_CHUNK, combined.INGRESS_GATES, 1 << 17
SOURCES = {"prefill": "pq2", "decode": "dq2"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(run, unit, pilot):
    summary = json.loads((run / "summary.json").read_bytes())
    ref = json.loads((BASE / "results/commit_time" / (SOURCES[unit] + ".json")).read_bytes())
    require(summary["unit"] == unit and summary["mode"] == "live"
            and summary["protocol"]["receipt"] == ref["receipt"]
            and summary["profile"]["kv_cache_memory_bytes"] == e.PROFILE["kv_cache_memory_bytes"]
            and summary["submission_window"] == (2 if unit == "prefill" else 0), "unexpected demo")
    offsets = np.fromfile(run / "index.bin", dtype="<u8")
    cases = []
    with (run / "steps.bin").open("rb") as src:
        for i, (a, b) in enumerate(zip(offsets, offsets[1:]), 1):
            step = Step.decode(i, src.read(int(b-a)))
            if not step.ni:
                continue
            lengths = step.inject[:, 2].tolist()
            slots = step.rows[:step.ni, 3].astype(np.int64)
            require(len(np.unique(slots)) == len(slots) and slots.min() >= e.BS
                    and slots.max() < e.BLOCKS * e.BS, "duplicate or invalid destination")
            require((slots.reshape(-1, e.BS) % e.BS == np.arange(e.BS)).all()
                    and (np.diff(slots.reshape(-1, e.BS)) == 1).all(), "invalid whole blocks")
            if pilot:
                if i not in ({"prefill": (2, 4), "decode": (1, 27)}[unit]):
                    continue
                # A cross-request group and a partial last gate in prefill.
                lengths = [784, 736] if unit == "prefill" else [1520]
                offsets_in = np.r_[0, np.cumsum(step.inject[:, 2])]
                slots = np.concatenate([slots[a:a+n] for a, n in zip(offsets_in, lengths)])
            cases.append((i, lengths, slots))
    if not pilot:
        observed = [[i, sum(l), len(e.chunks(sum(l), STOCK))] for i, l, _ in cases]
        np.testing.assert_array_equal(observed, np.load(run / "ingress.npy")[:, :3])
    return cases, summary["submission_window"], ref["receipt"]


def id_at(k):
    # Overflow IDs are lab-only. A live implementation must reserve and decode these.
    return k if k <= LIMIT else EXTRA + k


class Case:
    def __init__(self, case, kv, slab, gates):
        import transfer
        self.transfer = transfer
        self.step, self.lengths, self.slots = case
        self.kv, self.gates, self.n = kv, gates, len(self.slots)
        self.stream = torch.cuda.current_stream()
        self.park = Park(gates._words)
        self.parts = []
        self.host = {}
        start = 0
        for p, n in enumerate(self.lengths):
            self.parts.append((p, self.slots[start:start+n]))
            self.host[p] = slab[start:start+n].view(e.LAYERS, n, e.SLOT)
            start += n
        transfer.host.clear()
        transfer.host.update(self.host)

    def launch(self, width, probe=None):
        if not width:
            for p, slots in self.parts:
                self.transfer.receive(self.kv, p, (slots[::e.BS] // e.BS).tolist())
            return

        def gate(j):
            k = first + j
            self.gates._gate(self.gates._ptr, id_at(k))
            if probe is not None:
                probe(k)
            if k % 64 == 0:
                self.gates.checkpoint()

        # Keep the actual connector, its input validation, run coalescing, pinned
        # strides and cudaMemcpy2DAsync calls. The connector limits gate count per
        # invocation. Split only if necessary, at a whole gate, with global IDs.
        first = 0
        if self.n <= LIMIT * width:
            self.transfer.receive_rows(self.kv, self.parts, width, gate)
            return
        for j, pieces in e.chunk_pieces(self.lengths, LIMIT * width):
            first = (j - 1) * LIMIT
            parts = []
            for p, lo, hi in pieces:
                key = len(self.parts) + p
                self.transfer.host[key] = self.host[p][:, lo:hi]
                parts.append((key, self.parts[p][1][lo:hi]))
            self.transfer.receive_rows(self.kv, parts, width, gate)

    def validate(self, widths):
        # A separate, contiguous reference made directly from the synthetic inputs.
        slots = torch.tensor(self.slots, device="cuda")
        ref = torch.empty((e.LAYERS, self.n, e.SLOT), device="cuda", dtype=torch.uint8)
        offset = 0
        for p, n in enumerate(self.lengths):
            ref[:, offset:offset+n].copy_(self.host[p], non_blocking=True)
            offset += n
        # Guard one free slot on each side of every run, including padding block 0.
        neighbors = np.setdiff1d(np.r_[self.slots-1, self.slots+1], self.slots)
        guard = torch.tensor(neighbors[neighbors < self.kv.size(1)], device="cuda")
        self.kv.index_fill_(1, guard, 37)
        checks = {}
        for width in widths:
            self.kv.index_fill_(1, slots, 189)
            count = 0
            stop = min(self.n - 1, self.lengths[0]) // width if width else 0
            stop = max(1, stop) if width and width < self.n else 0
            if len(self.lengths) == 1 and stop:
                stop = max(1, (self.n // 2) // width)
            def check(k):
                nonlocal count
                count += 1
                require(k == count, "gate skipped")
                if k == stop:
                    # No later copy submitted. Check all earlier and later rows.
                    cut = k * width
                    got = self.kv.index_select(1, slots)
                    require(torch.equal(got[:, :cut], ref[:, :cut]), "incorrect prefix")
                    require(bool((got[:, cut:] == 189).all()), "early suffix write")
            self.launch(width, check)
            require(count == (len(e.chunks(self.n, width)) if width else 0), "short gate sequence")
            require(torch.equal(self.kv.index_select(1, slots), ref), "incorrect full transfer")
            require(bool((self.kv.index_select(1, guard) == 37).all()), "adjacent slot changed")
            checks[width] = stop * width
        return dict(prefix_rows=checks, guard_slots=len(guard))

    def native(self, width, delay):
        armed = self.park.start(delay_us=delay / 1000, hold_us=HOLD_US)
        try:
            self.launch(width)
            submitted = time.monotonic_ns()
            self.stream.synchronize()
        finally:
            r = self.park.finish()
        gate = r["gate_id"]
        hit = gate >= 0
        require(not self.park.words.any(), "uncleared park")
        if hit:
            k = gate if gate <= LIMIT else gate - EXTRA
            require(1 <= k <= len(e.chunks(self.n, width)) and id_at(k) == gate, "invalid park")
        return dict(delay_ns=delay, request_ns=r["request_ns"] - armed if r["request_ns"] else None,
                    submitted_ns=submitted - armed, gate=gate,
                    wait_ns=r["parked_ns"] - r["request_ns"] if hit else None,
                    hold_ns=r["release_ns"] - r["parked_ns"] if hit else None, cpu_ns=r["cpu_ns"])


def measure(cases, kv, slab, gates, args, widths, rng):
    stream = torch.cuda.current_stream()
    num = max(len(slots) for _, _, slots in cases) // min(args.widths) + 2
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(num)]
    for event in ev:
        event.record(stream)
    stream.synchronize()

    def timed(c, w):
        ev[0].record(stream)
        c.launch(w)
        ev[1].record(stream)
        ev[1].synchronize()
        return round(ev[0].elapsed_time(ev[1]) * 1e6)

    def probe(c, w):
        n = len(e.chunks(c.n, w))
        ev[0].record(stream)
        c.launch(w, lambda k: ev[k].record(stream))
        ev[n].synchronize()
        return [round(ev[k].elapsed_time(ev[k+1]) * 1e6) for k in range(n)]

    rows = []
    for case in cases:
        c = Case(case, kv, slab, gates)
        row = dict(step=c.step, lengths=c.lengths, rows=c.n, runs=len(list(e.runs(c.slots))),
                   slots_sha256=hashlib.sha256(c.slots.astype("<i8")).hexdigest(),
                   checks=c.validate(widths), order=[], timings_ns={w: [] for w in widths},
                   intervals_ns={}, trials={w: [] for w in widths if w})
        rows.append(row)
    deadline = time.monotonic() + args.warm_s
    while time.monotonic() < deadline:
        timed(Case(rng.choice(cases), kv, slab, gates), rng.choice(widths))
    order = widths.copy()
    for r in range(args.rounds):
        for case, row in zip(cases, rows, strict=True):
            c = Case(case, kv, slab, gates)
            if r % 2:
                order = row["order"][-1][::-1]
            else:
                rng.shuffle(order)
            row["order"].append(order.copy())
            for w in order:
                row["timings_ns"][w].append(timed(c, w))
        sums = {w: sum(t["timings_ns"][w][-1] for t in rows) / 1e6 for w in widths}
        print("sweep", r+1, "ms", {k: round(v, 2) for k, v in sums.items()}, flush=True)
    for case, row in zip(cases, rows, strict=True):
        c = Case(case, kv, slab, gates)
        rng.shuffle(order)
        for w in order:
            if w:
                row["intervals_ns"][w] = probe(c, w)
        for _ in range(args.trials):
            rng.shuffle(order)
            phase = rng.uniform(.025, .95)
            for w in order:
                if w:
                    delay = round(phase * np.median(row["timings_ns"][w]))
                    row["trials"][w].append(c.native(w, delay))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--widths", nargs="+", type=int, default=[48, 32, 16])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--warm-s", type=float, default=1.)
    args = p.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "need live/job.sh and fresh output")
    require(min(args.rounds, args.trials) > 0 and args.warm_s >= 0, "invalid trial count")
    require(len(set(args.widths)) == len(args.widths) and
            all(0 < w < STOCK and w % e.BS == 0 for w in args.widths), "invalid widths")
    import transfer
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0), "SM90 required")
    files = [BASE / name for name in ("live/job.sh", "live/gates.py", "live/combined.py", "live/transfer.py",
             "live/engine.py", "live/state.py", "live/online.py", "live/remainder.py", "src/b3k.py",
             "src/rowmeta.py", "src/paths.py", "src/verify.py", "pause_lab/pause_host.py", "pause_lab/park.cpp")]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    meta.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
                command="python -u " + meta["command"], vllm=version("vllm"))
    root = Path(os.environ["CT"])
    roles = {u: load(root / src, u, args.pilot) for u, src in SOURCES.items()}
    widths = [0, STOCK, *args.widths]
    capacity = e.BLOCKS * e.BS
    maxrows = max(len(s) for cases, _, _ in roles.values() for _, _, s in cases)
    slab = torch.empty((maxrows, e.LAYERS, e.SLOT), dtype=torch.uint8, pin_memory=True)
    gen = np.random.default_rng(SEED)
    for piece in slab.split(128):
        piece.numpy()[:] = gen.integers(0, 256, size=tuple(piece.shape), dtype=np.uint8)
    kv = torch.empty((e.LAYERS, capacity, e.SLOT), dtype=torch.uint8, device="cuda")
    gates = GateBank()
    result = dict(seed=SEED, rounds=args.rounds, trials=args.trials, warm_s=args.warm_s, pilot=args.pilot,
                  widths=widths, stock=STOCK, limit=LIMIT, extra=EXTRA, hold_us=HOLD_US,
                  pinned_bytes=slab.numel(), capacity=capacity, roles={})
    for i, (unit, (cases, window, receipt)) in enumerate(roles.items()):
        gates.limit_submissions(window)
        print(unit, len(cases), "placements", flush=True)
        rows = measure(cases, kv, slab, gates, args, widths, random.Random(SEED+i))
        result["roles"][unit] = dict(source_receipt=receipt, window=window, cases=rows)
        for w in widths[1:]:
            waits = [t["wait_ns"]/1e3 for row in rows for t in row["trials"][w] if t["wait_ns"] is not None]
            intervals = [ns/1e3 for row in rows for ns in row["intervals_ns"][w]]
            print(unit, w, "hits", len(waits), "wait p99/max us", np.percentile(waits, [99, 100]) if waits else [],
                  "interval p99/max us", np.percentile(intervals, [99, 100]), flush=True)
    result["meta"] = rowmeta.recheck(meta, __file__, files)
    with args.out.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
