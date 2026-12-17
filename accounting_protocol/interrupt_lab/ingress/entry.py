"""Requests at the start of long imports on real placements, using the existing kernels."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

import bench
from bench import BASE, GateBank, HOLD_US, SEED, STOCK, LIMIT, EXTRA, SOURCES, e, require, rowmeta
import pull

# Include first-interval outliers from the copy sweep and long, fragmented steps.
STEPS = {"prefill": [19, 23, 27], "decode": [5, 13, 618]}
ARMS = {"copy": [256, 48], "pull": [48, 32, 16]}


def measure(case, kv, slab, gates, rng, rounds, delays):
    c = bench.Case(case, kv, slab, gates)
    paths = {"copy": c, "pull": pull.Pull(case, kv, slab, gates)}
    checks = {name: paths[name].validate(widths) for name, widths in ARMS.items()}
    row = dict(step=c.step, lengths=c.lengths, rows=c.n, runs=len(list(e.runs(c.slots))),
               slots_sha256=hashlib.sha256(c.slots.astype("<i8")).hexdigest(),
               checks=checks, trials=[])
    arms = [(name, w) for name in paths for w in ARMS[name]]
    orders = {}
    for i in range(rounds):
        for delay in delays:
            if i % 2:
                order = orders[delay][::-1]
            else:
                order = rng.sample(arms, len(arms))
                orders[delay] = order
            for name, width in order:
                trial = paths[name].native(width, delay * 1000)
                row["trials"].append(dict(round=i, path=name, width=width, **trial))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--delays-us", nargs="+", type=int, default=[0, 25])
    args = p.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "need live/job.sh and fresh output")
    require(args.rounds > 0 and min(args.delays_us) >= 0 and len(set(args.delays_us)) == len(args.delays_us),
            "invalid rounds or delays")
    import transfer
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0), "SM90 required")
    files = [pull.HERE / "bench.py", pull.HERE / "pull.py", pull.SOURCE] + [BASE / name for name in (
             "live/job.sh", "live/gates.py", "live/combined.py", "live/transfer.py",
             "live/engine.py", "live/state.py", "live/online.py", "live/remainder.py", "src/b3k.py",
             "src/rowmeta.py", "src/paths.py", "src/verify.py", "pause_lab/pause_host.py", "pause_lab/park.cpp")]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    meta.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
                command="python -u " + meta["command"], vllm=version("vllm"),
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])
    root = Path(os.environ["CT"])
    roles = {u: bench.load(root / src, u, False) for u, src in SOURCES.items()}
    pull.Pull.lib = pull.build()
    pull.Pull.stripes = 1
    node = pull.nodes(pull.Pull.lib)
    capacity = e.BLOCKS * e.BS
    maxrows = max(len(s) for cases, _, _ in roles.values() for _, _, s in cases)
    slab = torch.empty((maxrows, e.LAYERS, e.SLOT), dtype=torch.uint8, pin_memory=True)
    gen = np.random.default_rng(SEED)
    for piece in slab.split(128):
        piece.numpy()[:] = gen.integers(0, 256, size=tuple(piece.shape), dtype=np.uint8)
    location = pull.locality(slab, node)
    print("sampled pages", location, flush=True)
    kv = torch.empty((e.LAYERS, capacity, e.SLOT), dtype=torch.uint8, device="cuda")
    gates = GateBank()
    rng = random.Random(SEED)
    result = dict(seed=SEED, rounds=args.rounds, delays_us=args.delays_us, entry=True,
                  arms=ARMS, stripes=pull.Pull.stripes, stock=STOCK, limit=LIMIT,
                  extra=EXTRA, hold_us=HOLD_US, pinned_bytes=slab.numel(), capacity=capacity,
                  numa=location, flags=pull.FLAGS, roles={})
    for unit, (cases, window, receipt) in roles.items():
        gates.limit_submissions(window)
        rows = [measure(c, kv, slab, gates, rng, args.rounds, args.delays_us)
                for c in cases if c[0] in STEPS[unit]]
        require([c["step"] for c in rows] == STEPS[unit], "missing placement")
        result["roles"][unit] = dict(source_receipt=receipt, window=window, cases=rows)
        for name, widths in ARMS.items():
            for width in widths:
                trials = [t for row in rows for t in row["trials"] if (t["path"], t["width"]) == (name, width)]
                waits = [t["wait_ns"]/1e3 for t in trials if t["wait_ns"] is not None]
                print(unit, name, width, "parks", len(waits), "at first", sum(t["gate"] == 1 for t in trials),
                      "wait median/max us", np.percentile(waits, [50, 100]) if waits else [], flush=True)
    result["numa_end"] = pull.locality(slab, node)
    result["meta"] = rowmeta.recheck(meta, __file__, files)
    with args.out.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
