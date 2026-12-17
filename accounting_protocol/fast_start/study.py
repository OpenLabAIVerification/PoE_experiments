"""Measure request-to-lane and request-to-keyed-root times on one board.
Run --small under compute-sanitizer first. Each part writes fresh rows and
lossless, lane-indexed traces. No engine and no access to serving KV.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

import probe
from probe import DRY, EARLY, WAIT, IDLE, SHADOW, SEED, Probe, check
import probe_ext
import stimuli
from stimuli import HERE, LAB
import bench
import igemm
import rows
import tile_ext


def files():
    return (bench.FILES + [LAB / n for n in ("bench.py", "prefill_runs.py")]
            + [HERE / n for n in ("probe.cu", "probe_ext.py", "probe.py", "stimuli.py", "tile_ext.py", "tile_step.cuh")]
            + [HERE.parent / "src" / n for n in ("chal.py", "paths.py", "rowmeta.py")])


def config(small):
    return dict(small=small, warm_s=0 if small else 5, rounds=1 if small else 48,
                layer_rounds=1 if small else 64, op_rounds=1 if small else 16,
                available=[130, 132] if small else [33, 66, 99, 132],
                seed=SEED, phase_min=.01, phase_max=.96)


def save(out, name, p, payload, meta):
    path = out / (name + ".npz")
    a = np.stack(p.traces)
    with path.open("xb") as f:
        np.savez_compressed(f, start_ns=a[:, :, 0], last_ns=a[:, :, 1], sm=a[:, :, 2].astype(np.uint8))
    payload.update(meta=rows.recheck(meta, __file__, files()), resources=p.attrs, challenge=p.cfg,
                   traces=dict(file=path.name, count=len(a), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                   checked_roots={k: v.hex() for k, v in p.expected.items()})
    with (out / (name + ".json")).open("x") as f:
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)
    print("wrote", name, "traces", len(a), "bytes", path.stat().st_size, flush=True)
    p.traces.clear()


def shuffle(rng, seq):
    a = list(seq)
    rng.shuffle(a)
    return a


def warm(p, plan, span=None):
    until = time.monotonic() + plan["warm_s"]
    while time.monotonic() < until:
        p.run(IDLE, p.cfg["lanes"])
        if span:
            p.run(SHADOW, span=span)


class Monitor:
    def __init__(self, plan):
        self.stalls = []
        self.clocks = None if plan["small"] else rows.Clocks(every=.05)
        if self.clocks:
            self.clocks.on = True

    def stop(self):
        if self.clocks:
            self.clocks.on = False
        return dict(clocks=self.clocks.summary() if self.clocks else None, slow_calls=self.stalls)

    def call(self, p, *args, **kw):
        start = time.monotonic_ns()
        result = p.run(*args, **kw)
        wall = time.monotonic_ns() - start
        if wall > 500_000_000:
            row = dict(wall_ms=wall / 1e6, start_utc_ns=time.time_ns() - wall, mode=args[0])
            self.stalls.append(row)
            print("slow call", row, flush=True)
        return result


def capacity(p, plan):
    rng = random.Random(plan["seed"])
    cases = [(p.nsm, k, False) for k in p.cfg["prefix"].values() if k != p.cfg["lanes"]]
    cases += [(sm, p.cfg["lanes"], trace) for sm in plan["available"] for trace in (False, True)]
    warm(p, plan)
    monitor = Monitor(plan)
    tests = []
    for i in range(plan["rounds"]):
        for sm, k, logged in shuffle(rng, cases):
            r = monitor.call(p, IDLE, k, logged=logged, available=sm)
            tests.append(dict(pair=i, available=sm, **r))
    return dict(plan=plan, cases=tests, **monitor.stop())


def phases(rng, plan, n):
    # Stratify the request offset, jitter inside each interval, then shuffle.
    scale = plan["phase_max"] - plan["phase_min"]
    return shuffle(rng, [plan["phase_min"] + scale * (i + rng.random()) / n for i in range(n)])


def start_times(p, plan, shape, index):
    print("capture", shape, flush=True)
    lab, spans, info = stimuli.make(p, shape)
    rng = random.Random(plan["seed"] + index)
    n = p.cfg["lanes"]
    result = {name: dict(**span.info, rounds=[]) for name, span in spans.items()}
    offsets = {name: phases(rng, plan, plan["layer_rounds" if span.kv else "op_rounds"])
               for name, span in spans.items()}
    variants = [(m, k, False) for m in (EARLY, WAIT) for k in p.cfg["prefix"].values()]
    variants.append((EARLY, n, True))
    warm(p, plan, spans["stock"])
    monitor = Monitor(plan)
    idle = []
    print("timing", len(spans), "spans", flush=True)
    for i in range(plan["layer_rounds"]):
        # Distribute op rounds through the layer study. Each layer or kernel
        # gets both start policies and every k in a fresh order at one offset.
        ratio = plan["layer_rounds"] // plan["op_rounds"]
        names = [name for name, g in spans.items() if g.kv or i % ratio == 0]
        for name in shuffle(rng, names):
            g = spans[name]
            j = i if g.kv else i // ratio
            phase = offsets[name][j]
            control = {}
            for mode in shuffle(rng, [DRY, SHADOW]):
                control["dry_ns" if mode == DRY else "shadow_ns"] = monitor.call(p, mode, span=g)
            delay = round(phase * control["shadow_ns"])
            cases = []
            if name != "fa_short":  # Length-slope control only
                for m, k, logged in shuffle(rng, variants):
                    r = monitor.call(p, m, k, logged=logged, span=g, delay=delay)
                    cases.append(r)
            result[name]["rounds"].append(dict(pair=i, phase=phase, delay_ns=delay, **control, cases=cases))
        idle.append(monitor.call(p, IDLE, n))
        if i % 8 == 0 or i + 1 == plan["layer_rounds"]:
            print("finished round", i + 1, "traces", len(p.traces), flush=True)
    # lab owns all graph pointers until the final synchronization.
    torch.cuda.synchronize()
    check(lab.b.M == info["tokens"], "shape changed")
    return dict(plan=plan, shape=info, spans=result, idle=idle, **monitor.stop())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--part", nargs="+", help="only run the named independent parts")
    args = parser.parse_args()
    check(os.environ.get("POE_JOB_ID") and os.environ.get("POE_BOARD_LABEL"), "use the job launcher")
    args.out.mkdir(exist_ok=True, parents=True)
    groups = {"capacity": None, **stimuli.shapes(args.small)}
    parts = args.part or list(groups)
    check(len(set(parts)) == len(parts) and set(parts) <= groups.keys(), "invalid parts")
    for name in parts:
        for ext in (".json", ".npz"):
            if (args.out / (name + ext)).exists():
                raise FileExistsError(name + ext)
    meta = rows.meta(__file__, files())
    meta["probe_sha256"] = hashlib.sha256(probe_ext.source().encode()).hexdigest()
    meta["step_sha256"] = tile_ext.digest(tile_ext.sources())
    plan = config(args.small)
    print("preparing graphs and reference", probe.geometry(args.small), flush=True)
    if set(parts) != {"capacity"}:
        igemm.ext()
        tile_ext.ext()
    p = Probe(args.small)
    print("resource checks passed", p.attrs, flush=True)
    for name in parts:
        if name == "capacity":
            data = capacity(p, plan)
        else:
            data = start_times(p, plan, groups[name], list(groups).index(name))
        save(args.out, name, p, data, meta)


if __name__ == "__main__":
    main()
