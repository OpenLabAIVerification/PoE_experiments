"""A scheduled challenge can release every SM at an attention boundary.

Compare a resident device gate with two prewarmed graphs and a stream event.
The high-priority graph is already queued. Its trigger observes completion of
the attention pass. Resume cannot start before the response graph completes.
This is one scheduled response per trial, not a way to queue arbitrary arrivals.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import bench
import build
from op import HERE, Call, require
import p2
import rows


def files():
    return bench.files() + [HERE / "bench.py"]


class Split:
    """No host synchronization between forward, challenge and resume."""
    def __init__(self, p, call, variant):
        self.p = p
        self.lse = call.lse
        self.done = torch.cuda.Event()
        self.interval = int(variant[4:]) if bench.is_step(variant) else 0
        # Word 0 is the request for FA3. Word 3 is always zero. The same
        # window kernel can therefore publish 'closed' without staying
        # resident. The existing WAIT trigger accepts either park or closed.
        require(p.flag.numel() >= 4 and p.flag.is_contiguous(), "control layout")
        zero = p.flag.data_ptr() + 3 * p.flag.element_size()

        def stamp(event, gid):
            p.ext.emit(p.lo.cuda_stream, p.state.data_ptr(), zero, event, gid)

        def first():
            p.emit(p2.BEGIN, 1000)
            if variant == "vllm":
                self.lse = call.stock()
            elif self.interval:
                call.private(1, self.interval)
            elif variant != "empty":
                raise ValueError(variant)
            stamp(p2.LAST, bench.GATE)

        def second():
            if self.interval:
                call.private(2)
            # Update previous_time after the wait without changing closed.
            stamp(p2.GATE, 2000)

        p.reset(p2.DRY)
        self.pre = p2.capture(p.lo, first)
        self.post = p2.capture(p.lo, second)
        self.replay()
        p.lo.synchronize()
        if variant != "empty":
            call.compare(self.lse)
        if self.interval:
            require(not call.read(self.interval)["aborted"], "dry handoff aborted")

    def replay(self):
        # The challenge graph on hi is already enqueued by Probe.run.
        # It can now leave its trigger when pre records closed. Order only
        # post behind hi. Waiting before pre would create a dependency cycle.
        self.pre.replay()
        self.done.record(self.p.hi)
        self.p.lo.wait_event(self.done)
        self.post.replay()


def trial(p, call, v, span, split, delay, threads):
    if v == "idle":
        return p.run(p2.IDLE, p.cfg["lanes"], threads=threads)
    if v == "empty" and not split:
        return p.idle_park(threads=threads)
    if v != "empty":
        call.poison(span.lse)
    r = p.run(p2.WAIT, p.cfg["lanes"], span=span, delay=delay, threads=threads)
    if split:
        require(r["park_ns"] is None and r["closed_ns"] <= r["go_ns"], "wrong handoff")
        require(r["previous"] == 2000 and r["previous_ns"] >= r["root_ns"], "crossed the event early")
        require(int(p.flag[3]) == 0 and int(p.flag[0]) == 1, "mapped control changed")
        r.update(drain_ns=r["closed_ns"], finish_ns=r["previous_ns"])
        # Both graphs have completed at this point.
        p.flag.zero_()
    else:
        r.update(drain_ns=r["park_ns"], finish_ns=r["closed_ns"])
    if v != "empty":
        call.compare(span.lse)
        r["exact"] = True
    if bench.is_step(v):
        stats = call.read(int(v[4:]))
        require(not stats["aborted"] or (stats["relay"] and r["drain_ns"] is not None
                                        and r["drain_ns"] >= 0), "invalid interrupt")
        r.update(stats)
    return r


def case(ext, p, shape, plan, rng, clocks):
    k, q = shape
    print("handoff", k, q, flush=True)
    call = Call(ext, k, q, p.flag, plan["seed"] + k)
    inputs = call.inputs()
    names = plan["variants"]
    spans = {}
    for v in names:
        if v != "empty":
            spans[v, False] = bench.capture(call, p.lo, v, p)
        graph = Split(p, call, v)
        spans[v, True] = SimpleNamespace(unsafe=False, kv=False, graph=graph, lse=graph.lse)
    calibration = {v: [] for v in names if v != "empty"}
    for _ in range(plan["calibration"]):
        for v in rng.permutation(list(calibration)).tolist():
            calibration[v].append(p.run(p2.SHADOW, span=spans[v, False]))
    # Use identical absolute offsets for both implementations. Also keep
    # the installed and modified FA3 requests at the same time from BEGIN.
    uspan = min(np.median(t) for t in calibration.values())
    choices = [(v, False, t) for v in ["idle", *names] for t in plan["threads"]]
    choices += [(v, True, 512) for v in names]
    trials = []
    if clocks:
        clocks.on = True
    offsets = (rng.permutation(plan["replies"]) / plan["replies"]).tolist()
    for i, fraction in enumerate(offsets):
        for idx in rng.permutation(len(choices)):
            v, split, threads = choices[idx]
            delay = 0 if v in ("idle", "empty") else int(fraction * uspan)
            r = trial(p, call, v, spans.get((v, split)), split, delay, threads)
            trials.append(dict(name=v, split=split, pair=i, fraction=fraction, delay_ns=delay, **r))
    if clocks:
        clocks.on = False
    require(inputs == call.inputs(), "attention modified its inputs")
    for v, s, threads in choices:
        data = [r for r in trials if r["name"] == v and r["split"] == s and r["threads"] == threads]
        print(v, "event" if s else threads, "root us", round(np.median([r["root_ns"] for r in data])/1e3, 2),
              "SMs", sorted(set(r["chain_sms"] for r in data)), flush=True)
    return dict(keys=k, queries=q, tile_steps=call.totals, input_sha256=inputs, inputs_exact=True,
                calibration_ns=calibration, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")), "run through live/job.sh")
    require(not args.out.exists(), "use a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    plan = dict(small=args.small, variants=["empty", "vllm", "step1"], seed=bench.SEED,
                shapes=[(1024, 248)] if args.small else [(40960, 256)], replies=1 if args.small else 128,
                calibration=1 if args.small else 13, threads=p2.THREADS)
    result = dict(plan=plan, cases=[], complete=False)
    try:
        ext, p, _ = bench.setup(meta, args.small)
        result.update(challenge=p.cfg, attributes=p.attrs)
        clocks = None if args.small else rows.Clocks(every=.05)
        rng = np.random.default_rng(plan["seed"] + 1)
        with torch.cuda.stream(p.lo):
            for shape in plan["shapes"]:
                result["cases"].append(case(ext, p, shape, plan, rng, clocks))
            p.lo.synchronize()
        require(meta["build"] == build.info(build.sources(build.tree())), "generated files changed")
        require(meta["p2_sha256"] == p2.digest(), "p2 changed")
        result.update(complete=True, clocks=clocks.summary() if clocks else None)
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rows.recheck(meta, __file__, files())
        with args.out.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
