"""FA3 attention only. First run --small under compute-sanitizer memcheck."""
import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import build
from op import HERE, LAB, Call, require
import b3k
import p2
from pause_host import Park
from prefill_runs import request
import rows
import rowmeta

GATE = 7
HOLD_US = 2000
SEED = 6885
SHAPES = ((32768, 256), (40960, 256), (40952, 248))
INTERVALS = (1, 2, 4, 8, 16)


def files():
    return ([HERE / f for f in ("build.py", "launch.cu", "stop.cuh", "op.py")]
            + [LAB / f for f in ("layer.py", "pause_host.py", "park.cpp", "prefill_runs.py", "rows.py")]
            + [HERE.parent / "src/rowmeta.py"] + p2.files())


def is_step(name):
    return name.startswith("step")


def capture(call, stream, name, probe=None):
    """For the interrupted variants, the next operation after the gate is a masked resume."""
    span = SimpleNamespace(unsafe=False, kv=False, lse=call.lse)
    interval = int(name[4:]) if is_step(name) else None

    def launch():
        if probe:
            probe.emit(p2.BEGIN, 1000)
        if name == "vllm":
            span.lse = call.stock()
        elif name == "rebuilt":
            call.private(-1)
        elif name == "static":
            call.private(0)
        elif interval:
            call.private(1, interval)
        else:
            raise ValueError(name)
        if probe:
            probe.emit(p2.GATE, GATE)
        else:
            b3k.ext().gate(call.flag.data_ptr(), GATE)
        if interval:
            call.private(2)
        if probe:
            probe.emit(p2.LAST, 2000)

    if probe:
        probe.reset(p2.DRY)
    span.graph = p2.capture(stream, launch)
    call.poison(span.lse)
    stream.synchronize()
    span.graph.replay()
    stream.synchronize()
    call.compare(span.lse)
    if interval:
        stats = call.read(interval)
        require(not stats["aborted"] and not stats["relay"], "unexpected dry request")
    return span


def checked_trial(call, name, span, r):
    call.compare(span.lse)
    if is_step(name):
        stats = call.read(int(name[4:]))
        require(not stats["aborted"] or stats["relay"], "aborted without a request")
        require(not stats["aborted"] or r.get("gate_id", r.get("gate")) == GATE, "aborted without parking")
        r.update(stats)
    return dict(name=name, exact=True, **r)


def clock_graph(stream, count):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def measure(span):
        start.record(stream)
        for _ in range(count):
            span.graph.replay()
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end) * 1000 / count
    return measure


def warm(measure, spans, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for span in spans.values():
            measure(span)


def native(call, probe, park, plan, clocks, rng):
    stream = probe.lo
    names = ["vllm", "rebuilt", "static"] + [f"step{k}" for k in plan["intervals"]]
    spans = {name: capture(call, stream, name) for name in names}
    measure = clock_graph(stream, plan["reps"])
    for span in spans.values():
        measure(span)
    warm(measure, spans, plan["warm_s"])
    if clocks:
        clocks.on = True
    times, ratios = rows.paired_rounds(lambda n: measure(spans[n]), "vllm", names, plan["rounds"], SEED)
    if clocks:
        clocks.on = False
    print("dry us", {name: round(float(np.median(t)), 2) for name, t in times.items()}, flush=True)
    for name, span in spans.items():
        call.poison(span.lse)
        span.graph.replay()
        checked_trial(call, name, span, {})
    # Equal fractions of each variant's own span. Shuffle both positions
    # and the order within each pair. The native time origin precedes replay.
    # The clock under sustained dry load is different from the clock
    # after a hold. Calibrate single replays between the same holds.
    single = clock_graph(stream, 1)
    dry = {n: [] for n in plan["stop_variants"]}
    for _ in range(plan["calibration"]):
        for name in rng.permutation(plan["stop_variants"]).tolist():
            time.sleep(HOLD_US * 1e-6)
            dry[name].append(single(spans[name]))
    duration = {n: np.median(t) for n, t in dry.items()}
    fractions = offsets(rng, plan["pauses"])
    trials = []
    if clocks:
        clocks.on = True
    for i, fraction in enumerate(fractions):
        for name in rng.permutation(plan["stop_variants"]).tolist():
            span = spans[name]
            delay = float(duration[name] * fraction)
            call.poison(span.lse)
            stream.synchronize()
            r = request(park, span.graph.replay, stream, delay, HOLD_US)
            require(r["gate_id"] in (-1, GATE), "unexpected host gate")
            r.update(pair=i, fraction=fraction, delay_us=delay)
            trials.append(checked_trial(call, name, span, r))
    if clocks:
        clocks.on = False
    print("native parks", sum(t["gate_id"] == GATE for t in trials), "of", len(trials), flush=True)
    return dict(times_us=times, ratios=ratios, calibration_us=dry, trials=trials)


def offsets(rng, count):
    # Stratified, covering the whole interior of the call.
    return rng.permutation((np.arange(count) + rng.uniform(.1, .9, count)) / count * .9 + .04).tolist()


def challenge(call, probe, plan, clocks, rng):
    names = plan["stop_variants"]
    spans = {n: capture(call, probe.lo, n, probe) for n in names}
    dry = {n: [] for n in names}
    for _ in range(plan["calibration"]):
        for n in rng.permutation(names).tolist():
            dry[n].append(probe.run(p2.SHADOW, span=spans[n]))
    duration = {n: np.median(t) for n, t in dry.items()}
    lanes = probe.cfg["lanes"]
    variants = [*names, "idle", "park_only"]
    trials = []
    if clocks:
        clocks.on = True
    for i, fraction in enumerate(offsets(rng, plan["replies"])):
        for name in rng.permutation(variants).tolist():
            if name == "idle":
                r = dict(name=name, **probe.run(p2.IDLE, lanes))
            elif name == "park_only":
                r = dict(name=name, **probe.idle_park())
            else:
                span = spans[name]
                delay = int(duration[name] * fraction)
                call.poison(span.lse)
                r = probe.run(p2.WAIT, lanes, span=span, delay=delay)
                r = checked_trial(call, name, span, dict(delay_ns=delay, **r))
            trials.append(dict(pair=i, fraction=fraction, **r))
    if clocks:
        clocks.on = False
    print("full replies", len(trials), flush=True)
    return dict(shadow_ns=dry, trials=trials)


def case(ext, probe, park, shape, plan, clocks, rng):
    keys, queries = shape
    call = Call(ext, keys, queries, probe.flag, plan["seed"] + keys)
    before = call.inputs()
    record = dict(keys=keys, queries=queries, head_group=call.head_group, tile_steps=call.totals, input_sha256=before,
                  checks=call.validate(plan["intervals"]))
    record["native"] = native(call, probe, park, plan, clocks, rng)
    record["p2"] = challenge(call, probe, plan, clocks, rng)
    require(before == call.inputs(), "attention modified its inputs")
    record["inputs_exact"] = True
    return record


def configuration(small):
    return dict(small=small, seed=SEED, scheduler="persistent", resume="persistent",
                fixed_intervals=[1, 4], per_step="descending", intervals=INTERVALS, hold_us=HOLD_US, gate_id=GATE,
                warm_s=0 if small else .75, reps=1 if small else 5, rounds=1 if small else 31,
                pauses=1 if small else 96, calibration=1 if small else 13, replies=1 if small else 96,
                stop_variants=["vllm", "static", "step1", "step4", "step8"],
                shapes=[(1024, 248)] if small else SHAPES)


def setup(meta, small):
    import vllm.vllm_flash_attn as fa
    fa_dir = Path(fa.__file__).parent
    meta["vllm_sha256"] = {p.name: rowmeta.sha256(p) for p in (fa_dir / "flash_attn_interface.py",
                                                              *fa_dir.glob("_vllm_fa3_C*.so"))}
    require(len(meta["vllm_sha256"]) == 2, "expected one installed FA3 extension")
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0), "SM90 required")
    ext, meta["build"] = build.build()
    meta["p2_sha256"] = p2.digest()
    b3k.ext()
    print("checking p2", flush=True)
    probe = p2.Probe(small)
    with patch.dict(os.environ, POE_SCRATCH=str(p2.scratch())):
        park = Park(probe.flag.numpy())
    return ext, probe, park


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")), "run through live/job.sh")
    require(not args.out.exists(), "use a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    plan = configuration(args.small)
    result = dict(plan=plan, cases=[], complete=False)
    try:
        ext, probe, park = setup(meta, args.small)
        result.update(challenge=probe.cfg, attributes=probe.attrs)
        clocks = None if args.small else rows.Clocks(every=.05)
        rng = np.random.default_rng(SEED)
        with torch.cuda.stream(probe.lo):
            for shape in plan["shapes"]:
                result["cases"].append(case(ext, probe, park, shape, plan, clocks, rng))
            probe.lo.synchronize()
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
