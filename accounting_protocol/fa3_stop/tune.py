"""Isolate uninterrupted attention cost and compare FP32 backup placements.

The bare, empty and first-only controls are timing controls without stop
support. Only the complete variants receive the forced stop tests.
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
import cutoff
from op import HERE, Call, fingerprint, require
import b3k
import p2
import one_wave
import rows
import schedule
import stage


def files():
    return bench.files() + [HERE / "bench.py", HERE / "stage.py", HERE / "schedule.py", HERE / "one_wave.py", HERE / "cutoff.py"]


def capture_control(call, stream, name, empty):
    span = SimpleNamespace(lse=call.lse)
    # This never-interrupted control can only skip every block on resume.
    skip = call.ptr[:-1] + [empty.data_ptr()]

    def launch():
        if name == "bare":
            span.lse = call.stock()
            return
        if name == "empty":
            empty[128:].zero_()
            call.private(-1)
        elif name == "first":
            call.private(1)
        else:
            raise ValueError(name)
        b3k.ext().gate(call.flag.data_ptr(), bench.GATE)
        if name == "empty":
            call.ext.launch(skip, stream.cuda_stream, call.queries, call.keys, call.k.size(0), 2, 1, 0)
    span.graph = p2.capture(stream, launch)
    return span


def measure(ext, variants, stream, flag, plan, clocks, shape):
    keys, queries = shape
    print("screen", keys, queries, flush=True)
    call = Call(ext, keys, queries, flag, plan["seed"] + keys)
    before = call.inputs()
    record = dict(keys=keys, queries=queries, tile_steps=call.totals, input_sha256=before,
                  ref_sha256=dict(o=fingerprint(call.ref), lse=fingerprint(call.ref_lse)))
    empty = torch.zeros_like(call.work)
    spans = {name: capture_control(call, stream, name, empty) for name in ("bare", "empty", "first")}
    for name in ("vllm", "rebuilt", "step1", "step4"):
        spans[name] = bench.capture(call, stream, name)
    record["forced"] = {}
    top = max(call.totals)
    for name, impl in variants.items():
        call.ext = impl
        if "modes" in plan:
            spans["plain_" + name] = bench.capture(call, stream, "rebuilt")
        record["forced"][name] = [call.forced(1, n) for n in (0, 1, 2, top//2, top-1)]
        spans[name] = bench.capture(call, stream, "step1")
    call.ext = ext

    def validate():
        for name, span in spans.items():
            call.poison(span.lse)
            span.graph.replay()
            call.compare(span.lse)
            if name in variants or name in ("first", "step1", "step4"):
                s = call.read(4 if name == "step4" else 1)
                require(not s["aborted"] and not s["relay"], "unexpected dry stop")
    validate()
    single = bench.clock_graph(stream, plan["reps"])
    for span in spans.values():
        single(span)
    bench.warm(single, spans, plan["warm_s"])
    if clocks:
        clocks.on = True
    times, ratios = rows.paired_rounds(lambda n: single(spans[n]), "vllm", list(spans), plan["rounds"], plan["seed"])
    if clocks:
        clocks.on = False
    validate()
    require(before == call.inputs(), "attention modified its inputs")
    record.update(inputs_exact=True, outputs_exact=True, times_us=times, ratios=ratios, order=list(spans))
    print("change %", {n: round(float(np.median(t))*100-100, 2) for n, t in ratios.items()}, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cutoff", action="store_true", help="use a single stop announcement")
    group.add_argument("--wave", action="store_true", help="evaluate pipelined polls and one-wave scheduling")
    group.add_argument("--schedule", action="store_true", help="pair each schedule with its no-hook control")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")), "run through live/job.sh")
    require(not args.out.exists(), "use a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    plan = dict(small=args.small, shapes=bench.configuration(args.small)["shapes"],
                seed=bench.SEED, warm_s=0 if args.small else .75, reps=1 if args.small else 5,
                rounds=1 if args.small else 31, widths=stage.WIDTHS)
    if args.schedule or args.wave or args.cutoff:
        del plan["widths"]
        plan["modes"] = ("both", *one_wave.MODES) if args.wave else schedule.MODES
        if args.cutoff:
            plan["modes"] = ("combined", "stagger", *cutoff.MODES)
    result = dict(plan=plan, cases=[], complete=False)
    try:
        # Keep the challenge image and controls identical to the main study,
        # but do not launch challenges or hold gates during no-stop samples.
        ext, p, _ = bench.setup(meta, args.small)
        result.update(challenge=p.cfg, attributes=p.attrs)
        if "modes" in plan:
            variants, meta["schedules"] = {}, {}
            for mode in plan["modes"]:
                if mode in cutoff.MODES:
                    variants[mode], meta["schedules"][mode] = cutoff.compile_one(mode)
                elif mode in one_wave.MODES:
                    variants[mode], meta["schedules"][mode] = one_wave.compile_one(mode)
                else:
                    custom, meta["schedules"][mode] = schedule.compile_one(mode)
                    variants[mode] = schedule.Variant(ext, custom)
        else:
            custom, meta["stage"] = stage.compile_set(stage.WIDTHS)
            compiler, meta["compiler_control"] = stage.compile_set((-1,))
            variants = dict(reg3=stage.Variant(ext, compiler, -1))
            variants.update({f"save{n}": stage.Variant(ext, custom, n) for n in stage.WIDTHS})
        clocks = None if args.small else rows.Clocks(every=.05)
        with torch.cuda.stream(p.lo):
            for shape in plan["shapes"]:
                result["cases"].append(measure(ext, variants, p.lo, p.flag, plan, clocks, shape))
            p.lo.synchronize()
        path = build.tree()
        require(meta["build"] == build.info(build.sources(path)), "base changed")
        if "modes" in plan:
            for name in plan["modes"]:
                module = one_wave if name in one_wave.MODES else schedule
                if name in cutoff.MODES:
                    module = cutoff
                expected = build.info(module.sources(path, name))
                require(meta["schedules"][name] == expected, "schedule changed")
        else:
            for name, widths in (("stage", stage.WIDTHS), ("compiler_control", (-1,))):
                require(meta[name] == build.info(stage.sources(path, widths), stage.flags(widths)), "build changed")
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
