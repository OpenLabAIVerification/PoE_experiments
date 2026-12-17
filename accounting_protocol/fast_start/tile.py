"""FP8 GEMM stop inside a tile. Run --small under memcheck before the timing job.

    python fast_start/tile.py OUT.json [--small]

Each graph contains vLLM alone or (interruptible GEMM, gate, original mode 3).
A native thread requests a park at a random time and releases it independently
of stream synchronization. Forced cuts check partial output before any resume.
"""
import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import tile_ext
from tile_ext import HERE, LAB
import b3k
import igemm
from igemm_test import SHAPES
import layer
from pause_host import Park
from prefill_runs import identical, request
import rows
from tile_tables import counts

CASES = [(32768, 8192), (40952, 8184)]
GATE = 7
HOLD_US = 2000
SEED = 147
DONE = 2 ** 31 - 1
EMPTY = -2 ** 31


def files():
    return ([HERE / f for f in ("tile_ext.py", "tile_step.cuh", "tile_tables.py")]
            + [LAB / f for f in ("igemm.py", "igemm.cu", "pause_latch.cuh", "igemm_test.py", "layer.py",
                                  "pause_host.py", "park.cpp", "prefill_runs.py", "rows.py")]
            + [HERE.parent / "src" / f for f in ("b3k.py", "paths.py", "rowmeta.py")])


def shapes(small):
    if small:
        # At least two full iterations on each CTA. Exercise the ragged last
        # M tile in pingpong and both consumer groups in cooperative.
        yield None, "small_pp", 1016, 5120, 1024, 0
        yield None, "small_co", 2048, 5120, 1024, 1
        return
    for context, m in CASES:
        for name, (n, k, cfg) in SHAPES.items():
            yield context, name, m, n, k, cfg if m == 8192 else 0


def check_partial(out, ref, tm, written):
    # The first word labels each tile. Check *all* its bytes, including the
    # visible rows of a ragged last tile, against either the poison or vLLM.
    missing = torch.isnan(out[::tm, ::128])
    if int((~missing).sum()) != written:
        return False
    mask = missing.repeat_interleave(tm, 0).repeat_interleave(128, 1)[:out.size(0)]
    return identical(out, torch.where(mask, torch.full_like(ref, float("nan")), ref))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def measure(shape, ctl, park, stream, gen, rng, plan, clocks):
    context, name, m, n, k, cfg = shape
    tm, steps = (128, 256)[cfg], k // 128
    tiles = ((m + tm - 1) // tm) * (n // 128)
    result = dict(context=context, name=name, m=m, n=n, k=k, tile_m=tm, tile_n=128, tile_k=128,
                  steps=steps, tiles=tiles, forced=[], no_stop={}, trials=[], stalls=[])
    print("setting up", shape, flush=True)
    a = torch.empty(m, k, dtype=layer.FP8, device="cuda")
    w = torch.empty(n, k, dtype=layer.FP8, device="cuda")
    layer.fill_fp8(a, gen)
    layer.fill_fp8(w, gen)
    sa = (0.5 + torch.rand(m, 1, device="cuda", generator=gen)) * 0.01
    sb = torch.full((1, 1), 0.02, device="cuda")
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    args = out, a, w.t(), sa, sb
    ptr = ctl.data_ptr()
    progress = torch.zeros(512, dtype=torch.int32, device="cuda")

    def resume():
        igemm.gemm(*args, cfg, 3, ptr, progress)

    def launch(which):
        if which == "vllm":
            torch.ops._C.cutlass_scaled_mm(*args, None)
            return
        if which == "step":
            tile_ext.ext().igemm(*args, cfg, ptr, progress, -1)
        else:
            igemm.gemm(*args, cfg, 1, ptr, progress)
        b3k.ext().gate(ptr, GATE)
        resume()

    def poison():
        out.fill_(float("nan"))
        progress[256:].fill_(EMPTY)

    def snapshot():
        words = progress.cpu().tolist()
        encoded = [v for v in words[256:] if v != EMPTY]
        require(encoded and words[256:256 + len(encoded)] == encoded, "missing CTA counters")
        require(result.setdefault("ctas", len(encoded)) == len(encoded), "grid size changed")
        return words[:len(encoded)], encoded

    launch("vllm")
    ref = out.clone()
    require(bool(torch.isfinite(ref).all()), "nonfinite reference")
    # Cut just before the first grant, inside the pipeline, and across the
    # pingpong handoff. Inspect the first pass before the resume can hide it.
    cuts = ([0, 1, steps - 1, steps, steps + 1, 2 * steps - 1] if plan["small"]
            else [steps + steps // 2])
    for cut in cuts:
        poison()
        tile_ext.ext().igemm(*args, cfg, ptr, progress, cut)
        points, encoded = snapshot()
        work = counts(encoded, steps, tiles)
        expected = [cut // steps] * len(encoded)
        require(points == expected and encoded == [~cut] * len(encoded), "wrong forced cut or resume point")
        partial = check_partial(out, ref, tm, work["committed_tiles"])
        require(partial, f"{name} partial store before resume")
        resume()
        same = identical(out, ref)
        require(same, f"{name} forced resume differs from vLLM")
        result["forced"].append(dict(after=cut, partial_exact=partial, identical=same, **work))
    print("forced cuts checked", name, flush=True)

    def capture(which, reps):
        launch(which)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(reps):
                launch(which)
        poison()
        graph.replay()
        ok = identical(out, ref)
        require(ok, f"{name} {which} no-stop mismatch")
        if which == "step":
            points, encoded = snapshot()
            work = counts(encoded, steps, tiles)
            require(points == [DONE] * len(encoded) and work["committed_tiles"] == tiles,
                    "incomplete no-stop pass")
        result["no_stop"][f"{which}_{reps}"] = ok
        return graph

    variants = ["vllm", "tile", "step"]
    singles = {v: capture(v, 1) for v in variants}
    reps = plan["reps"]
    graphs = singles if reps == 1 else {v: capture(v, reps) for v in variants}

    def monitor(variant, phase, start):
        elapsed = time.monotonic_ns() - start
        if elapsed > 500_000_000:
            stall = dict(variant=variant, phase=phase, start_utc_ns=time.time_ns() - elapsed,
                         wall_ms=elapsed / 1e6)
            result["stalls"].append(stall)
            print("slow graph", stall, flush=True)

    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def timed(variant):
        start = time.monotonic_ns()
        begin.record()
        graphs[variant].replay()
        end.record()
        end.synchronize()
        monitor(variant, "no_stop", start)
        return begin.elapsed_time(end) / reps

    if clocks:
        clocks.on = True
    deadline = time.monotonic() + plan["warm_s"]
    while time.monotonic() < deadline:
        for variant in variants:
            timed(variant)
    # Step, comparator, comparator, step. Both direct paired costs use the
    # unmodified comparator as denominator.
    times, ratios = rows.paired_rounds(timed, "step", variants, plan["rounds"], SEED)
    result["ms"] = times
    result["step_over"] = {v: [1 / x for x in a] for v, a in ratios.items()}

    # Match the fraction of a single GEMM's own duration across methods.
    for i in range(plan["pauses"]):
        fraction = float(rng.uniform(.05, .85))
        for variant in rng.permutation(["tile", "step"]).tolist():
            poison()
            stream.synchronize()
            delay = fraction * float(np.median(times[variant])) * 1000
            start = time.monotonic_ns()
            r = request(park, singles[variant].replay, stream, delay, HOLD_US)
            monitor(variant, "request", start)
            require(r["gate_id"] in (-1, GATE), "unexpected gate")
            same = identical(out, ref)
            require(same, f"{name} {variant} request differs from vLLM")
            if variant == "step":
                points, encoded = snapshot()
                require(points == [DONE] * len(encoded), "incomplete resume")
                work = counts(encoded, steps, tiles)
                require(not work["stopped_ctas"] or r["gate_id"] == GATE, "stop missed its gate")
                # One signed grant count per cluster. Partners have already
                # been checked for agreement. A negative value v means ~v
                # grants before stopping. Mode 3 leaves this area intact.
                r["cluster_counts"] = encoded[::2]
            result["trials"].append(dict(variant=variant, pair=i, fraction=fraction, delay_us=delay,
                                         identical=same, **r))
    if clocks:
        clocks.on = False
    print("completed", shape, "parks", sum(r["pause_us"] is not None for r in result["trials"]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    meta["generated_sha256"] = tile_ext.digest(tile_ext.sources())
    meta["cutlass_headers"] = "CUTLASS 4.2.1 installed with vLLM"
    plan = dict(small=args.small, seed=SEED, hold_us=HOLD_US, gate_id=GATE, warm_s=0 if args.small else .75,
                reps=1 if args.small else 3, rounds=1 if args.small else 21, pauses=1 if args.small else 64)
    print("compiling", flush=True)
    tile_ext.ext()
    igemm.ext()
    b3k.ext()
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    # Keep the transient native library under the new study's scratch area.
    scratch = Path(os.environ["POE_SCRATCH"]) / "lab-fast-start" / "tile"
    with patch.dict(os.environ, POE_SCRATCH=str(scratch)):
        park = Park(ctl.numpy())
    clocks = None if args.small else rows.Clocks(every=.05)
    stream = torch.cuda.Stream()
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    with torch.cuda.stream(stream):
        cases = [measure(s, ctl, park, stream, gen, rng, plan, clocks) for s in shapes(args.small)]
        stream.synchronize()
    require(meta["generated_sha256"] == tile_ext.digest(tile_ext.sources()), "generated sources changed")
    result = dict(meta=rows.recheck(meta, __file__, files()), plan=plan, cases=cases,
                  clocks=clocks.summary() if clocks else None)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
