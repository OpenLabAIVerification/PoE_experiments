"""Check whether the CPU starves an eager stream. Time individual FA3 waves for the stop estimate.

Separate diagnostic forwards. No profiler in bench.py timing. Export the trace to scratch only, then keep
durations, counts and relative timing derived from matching the CUDA API and device correlation ids.
"""
import argparse
import json
import os
from pathlib import Path
import random
import tempfile
import time


def summarize(ops, launches):
    """Treat a GPU gap as host-late only if the next API call started after the previous GPU op ended.
    Also count ambiguous cases where the driver call was in flight at that instant.
    """
    gaps, late, overlap, missing, stalls = [], [], [], [], []
    for i, (prev, op) in enumerate(zip(ops, ops[1:]), 1):
        end = prev["ts"] + prev["dur"]
        gap = max(op["ts"] - end, 0)
        gaps.append(gap)
        api = launches.get(op["args"].get("correlation"))
        if api is None:
            missing.append(gap)
        elif api["ts"] > end:
            late.append(min(api["ts"] - end, gap))
        elif api["ts"] + api["dur"] > end:
            overlap.append(gap)
        if gap >= 100:
            stalls.append(dict(completed_ops=i, gap_us=gap, offset_us=end - ops[0]["ts"],
                               api_after_end_us=api["ts"] - end if api else None))
    fa = [k for k in ops if "FlashAttnFwdSm90" in k["name"]]
    if not fa:
        raise ValueError("no FA3 kernels")
    span = ops[-1]["ts"] + ops[-1]["dur"] - ops[0]["ts"]
    if span <= 0 or min(k["dur"] for k in fa) <= 0:
        raise ValueError("invalid CUDA trace duration")
    return dict(ops=len(ops), gates=sum("gate_kernel(" in k["name"] for k in ops),
                span_us=span, max_gap_us=max(gaps),
                gaps_us=sum(gaps), late_us=late, overlap_gaps_us=overlap, stalls=stalls,
                unpaired=len(missing), unpaired_gaps_us=sum(missing),
                fa_us=[k["dur"] for k in fa], grid=fa[0]["args"]["grid"])


def split(trace):
    # A reset is exactly two contiguous BF16 device-to-device copies before each forward.
    ev = trace["traceEvents"]
    launches = {}
    for e in ev:
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            cid = e["args"]["correlation"]
            if cid not in launches or launches[cid]["ts"] > e["ts"]:
                launches[cid] = e
    streams = {k["args"]["stream"] for k in ev if "FlashAttnFwdSm90" in k.get("name", "")
               and k.get("cat") == "kernel"}
    if len(streams) != 1:
        raise ValueError("expected FA3 on one stream")
    gpu = [k for k in ev if k.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and
           k["args"].get("stream") in streams]
    gpu.sort(key=lambda k: k["ts"])
    copies = [i for i, k in enumerate(gpu) if k["name"].startswith("Memcpy DtoD")]
    if not copies or len(copies) % 2 or any(i + 1 != j for i, j in zip(copies[::2], copies[1::2])):
        raise ValueError(f"unrecognized reset sequence: {copies}")
    edges = [*copies[::2], len(gpu)]
    return [summarize(gpu[i + 2:j], launches) for i, j in zip(edges, edges[1:])]


def trace(args):
    import bench
    import rows
    import torch

    if args.out.exists():
        raise FileExistsError(args.out)
    if not os.environ.get("POE_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("run via live/job.sh on one GPU")
    deps = [bench.__file__, *bench.FILES]
    meta = rows.meta(__file__, deps)
    lab = bench.make_lab("prefill", args.prefix, tokens=args.tokens)
    names = ["none", *bench.GRID, "g4+e8", "i+e8"]
    cfgs = {n: bench.LONG_PREFILL[n] for n in names}
    stream = torch.cuda.Stream()
    order = []
    rng = random.Random(args.seed)
    for _ in range(args.rounds):
        rng.shuffle(names)
        order.extend(names)
    clocks = rows.Clocks(every=.2)
    for cfg in cfgs.values():
        lab.attn_plan(cfg[1])
    torch.cuda.synchronize()

    def run(name):
        lab.reset()
        stream.synchronize()
        lab.forward(1, *cfgs[name])
        if args.layers > 1:
            lab.forward(args.layers - 1, *cfgs[name], start=1)
        stream.synchronize()

    scratch = Path(os.environ["POE_SCRATCH"]) / "lab-prefill-pause" / "trace"
    scratch.mkdir(parents=True, exist_ok=True)
    walls, paths = [], []
    with torch.cuda.stream(stream):
        for name in cfgs:
            run(name)
        warm = time.monotonic() + args.warm_s
        while time.monotonic() < warm:
            for name in cfgs:
                run(name)
        block = len(cfgs) if args.trace_per_round else len(order)
        for offset in range(0, len(order), block):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                clocks.on = True
                for name in order[offset:offset + block]:
                    start = time.time_ns()
                    t0 = time.monotonic_ns()
                    run(name)
                    walls.append(dict(start_utc_ns=start, wall_ms=(time.monotonic_ns() - t0) / 1e6))
                clocks.on = False
            # A later profiler can invalidate the CUDA timings of a previous one.
            with tempfile.NamedTemporaryFile(dir=scratch, suffix=".json", delete=False) as f:
                path = Path(f.name)
            prof.export_chrome_trace(str(path))
            paths.append(path)
            print("scratch trace", path, flush=True)
    samples = []
    for path in paths:
        samples.extend(split(json.loads(path.read_text())))
    results = {n: [] for n in cfgs}
    for name, summary, wall in zip(order, samples, walls, strict=True):
        if summary["unpaired"] == summary["ops"] - 1:
            raise RuntimeError("no matched launches")
        if summary["span_us"] > wall["wall_ms"] * 1000:
            raise ValueError(f"GPU span exceeds wall time for {name}")
        expected = 32 * (int(name[-1]) if "kv" in name else 1) if "+q32" in name else 1
        if len(summary["fa_us"]) != args.layers * expected:
            raise ValueError(f"wrong FA3 count for {name}")
        results[name].append(dict(**wall, **summary))
        print(name, "GPU ops", summary["ops"], "unmatched", summary["unpaired"], "late",
              len(summary["late_us"]), "max late µs", max(summary["late_us"], default=0),
              "max FA µs", max(summary["fa_us"]), flush=True)
    slow = [dict(option=k, phase="trace", **w) for k, w in zip(order, walls) if w["wall_ms"] > 500]
    out = dict(prefix=args.prefix, tokens=lab.b.M, layers=args.layers, rounds=args.rounds, warm_s=args.warm_s,
               seed=args.seed, trace_per_round=args.trace_per_round,
               slow_forwards=slow, slow_ms=500,
               configs=results, clocks=clocks.summary(), meta=rows.recheck(meta, __file__, deps))
    with args.out.open("x") as f:
        json.dump(out, f, allow_nan=False)
    for path in paths:
        path.unlink()


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--tokens", type=int, choices=[8184, 8192], required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=226)
    parser.add_argument("--trace-per-round", action="store_true", help="restart profiling between rounds")
    parser.add_argument("--warm-s", type=float, default=10)
    with torch.inference_mode():
        trace(parser.parse_args())
