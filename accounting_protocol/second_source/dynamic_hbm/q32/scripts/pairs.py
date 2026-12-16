"""Balanced comparisons on the same live replica. The witness rate stays fixed."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage
from hbm32.memory import Meter
from hbm32.online import Service, initialize, prewarm, request_stream
from hbm32.runner import Profile, demand

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--public", type=Path, default=RESULTS)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=9126)
    parser.add_argument(
        "--order",
        choices=("balanced", "base", "online"),
        default="balanced",
        help="specify a starting leg for one half of a two-board crossover",
    )
    parser.add_argument("--pad", type=int, default=3208)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--blocks", type=int, default=7168)
    parser.add_argument(
        "--bare", action="store_true", help="release all optional buffers before the baseline"
    )
    parser.add_argument(
        "--workload", choices=("compact", "map", "decode", "extended"), default="compact"
    )
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if (
        args.pairs <= 0
        or args.reps <= 0
        or Path(args.name).name != args.name
        or (args.pairs % 2 if args.order == "balanced" else args.pairs != 1)
    ):
        raise ValueError("use balanced pairs or one explicit pair for a crossover and a new name")
    public = args.public / args.name
    private = args.private / args.name
    public.mkdir()
    private.mkdir(mode=0o700)
    m = Meter()
    m.sample("context")
    big = args.workload == "map"
    profile = Profile(
        args.blocks,
        64 if big else 16,
        1024 if big else 128,
        8192 if big or args.workload == "extended" else 4096,
        not args.eager,
        big or args.prefix,
    )
    llm = profile.open()
    results = []
    try:
        torch.cuda.empty_cache()
        img = ServingImage(llm, os.urandom(32), args.pad, max_records=AUDIT.records)
        prewarm(img)
        profile_data = img.profile
        if args.bare:
            img = None
            gc.collect()
            torch.cuda.empty_cache()
        run_stream(llm, demand("tight"), lean_baseline=True)
        for i in range(args.pairs):
            seed = args.seed + i
            req = request_stream(args.workload, seed, args.reps)
            base_first = i % 2 == 0 if args.order == "balanced" else args.order == "base"
            a = {
                "pair": i,
                "seed": seed,
                "order": ["base", "online"] if base_first else ["online", "base"],
            }
            for tag in a["order"]:
                if profile.prefix and not llm.reset_prefix_cache():
                    raise RuntimeError("could not reset prefix state before this leg")
                if args.bare:
                    gc.collect()
                    torch.cuda.empty_cache()
                start = perf_counter()
                if not args.bare:
                    img.initialize()
                elif tag == "online":
                    img = ServingImage(llm, os.urandom(32), args.pad, max_records=AUDIT.records)
                    if img.profile != profile_data:
                        raise ValueError("profile drift")
                    prewarm(img)
                sink = None
                if tag == "online":
                    pid = private / str(i)
                    out = public / str(i)
                    pid.mkdir(mode=0o700)
                    out.mkdir()
                    (pid / "plan.json").write_bytes(
                        encode(dict(name=args.workload, seed=seed, reps=args.reps))
                    )
                    blind = os.urandom(32)
                    img.engine.blind = blind
                    writer, state = initialize(img, req, profile, args.window, blind)
                    sink = Service(
                        img,
                        writer,
                        state,
                        public=out,
                        private=pid,
                        mode="quiet" if args.quiet else "random",
                        verbose=args.reps > 1,
                    )
                setup = perf_counter() - start
                torch.cuda.reset_peak_memory_stats()
                a[tag + "_preallocated"] = torch.cuda.memory_allocated()
                if args.reps > 1:
                    print(
                        "enter", tag, "initialization", setup, "allocated", a[tag + "_preallocated"]
                    )
                try:
                    stats, answers = run_stream(llm, req, sink, lean_baseline=(sink is None))
                except BaseException:
                    if sink:
                        sink.abort()
                    raise
                row = m.sample(f"{tag}_{i}")
                h = hashlib.sha256(encode(answers)).hexdigest()
                if a.setdefault("_private_match", h) != h:
                    raise ValueError("outputs differ")
                a[tag] = dict(
                    initialize_s=setup,
                    outputs=stats["outputs"],
                    seconds=stats["seconds"],
                    rate=stats["outputs"] / stats["seconds"],
                    free=row["free"],
                    peak_reserved=row["peak_reserved"],
                )
                if sink:
                    a[tag]["setup_details"] = img.costs
                    start = perf_counter()
                    a[tag]["evidence"] = sink.verify_final()
                    a[tag]["final_check_s"] = perf_counter() - start
                    (out / "service_times.json").write_bytes(encode(sink.times) + b"\n")
                    if args.workload == "extended":
                        if stats["preemptions"] or stats["resumes"]:
                            raise ValueError("unscored long-context demand")
                        evidence = a[tag]["evidence"]
                        data = dict(
                            info=m.info,
                            evidence=evidence,
                            run=stats,
                            setup_s=img.costs,
                            series=m.series,
                            cuda_gap=row["capacity"] - img.profile["total"],
                            nvml_gap=row["nvml_total"] - img.profile["total"],
                        )
                        (out / "record.json").write_bytes(encode(data) + b"\n")
                    if args.bare:
                        sink = img = writer = state = None
                if args.reps > 1:
                    print("finish", tag, stats["seconds"], stats["outputs"])
                    (public / (tag + "_time.json")).write_text(json.dumps(a[tag], indent=2) + "\n")
            del a["_private_match"]
            a["outputs_match"] = True
            a["loss_pct"] = 100 * (1 - a["online"]["rate"] / a["base"]["rate"])
            results.append(a)
            (public / "pairs.json").write_text(
                json.dumps(
                    dict(
                        profile=profile.json(),
                        info=m.info,
                        image=profile_data,
                        workload=args.workload,
                        window=args.window,
                        quiet=args.quiet,
                        bare=args.bare,
                        reps=args.reps,
                        order=args.order,
                        pairs=results,
                        median_loss_pct=median(d["loss_pct"] for d in results),
                    ),
                    indent=2,
                )
                + "\n"
            )
            print(
                "pair",
                i,
                a["online"]["seconds"],
                a["base"]["seconds"],
                "loss",
                round(a["loss_pct"], 2),
                a["online"]["evidence"]["answers"],
            )
    finally:
        close_llm(llm)


if __name__ == "__main__":
    main()
