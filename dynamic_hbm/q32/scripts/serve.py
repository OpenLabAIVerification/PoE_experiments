"""One integrated recording or independent all-step replay. The latter is a private control."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import torch
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage, read
from hbm32.memory import Meter
from hbm32.online import Service, Window, initialize, prewarm, request_stream
from hbm32.runner import Profile

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


def execute():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("record", "replay"))
    ap.add_argument("name")
    ap.add_argument("--public", type=Path, default=RESULTS)
    ap.add_argument("--private", type=Path, default=PRIVATE)
    ap.add_argument(
        "--workload",
        choices=("small", "proof", "tight", "map", "compact", "stream", "decode", "extended"),
        default="proof",
    )
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=8123)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--pad", type=int, default=3208)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=7168)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--prefix", action="store_true")
    ap.add_argument("--weights", action="store_true")
    ap.add_argument("--random", action="store_true")
    capture_opts = ap.add_mutually_exclusive_group()
    capture_opts.add_argument("--extract", type=int)
    capture_opts.add_argument(
        "--snapshot", type=int, help="copy only one private directory boundary during replay"
    )
    ap.add_argument("--follow", action="store_true", help="private replay of a still-growing trace")
    args = ap.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        ap.error("use a new test name")
    public = args.public / args.name
    private = args.private / args.name
    replay = args.mode == "replay"
    if args.follow and not replay:
        ap.error("only replay can follow the recording")
    capture = None
    if replay:
        meta = read(public / "metadata.json")
        profile = Profile(**meta["profile"])
        blind = (private / "blind.bin").read_bytes()
        plan = read(private / "plan.json")
        size = meta["window"]
        pad = meta["image"]["pad"] >> 20
        if args.extract is not None:
            capture = Window(private / f"window_{args.extract}", args.extract, size)
        if args.snapshot is not None:
            if args.snapshot <= 0 or args.snapshot % size:
                ap.error("snapshot requires a positive directory boundary")
            capture = Window(private / f"snapshot_{args.snapshot}", args.snapshot, size)
            capture.end = capture.start
    else:
        if args.extract is not None or args.snapshot is not None:
            ap.error("capture from a later private replay")
        private.mkdir(mode=0o700)
        public.mkdir()
        profile = Profile(
            args.blocks, args.batch, args.tokens, args.context, not args.eager, args.prefix
        )
        plan = dict(name=args.workload, seed=args.seed, reps=args.reps)
        (private / "plan.json").write_bytes(encode(plan))
        size = args.window
        pad = args.pad
        blind = os.urandom(32)
    dest = public / f"{args.mode}.json"
    if dest.exists():
        raise FileExistsError(dest)
    forced = (
        {1090: "bulk", 1091: "scatter", 1092: "chunk_c2"}
        if plan["name"] == "proof"
        else {1: "chunk_c2", 3: "bulk", 5: "scatter"}
    )
    req = request_stream(**plan)
    meter = Meter()
    meter.sample("context")
    start = perf_counter()
    llm = profile.open()
    sink = None
    try:
        meter.sample("new_llm", detail=True)
        torch.cuda.empty_cache()
        image = ServingImage(
            llm, blind, pad, max_records=AUDIT.records, verify_weights=args.weights
        )
        prewarm(image)
        writer, state = initialize(image, req, profile, size, blind)
        meter.sample("prepared", detail=True)
        print("initialized in", perf_counter() - start)
        torch.cuda.reset_peak_memory_stats()
        sink = Service(
            image,
            writer,
            state,
            public=public,
            private=private,
            replay=replay,
            follow=args.follow,
            mode="random" if args.random else "fixed",
            forced=forced,
            window=capture,
            verbose=True,
        )
        stats, _ = run_stream(llm, req, sink)
        row = meter.sample("served", detail=True)
        evidence = sink.verify_final()
        if args.follow:
            from time import sleep

            for _ in range(1200):
                if (public / "record.json").exists():
                    break
                sleep(0.1)
        if replay and evidence != read(public / "record.json")["evidence"]:
            raise ValueError("terminal evidence mismatch")
        if capture and not capture.saved:
            raise ValueError("missing anchor")
        if not replay:
            (public / "service_times.json").write_bytes(encode(sink.times) + b"\n")
        out = dict(
            info=meter.info,
            evidence=evidence,
            run=stats,
            setup_s=image.costs,
            series=meter.series,
            cuda_gap=row["capacity"] - image.profile["total"],
            nvml_gap=row["nvml_total"] - image.profile["total"],
            capture_start=args.extract,
            followed=args.follow,
        )
        if args.snapshot is not None:
            out["snapshot"] = args.snapshot
        print(evidence, stats, "gap", out["cuda_gap"])
        dest.write_bytes(encode(out) + b"\n")
    finally:
        if sink:
            sink.abort()
        close_llm(llm)


if __name__ == "__main__":
    execute()
