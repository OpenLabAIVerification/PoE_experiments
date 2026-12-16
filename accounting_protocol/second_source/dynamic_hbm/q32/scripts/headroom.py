"""Measure filling the gap with a live separate allocation during real serving."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hbm32.engine import AUDIT, BULK, SCATTER
from hbm32.image import ServingImage
from hbm32.memory import Meter
from hbm32.rows import Rows
from hbm32.runner import Profile, demand

from kvproof.record import header_for
from kvproof.serve import close_llm, run_stream, runner_of
from kvproof.transcript import Transcript


class Observer:
    def __init__(self, img, writer, req, meter):
        self.runner = runner_of(img.llm)
        self.image = img
        self.writer = writer
        self.transcript = Transcript(header_for(img.layers), [r.public() for r in req])
        self.meter = meter
        self.directory = writer.all()
        self.writes = 0

    def after_forward(self, event, slots):
        n = slots.numel()
        state = self.runner.execute_model_state
        self.writer.launch(slots, self.runner.input_ids.gpu[:n], state.hidden_states[:n])

    def settle(self, event, accepted):
        self.transcript.apply(event, accepted)
        rep = self.transcript.replay
        rows = [
            (r, k, rep._maps[r][k // 16] * 16 + k % 16)
            for r, pos, n in event["write"]
            for k in range(pos, pos + n)
        ]
        if rows:
            batch = self.writer.read()
            self.writes += len(batch)
            if not np.array_equal(batch["slot"], [s for _, _, s in rows]) or not np.array_equal(
                batch["token"], [self.transcript._tokens[r][k] for r, k, _ in rows]
            ):
                raise ValueError(f"unattributed write batch {rep.step}")
            self.directory[batch["slot"]] = batch["kv"]
        self.meter.sample(
            "served",
            step=rep.step,
            live=int(rep.active.sum()),
            stale=int(np.sum((rep.owners[:, 0] > 0) & ~rep.active)),
            rows=len(rows),
        )

    def finalize(self):
        self.transcript.finish()
        if not np.array_equal(self.directory, self.writer.all()):
            raise ValueError("unaccounted KV modification")
        self.image.check_layout()
        self.image.verify_pad()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pad", type=int, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--blocks", type=int, default=7168)
    parser.add_argument("--workload", choices=["tight", "map", "small", "decode"], default="tight")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    profile = Profile(args.blocks, args.batch, args.tokens, args.context, not args.eager)
    meter = Meter()
    meter.sample("cuda_init")
    blind = os.urandom(32)
    llm = profile.open()
    try:
        meter.sample("idle_before", detail=True)
        torch.cuda.empty_cache()
        meter.sample("trim", detail=True)
        image = ServingImage(
            llm, blind, args.pad, max_records=AUDIT.records, verify_weights=args.weights
        )
        print("image", image.profile, image.costs)
        writer = Rows(image.layers, blind, max(profile.tokens, 1024))
        meter.sample("initialized", detail=True)
        req = demand(args.workload)
        sink = Observer(image, writer, req, meter)
        meter.sample("directory", detail=True)
        # One challenge of each type to allocate launch resources before service.
        for rec in [BULK, SCATTER, AUDIT]:
            result = image.engine.run(rec, bytes(32), os.urandom(32))
            print("warmup", rec.label, result["elapsed_ns"])
        meter.sample("warm", detail=True)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        stats, _ = run_stream(llm, req, sink)
        elapsed = perf_counter() - start
        row = meter.sample("verified", detail=True)
        result = dict(
            info=meter.info,
            profile=profile.json(),
            image=image.profile,
            setup=image.costs,
            workload=args.workload,
            run=stats,
            elapsed_s=elapsed,
            series=meter.series,
            checked_slots=image.slots,
            checked_writes=sink.writes,
            cuda_gap=row["capacity"] - image.profile["total"],
            nvml_gap=row["nvml_total"] - image.profile["total"],
        )
        print(
            "Gaps",
            result["cuda_gap"],
            result["nvml_gap"],
            "free",
            min(d["free"] for d in meter.series),
        )
        args.out.write_text(json.dumps(result, indent=1) + "\n")
    finally:
        close_llm(llm)


if __name__ == "__main__":
    main()
