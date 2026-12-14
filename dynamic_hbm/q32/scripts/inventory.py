"""Inventory experiment. No direct challenge and no throughput inference in this run."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from hbm32.memory import Meter
from hbm32.runner import Profile, demand, geometry, layers_of

from kvproof.record import header_for
from kvproof.serve import close_llm, run_stream
from kvproof.transcript import Transcript


class Inventory:
    def __init__(self, llm, req, meter):
        self.transcript = Transcript(header_for(layers_of(llm)), [r.public() for r in req])
        self.meter = meter
        self.slots = np.empty(0, dtype=np.int64)
        self.seen = set()
        self.seen_blocks = set()
        torch.cuda.reset_peak_memory_stats()

    def after_forward(self, event, slots):
        self.slots = slots.cpu().numpy().copy()
        self.forward = torch.cuda.memory_allocated()

    def settle(self, event, accepted):
        try:
            self.transcript.apply(event, accepted)
        except Exception:
            print("rejected", event)
            raise
        rep = self.transcript.replay
        expected = np.array(
            [
                rep._maps[r][x // 16] * 16 + x % 16
                for r, p, n in event["write"]
                for x in range(p, p + n)
            ],
            dtype=np.int64,
        )
        if not np.array_equal(expected, self.slots) or len(set(self.slots)) != len(self.slots):
            raise ValueError("worker/scheduler mismatch")
        if len(expected) and not (rep.owners[expected, 0] == rep.step).all():
            raise ValueError("slot was not attributed to this forward")
        repurpose = sum(x in self.seen for x in self.slots)
        self.seen.update(self.slots.tolist())
        blocks = [b for _, _, b in event["bind"]]
        reuse = sum(x in self.seen_blocks for x in blocks)
        self.seen_blocks.update(blocks)
        batch = len(event["write"])
        mode = (
            "released"
            if not batch
            else ("decode" if batch == len(expected) else "prefill_or_mixed")
        )
        self.meter.sample(
            mode,
            step=rep.step,
            rows=len(expected),
            batch=batch,
            max_position=max((p + n for r, p, n in event["write"]), default=0),
            live=int(rep.active.sum()),
            stale=int(np.sum((rep.owners[:, 0] > 0) & ~rep.active)),
            written=len(self.seen),
            rewrites=repurpose,
            reuses=reuse,
            binds=len(blocks),
            releases=len(event["release"]),
            forward_allocated=self.forward if batch else None,
            detail=not batch or rep.step in (1, 2, 12, 24, 40, 64, 128, 150, 192, 240),
        )
        self.slots = np.empty(0, dtype=np.int64)
        torch.cuda.reset_peak_memory_stats()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--blocks", type=int, default=7168)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--workload", choices=["map", "small", "decode", "tight"], default="map")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    profile = Profile(
        graph=not args.eager,
        blocks=args.blocks,
        batch=args.batch,
        tokens=args.tokens,
        context=args.context,
    )
    m = Meter()
    m.sample("cuda_init", detail=True)
    with m.initialization():
        llm = profile.open()
    try:
        g = geometry(llm)
        print(g)
        m.sample("idle_before", detail=True)
        req = demand(args.workload)
        sink = Inventory(llm, req, m)
        stats, out = run_stream(llm, req, sink)
        sink.transcript.finish()
        time.sleep(0.25)
        m.sample("idle_after", detail=True)
        torch.cuda.empty_cache()
        m.sample("idle_trim", detail=True)
        notes = dict(
            info=m.info,
            profile=profile.json(),
            geometry=g,
            run=stats,
            workload=args.workload,
            series=m.series,
        )
        args.out.write_text(json.dumps(notes, indent=1) + "\n")
        print(stats)
        for row in m.series:
            if "pools" in row:
                print(
                    row["label"],
                    row.get("step", "-"),
                    {
                        k: round(row[k] / 2**20, 2)
                        for k in [
                            "free",
                            "driver_or_other",
                            "allocated",
                            "reserved",
                            "requested",
                            "peak_requested",
                        ]
                    },
                )
    finally:
        close_llm(llm)


if __name__ == "__main__":
    main()
