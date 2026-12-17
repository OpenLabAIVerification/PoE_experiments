"""Use the worker's pre-announcement split, reporting its CPU preparation cost separately."""
from argparse import ArgumentParser
import gc
import os
from pathlib import Path
import time

import torch

from checks import Row
from commit import Fixture, bench, tails
import publication
import responder
import responder_p2
import seedfill


class Prepared(bench.Run):
    collection = None

    def attach(self):
        stats = super().attach()
        if self.collection is not None:
            ranges = self.collection.spans
            stages = self.x.rsp.stages().tolist()
            for record, stage in zip(self.replies, stages, strict=True):
                begin, ready = stage[3], stage[6]
                record["gc_overlap_ns"] = sum(max(0, min(b, ready)-max(a, begin)) for a, b, _ in ranges)
            stats["collections"] = [[g, b-a] for a, b, g in ranges]
        return stats

    def double(self, step):
        self.x.pub.prepare(step)
        return super().double(step)

    def once(self, step, stage, delay=None):
        ns = 0
        if stage:
            start = time.perf_counter_ns()
            self.x.pub.prepare(step)
            ns = time.perf_counter_ns()-start
        result = super().once(step, stage, delay)
        result["prepare_ns"] = ns
        return result


class Collections:
    def __init__(self):
        self.spans = []

    def __call__(self, phase, info):
        if phase == "start":
            self.start = time.monotonic_ns()
        elif hasattr(self, "start"):
            self.spans.append((self.start, time.monotonic_ns(), info["generation"]))


def main():
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--trials", type=int, default=6)
    p.add_argument("--trace-gc", action="store_true")
    p.set_defaults(check=False)
    a = p.parse_args()
    assert min(a.rounds, a.trials, a.chunk) > 0 and not os.getenv("B3K_DB")
    row = Row(__file__, a, [bench.SOURCE, responder_p2.CHAIN, Path(seedfill.lab.__file__), *seedfill.SOURCES,
                            *publication.SOURCES])
    row.meta["responder_sha256"] = responder.digest(p2=True)
    cases = bench.placements(Path(os.environ["CT"]), False)
    if a.pilot:
        cases = [(role, i, s) for role, i, s in cases if i in {"prefill": (4, 6, 60), "decode": (5, 28, 2721)}[role]]
    x = Fixture(False, max(max(len(s.rows), len(s.rs)) for _, _, s in cases))
    x.pub = publication.Publication(x)
    assert a.chunk <= x.ld_scratch.nbytes // 32
    x.pub.chunk = a.chunk
    x.pub.warm(x.ctl.data_ptr())
    bench.Run = Prepared
    with torch.cuda.stream(torch.cuda.Stream()):
        sizes = tails(x, False)
        if a.trace_gc:
            gc.callbacks.append(collector := Collections())
            Prepared.collection = collector
        try:
            data = bench.measure(x, cases, a)
        finally:
            if a.trace_gc:
                gc.callbacks.remove(collector)
    for c in data["cases"]:
        c["device_digest"] = c["imports"] + c["new"] > 32
    data.update(trace_gc=a.trace_gc, seed=bench.SEED, slots=x.slot_count, chunk=x.pub.chunk, sizes=sizes,
                extra_device_bytes=x.pub.dk.nbytes,
                extra_host_bytes=x.pub.digest.nbytes+x.pub.seen.nbytes, check=False, pilot=a.pilot,
                pages=len(x.ch.pt), lanes=x.ch.nlanes, rounds_per_lane=x.ch.S)
    row.save(data)


if __name__ == "__main__":
    main()
