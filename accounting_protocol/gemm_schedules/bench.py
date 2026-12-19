"""Cross each existing prefill GEMM with both CUTLASS schedules, unchanged kernels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FAST = HERE.parent / "fast_start"
sys.path.insert(0, str(FAST))
import tile
from tile import (b3k, igemm, layer, rows, tile_ext, counts, identical, require,
                  request, GATE, HOLD_US, EMPTY, DONE, SHAPES)

SEED = 9276
SCHEDULES = ["pp", "co"]
HOOKS = [s + "_" + method for s in SCHEDULES for method in ("tile", "step")]
VARIANTS = ["vllm", "gate", "pp_plain", "co_plain", *HOOKS]


def files():
    return [FAST / "tile.py", *tile.files()]


def sources():
    return dict(step=tile_ext.digest(tile_ext.sources()), boundary=tile_ext.digest(igemm.patched_sources()))


def shapes(small):
    if small:
        return [("check", m, 5120, 1024) for m in (2048, 2040)]
    return [(name, m, n, k) for m in (8192, 8184) for name, (n, k, _) in SHAPES.items()]


def digest(t):
    return hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).cpu().numpy())).hexdigest()


class Problem:
    def __init__(self, shape, ctl, stream, seed):
        self.name, self.m, self.n, self.k = shape
        self.stream, self.ctl, m, n, k = stream, ctl, self.m, self.n, self.k
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.a = torch.empty(m, k, dtype=layer.FP8, device="cuda")
        self.w = torch.empty(n, k, dtype=layer.FP8, device="cuda")
        layer.fill_fp8(self.a, gen)
        layer.fill_fp8(self.w, gen)
        self.sa = (0.5 + torch.rand(m, 1, device="cuda", generator=gen)) * 0.01
        self.sb = torch.full((1, 1), 0.02, device="cuda")
        self.out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        self.args = (self.out, self.a, self.w.t(), self.sa, self.sb)
        self.ptr = ctl.data_ptr()
        self.progress = None
        self.steps = k // 128
        self.launch("vllm")
        self.ref = self.out.clone()
        require(bool(torch.isfinite(self.ref).all()), "nonfinite vLLM reference")

    def inputs(self):
        return {k: digest(getattr(self, k)) for k in ("a", "w", "sa", "sb")}

    def launch(self, variant):
        if variant in ("vllm", "gate"):
            torch.ops._C.cutlass_scaled_mm(*self.args, None)
            if variant == "gate":
                b3k.ext().gate(self.ptr, GATE)
            return
        schedule, kind = variant.split("_")
        cfg = SCHEDULES.index(schedule)
        if kind == "plain":
            igemm.gemm(*self.args, cfg, 0, self.ptr, self.progress)
            return
        if kind == "step":
            tile_ext.ext().igemm(*self.args, cfg, self.ptr, self.progress, -1)
        elif kind == "tile":
            igemm.gemm(*self.args, cfg, 1, self.ptr, self.progress)
        else:
            raise ValueError(variant)
        b3k.ext().gate(self.ptr, GATE)
        igemm.gemm(*self.args, cfg, 3, self.ptr, self.progress)

    def poison(self):
        self.out.fill_(float("nan"))
        if self.progress is not None:
            self.progress[256:].fill_(EMPTY)

    def snapshot(self, cfg, forced=None):
        words = self.progress.cpu().tolist()
        encoded = [v for v in words[256:] if v != EMPTY]
        require(encoded and words[256:256 + len(encoded)] == encoded, "missing counters")
        points = [DONE if forced is None else forced // self.steps] * len(encoded)
        require(points == words[:len(points)], "wrong resume points")
        if forced is not None:
            require(encoded == [~forced] * len(encoded), "wrong forced cut")
        tm = (128, 256)[cfg]
        tiles = ((self.m + tm - 1) // tm) * (self.n // 128)
        return dict(cluster_counts=encoded[::2], **counts(encoded, self.steps, tiles))

    def forced(self, schedule, cut):
        cfg = SCHEDULES.index(schedule)
        self.poison()
        tile_ext.ext().igemm(*self.args, cfg, self.ptr, self.progress, cut)
        work = self.snapshot(cfg, cut)
        require(tile.check_partial(self.out, self.ref, (128, 256)[cfg], work["committed_tiles"]),
                "wrong intermediate tiles")
        igemm.gemm(*self.args, cfg, 3, self.ptr, self.progress)
        require(identical(self.out, self.ref), "bad forced resume")
        return dict(schedule=schedule, cut=cut, partial_exact=True, exact=True, **work)

    def capture(self, name, reps):
        self.launch(name)
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            for _ in range(reps):
                self.launch(name)
        self.validate(name, graph)
        return graph

    def validate(self, name, graph):
        self.poison()
        graph.replay()
        require(identical(self.out, self.ref), "wrong dry result for " + name)
        if name.endswith("_step"):
            require(not self.snapshot(SCHEDULES.index(name[:2]))["stopped_ctas"], "unexpected stop")


def measure(shape, ctl, park, stream, plan, index, clocks):
    seed = plan["seed"] + index
    rng = np.random.default_rng(seed)
    print("GEMM", *shape, flush=True)
    b = Problem(shape, ctl, stream, seed)
    b.progress = torch.zeros(512, dtype=torch.int32, device="cuda")
    before = b.inputs()
    record = dict(name=b.name, m=b.m, n=b.n, k=b.k, input_sha256=before, ref_sha256=digest(b.ref))
    steps = b.steps
    cuts = [0, 1, steps-1, steps, steps+1, 2*steps-1] if plan["small"] else [steps + steps//2]
    record["forced"] = [b.forced(s, cut) for s in SCHEDULES for cut in cuts]
    reps = plan["reps"]
    singles = {v: b.capture(v, 1) for v in VARIANTS}
    graphs = singles if reps == 1 else {v: b.capture(v, reps) for v in VARIANTS}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def timed(v):
        start.record(stream)
        graphs[v].replay()
        end.record(stream)
        end.synchronize()
        return start.elapsed_time(end)/reps

    deadline = time.monotonic() + plan["warm_s"]
    while time.monotonic() < deadline:
        for v in VARIANTS:
            timed(v)
    # A separate direct reference pair for every comparison, randomized
    # within each round. Keep every time and its position for offline checks.
    pairs = [("vllm", v) for v in VARIANTS[1:]]
    pairs.extend((s+"_plain", s+"_step") for s in SCHEDULES)
    pairs.append(("pp_step", "co_step"))
    rounds = []
    if clocks:
        clocks.on = True
    for _ in range(plan["rounds"]):
        samples = []
        for j in rng.permutation(len(pairs)):
            a, x = pairs[j]
            ms = [timed(v) for v in (a, x, x, a)]
            samples.append(dict(base=a, test=x, ms=ms))
        rounds.append(samples)
    if clocks:
        clocks.on = False
    record.update(rounds=rounds, dry_exact=True)
    for name in VARIANTS:
        b.validate(name, graphs[name])
    def values(n):
        return [r["ms"] for sample in rounds for r in sample if r["base"] == "vllm" and r["test"] == n]
    print("paired change %", {n: round(100*(float(np.median([(b+c)/(a+d)
          for a, b, c, d in values(n)]))-1), 2) for n in VARIANTS[1:]}, flush=True)
    # Timed separately. One native request per single-call graph.
    scale = {n: float(np.median([v for t in values(n) for v in t[1:3]]))*1000 for n in HOOKS}
    trials = []
    if clocks:
        clocks.on = True
    for pair, f in enumerate(((rng.permutation(plan["requests"])+.5)/plan["requests"]).tolist()):
        for n in rng.permutation(HOOKS).tolist():
            b.poison()
            stream.synchronize()
            delay = f*scale[n]
            r = request(park, singles[n].replay, stream, delay, HOLD_US)
            require(r["gate_id"] in (-1, GATE), "unexpected gate")
            require(identical(b.out, b.ref), "request mismatch " + n)
            if n.endswith("_step"):
                work = b.snapshot(SCHEDULES.index(n[:2]))
                require(not work["stopped_ctas"] or r["gate_id"] == GATE, "aborted without park")
                r.update(work)
            trials.append(dict(variant=n, pair=pair, fraction=f, delay_us=delay, exact=True, **r))
    if clocks:
        clocks.on = False
    require(b.inputs() == before, "inputs changed")
    record.update(inputs_exact=True, trials=trials)
    print("parks", sum(r["pause_us"] is not None for r in trials), "of", len(trials), flush=True)
    return record


def setup(meta):
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0), "SM90 required")
    meta["generated_sha256"] = sources()
    meta["modules"] = [e.ext().__name__ for e in (tile_ext, igemm, b3k)]


def scratch():
    return Path(os.environ["POE_SCRATCH"]) / "lab-gemm-schedules"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")) and not args.out.exists(), "use live/job.sh and a fresh output")
    from vllm import _custom_ops  # noqa: F401
    meta = rows.meta(__file__, files())
    plan = dict(small=args.small, shapes=shapes(args.small), seed=SEED, hold_us=HOLD_US, gate_id=GATE,
                warm_s=0 if args.small else 1, reps=1 if args.small else 2, rounds=1 if args.small else 31,
                requests=1 if args.small else 128)
    result = dict(plan=plan, cases=[], complete=False)
    try:
        with patch.dict(os.environ, POE_SCRATCH=str(scratch())):
            setup(meta)
            ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
            park = tile.Park(ctl.numpy())
            stream = torch.cuda.Stream()
            clocks = None if args.small else rows.Clocks(every=.05)
            with torch.cuda.stream(stream):
                for i, shape in enumerate(plan["shapes"]):
                    result["cases"].append(measure(shape, ctl, park, stream, plan, i, clocks))
            stream.synchronize()
        require(meta["generated_sha256"] == sources(), "generated sources changed")
        result.update(complete=True, clocks=clocks.summary() if clocks else None)
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rows.recheck(meta, __file__, files())
        with args.out.open("x") as f:
            json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
