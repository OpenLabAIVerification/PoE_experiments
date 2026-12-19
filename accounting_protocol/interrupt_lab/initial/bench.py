"""One projection on synthetic Qwen3 data, interleaved with installed vLLM at the same shape.

In each candidate the last piece has a gate too. Eager preparation of row
views, graph construction, correctness checks and requests run outside
the timed reference/test/test/reference graph replays.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
from gemm_schedules import bench as gemm
from gemm_schedules.bench import b3k, identical, igemm, rows, require, request

# The middle split for each projection is the earlier pause_lab g4 plan.
# Include shorter and longer pieces. Each length is a multiple of two M
# tiles of the corresponding schedule, avoiding a padded cluster at a cut.
GROUPS = {"qkv": (2,4,8), "o": (2,4), "gu": (8,11,16,32), "down": (4,5,8,16)}
SEED = 52013


def intervals(m, count, alignment):
    """Split evenly by whole clusters, with a shorter suffix if needed."""
    blocks, remainder = divmod(m, alignment)
    require(not remainder and blocks >= count, "cannot partition shape")
    q, r = divmod(blocks, count)
    cursor = 0
    for i in range(count):
        end = cursor + alignment*(q + (i < r))
        yield cursor, end
        cursor = end
    require(cursor == m, "missing rows")


class Split(gemm.Problem):
    def plans(self, groups, alignment):
        self.progress = torch.zeros(512, dtype=torch.int32, device="cuda")
        self.pieces = {}
        for g in groups:
            args = []
            for lo,hi in intervals(self.m, g, alignment):
                # K and the weight matrix remain unchanged. The output,
                # activations and their per-token scales share row boundaries.
                args.append((self.out[lo:hi], self.a[lo:hi], self.w.t(), self.sa[lo:hi], self.sb))
            self.pieces[f"stock_{g}"] = args
        return ["co_step", *self.pieces]

    def launch(self, variant):
        if not variant.startswith("stock_"):
            return super().launch(variant)
        for i, args in enumerate(self.pieces[variant], 1):
            torch.ops._C.cutlass_scaled_mm(*args, None)
            b3k.ext().gate(self.ptr, i)

    def verify_boundaries(self):
        for pieces in self.pieces.values():
            self.poison()
            lo = 0
            for args in pieces:
                torch.ops._C.cutlass_scaled_mm(*args, None)
                hi = lo + len(args[0])
                require(identical(self.out[lo:hi], self.ref[lo:hi]), "incorrect sliced output")
                if hi < self.m:
                    require(bool(torch.isnan(self.out[hi:]).all()), "wrote into later pieces")
                lo = hi
            require(identical(self.out,self.ref), "final output differs")


def measure(shape, stream, ctl, park, plan, index, clocks):
    name, m, n, k = shape
    print("GEMM", *shape, flush=True)
    seed = SEED + index
    rng = np.random.default_rng(seed)
    p = Split(shape, ctl, stream, seed)
    if plan["check"]:
        variants = p.plans((2,4,8), 256)
    else:
        alignment = 512 if gemm.SHAPES[name][2] else 256
        variants = p.plans(GROUPS[name], alignment)
    before = p.inputs()
    p.verify_boundaries()
    split_rows = {label:[len(v[0]) for v in parts] for label,parts in p.pieces.items()}
    names = ["vllm",*variants]
    singles = {v:p.capture(v,1) for v in names}
    reps = plan["reps"]
    graphs = singles if reps == 1 else {v:p.capture(v,reps) for v in names}
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record(stream)
    b.record(stream)
    stream.synchronize()

    def timed(v):
        a.record(stream)
        graphs[v].replay()
        b.record(stream)
        b.synchronize()
        return round(a.elapsed_time(b)*1e6/reps)

    deadline = time.monotonic() + plan["warm_s"]
    while time.monotonic() < deadline:
        for v in names:
            timed(v)
    rounds, trials = [], []
    if clocks:
        clocks.on = True
    for _ in range(plan["rounds"]):
        batch = {}
        for v in rng.permutation(variants).tolist():
            batch[v] = [timed(w) for w in ("vllm",v,v,"vllm")]
        rounds.append(batch)
    if clocks:
        clocks.on = False
    for v in names:
        p.validate(v,graphs[v])

    scale = {}
    for v in variants:
        times = np.asarray([r[v] for r in rounds])
        change = (times[:,1:3].sum(1) / times[:,[0,3]].sum(1) - 1)*100
        scale[v] = float(np.median(times[:,1:3]))/1000
        print(v, "paired percent", round(float(np.median(change)),2), flush=True)

    # Real requests to the mapped words, separate from the dry pairs.
    fractions = (rng.permutation(plan["requests"]) + .5)/plan["requests"] if plan["requests"] else []
    for fraction in [0., *fractions]:
        for v in rng.permutation(variants).tolist():
            p.poison()
            stream.synchronize()
            delay = float(fraction)*scale[v]
            t = request(park, singles[v].replay, stream, delay, gemm.HOLD_US)
            g = t["gate_id"]
            require(not ctl.numpy().any(), "control words still armed")
            require(identical(p.out,p.ref), "park changed output")
            if v == "co_step":
                require(g in (-1,gemm.GATE), "unexpected cooperative gate")
                stopped = p.snapshot(1)["stopped_ctas"]
                require(not stopped or g==gemm.GATE, "stop without park")
                t.update(stopped_ctas=stopped)
            else:
                require(g == -1 or 1 <= g <= len(p.pieces[v]), "unexpected split gate")
            trials.append(dict(variant=v, delay_us=delay, exact=True, **t))
    for v in variants:
        waits = [t["pause_us"] for t in trials if t["variant"]==v and t["gate_id"]>0]
        require(waits, "no park observed for "+v)
        print(v, "parks",len(waits),"max us",round(max(waits),2),flush=True)
    require(p.inputs()==before, "inputs changed")
    return dict(name=name,m=m,n=n,k=k,input_sha256=before,output_sha256=gemm.digest(p.ref),
                split_rows=split_rows,boundaries_exact=True,dry_exact=True,input_exact=True,
                rounds=rounds,trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--rounds",type=int,default=31)
    parser.add_argument("--requests",type=int,default=64)
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")) and not args.out.exists(), "use live/job.sh and a fresh output")
    require(min(args.rounds,args.requests)>0, "positive rounds and requests required")
    from vllm import _custom_ops  # noqa: F401
    files = [BASE/"gemm_schedules/bench.py",BASE/"live/job.sh",*gemm.files()]
    meta = rows.meta(__file__, files)
    meta["command"] = ("compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else "") + \
                      "python -u " + meta["command"].replace(str(args.out),"<OUT>")
    plan = dict(check=args.check, seed=SEED, hold_us=gemm.HOLD_US, warm_s=0 if args.check else 1,
                reps=1 if args.check else 2, rounds=1 if args.check else args.rounds,
                requests=0 if args.check else args.requests, terminal_gate=True, synthetic=True)
    shapes = gemm.shapes(True)[:1] if args.check else [(v,8192,*gemm.SHAPES[v][:2]) for v in GROUPS]
    with patch.dict(os.environ, POE_SCRATCH=str(gemm.scratch())):
        gemm.setup(meta)
        require(torch.cuda.get_device_properties(0).multi_processor_count==132, "unexpected SM count")
        ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
        park = gemm.tile.Park(ctl.numpy())
        stream = torch.cuda.Stream()
        clocks = None if args.check else rows.Clocks(every=.05)
        with torch.cuda.stream(stream):
            cases = [measure(s,stream,ctl,park,plan,i,clocks) for i,s in enumerate(shapes)]
        stream.synchronize()
    require(meta["generated_sha256"]==gemm.sources(), "generated files changed")
    meta = rows.recheck(meta,__file__,files)
    with args.out.open("x") as f:
        print(json.dumps(dict(plan=plan,cases=cases,meta=meta,clocks=clocks.summary() if clocks else None),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__ == "__main__":
    main()
