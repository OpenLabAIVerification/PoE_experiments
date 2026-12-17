"""Bench direct column bands of the two FP8 prefill ping-pong projections.

The wrapper changes D's row stride to the parent tensor's leading dimension.
Each plain CUTLASS call has a real gate, including the terminal call. A
one-band control has no internal stop. All comparisons use installed vLLM
on the original unsliced tensors. Run --check under memcheck first.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

import bench as sweep
from bench import BASE, HERE, b3k, gemm, identical, require, rows
import columns


CONFIG = {"pp": 0, "co": 1, "flip": 2}


def widths(shape):
    """Band widths in units of 128 output columns, each contiguous in W.

    With 8192 rows a ping-pong band of 33 tiles has 64*33 = 16*132
    output tiles. Compare it with shorter uniform bands. A 1x2 cluster
    ('flip') needs even widths to avoid a padded cluster at a cut.
    """
    if shape == "check":
        return {"pp_3": [17,13,10], "co_3": [17,13,10], "flip_3": [16,12,12]}
    if shape == "qkv":
        return {"pp_1": [80], "pp_2": [40]*2, "pp_3": [28,28,24], "pp_4": [20]*4,
                "co_4": [20]*4, "flip_2": [40]*2, "flip_4": [20]*4}
    if shape == "gu":
        even = [36]*4 + [32]*8
        exact = [37] + [33]*11
        return {"pp_1": [400], "pp_8": [57]+[49]*7, "pp_12": exact, "pp_16": [28]*4+[24]*12,
                "pp_20": [20]*20, "co_12": exact, "flip_12": even, "flip_20": [20]*20}
    raise ValueError(shape)


class Bands(sweep.Split):
    def plans(self, groups, alignment):
        # The harness reads the first tensor's length as the width of
        # each piece. For N bands that's W[lo:hi] rather than D[lo:hi].
        self.pieces = {}
        for variant, tiles in widths(self.name).items():
            parts = []
            lo = 0
            for t in tiles:
                hi = lo + 128*t
                require(lo < hi <= self.n, "invalid band")
                parts.append((self.w[lo:hi], self.out[:,lo:hi]))
                lo = hi
            require(lo==self.n, "missing columns")
            self.pieces[variant] = parts
        return list(self.pieces)

    def fragment(self, variant, w, d):
        columns.ext().columns(d, self.a, w.t(), self.sa, self.sb, CONFIG[variant.split("_")[0]])

    def launch(self, variant):
        if variant == "vllm":
            return super().launch(variant)
        for i, args in enumerate(self.pieces[variant], 1):
            self.fragment(variant, *args)
            b3k.ext().gate(self.ptr, i)

    def verify_boundaries(self):
        for variant, pieces in self.pieces.items():
            self.poison()
            hi = 0
            for w,d in pieces:
                self.fragment(variant, w, d)
                hi += len(w)
                require(identical(self.out[:,:hi],self.ref[:,:hi]), "incorrect prefix")
                if hi < self.n:
                    require(bool(torch.isnan(self.out[:,hi:]).all()), "wrote into later pieces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--requests", type=int, default=64)
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")) and not args.out.exists(), "use live/job.sh and a fresh output")
    require(min(args.rounds,args.requests)>0, "positive rounds and requests required")
    from vllm import _custom_ops  # noqa: F401
    files = [HERE/"bench.py",HERE/"columns.py",HERE/"columns.cu",
             BASE/"gemm_schedules/bench.py",BASE/"live/job.sh",*gemm.files()]
    meta = rows.meta(__file__, files)
    meta["command"] = ("compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else "") + \
                      "python -u " + meta["command"].replace(str(args.out),"<OUT>")
    plan = dict(check=args.check, seed=sweep.SEED, hold_us=gemm.HOLD_US, warm_s=0 if args.check else 1,
                reps=1 if args.check else 2, rounds=1 if args.check else args.rounds,
                requests=0 if args.check else args.requests, terminal_gate=True, synthetic=True)
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "SM90 required")
    require(torch.cuda.get_device_properties(0).multi_processor_count==132, "unexpected SM count")
    shapes = gemm.shapes(True)[:1] if args.check else [(v,8192,*gemm.SHAPES[v][:2]) for v in ("qkv","gu")]
    meta["column_sha256"] = sha256(columns.source().encode()).hexdigest()
    meta["modules"] = [columns.ext().__name__, b3k.ext().__name__]
    ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
    park = gemm.tile.Park(ctl.numpy())
    stream = torch.cuda.Stream()
    clocks = None if args.check else rows.Clocks(every=.05)
    cases = []
    # Reuse the measured row-split harness unchanged, with the same
    # seeds for matching projections and the same ABBA and request code.
    with torch.cuda.stream(stream), patch.object(sweep,"Split",Bands):
        for shape in shapes:
            index = list(sweep.GROUPS).index(shape[0]) if not args.check else 0
            case = sweep.measure(shape,stream,ctl,park,plan,index,clocks)
            case["split_columns"] = case.pop("split_rows")
            cases.append(case)
    stream.synchronize()
    require(meta["column_sha256"]==sha256(columns.source().encode()).hexdigest(), "generated file changed")
    meta = rows.recheck(meta,__file__,files)
    with args.out.open("x") as f:
        print(json.dumps(dict(plan=plan,cases=cases,meta=meta,clocks=clocks.summary() if clocks else None),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__ == "__main__":
    main()
