"""Fixed-K ping-pong first passes, with a stock-versus-stock timing control.

Use --cross to repeat each ABBA comparison as BAAB as well. Choose which
comes first randomly, save all eight observations and pool by assignment.
"""
import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from ahead_bench import Ahead, sweep, BASE, HERE, b3k, gemm, identical, igemm, request, require, rows
import fixed_ext


PERIOD = fixed_ext.PERIOD
VARIANTS = ("dynamic", *fixed_ext.CONFIGS)


class Fixed(Ahead):
    def begin(self, period, forced=-1):
        require(period==PERIOD, "unsupported period")
        if self.variant=="dynamic":
            return super().begin(period,forced)
        fixed_ext.ext(self.variant).igemm(*self.args,0,self.ptr,self.progress,forced,period)

    def launch(self, variant):
        if variant in ("vllm","stock"):
            return super().launch("vllm")
        self.variant = variant
        self.begin(PERIOD)
        b3k.ext().gate(self.ptr, gemm.GATE)
        self.resume()

    def validate(self, name, graph):
        gemm.Problem.validate(self,name,graph)
        if name not in ("vllm","stock"):
            require(not self.state(PERIOD)["stopped_ctas"], "unexpected stop")


def measure(shape, stream, ctl, park, plan, index, clocks):
    print("GEMM",*shape,flush=True)
    seed = plan["seed"]+index
    rng = np.random.default_rng(seed)
    p = Fixed(shape,ctl,stream,seed)
    before = p.inputs()
    start = torch.cuda.memory_allocated()
    p.progress = torch.zeros(512,dtype=torch.int32,device="cuda")
    memory = dict(progress_bytes=p.progress.nbytes, mapped_control_bytes=ctl.nbytes,
                  allocated_bytes=torch.cuda.memory_allocated()-start)
    forced = []
    variants = plan["variants"]
    for v in variants:
        p.variant = v
        for cut in (2, 2+PERIOD):
            forced.append(dict(variant=v,**p.check_cut(PERIOD,cut)))

    names = ["vllm","stock",*variants]
    singles = {name:p.capture(name,1) for name in names}
    reps = plan["reps"]
    graphs = singles if reps==1 else {name:p.capture(name,reps) for name in names}
    memory["replay_allocated_peak_extra"] = {}
    for name in names:
        stream.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        graphs[name].replay()
        stream.synchronize()
        memory["replay_allocated_peak_extra"][name] = torch.cuda.max_memory_allocated()-start
        require(identical(p.out,p.ref), "incorrect memory replay")
    a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def timed(name):
        a.record(stream)
        graphs[name].replay()
        b.record(stream)
        b.synchronize()
        return round(a.elapsed_time(b)*1e6/reps)

    for name in names:
        timed(name)
    deadline = time.monotonic()+plan["warm_s"]
    while time.monotonic()<deadline:
        for name in names:
            timed(name)
    rounds, trials = [], []
    if clocks:
        clocks.on = True
    for _ in range(plan["rounds"]):
        batch = {}
        for v in rng.permutation(names[1:]).tolist():
            abba = ("vllm",v,v,"vllm")
            baab = (v,"vllm","vllm",v)
            reverse = plan["cross"] and bool(rng.integers(2))
            order = (baab+abba if reverse else abba+baab) if plan["cross"] else abba
            batch[v] = dict(reverse_first=reverse,ns=[timed(name) for name in order])
        rounds.append(batch)
    if clocks:
        clocks.on = False

    medians = {}
    for v in names:
        p.validate(v,graphs[v])
        if v=="vllm":
            continue
        def normalized(r):
            t = r[v]
            ns = t["ns"]
            return ns[4:]+ns[:4] if t["reverse_first"] else ns
        ns = np.asarray([normalized(r) for r in rounds])
        stock = ns[:,[0,3,5,6] if plan["cross"] else [0,3]]
        tested = ns[:,[1,2,4,7] if plan["cross"] else [1,2]]
        change = (tested.sum(1)/stock.sum(1)-1)*100
        medians[v] = float(np.median(tested))/1000
        print(v, "paired percent", round(float(np.median(change)),2),flush=True)

    fractions = (rng.permutation(plan["requests"])+.5)/plan["requests"] if plan["requests"] else []
    for f in [0., *fractions]:
        for v in rng.permutation(variants).tolist():
            p.poison()
            stream.synchronize()
            delay = float(f)*medians[v]
            t = request(park,singles[v].replay,stream,delay,plan["hold_us"])
            require(not ctl.numpy().any(), "control words still armed")
            require(t["gate_id"] in (-1,gemm.GATE), "unexpected gate")
            require(identical(p.out,p.ref), "park changed output")
            work = p.state(PERIOD)
            require(not work["stopped_ctas"] or t["gate_id"]==gemm.GATE, "stop without park")
            trials.append(dict(variant=v,delay_us=delay,exact=True,**t,**work))
    for v in variants:
        waits = [t["pause_us"] for t in trials if t["variant"]==v and t["gate_id"]>0]
        require(waits and any(t["stopped_ctas"] for t in trials if t["variant"]==v), "no internal stop "+v)
        print(v, "parks",len(waits),"max us",round(max(waits),2),flush=True)
    require(before==p.inputs(), "inputs changed")
    return dict(name=p.name,m=p.m,n=p.n,k=p.k,input_sha256=before,output_sha256=gemm.digest(p.ref),
                memory=memory,forced=forced,dry_exact=True,input_exact=True,rounds=rounds,trials=trials)


def sources(variants):
    return {v:gemm.tile_ext.digest(fixed_ext.ahead_ext.sources() if v=="dynamic" else fixed_ext.sources(v))
            for v in variants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--cross",action="store_true")
    parser.add_argument("--variants",nargs="+",choices=VARIANTS,default=VARIANTS)
    parser.add_argument("--rounds",type=int,default=31)
    parser.add_argument("--requests",type=int,default=64)
    args = parser.parse_args()
    require(bool(os.getenv("POE_JOB_ID")) and not args.out.exists(), "use live/job.sh and a fresh output")
    require(min(args.rounds,args.requests)>0, "positive rounds and requests required")
    require(len(set(args.variants))==len(args.variants), "duplicate variants")
    from vllm import _custom_ops  # noqa: F401
    files = [HERE/"bench.py",HERE/"ahead_ext.py",HERE/"ahead_bench.py",HERE/"fixed_ext.py",
             BASE/"gemm_schedules/bench.py",BASE/"live/job.sh",*gemm.files()]
    meta = rows.meta(__file__, files)
    meta["command"] = ("compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else "") + \
                      "python -u " + meta["command"].replace(str(args.out),"<OUT>")
    plan = dict(check=args.check,seed=sweep.SEED,periods=[PERIOD],hold_us=gemm.HOLD_US,warm_s=0 if args.check else 1,
                reps=1 if args.check else 2, rounds=1 if args.check else args.rounds,
                requests=0 if args.check else args.requests, terminal_gate=True, synthetic=True,
                cross=args.cross,variants=args.variants,configs=fixed_ext.CONFIGS)
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "SM90 required")
    require(torch.cuda.get_device_properties(0).multi_processor_count==132, "unexpected SM count")
    shapes = [("check",4096,6144,5120)] if args.check else [(v,8192,*gemm.SHAPES[v][:2]) for v in ("qkv","gu")]
    digest = gemm.tile_ext.digest
    meta["fixed_sha256"] = sources(args.variants)
    meta["resume_sha256"] = digest(igemm.patched_sources())
    meta["modules"] = [(fixed_ext.ahead_ext.ext() if v=="dynamic" else fixed_ext.ext(v)).__name__
                       for v in args.variants]
    with patch.dict(os.environ,POE_SCRATCH=str(gemm.scratch())):
        meta["modules"].extend(e.ext().__name__ for e in (igemm,b3k))
        ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
        park = gemm.tile.Park(ctl.numpy())
        stream = torch.cuda.Stream()
        clocks = None if args.check else rows.Clocks(every=.05)
        cases = []
        with torch.cuda.stream(stream):
            for shape in shapes:
                index = list(sweep.GROUPS).index(shape[0]) if not args.check else 0
                cases.append(measure(shape,stream,ctl,park,plan,index,clocks))
        stream.synchronize()
    require(meta["fixed_sha256"]==sources(args.variants), "generated source changed")
    require(meta["resume_sha256"]==digest(igemm.patched_sources()), "resume source changed")
    meta = rows.recheck(meta,__file__,files)
    with args.out.open("x") as f:
        print(json.dumps(dict(plan=plan,cases=cases,meta=meta,clocks=clocks.summary() if clocks else None),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
