"""Ping-pong with cluster permission issued before consumers need the next pair.

Compare installed vLLM with complete graphs containing a first pass, a
mapped b3k gate and a mode-3 continuation. The continuation itself runs to
completion. The separate forced_2 control leaves all but the first pair
per CTA for that continuation. No challenge or live worker is involved.
"""
import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import bench as sweep
from bench import BASE, HERE, b3k, gemm, identical, igemm, request, require, rows
import ahead_ext


PERIODS = (2,4,8,16)


class Ahead(gemm.Problem):
    def begin(self, period, forced=-1):
        ahead_ext.ext().igemm(*self.args, 0, self.ptr, self.progress, forced, period)

    def resume(self):
        igemm.gemm(*self.args, 0, 3, self.ptr, self.progress)

    def launch(self, variant):
        if variant == "vllm":
            return super().launch(variant)
        kind, period = variant.split("_")
        self.begin(int(period), 2 if kind == "forced" else -1)
        b3k.ext().gate(self.ptr, gemm.GATE)
        self.resume()

    def state(self, period):
        work = self.snapshot(0)
        require(not work["partial_tiles"], "partial tile")
        require(all(((~v // self.steps - 2) % period == 0) for v in work["cluster_counts"] if v < 0),
                "stop did not align to a grant")
        require(self.progress[255].item()==0, "uncleared relay")
        return work

    def validate(self, name, graph):
        super().validate(name,graph)
        if name != "vllm":
            work = self.state(int(name.split("_")[1]))
            if name == "forced_2":
                require(all(x==~(2*self.steps) for x in work["cluster_counts"]), "wrong forced graph cursor")
            else:
                require(not work["stopped_ctas"], "unexpected stop")

    def check_cut(self, period, cut):
        self.poison()
        self.begin(period,cut)
        work = self.snapshot(0,cut*self.steps)
        require(gemm.tile.check_partial(self.out,self.ref,128,work["committed_tiles"]), "wrong partial tiles")
        self.resume()
        require(identical(self.out,self.ref), "bad forced continuation")
        require(self.state(period)==work, "continuation changed the saved counts")
        return dict(period=period,cut=cut,exact=True,partial_exact=True,**work)


def measure(shape, stream, ctl, park, plan, index, clocks):
    print("GEMM",*shape,flush=True)
    seed = plan["seed"]+index
    rng = np.random.default_rng(seed)
    p = Ahead(shape,ctl,stream,seed)
    before = p.inputs()
    start = torch.cuda.memory_allocated()
    p.progress = torch.zeros(512,dtype=torch.int32,device="cuda")
    memory = dict(progress_bytes=p.progress.nbytes, mapped_control_bytes=ctl.nbytes,
                  allocated_bytes=torch.cuda.memory_allocated()-start)
    forced = []
    for period in plan["periods"]:
        for cut in (2, 2+period):
            if cut < (p.m//128)*(p.n//128)//132:
                forced.append(p.check_cut(period,cut))

    variants = [f"ahead_{period}" for period in plan["periods"]]
    names = ["vllm",*variants,"forced_2"]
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
            batch[v] = [timed(name) for name in ("vllm",v,v,"vllm")]
        rounds.append(batch)
    if clocks:
        clocks.on = False

    medians = {}
    for v in names:
        p.validate(v,graphs[v])
        if v == "vllm":
            continue
        ns = np.asarray([r[v] for r in rounds])
        change = (ns[:,1:3].sum(1)/ns[:,[0,3]].sum(1)-1)*100
        medians[v] = float(np.median(ns[:,1:3]))/1000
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
            work = p.state(int(v.split("_")[1]))
            require(not work["stopped_ctas"] or t["gate_id"]==gemm.GATE, "stop without park")
            trials.append(dict(variant=v,delay_us=delay,exact=True,**t,**work))
    for v in variants:
        waits = [t["pause_us"] for t in trials if t["variant"]==v and t["gate_id"]>0]
        require(waits and any(t["stopped_ctas"] for t in trials if t["variant"]==v), "no internal stop "+v)
        print(v, "parks",len(waits),"max us",round(max(waits),2),flush=True)
    require(before==p.inputs(), "inputs changed")
    return dict(name=p.name,m=p.m,n=p.n,k=p.k,input_sha256=before,output_sha256=gemm.digest(p.ref),
                memory=memory,forced=forced,dry_exact=True,input_exact=True,rounds=rounds,trials=trials)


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
    files = [HERE/"bench.py",HERE/"ahead_ext.py",BASE/"gemm_schedules/bench.py",BASE/"live/job.sh",*gemm.files()]
    meta = rows.meta(__file__, files)
    meta["command"] = ("compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else "") + \
                      "python -u " + meta["command"].replace(str(args.out),"<OUT>")
    plan = dict(check=args.check,seed=sweep.SEED,periods=PERIODS,hold_us=gemm.HOLD_US,warm_s=0 if args.check else 1,
                reps=1 if args.check else 2, rounds=1 if args.check else args.rounds,
                requests=0 if args.check else args.requests, terminal_gate=True, synthetic=True)
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "SM90 required")
    require(torch.cuda.get_device_properties(0).multi_processor_count==132, "unexpected SM count")
    # At least 19 tiles per CTA even for the longest period. A request
    # already pending on launch can miss the first grant while CTA zero
    # starts relaying it. The next grant can then stop before tile 18.
    shapes = [("check",4096,12288,1024)] if args.check else [(v,8192,*gemm.SHAPES[v][:2]) for v in ("qkv","gu")]
    digest = gemm.tile_ext.digest
    meta["ahead_sha256"] = digest(ahead_ext.sources())
    meta["resume_sha256"] = digest(igemm.patched_sources())
    meta["modules"] = [ahead_ext.ext().__name__]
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
    require(meta["ahead_sha256"]==digest(ahead_ext.sources()), "generated source changed")
    require(meta["resume_sha256"]==digest(igemm.patched_sources()), "resume source changed")
    meta = rows.recheck(meta,__file__,files)
    with args.out.open("x") as f:
        print(json.dumps(dict(plan=plan,cases=cases,meta=meta,clocks=clocks.summary() if clocks else None),
                         allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
