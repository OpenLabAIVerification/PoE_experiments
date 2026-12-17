"""Synthetic interruptible packing and residual RMSNorm on Qwen3 prefill rows."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import triton

from bench import BASE, HERE, LAB, HOLD_US, SEED, Park, b3k, compare, digest, qk, require, rowmeta
import packing


def measure(n,op,kernels,plan,stream,gate,ptr,park):
    rng = random.Random(SEED+n)
    gen = torch.Generator(device="cuda").manual_seed(SEED+n)
    width = 8192 if op=="pack" else 5120
    opts = dict(device="cuda",dtype=torch.bfloat16,generator=gen)
    x = torch.randn((n,width),**opts)
    x[0].zero_()
    x[1].fill_(1)
    x[-1,::128] = -64
    y = torch.randn((n,width),**opts) if op!="pack" else None
    z = torch.randn((n,width),**opts) if op=="residual" else None
    for extra in (y,z):
        if extra is not None:
            extra[0].zero_()
    w = 1+0.25*torch.randn(width,**opts) if op!="pack" else None
    r = torch.empty_like(x) if op=="residual" else None
    u = torch.empty_like(x) if op=="residual" else None
    q = torch.empty((n,width),device="cuda",dtype=torch.float8_e4m3fn)
    scale = torch.empty((n,1),device="cuda",dtype=torch.float32)
    tensors = (x,y,z,w,r,u,q,scale)
    inputs = [t for t in tensors[:4] if t is not None]
    outputs = {key:t.view(torch.uint8) for key,t in zip(("residual","normalized","q","scale"),tensors[4:])
               if t is not None}
    result = dict(op=op,width=width,input_sha256=digest(inputs))
    cuts = {g:qk.stock.partition(n,g,plan["alignment"]) for g in plan["groups"]}
    result["ends"] = {g:[b for _,b in parts] for g,parts in cuts.items()}
    jobs = {(name,g):[k.bind(tensors,lo,hi,stream.cuda_stream) for lo,hi in parts]
            for name,k in kernels.items() for g,parts in cuts.items() if name!="stock" or g==1}

    def poison():
        for key,b in outputs.items():
            b.fill_(127 if key=="q" else 255)

    poison()
    jobs["stock",1][0]()
    ref = {key:b.clone() for key,b in outputs.items()}
    require(bool(torch.isfinite(scale).all()) and float(scale.min())>0 and bool((ref["q"]&127).ne(127).all()),
            "invalid stock FP8 output or scale")
    if op=="residual":
        require(bool(torch.isfinite(r).all()) and bool(torch.isfinite(u).all()),"invalid BF16 outputs")
    result["outputs_sha256"] = {key:digest([b]) for key,b in ref.items()}

    def verify(job,end=n):
        for key,b in outputs.items():
            compare(b[:end],ref[key][:end],f"{op} {job} {key} at {end}")
            if end<n:
                require(bool(b[end:].eq(127 if key=="q" else 255).all()),"modified suffix")

    def launch(job,gated,marks=None):
        for i,issue in enumerate(jobs[job],1):
            issue()
            if gated:
                gate(ptr,i)
            if marks:
                marks[i].record(stream)

    for job,parts in jobs.items():
        poison()
        for issue,(_,end) in zip(parts,cuts[job[1]],strict=True):
            issue()
            verify(job,end)
        poison()
        launch(job,True)
        verify(job)
    result["prefixes_exact"] = True

    marks = [torch.cuda.Event(enable_timing=True) for _ in range(max(plan["groups"])+1)]
    for mark in marks:
        mark.record(stream)
    stream.synchronize()

    def timed(job,gated):
        marks[0].record(stream)
        for _ in range(plan["reps"]):
            launch(job,gated)
        marks[1].record(stream)
        marks[1].synchronize()
        return round(marks[0].elapsed_time(marks[1]) * 1e6 / plan["reps"])

    rounds, probes = [], []
    if not plan["check"]:
        choices = [(job,True) for job in jobs]
        choices += [(("special",1),False)]
        base = ("stock",1)
        until = time.monotonic() + plan["warm_s"]
        while time.monotonic()<until:
            for job,gated in choices:
                timed(job,gated)
        for _ in range(plan["rounds"]):
            rng.shuffle(choices)
            batch = []
            for job,gated in choices:
                ns = [timed(base,False),timed(job,gated),timed(job,gated),timed(base,False)]
                batch.append(dict(base=base[0],kernel=job[0],groups=job[1],gated=gated,ns=ns))
            rounds.append(batch)
        for _ in range(plan["probe_rounds"]):
            for job in rng.sample(list(jobs),len(jobs)):
                m = len(jobs[job])
                marks[0].record(stream)
                launch(job,True,marks)
                marks[m].synchronize()
                ns = [round(a.elapsed_time(b)*1e6) for a,b in zip(marks[:m],marks[1:m+1])]
                probes.append(dict(kernel=job[0],groups=job[1],ns=ns))
    result.update(rounds=rounds,intervals=probes)

    # Publish a request from a separate native thread at a random stratum
    # of each gated call, park for 2 ms and validate the resumed bytes.
    lengths = {job:0 if not probes else float(np.median([sum(x["ns"]) for x in probes
               if (x["kernel"],x["groups"])==job])) for job in jobs}
    fractions = [(j+0.5)/plan["requests"] for j in range(plan["requests"])]
    rng.shuffle(fractions)
    trials = []
    for fraction in [0.0,*fractions]:
        for job in rng.sample(list(jobs),len(jobs)):
            poison()
            stream.synchronize()
            delay = round(lengths[job]*fraction)
            armed = park.start(delay/1000,HOLD_US)
            try:
                launch(job,True)
                stream.synchronize()
            finally:
                outcome = park.finish()
            gid = outcome["gate_id"]
            require((gid==-1 or 1<=gid<=len(jobs[job])) and not np.any(park.words), "unexpected park")
            verify(job)
            trials.append(dict(kernel=job[0],groups=job[1],delay_ns=delay,gate=gid,
                               request_offset_ns=outcome["request_ns"]-armed if outcome["request_ns"] else None,
                               wait_ns=outcome["parked_ns"]-outcome["request_ns"] if gid>=0 else None,
                               held_ns=outcome["release_ns"]-outcome["parked_ns"] if gid>=0 else None))
    for job in jobs:
        require(any((t["kernel"],t["groups"])==job and t["gate"]>0 for t in trials),"missed all parks")
    require(digest(inputs)==result["input_sha256"],"changed input")
    result.update(trials=trials, input_exact=True, outputs_exact=True)
    print("checked",op,"rows",n,"parks",sum(t["gate"]>0 for t in trials),"of",len(trials),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh output")
    files = [HERE/"packing.py", HERE/"bench.py", HERE/"qk.py", HERE.parent/"activation/stock.py", BASE/"live/job.sh", LAB/"pause_host.py",
             LAB/"park.cpp", BASE/"src/b3k.py", BASE/"src/paths.py", BASE/"src/rowmeta.py"]
    argv = (["--check"] if args.check else []) + ["<OUT>"]
    meta = rowmeta.meta(__file__, argv, files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"], vllm=version("vllm"), triton=triton.__version__)
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "need one SM90 device")
    stream = torch.cuda.Stream()
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    require(sm==132, "unexpected SM count")
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    park = Park(ctl.numpy())
    gate = b3k.ext().gate
    plan = dict(seed=SEED, simulated_inputs=True, check=args.check, groups=[1,2,4,8], hold_us=HOLD_US,
                alignment=4 if args.check else sm, sms=sm, warm_s=1, reps=4, rounds=0 if args.check else 21,
                probe_rounds=0 if args.check else 48, requests=0 if args.check else 32)
    with torch.cuda.stream(stream):
        kernels = {op:dict(stock=packing.Kernel(*pair), special=packing.Kernel(*packing.compile_pack(op)))
                   for op,pair in packing.selected().items()}
        meta["kernels"] = {op:{name:k.info for name,k in jobs.items()} for op,jobs in kernels.items()}
        cases = [dict(rows=n, ops=[measure(n,op,jobs,plan,stream,gate,ctl.data_ptr(),park)
                                   for op,jobs in kernels.items()]) for n in ((131,) if args.check else (8192,4831))]
    for op,(_,info) in packing.selected().items():
        require(info==meta["kernels"][op]["stock"], "worker artifact changed")
    result = dict(meta=rowmeta.recheck(meta,__file__,files), plan=plan, cases=cases)
    with args.out.open("x") as f:
        print(json.dumps(result, separators=(",",":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
