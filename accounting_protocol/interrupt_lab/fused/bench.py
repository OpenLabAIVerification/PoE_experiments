"""Synthetic Qwen3 pre-attention. Compare _1 and _4 plus FP8 KV insertion with gated alternatives."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import triton

import b3k
import rowmeta
import qk

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
LAB = BASE / "pause_lab"
sys.path.insert(0, str(LAB))
from pause_host import Park

SEED, HOLD_US = 4072, 2000


def require(test, why):
    if not test:
        raise RuntimeError(why)


def digest(tensors):
    h = sha256()
    for t in tensors:
        h.update(memoryview(t.reshape(-1).view(torch.uint8).cpu().numpy()))
    return h.hexdigest()


def compare(observed, expected, label):
    if not torch.equal(observed, expected):
        mismatch = observed != expected
        count = int(mismatch.sum())
        pos = int(mismatch.flatten().to(torch.int8).argmax())
        a, b = int(observed.flatten()[pos]), int(expected.flatten()[pos])
        raise RuntimeError(f"{label} differed in {count} bytes, first at {pos}, got {a} expected {b}")


def measure(n, plan, kernels, write_kv, stream, gate, ptr, park):
    rng = random.Random(SEED+n)
    gen = torch.Generator(device="cuda").manual_seed(SEED+n)
    opts = dict(device="cuda", generator=gen, dtype=torch.bfloat16)
    x = torch.randn((n,10240), **opts)
    x[0].zero_()
    x[1].fill_(1)
    x[-1,0::128] = -64
    wq, wk = (1 + torch.randn(128, **opts)*0.25 for _ in range(2))
    seq = torch.arange(n, device="cuda")
    pos = (seq%2048) + (seq//2048)*6144 + 767
    freq = 1.0e6**(-torch.arange(64, device="cuda").float()/64)
    theta = torch.arange(40960, device="cuda").float()[:,None] * freq[None,:]
    table = torch.cat((theta.cos(),theta.sin()), dim=1).bfloat16()
    qs, ks, vs = (torch.tensor(s, device="cuda") for s in plan["scales"])
    q = torch.empty((n,8192), device="cuda", dtype=torch.float8_e4m3fn)
    k = torch.empty((n,8,128), device="cuda", dtype=torch.bfloat16)
    v = x[:,9216:].view(n,8,128)
    blocks = 32 if plan["check"] else 24576
    pages = torch.randperm(blocks, device="cuda", generator=gen)
    slots = pages[seq//16]*16 + seq%16
    # Match the worker's transposed logical view and underlying contiguous bytes.
    cache = torch.empty((blocks,16,8,256), device="cuda", dtype=torch.uint8)
    key_cache, value_cache = cache.split(128, dim=-1)
    args = (x,wq,pos,table,qs,wk,q,k,slots,cache)
    inputs = (x,wq,pos,table,qs,wk,slots,ks,vs)
    result = dict(rows=n, blocks=blocks, input_sha256=digest(inputs))
    cuts = {g:qk.stock.partition(n,g,16) for g in plan["groups"]}
    result["ends"] = {g:[b for _,b in parts] for g,parts in cuts.items()}

    def write():
        write_kv(k,v,key_cache,value_cache,slots,"fp8",ks,vs)

    def poison():
        q.view(torch.uint8).fill_(127)
        k.view(torch.uint8).fill_(255)
        cache.fill_(127)

    # Reference always includes the original vLLM extension. All variants
    # also preserve the observable BF16 K intermediate.
    jobs = {}
    for name,kernel in kernels.items():
        for g in ([1] if name.startswith("stock") else plan["groups"]):
            ops = [kernel.bind(args,lo,hi,stream.cuda_stream) for lo,hi in cuts[g]]
            if not kernel.info["direct"]:
                ops.append(write)
            jobs[name,g] = ops

    def launch(job, gated=False, marks=None):
        for i,op in enumerate(jobs[job],1):
            op()
            if gated:
                gate(ptr,i)
            if marks:
                marks[i].record(stream)

    poison()
    launch(("stock4",1))
    refq, refk, refcache = q.view(torch.uint8).clone(), k.view(torch.uint8).clone(), cache.clone()
    stored = refcache.view(-1,2048)[slots]
    require(bool(torch.isfinite(k).all()) and bool((refq&127).ne(127).all()) and bool((stored&127).ne(127).all()),
            "nonfinite or missing reference output")
    result.update(q_sha256=digest([refq]), k_sha256=digest([refk]), kv_sha256=digest([refcache]))

    def verify(job, end=n, expected=refcache):
        for t, ref, empty in ((q,refq,127), (k,refk,255)):
            b = t.view(torch.uint8)
            compare(b[:end],ref[:end],f"{job} {t.dtype} at {end}")
            if end<n:
                require(bool(b[end:].eq(empty).all()), f"{job} modified suffix")
        compare(cache,expected,f"{job} KV at {end}")

    expected = torch.empty_like(cache)
    for job,ops in jobs.items():
        name,g = job
        poison()
        expected.fill_(127)
        for i,(lo,hi) in enumerate(cuts[g]):
            ops[i]()
            if kernels[name].info["direct"]:
                expected.view(-1,2048)[slots[lo:hi]] = stored[lo:hi]
            verify(job,hi,expected)
        if not kernels[name].info["direct"]:
            ops[-1]()
        verify(job)
        poison()
        launch(job,True)
        verify(job)
    result["prefixes_exact"] = True
    print("verified every boundary",n,flush=True)

    marks = [torch.cuda.Event(enable_timing=True) for _ in range(max(plan["groups"])+2)]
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
        choices += [((name,1),False) for name in ("split","direct")]
        bases = [("stock1",1),("stock4",1)]
        until = time.monotonic() + plan["warm_s"]
        while time.monotonic()<until:
            for job,gated in choices:
                timed(job,gated)
        for _ in range(plan["rounds"]):
            pairs = [(base,job,gated) for base in bases for job,gated in choices
                     if not job[0].startswith("stock") or base==job]
            rng.shuffle(pairs)
            batch = []
            for base,job,gated in pairs:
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
    # of each gated prefix, park for 2 ms and validate the resumed bytes.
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
    result.update(trials=trials, input_exact=True, q_exact=True, k_exact=True, kv_exact=True)
    print("checked rows",n,"parks",sum(t["gate"]>0 for t in trials),"of",len(trials),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh output")
    files = [HERE/"qk.py", HERE.parent/"activation/stock.py", BASE/"live/job.sh", LAB/"pause_host.py",
             LAB/"park.cpp", BASE/"src/b3k.py", BASE/"src/paths.py", BASE/"src/rowmeta.py"]
    argv = (["--check"] if args.check else []) + ["<OUT>"]
    meta = rowmeta.meta(__file__, argv, files)
    from vllm import _custom_ops as ops
    extension, = Path(ops.__file__).parent.glob("_C_stable_libtorch*.so")
    with extension.open("rb") as f:
        h = sha256()
        while data := f.read(1<<20):
            h.update(data)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"], vllm=version("vllm"), triton=triton.__version__,
                vllm_extension_sha256=h.hexdigest(), vllm_wrapper_sha256=rowmeta.sha256(ops.__file__))
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "need one SM90 device")
    stream = torch.cuda.Stream()
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    require(sm==132, "unexpected SM count")
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    park = Park(ctl.numpy())
    gate = b3k.ext().gate
    plan = dict(seed=SEED, simulated_inputs=True, check=args.check, groups=[1,2,4,8], hold_us=HOLD_US,
                scales=[0.03125,1.0,1.0], sms=sm, warm_s=1, reps=4, rounds=0 if args.check else 21,
                probe_rounds=0 if args.check else 48, requests=0 if args.check else 32)
    with torch.cuda.stream(stream):
        kernels = dict(stock1=qk.Kernel(*qk.selected(1)), stock4=qk.Kernel(*qk.selected(4)),
                       split=qk.Kernel(*qk.compile_prefix(False)), direct=qk.Kernel(*qk.compile_prefix(True)))
        meta["kernels"] = {name:k.info for name,k in kernels.items()}
        cases = [measure(n,plan,kernels,ops.reshape_and_cache_flash,stream,gate,ctl.data_ptr(),park)
                 for n in ((131,) if args.check else (8192,4831))]
    for layer in (1,4):
        require(qk.selected(layer)[1]==meta["kernels"]["stock"+str(layer)], "Triton selection changed")
    result = dict(meta=rowmeta.recheck(meta,__file__,files), plan=plan, cases=cases)
    with args.out.open("x") as f:
        print(json.dumps(result, separators=(",",":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
