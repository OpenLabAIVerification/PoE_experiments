"""Specialized SiLU × up + E4M3 conversion with gates, against the demo cubin (synthetic inputs)."""
import argparse
import ctypes as C
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl
from triton.language.extra.cuda import libdevice

from bench import BASE, HERE, LAB, HOLD_US, SEED, Park, b3k, digest, require, rowmeta, stock


@triton.jit
def _activate(g, up):
    # Preserve the division and libdevice exponential of the cached reduction.
    x = g.to(tl.float32)
    return (x / (1.0 + libdevice.exp(-x))) * up.to(tl.float32)


@triton.jit
def _scale(m):
    return tl.maximum(m * (1.0 / 448.0), 1.0 / (512.0 * 448.0), propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _pack(v, inv):
    v = tl.maximum(v*inv, -448.0, propagate_nan=tl.PropagateNan.ALL)
    return tl.minimum(v, 448.0, propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)


@triton.jit
def _absmax(v):
    # Absolute FP32 values have sign bit zero, so integer max has the
    # desired order and compiles to a warp reduction. NaNs sort above +inf.
    return tl.max(tl.abs(v).to(tl.int32, bitcast=True), 0).to(tl.float32, bitcast=True)


@triton.jit
def _row(X, Y, S, EXACT: tl.constexpr):
    r = tl.program_id(0)
    x = X + 51200*r
    y = Y + 25600*r
    if EXACT:
        # Three vectorized spans plus one scalar per thread cover precisely
        # 25,600 output values. Reduce locally before the single block reduction.
        i = tl.arange(0, 8192)
        a = _activate(tl.load(x+i), tl.load(x+i+25600))
        b = _activate(tl.load(x+i+8192), tl.load(x+i+25600+8192))
        c = _activate(tl.load(x+i+16384), tl.load(x+i+25600+16384))
        j = tl.arange(0, 1024)
        d = _activate(tl.load(x+j+24576), tl.load(x+j+25600+24576))
        ab = tl.maximum(tl.abs(a), tl.abs(b), propagate_nan=tl.PropagateNan.ALL)
        abc = tl.maximum(ab, tl.abs(c), propagate_nan=tl.PropagateNan.ALL)
        local = tl.max(tl.reshape(abc.to(tl.int32, bitcast=True), (1024, 8)), 1)
        m = tl.max(tl.maximum(local, tl.abs(d).to(tl.int32, bitcast=True)), 0).to(tl.float32, bitcast=True)
        s = _scale(m)
        inv = 1.0 / s
        tl.store(y+i, _pack(a, inv))
        tl.store(y+i+8192, _pack(b, inv))
        tl.store(y+i+16384, _pack(c, inv))
        tl.store(y+j+24576, _pack(d, inv))
    else:
        # Keep the stock reduction width but retain the activation once.
        i = tl.arange(0, 32768)
        z = _activate(tl.load(x+i, i<25600, 0), tl.load(x+i+25600, i<25600, 0))
        s = _scale(_absmax(z))
        tl.store(y+i, _pack(z, 1.0/s), i<25600)
    tl.store(S+r, s)


def compile_row(exact):
    src = ASTSource(fn=_row, signature={"X":"*bf16", "Y":"*fp8e4nv", "S":"*fp32", "EXACT":"constexpr"},
                    constexprs={"EXACT":exact}, attrs={(i,): [("tt.divisibility",16)] for i in range(3)})
    kernel = triton.compile(src, target=GPUTarget("cuda",90,32),
                            options=dict(num_warps=32, num_stages=1, enable_fp_fusion=True, enable_reflect_ftz=True))
    m, ptx = kernel.metadata, kernel.asm["ptx"]
    params = ptx.split(".visible .entry " + m.name + "(", 1)[1].split(")", 1)[0]
    abi = re.findall(r"\.param\s+\.(u\d+)", params)
    require(abi == ["u64"]*5 and m.num_warps==32 and not m.profile_scratch_size and not m.global_scratch_size,
            "unsupported Triton launch ABI")
    return kernel.asm["cubin"], dict(cubin_sha256=sha256(kernel.asm["cubin"]).hexdigest(),
                                     name=m.name, shared=m.shared, warps=m.num_warps,
                                     exp=ptx.count("ex2.approx.ftz.f32"), div=ptx.count("div.full.f32"))


class Specialized:
    """Use the same CUDA driver launch path as the stock kernel."""
    def __init__(self, base, exact):
        binary, self.info = compile_row(exact)
        api = C.CDLL("libcuda.so.1")
        self.module, self.fun = C.c_void_p(), C.c_void_p()
        stock.check(api.cuModuleLoadData(C.byref(self.module), C.c_char_p(binary)))
        stock.check(api.cuModuleGetFunction(C.byref(self.fun), self.module, self.info["name"].encode()))
        self.launch = base.launch

    def bind(self, tensors, lo, hi, stream):
        args = [C.c_uint64(t.data_ptr() + lo*t.stride(0)*t.element_size()) for t in tensors]
        require(0 <= lo < hi <= len(tensors[0]) and all(v.value%16==0 for v in args), "invalid slice")
        args += [C.c_uint64(0), C.c_uint64(0)]
        ptrs = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
        def issue(_keep=(tensors, args)):
            stock.check(self.launch(self.fun, hi-lo, 1, 1, 1024, 1, 1, self.info["shared"], stream, ptrs, None))
        return issue


def measure(n, plan, kernels, stream, gate, ptr, park):
    rng = random.Random(SEED+n)
    gen = torch.Generator(device="cuda").manual_seed(SEED+n)
    x = torch.randn((n, 2*stock.WIDTH), dtype=torch.bfloat16, device="cuda", generator=gen)
    x[0].zero_()
    x[1].fill_(1)
    x[2, :stock.WIDTH].fill_(-100)
    x[-1, :stock.WIDTH].fill_(100)
    y = torch.empty((n, stock.WIDTH), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.empty((n, 1), device="cuda", dtype=torch.float32)
    result = dict(rows=n, input_sha256=digest(x))
    cuts = {g: stock.partition(n, g, plan["alignment"]) for g in plan["groups"]}
    result["ends"] = {g:[b for _,b in parts] for g,parts in cuts.items()}
    jobs = {(name,g): [k.bind((x,y,scale), lo,hi,stream.cuda_stream) for lo,hi in parts]
            for name,k in kernels.items() for g,parts in cuts.items() if name!="stock" or g==1}
    jobs["stock",1][0]()
    ref, scales = y.view(torch.uint8).clone(), scale.view(torch.uint8).clone()
    require(bool(torch.isfinite(scale).all()) and float(scale.min())>0 and bool((ref & 127).ne(127).all()),
            "invalid stock output or scale")
    result.update(fp8_sha256=digest(ref), scale_sha256=digest(scales))

    def poison():
        y.view(torch.uint8).fill_(127)
        scale.view(torch.uint8).fill_(255)

    def verify(name,k=n):
        for t, expected, empty in ((scale,scales,255), (y,ref,127)):
            b = t.view(torch.uint8)
            if not torch.equal(b[:k], expected[:k]):
                count = int((b[:k]!=expected[:k]).sum())
                raise RuntimeError(f"{name} {t.dtype} at {k} rows differed in {count} bytes")
            if k<n:
                require(bool(b[k:].eq(empty).all()), "modified suffix")

    def launch(name,g,terminal,markers=None):
        for i, issue in enumerate(jobs[name,g],1):
            issue()
            if i<g or terminal:
                gate(ptr,i)
            if markers is not None:
                markers[i].record(stream)

    for (name,g),parts in jobs.items():
        poison()
        for issue,(_,end) in zip(parts,cuts[g]):
            issue()
            verify(name,end)
        poison()
        launch(name,g,False)
        verify(name)
    result["prefixes_exact"] = True

    marks = [torch.cuda.Event(enable_timing=True) for _ in range(max(plan["groups"])+1)]
    for mark in marks:
        mark.record(stream)
    stream.synchronize()

    def timed(name="stock",g=1,terminal=False):
        marks[0].record(stream)
        for _ in range(plan["reps"]):
            launch(name,g,terminal)
        marks[1].record(stream)
        marks[1].synchronize()
        return round(marks[0].elapsed_time(marks[1]) * 1e6 / plan["reps"])

    rounds, probes = [], []
    if not plan["check"]:
        variants = [(name,g,t) for name,g in jobs for t in (False,True) if name!="stock" or t]
        until = time.monotonic() + plan["warm_s"]
        while time.monotonic()<until:
            for v in variants:
                timed(*v)
        for _ in range(plan["rounds"]):
            rng.shuffle(variants)
            batch = []
            for name,g,t in variants:
                ns = [timed(),timed(name,g,t),timed(name,g,t),timed()]
                batch.append(dict(kernel=name, groups=g, terminal=t, ns=ns))
            rounds.append(batch)
        for _ in range(plan["probe_rounds"]):
            for name,g in rng.sample(list(jobs),len(jobs)):
                marks[0].record(stream)
                launch(name,g,True,marks)
                marks[g].synchronize()
                ns = [round(a.elapsed_time(b)*1e6) for a,b in zip(marks[:g],marks[1:g+1])]
                probes.append(dict(kernel=name,groups=g,ns=ns))
    result.update(rounds=rounds,intervals=probes)

    # A final gate catches an arrival in the last part. Each trial issues
    # one real request for a synthetic 2 ms hold through the native listener.
    lengths = {(name,g): 0 if not probes else float(np.median([sum(x["ns"]) for x in probes
               if x["kernel"]==name and x["groups"]==g])) for name,g in jobs}
    fractions = [(j+0.5)/plan["requests"] for j in range(plan["requests"])]
    rng.shuffle(fractions)
    trials = []
    for fraction in [0.0,*fractions]:
        for name,g in rng.sample(list(jobs),len(jobs)):
            poison()
            stream.synchronize()
            delay = round(lengths[name,g]*fraction)
            armed = park.start(delay/1000,HOLD_US)
            try:
                launch(name,g,True)
                stream.synchronize()
            finally:
                outcome = park.finish()
            gid = outcome["gate_id"]
            require((gid==-1 or 1<=gid<=g) and not np.any(park.words), "unexpected park")
            verify(name)
            trials.append(dict(kernel=name,groups=g,delay_ns=delay,gate=gid,
                               request_offset_ns=outcome["request_ns"]-armed if outcome["request_ns"] else None,
                               wait_ns=outcome["parked_ns"]-outcome["request_ns"] if gid>=0 else None,
                               held_ns=outcome["release_ns"]-outcome["parked_ns"] if gid>=0 else None))
    for name,g in jobs:
        require(any(t["kernel"]==name and t["groups"]==g and t["gate"]>0 for t in trials),"missed all parks")
    require(digest(x)==result["input_sha256"],"changed input")
    result.update(trials=trials, input_exact=True, fp8_exact=True, scale_exact=True)
    print("checked rows",n,"parks",sum(t["gate"]>0 for t in trials),"of",len(trials),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh output")
    files = [HERE/"stock.py", HERE/"bench.py", BASE/"live/job.sh", LAB/"pause_host.py", LAB/"park.cpp",
             BASE/"src/b3k.py", BASE/"src/paths.py", BASE/"src/rowmeta.py"]
    argv = (["--check"] if args.check else []) + ["<OUT>"]
    meta = rowmeta.meta(__file__, argv, files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"], vllm=version("vllm"), triton=triton.__version__)
    binary, info = stock.selected()
    meta["selected"] = info
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "need one SM90 device")
    stream = torch.cuda.Stream()
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    require(sm==132, "unexpected SM count")
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    park = Park(ctl.numpy())
    gate = b3k.ext().gate
    plan = dict(seed=SEED, simulated_inputs=True, check=args.check, groups=[1,2,4,8], hold_us=HOLD_US,
                width=stock.WIDTH, sms=sm, alignment=4 if args.check else sm, warm_s=1,
                reps=4, rounds=0 if args.check else 31, probe_rounds=0 if args.check else 64,
                requests=0 if args.check else 48)
    with torch.cuda.stream(stream):
        base = stock.Activation(binary)
        kernels = dict(stock=base, exact=Specialized(base,True), padded=Specialized(base,False))
        meta["candidates"] = {name:k.info for name,k in kernels.items() if name!="stock"}
        cases = [measure(n,plan,kernels,stream,gate,ctl.data_ptr(),park)
                 for n in ((41,) if args.check else (8192,4831))]
    require(stock.selected()[1]==info, "Triton selection changed")
    result = dict(meta=rowmeta.recheck(meta,__file__,files), plan=plan, cases=cases)
    with args.out.open("x") as f:
        print(json.dumps(result, separators=(",",":"), allow_nan=False), file=f)


if __name__ == "__main__":
    main()
