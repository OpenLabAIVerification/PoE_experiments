"""Ping-pong first pass and an unlimited sequence of interruptible ping-pong resumes.

Synthetic FP8 microbenchmark. Fixed buffers, one invocation per CUDA graph.
The ordinary, forced and many-request replays use the same dynamic loop.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import pp_resume_ext
from pp_resume_ext import BASE, HERE, INITIAL, ahead_ext, tile_ext
from loop import Loop, native, call
sys.path.insert(0,str(INITIAL))
from ahead_bench import Ahead, sweep, gemm, b3k, igemm, require, identical
import rowmeta

PERIOD = 8
HOLD = 2_000_000
# Interleave independent paired measurements each round. The self-pair
# captures the drift affecting the other reference/test/test/reference runs.
PAIRS = (("vllm","vllm"), ("vllm","ahead_8"), ("vllm","pp_loop"), ("ahead_8","pp_loop"),
         ("matched","pp_loop"), ("matched_cut","pp_cut"), ("vllm","pp_cut"), ("vllm","pp_four"))


def first_build(name):
    """Replace only the initial pass. All options use one common PP continuation."""
    if name=="ahead":
        return ahead_ext.ext(),ahead_ext.sources()
    import fixed_ext
    return fixed_ext.ext(name),fixed_ext.sources(name)


def files(first):
    return [HERE/n for n in ("pp_resume_ext.py","loop.py","loop.cu","resume_ext.py")] + [
        INITIAL/"ahead_ext.py", INITIAL/"ahead_bench.py",INITIAL/"bench.py",
        BASE/"live/job.sh",BASE/"gemm_schedules/bench.py",*gemm.files()
    ] + ([] if first=="ahead" else [INITIAL/"fixed_ext.py"])


class Problem(Ahead):
    def pp_args(self,cut):
        return (*self.args,0,self.ptr,self.progress,cut,PERIOD)

    def launch(self,variant):
        if variant not in ("matched","matched_cut"):
            return super().launch(variant)
        self.initial(*self.pp_args(2 if variant=="matched_cut" else -1))
        b3k.ext().gate(self.ptr,gemm.GATE)
        self.resume()  # old uninterruptible mode 3

    def validate(self,name,graph):
        if name not in ("matched","matched_cut"):
            return super().validate(name,graph)
        gemm.Problem.validate(self,name,graph)
        work = self.state(PERIOD)
        if name=="matched":
            require(work["stopped_ctas"]==0, "unexpected interruption")
        else:
            require(all(x==~(2*self.steps) for x in work["cluster_counts"]), "wrong matched cut")


class PPLoop(Loop):
    def __init__(self,p,first=-1,again=-1):
        self.problem = p
        require(p.stream==torch.cuda.current_stream() and p.stream.cuda_stream and p.ctl.is_pinned()
                and p.ctl.dtype==torch.int32 and p.ctl.numel()==4 and p.ctl.is_contiguous(),
                "invalid stream or control")
        self.lib = native()
        self.graph = C.c_void_p()
        ctas = C.c_uint()
        call(self.lib.first_pass, C.byref(self.graph), p.stream.cuda_stream, p.progress.data_ptr(),
             p.ptr, gemm.GATE)
        p.initial(*p.pp_args(first))
        call(self.lib.resume_pass, self.graph)
        p.more(*p.pp_args(again))
        call(self.lib.instantiate, self.graph, C.byref(ctas))
        self.ctas = ctas.value

    def check_done(self):
        p = self.problem
        words = p.progress.cpu().tolist()
        require(words[:self.ctas]==[gemm.DONE]*self.ctas and words[255]==0,"unfinished or armed")
        require(identical(p.out,p.ref),"resumed result differs from vLLM")
        return words[254]


def forced(p,ctas):
    # Inspect unwrapped launches at four cut points. A CUDA graph then
    # exercises the same resume under the actual conditional gate.
    limits = [2,10,2,2]
    require(sum(limits)*ctas < (p.m//128)*(p.n//128),"too few complete tiles")
    p.poison()
    p.progress.zero_()
    cursor = 0
    written = []
    for i,cut in enumerate(limits):
        # The same gate metadata as loop.cu for aligned, identical cursors.
        p.progress[254].fill_(i)
        (p.initial if i==0 else p.more)(*p.pp_args(cut))
        words = p.progress.cpu().tolist()
        cursor += cut
        require(words[:ctas]==[cursor]*ctas and words[256:256+ctas]==[~(cut*p.steps)]*ctas,
                "wrong cursor or issued tile count")
        require(gemm.tile.check_partial(p.out,p.ref,128,cursor*ctas),"invalid prefix")
        written.append(cursor*ctas)
    p.more(*p.pp_args(-1))
    require(identical(p.out,p.ref),"forced resume mismatch")
    return dict(cuts=limits,written=written,partial_exact=True,exact=True)


def measure(shape,stream,ctl,initial,plan):
    print("GEMM",*shape,"first",plan["first"],flush=True)
    seed = plan["seed"] + (0 if plan["small"] else list(sweep.GROUPS).index(shape[0]))
    rng = np.random.default_rng(seed)
    p = Problem(shape,ctl,stream,seed)
    before = p.inputs()
    p.initial = initial.igemm
    p.more = pp_resume_ext.ext().igemm
    p.progress = torch.zeros(512,dtype=torch.int32,device="cuda")
    graphs = {v:p.capture(v,1) for v in ("vllm","ahead_8","matched","matched_cut")}
    checks = forced(p,132)
    graphs.update(pp_loop=PPLoop(p),pp_cut=PPLoop(p,2),pp_four=PPLoop(p,2,2))
    g = graphs["pp_loop"]
    def dry():
        for name,graph in graphs.items():
            if isinstance(graph,PPLoop):
                require(graph.ctas==132,"unexpected launch size")
                p.poison()
                graph.replay()
                require(graph.check_done()==dict(pp_loop=1,pp_cut=2,pp_four=5)[name],"unexpected passes")
            else:
                p.validate(name,graph)
    dry()
    start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    def timed(name):
        start.record(stream)
        graphs[name].replay()
        end.record(stream)
        end.synchronize()
        return round(start.elapsed_time(end)*1e6)
    deadline = time.monotonic()+plan["warm_s"]
    while time.monotonic()<deadline:
        for name in graphs:
            timed(name)
    timings = []
    for _ in range(plan["rounds"]):
        for j in rng.permutation(len(PAIRS)):
            a,b = PAIRS[j]
            timings.append(dict(base=a,test=b,ns=[timed(v) for v in (a,b,b,a)]))
    dry()
    for a,b in PAIRS:
        ratios = [(x+y)/(u+v) for t in timings if (t["base"],t["test"])==(a,b) for u,x,y,v in [t["ns"]]]
        print(f"{b} vs {a} {100*(np.median(ratios)-1):+.2f}%",flush=True)
    scale = np.median([v for t in timings if t["test"]=="pp_loop" for v in t["ns"][1:3]])
    trials = []
    for j in rng.permutation(plan["trials"]):
        delays = [round(scale*int(j)/plan["trials"])]
        delays.extend(rng.integers(30_000,90_001,size=4).tolist())
        p.poison()
        stream.synchronize()
        t0 = time.perf_counter_ns()
        events = g.series(delays,plan["hold_ns"])
        wall = time.perf_counter_ns()-t0
        passes = g.check_done()
        observed = [r for r in events if r[1]>=0]
        require(all(r[2]==gemm.GATE and r[4]==int(r[3]<passes) for r in observed),"wrong park status")
        require([r[3] for r in observed]==list(range(1,len(observed)+1)), "misordered gates")
        require(passes==1+sum(r[4] for r in observed), "stop without park")
        trials.append(dict(delays_ns=delays,events=events,passes=passes,wall_ns=wall,exact=True))
    maximum = max(t["passes"] for t in trials)
    print("maximum passes",maximum,flush=True)
    require(plan["small"] or maximum>=4,"no triple interruption")
    require(p.inputs()==before,"input changed")
    for v in ("pp_loop","pp_cut","pp_four"):
        graphs[v].close()
    return dict(name=p.name,m=p.m,n=p.n,k=p.k,ctas=g.ctas,steps=p.steps,checks=checks,
                inputs_exact=True,dry_exact=True,input_sha256=before,ref_sha256=gemm.digest(p.ref),
                timings=timings,trials=trials,progress_bytes=p.progress.nbytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    parser.add_argument("--first",default="ahead")
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh path")
    from vllm import _custom_ops  # noqa: F401
    small = args.small
    cases = ([("check",4096,10240,5120)] if small else
             [(name,8192,*gemm.SHAPES[name][:2]) for name in ("qkv","gu")])
    plan = dict(shapes=cases,seed=sweep.SEED,hold_ns=HOLD,gate_id=gemm.GATE,small=small,warm_s=0 if small else 1,
                trials=2 if small else 64,rounds=1 if small else 31,first=args.first,period=PERIOD,synthetic=True,
                event_fields=["since_enqueue_ns","wait_ns","gate","pass","unfinished","held_ns"])
    paths = files(args.first)
    meta = rowmeta.meta(__file__,argv=["<OUT>"]+(["--small"] if small else [])+["--first",args.first],
                        extra_files=paths)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if small else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"])
    result = dict(plan=plan,cases=[],complete=False)
    try:
        require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
                and torch.cuda.get_device_properties(0).multi_processor_count==132,"require one SM90 with 132 SMs")
        initial,generated = first_build(args.first)
        digest = tile_ext.digest
        meta["generated_sha256"] = dict(initial=digest(generated),ahead=digest(ahead_ext.sources()),
                                        more=digest(pp_resume_ext.sources()),boundary=digest(igemm.patched_sources()))
        meta["modules"] = [initial.__name__,ahead_ext.ext().__name__,pp_resume_ext.ext().__name__]
        native()
        with patch.dict(os.environ,POE_SCRATCH=str(gemm.scratch())):
            meta["modules"].extend(e.ext().__name__ for e in (igemm,b3k))
            ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for shape in cases:
                    result["cases"].append(measure(shape,stream,ctl,initial,plan))
            stream.synchronize()
        result["complete"] = True
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rowmeta.recheck(meta,__file__,paths)
        with args.out.open("x") as f:
            print(json.dumps(result,allow_nan=False),file=f)


if __name__=="__main__":
    main()
