"""Microbenchmark conditional, repeatedly interruptible cooperative GEMM resumes."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from loop import Loop, native
import resume_ext
from resume_ext import HERE, BASE, tile_ext

sys.path.insert(0, str(BASE/"gemm_schedules"))
import bench as old
from bench import tile, igemm, b3k, require, identical, GATE, DONE
import rowmeta

SEED = 8867
HOLD = 2_000_000  # ns, stand-in for a reply
PAIRS = (("vllm","loop"),("co_step","loop"),("old_resume","loop_resume"),("vllm","loop_resume"))


def files():
    return [HERE/n for n in ("loop.py","loop.cu","resume_ext.py")] + [
        BASE/"live/job.sh",Path(old.__file__),*old.files()]


def capture_old_resume(p):
    """Stop the first pass at zero grants. The old mode 3 does all the work."""
    def launch():
        tile_ext.ext().igemm(*p.args,1,p.ptr,p.progress,0)
        b3k.ext().gate(p.ptr,GATE)
        igemm.gemm(*p.args,1,3,p.ptr,p.progress)
    launch()
    p.stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=p.stream):
        launch()
    return g


def check_done(p, g):
    progress = p.progress.cpu().tolist()
    require(progress[:g.ctas] == [DONE]*g.ctas and progress[255]==0, "unfinished work or uncleared relay")
    require(identical(p.out,p.ref), "output differs from stock")
    return progress[254]


def forced(p,ctas):
    # Four partial prefixes followed by a full pass. Persist only complete
    # tiles. At each cut, every element must be either stock or the poison.
    s = p.steps
    limits = [s+s//2,1,s//2,s+1]
    require(((p.m+255)//256)*(p.n//128) >= 3*ctas, "need three full scheduler iterations")
    p.poison()
    p.progress.zero_()
    cursor = 0
    written = []
    for i,cut in enumerate(limits):
        kernel = tile_ext.ext() if i==0 else resume_ext.ext()
        kernel.igemm(*p.args,1,p.ptr,p.progress,cut)
        words = p.progress.cpu().tolist()
        cursor += cut//s
        require(words[:ctas]==[cursor]*ctas and words[256:256+ctas]==[~cut]*ctas, "wrong forced cursor")
        require(tile.check_partial(p.out,p.ref,256,cursor*ctas), "incorrect partial tiles")
        written.append(cursor*ctas)
    resume_ext.ext().igemm(*p.args,1,p.ptr,p.progress,-1)
    require(identical(p.out,p.ref), "forced cumulative resume mismatch")
    # Also exercise four partial stops *inside* the device loop. Each pass
    # forces a cut before its first tile can commit. Pass five must finish.
    g = Loop(p,GATE,s//2,s//2)
    p.poison()
    g.replay()
    passes = check_done(p,g)
    require(passes==5, "unexpected loop count for repeated partial pauses")
    g.close()
    return dict(cuts=limits, written=written, partial_exact=True, repeated_cut=s//2, passes=passes, exact=True)


def measure(shape, ctl, stream, plan, index):
    print("GEMM", *shape, flush=True)
    seed = plan["seed"]+index
    rng = np.random.default_rng(seed)
    p = old.Problem(shape,ctl,stream,seed)
    p.progress = torch.zeros(512,dtype=torch.int32,device="cuda")
    before = p.inputs()
    graphs = {v:p.capture(v,1) for v in ("vllm","co_step")}
    graphs["old_resume"] = capture_old_resume(p)
    # Warm the extra kernel before capture.
    tile_ext.ext().igemm(*p.args,1,p.ptr,p.progress,0)
    resume_ext.ext().igemm(*p.args,1,p.ptr,p.progress,-1)
    stream.synchronize()
    require(identical(p.out,p.ref), "warm resume mismatch")
    graphs["loop"] = Loop(p,GATE)
    graphs["loop_resume"] = Loop(p,GATE,0)
    g = graphs["loop"]
    checks = forced(p,g.ctas)

    def dry():
        for name,graph in graphs.items():
            p.poison()
            graph.replay()
            if isinstance(graph,Loop):
                require(check_done(p,graph)==(1 if name=="loop" else 2), "unexpected dry loop count")
            else:
                require(identical(p.out,p.ref), "reference mismatch "+name)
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
    scale = np.median([v for t in timings if t["test"]=="loop" for v in t["ns"][1:3]])
    trials = []
    for j in rng.permutation(plan["trials"]):
        # The first delay spans the dry duration. The next releases
        # exercise closely spaced arrivals, with no CUDA calls by the host
        # thread operating the request and park words.
        d = [round(scale*(int(j)+0.5)/plan["trials"])]
        d.extend(rng.integers(30_000,90_001,size=4).tolist())
        p.poison()
        stream.synchronize()
        events = g.series(d,plan["hold_ns"])
        passes = check_done(p,g)
        observed = [r for r in events if r[1]>=0]
        require(all(r[2]==GATE and 1<=r[3]<=passes and r[4]==int(r[3]<passes) for r in observed),
                "wrong park metadata")
        require([r[3] for r in observed]==list(range(1,len(observed)+1)), "misordered gates")
        require(passes==1+sum(r[4] for r in observed), "stop without park")
        trials.append(dict(delays_ns=d, events=events, passes=passes, exact=True))
    print("maximum passes",max(t["passes"] for t in trials),flush=True)
    require(p.inputs()==before,"inputs changed")
    for v in ("loop","loop_resume"):
        graphs[v].close()
    return dict(name=p.name,m=p.m,n=p.n,k=p.k,ctas=g.ctas,steps=p.steps,checks=checks,
                inputs_exact=True,dry_exact=True,input_sha256=before,ref_sha256=old.digest(p.ref),
                timings=timings,trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh path")
    from vllm import _custom_ops  # noqa: F401
    small = args.small
    cases = ([("check",m,10240,1024) for m in (2048,2040)] if small else
             [(name,8192,n,k) for name,(n,k,_) in old.SHAPES.items()])
    plan = dict(shapes=cases,seed=SEED,hold_ns=HOLD,gate_id=GATE,small=small,warm_s=0 if small else 1,
                trials=2 if small else 40,rounds=1 if small else 31,
                event_fields=["since_enqueue_ns","wait_ns","gate","pass","unfinished","held_ns"])
    meta = rowmeta.meta(__file__,argv=["<OUT>"]+(["--small"] if small else []),extra_files=files())
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if small else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"])
    result = dict(plan=plan,cases=[],complete=False)
    try:
        old.setup(meta)
        meta["generated_sha256"]["resume"] = tile_ext.digest(resume_ext.sources())
        meta["modules"].append(resume_ext.ext().__name__)
        native()
        ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for i,shape in enumerate(cases):
                result["cases"].append(measure(shape,ctl,stream,plan,i))
        stream.synchronize()
        result["complete"] = True
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rowmeta.recheck(meta,__file__,files())
        with args.out.open("x") as f:
            print(json.dumps(result,allow_nan=False),file=f)


if __name__=="__main__":
    main()
