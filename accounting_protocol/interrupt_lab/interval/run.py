"""Microbenchmark FP8 ping-pong GEMMs with the same grant period on every pass.

One worker, one side stream, fixed synthetic input buffers. No live model or
tracer. Compare CUDA graphs at fixed shapes before the separate pause tests.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0,str(LAB/"resume"))
import pp_bench as pp
from pp_bench import gemm, identical, require, rowmeta, tile_ext, pp_resume_ext
sys.path.insert(0,str(HERE))

CONTROL = 0  # an independent stock graph as the second arm of the self-pair
CTAS = 132


class Problem(pp.Problem):
    def pp_args(self,cut):
        # Both captured launches receive the same period. Neither changes
        # when this descriptor is reused to capture the next graph.
        return (*self.args,0,self.ptr,self.progress,cut,self.period)


def dependencies(mod,variant):
    extra = [Path(mod.__file__), LAB/"resume/pp_bench.py"]
    if mod.__name__=="first" and variant=="late":
        extra.append(HERE/"late.py")
    if hasattr(mod,"files"):
        extra.extend(mod.files(variant))
    return [*extra,*pp.files("mma3")]


def forced(p,cuts):
    require(sum(cuts)*CTAS < (p.m//128)*(p.n//128),"need more tiles per CTA")
    p.poison()
    p.progress.zero_()
    cursor = 0
    written = []
    for i,cut in enumerate(cuts):
        # Emulate finish_pass between direct launches. The selected CTA
        # is zero when all CTAs have identical unfinished cursors.
        p.progress[254].fill_(i)
        (p.initial if i==0 else p.more)(*p.pp_args(cut))
        cursor += cut
        words = p.progress.cpu().tolist()
        require(words[:CTAS]==[cursor]*CTAS and words[256:256+CTAS]==[~(cut*p.steps)]*CTAS,
                "wrong cumulative cursor or local grant count")
        require(gemm.tile.check_partial(p.out,p.ref,128,cursor*CTAS),"invalid partial output")
        written.append(cursor*CTAS)
    p.more(*p.pp_args(-1))
    require(identical(p.out,p.ref),"incorrect forced continuation")
    return dict(cuts=cuts,written=written,partial_exact=True,exact=True)


def capture(p,module,period):
    p.period = period
    p.initial = module.igemm
    tests = [forced(p,cuts) for cuts in ([2+period,2,2,2],[2,2+period,2,2])]
    # Four forced stops from inside a single graph, then the unrestricted
    # pass must finish. The native tests below use no forced cut.
    g = pp.PPLoop(p,2,2)
    p.poison()
    g.replay()
    passes = g.check_done()
    require(passes==5 and g.ctas==CTAS,"incorrect conditional loop")
    g.close()
    return pp.PPLoop(p), dict(period=period,forced=tests,passes=passes)


def dry(p,graphs):
    for g in graphs.values():
        p.poison()
        g.replay()
        if isinstance(g,pp.PPLoop):
            require(g.ctas==CTAS and g.check_done()==1,"unexpected loop without a pause")
        else:
            require(identical(p.out,p.ref),"reference mismatch")


def timing(p,graphs,plan,rng):
    # One block per comparison per round, alternating the outer arm.
    # Enqueue a stock call first to hide the host's dispatch. Time adjacent
    # individual replays with events and synchronize once after all eight.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
    variants = [CONTROL,*plan["periods"]]

    def block(period,reverse):
        order = "BAABABBA" if reverse else "ABBABAAB"
        graphs["stock"].replay()
        events[0].record(p.stream)
        for tag,event in zip(order,events[1:],strict=True):
            graphs["stock" if tag=="A" else period].replay()
            event.record(p.stream)
        events[-1].synchronize()
        ns = [round(x.elapsed_time(y)*1e6) for x,y in zip(events,events[1:])]
        require(min(ns)>0,"invalid time")
        return dict(period=period,order=order,ns=ns)

    until = time.monotonic()+plan["warm_s"]
    for period in variants:
        block(period,False)
    while time.monotonic()<until:
        for period in variants:
            block(period,True)
    rounds = []
    for _ in range(plan["rounds"]):
        rounds.append([block(period,bool(rng.integers(2))) for period in rng.permutation(variants).tolist()])
    scale = {}
    for period in variants:
        a,b = [],[]
        for group in rounds:
            t = next(v for v in group if v["period"]==period)
            for tag,ns in zip(t["order"],t["ns"],strict=True):
                (a if tag=="A" else b).append(ns)
        scale[period] = float(np.median(b))
        ratio = np.array(b).reshape(-1,4).sum(1)/np.array(a).reshape(-1,4).sum(1)
        print("P",period,"paired %",round(100*(np.median(ratio)-1),3),flush=True)
    return rounds,scale


def delays(n,rng):
    # Use common target fractions and follow-up delays for the three
    # schedules. Extra early arrivals give more second and later stops.
    early = n//3
    requests = [("span",j/(n-early)) for j in range(n-early)]
    requests += [("early",(j+.5)/(early*6)) for j in range(early)]
    for i in rng.permutation(n):
        kind,fraction = requests[i]
        yield kind, fraction, rng.integers(30_000,90_001,size=4).tolist()


def trial(p,g,period,kind,fraction,waits,scale,hold):
    delays_ns = [round(scale*fraction),*waits]
    p.poison()
    p.stream.synchronize()
    events = g.series(delays_ns,hold)
    passes = g.check_done()
    parked = [e for e in events if e[1]>=0]
    require(all(e[2]==gemm.GATE and e[4]==int(e[3]<passes) for e in parked),"invalid park")
    require([e[3] for e in parked]==list(range(1,len(parked)+1)), "misordered gates")
    require(passes==1+sum(e[4] for e in parked),"interruption without a park")
    return dict(period=period,kind=kind,fraction=fraction,delays_ns=delays_ns,events=events,
                passes=passes,exact=True)


def measure(shape,stream,ctl,modules,plan):
    print("GEMM",*shape,"variant",plan["variant"],flush=True)
    seed = plan["seed"] + (0 if plan["small"] else list(pp.sweep.GROUPS).index(shape[0]))
    rng = np.random.default_rng(seed)
    p = Problem(shape,ctl,stream,seed)
    before = p.inputs()
    p.more = pp_resume_ext.ext().igemm
    p.progress = torch.zeros(512,dtype=torch.int32,device="cuda")
    graphs = {"stock":p.capture("vllm",1), CONTROL:p.capture("vllm",1)}
    checks = []
    for period,mod in modules.items():
        graphs[period],check = capture(p,mod,period)
        checks.append(check)
    dry(p,graphs)
    rounds,scale = timing(p,graphs,plan,rng)
    dry(p,graphs)
    trials = []
    for kind,fraction,waits in delays(plan["trials"],rng):
        trials.append([trial(p,graphs[k],k,kind,fraction,waits,scale[k],plan["hold_ns"])
                       for k in rng.permutation(plan["periods"]).tolist()])
    for k in modules:
        samples = [v for group in trials for v in group if v["period"]==k]
        waits = [e[1] for v in samples for e in v["events"] if e[1]>=0]
        maximum = max(v["passes"] for v in samples)
        print("P",k,"maximum passes",maximum,"parks",len(waits),"max us",max(waits,default=0)/1e3,flush=True)
        require(plan["small"] or maximum>=4,"no triple interruption")
        graphs[k].close()
    require(p.inputs()==before,"input changed")
    return dict(name=p.name,m=p.m,n=p.n,k=p.k,ctas=CTAS,steps=p.steps,checks=checks,
                inputs_exact=True,dry_exact=True,input_sha256=before,ref_sha256=gemm.digest(p.ref),
                rounds=rounds,trials=trials,progress_bytes=p.progress.nbytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    parser.add_argument("--module",default="first")
    parser.add_argument("--variant",default="mma3")
    parser.add_argument("--periods",type=int,nargs="+",default=[2,4,8])
    parser.add_argument("--rounds",type=int,default=31)
    parser.add_argument("--trials",type=int,default=96)
    args = parser.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "use live/job.sh and a fresh path")
    require(len(set(args.periods))==len(args.periods) and
            all(k in (2,4,8) for k in args.periods),"invalid intervals")
    require(args.module.isidentifier() and args.variant.isidentifier(),"invalid module or variant")
    require(min(args.rounds,args.trials)>0,"invalid repeat counts")
    from vllm import _custom_ops  # noqa: F401
    small = args.small
    mod = importlib.import_module(args.module)
    cases = ([("check",4096,10240,5120)] if small else
             [(name,8192,*gemm.SHAPES[name][:2]) for name in ("qkv","gu")])
    plan = dict(shapes=cases,seed=pp.sweep.SEED,hold_ns=pp.HOLD,gate_id=gemm.GATE,small=small,
                warm_s=0 if small else 1,trials=2 if small else args.trials,rounds=1 if small else args.rounds,
                module=args.module,variant=args.variant,periods=args.periods,synthetic=True,
                event_fields=["since_enqueue_ns","wait_ns","gate","pass","unfinished","held_ns"])
    paths = dependencies(mod,args.variant)
    argv = ["<OUT>" if x==str(args.out) else x for x in sys.argv[1:]]
    meta = rowmeta.meta(__file__,argv=argv,extra_files=paths)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if small else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"])
    result = dict(plan=plan,cases=[],complete=False)
    try:
        require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
                and torch.cuda.get_device_properties(0).multi_processor_count==CTAS,
                "require one SM90 with 132 SMs")
        modules = {k:mod.ext(args.variant,k) for k in args.periods}
        digest = tile_ext.digest
        meta["generated_sha256"] = dict(initial={k:digest(mod.sources(args.variant,k)) for k in modules},
                                        resume=digest(pp_resume_ext.sources()))
        meta["modules"] = [v.__name__ for v in modules.values()] + [pp_resume_ext.ext().__name__]
        pp.native()
        ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for shape in cases:
                result["cases"].append(measure(shape,stream,ctl,modules,plan))
        stream.synchronize()
        result["complete"] = True
    except Exception as e:
        result["exception_type"] = type(e).__name__
        raise
    finally:
        result["meta"] = rowmeta.recheck(meta,__file__,paths)
        with args.out.open("x") as f:
            print(json.dumps(result,allow_nan=False,separators=(",",":")),file=f)


if __name__=="__main__":
    main()
