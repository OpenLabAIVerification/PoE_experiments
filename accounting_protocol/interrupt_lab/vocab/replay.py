"""Whole-range stops within a single BF16 vocabulary projection with conditional replay."""
import argparse
import hashlib
from importlib.metadata import version
import importlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from common import HERE, HOLD, K, N, SEED, fingerprint, inputs, reference, require, save, start
import row_loop

CONFIGS = {"base": (64,128,4,3,0),"cache": (64,128,4,3,1),
           "short": (64,64,4,4,1),"pipe": (64,128,4,4,1)}


def exact(a,b):
    return torch.equal(a.view(torch.int16),b.view(torch.int16))


def check_prefix(graph,ref):
    # Three direct cuts, then a complete resume. Include a cut before
    # the very first CTA. The output suffix and the mask must agree.
    y,p,ctl,stream = graph.y,graph.p,graph.ctl,graph.stream
    y.fill_(float("nan"))
    cuts = [0,graph.tiles//3,2*graph.tiles//3,graph.tiles]
    for i,cut in enumerate(cuts):
        stream.synchronize()
        ctl.numpy()[0] = cut+1 if cut<graph.tiles else 0
        p[0].zero_()
        binary = graph.launch(i>0)
        stream.synchronize()
        ctl.numpy()[0] = 0
        count = int(p[0])
        require(count==graph.tiles-cut, "incorrect remaining work")
        flags = p[256:].cpu().numpy()
        require(np.array_equal(flags,np.arange(graph.tiles)>=cut), "incorrect mask")
        end = cut*graph.config[0]
        require(bool(torch.isnan(y[:,end:]).all()), "wrote into later range")
        require(exact(y[:,:end],ref[:,:end]), "incorrect resumed logits")
    require(exact(y,ref),"partial output mismatch")
    return cuts


def check_done(g,ref):
    passes = int(g.p[254])
    require(exact(g.y,ref),"logit mismatch")
    require(passes and int(g.p[0])==int(g.p[253])==0 and not bool(g.p[256:].any()),"unfinished work")
    return passes


def measure(x,w,ctl,stream,plan,mod):
    rng = np.random.default_rng(plan["seed"]+len(x))
    y = torch.empty((len(x),len(w)),dtype=x.dtype,device=x.device)
    ref = torch.nn.functional.linear(x,w)
    require(bool(torch.isfinite(ref).all()),"reference")
    wt = w.t()
    runners = {}
    schedules = {}
    for key in ("stock","control"):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            torch.mm(x,wt,out=y)
        y.fill_(float("nan"))
        g.replay()
        require(exact(y,ref),"baseline")
        runners[key] = g
    for name in plan["variants"]:
        g = mod.Projection(x,w,y,ctl,mod.CONFIGS[name])
        hashes = []
        y.fill_(float("nan"))
        for more in (False,True):
            b = g.launch(more)
            hashes.append(hashlib.sha256(b.asm["cubin"]).hexdigest())
            require(exact(y,ref) and int(g.p[0])==0,"incorrect uncut output")
        cuts = check_prefix(g,ref)
        g.capture()
        y.fill_(float("nan"))
        g.replay()
        require(check_done(g,ref)==1,"dry replay")
        schedules[name] = dict(config=g.config,tiles=g.tiles,extra_bytes=g.p.nbytes,cuts=cuts,
                               cubin_sha256=hashes,forced_exact=True,trials=[])
        runners[name] = g
    stream.synchronize()
    pairs = {name:[] for name in list(runners)[1:]}
    events = [torch.cuda.Event(enable_timing=True) for i in range(9)]
    def block(name, reverse):
        runners["stock"].replay()
        events[0].record(stream)
        order = "BAABABBA" if reverse else "ABBABAAB"
        for e,tag in zip(events[1:],order):
            runners[name if tag=="B" else "stock"].replay()
            e.record(stream)
        events[-1].synchronize()
        ns = [round(a.elapsed_time(b)*1e6) for a,b in zip(events,events[1:])]
        return dict(reverse_first=reverse,ns=ns[4:]+ns[:4] if reverse else ns)
    scale = {name:0 for name in schedules}
    if not plan["check"]:
        for name in pairs:
            block(name,False)
        deadline = time.monotonic()+plan["warm_s"]
        while time.monotonic()<deadline:
            for name in pairs:
                block(name,True)
        for _ in range(plan["rounds"]):
            for name in rng.permutation(list(pairs)).tolist():
                pairs[name].append(block(name,bool(rng.integers(2))))
        for name,group in pairs.items():
            ns = np.asarray([t["ns"] for t in group])
            a,b = ns[:,[0,3,5,6]],ns[:,[1,2,4,7]]
            scale[name] = float(np.median(b))
            print(len(x),name,"paired %",round(float(np.median(100*(b.sum(1)/a.sum(1)-1))),3),
                  "time us",round(scale[name]/1e3,2),flush=True)
    for i in rng.permutation(plan["trials"]):
        fraction = i/plan["trials"]
        gaps = rng.integers(12_000,40_001,size=2).tolist()
        for name in rng.permutation(list(schedules)).tolist():
            g = runners[name]
            y.fill_(float("nan"))
            stream.synchronize()
            delays = [round(scale[name]*fraction),*gaps]
            events_out = g.series(delays,HOLD*1000)
            passes = check_done(g,ref)
            hits = [e for e in events_out if e[1]>=0]
            require(passes==1+sum(e[4] for e in hits),"missed block mask")
            require(all(e[2]==row_loop.GATE and e[3]==j and e[4]==int(j<passes)
                        for j,e in enumerate(hits,1)),"incorrect gate")
            schedules[name]["trials"].append(dict(delays_ns=delays,events=events_out,passes=passes,exact=True))
    for name,s in schedules.items():
        hits = [e for t in s["trials"] for e in t["events"] if e[1]>=0]
        require(hits and (plan["check"] or any(e[4] for e in hits)),"no pause")
        print(len(x),name,"parks",len(hits),"max us",max(e[1] for e in hits)/1e3,flush=True)
        runners[name].close()
    return dict(rows=len(x),ref_sha256=fingerprint(ref),schedules=schedules,pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--module",default="row_loop")
    parser.add_argument("--variants",nargs="+",default=list(CONFIGS))
    parser.add_argument("--sizes",type=int,nargs="+",default=[2,15,23,27])
    parser.add_argument("--rounds",type=int,default=31)
    parser.add_argument("--trials",type=int,default=64)
    parser.add_argument("--seed",type=int,default=SEED)
    args = parser.parse_args()
    require(args.module.isidentifier() and min(args.rounds,args.trials)>0,"invalid settings")
    mod = importlib.import_module(args.module)
    require(Path(mod.__file__).resolve().parent==HERE,"local modules only")
    if mod is row_loop:
        mod.CONFIGS = CONFIGS
    require(all(v in mod.CONFIGS for v in args.variants),"unknown variant")
    extra = [HERE/"row_loop.py",*row_loop.FILES]
    if mod is not row_loop:
        extra += [Path(mod.__file__),*getattr(mod,"FILES",[])]
    m,files = start(__file__,args.out,args.check,sys.argv[2:],extra)
    m["triton"] = version("triton")
    m["gate_sha256"] = hashlib.sha256(row_loop.source().encode()).hexdigest()
    sizes = reference()["steps"]["forward"]
    require(set(args.sizes)<=set(sizes),"unexpected batch size")
    plan = dict(synthetic=True,check=args.check,n=37888 if args.check else N,k=K,sizes=args.sizes,
                seed=args.seed,rounds=0 if args.check else args.rounds,trials=2 if args.check else args.trials,
                warm_s=0 if args.check else .5,variants=args.variants,module=args.module,hold_us=HOLD)
    stream = torch.cuda.Stream()
    ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
    with torch.cuda.stream(stream):
        x,w = inputs(max(sizes),plan["n"],plan["seed"])
        before = [fingerprint(v) for v in (x,w)]
        cases = [measure(x[:n],w,ctl,stream,plan,mod) for n in args.sizes]
        require(before==[fingerprint(v) for v in (x,w)],"inputs changed")
    stream.synchronize()
    save(__file__,args.out,m,files,plan=plan,cases=cases,inputs_exact=True,inputs_sha256=before)


if __name__=="__main__":
    main()
