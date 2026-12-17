"""Standalone projection on synthetic BF16 tensors. One native request per single replay."""
import argparse
from collections import Counter
import importlib
from pathlib import Path
import time

import numpy as np
import torch

from common import BASE, HERE, HOLD, K, N, SEED, Park, fingerprint, inputs, native, reference, require, save, start


def same(a,b):
    return torch.equal(a.view(torch.int16),b.view(torch.int16))


def check_edges(variant,y,ref):
    # The uncomputed suffix must be unchanged. Some library choices for
    # narrower matrices could legally use a different reduction order.
    y.fill_(float("nan"))
    checked = []
    def check(stop):
        require(bool(torch.isnan(y[:,stop:]).all()), "wrote into later range")
        checked.append(same(y[:,:stop],ref[:,:stop]))
    variant.run(check)
    require(len(checked)==len(variant.stops)-1, "missed boundary")
    mismatch = int(torch.count_nonzero(y.view(torch.int16)!=ref.view(torch.int16)))
    require(checked[-1]==(mismatch==0), "unstable verification")
    return dict(boundaries=checked, different=mismatch)


def measure(x,w,stream,ctl,park,impl,plan):
    rows = len(x)
    rng = np.random.default_rng(plan["seed"]+rows)
    y = torch.empty((rows,len(w)),dtype=x.dtype,device=x.device)
    ref = torch.nn.functional.linear(x,w)
    require(bool(torch.isfinite(ref).all()), "nonfinite reference")
    wt = w.t()
    def stock():
        torch.mm(x,wt,out=y)
    stock()
    require(same(y,ref), "out= and linear mismatch")
    variants = impl.options(x,w,y,ctl.data_ptr(),plan["groups"])
    result = dict(rows=rows,ref_sha256=fingerprint(ref),schedules={})
    launch = dict(stock=stock,control=stock)
    for name,v in variants.items():
        check = check_edges(v,y,ref)
        result["schedules"][name] = dict(stops=v.stops,**check)
        if all(check["boundaries"]):
            launch[name] = v.run
        else:
            print("excluded",rows,name,check["different"],"different values",flush=True)
    require(len(launch)>2,"no exact schedule")
    graphs = {}
    for name,run in launch.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            run()
        y.fill_(float("nan"))
        graph.replay()
        require(same(y,ref), "graph mismatch "+name)
        graphs[name] = graph
    stream.synchronize()
    # Use one call per graph and the same output allocation for every schedule.
    begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    def timed(name):
        begin.record(stream)
        graphs[name].replay()
        end.record(stream)
        end.synchronize()
        return round(begin.elapsed_time(end)*1e6)
    names = list(graphs)[1:]
    if not plan["check"]:
        for name in graphs:
            timed(name)
        deadline = time.monotonic()+plan["warm_s"]
        while time.monotonic()<deadline:
            for name in graphs:
                timed(name)
        for _ in range(plan["rounds"]):
            for name in rng.permutation(names).tolist():
                # Alternate which arm occupies the inner pair, randomize order.
                abba = ("stock",name,name,"stock")
                baab = (name,"stock","stock",name)
                reverse = bool(rng.integers(2))
                ns = [timed(s) for s in (baab+abba if reverse else abba+baab)]
                if reverse:
                    ns = ns[4:]+ns[:4]
                result.setdefault("pairs",{}).setdefault(name,[]).append(dict(ns=ns,reverse_first=reverse))
    durations = {}
    for name in names:
        durations[name] = 0
        if plan["check"]:
            continue
        ns = np.asarray([pair["ns"] for pair in result["pairs"][name]])
        a,b = ns[:,[0,3,5,6]],ns[:,[1,2,4,7]]
        durations[name] = np.median(b)
        print(rows,name,"percent",round(float(np.median(100*(b.sum(1)/a.sum(1)-1))),2),
              "us",round(float(np.median(b)/1e3),1),flush=True)
    attempts = [0.]
    if not plan["check"]:
        attempts += ((rng.permutation(plan["trials"])+.5)/plan["trials"]).tolist()
    for f in attempts:
        for name in rng.permutation(names[1:]).tolist():
            y.fill_(float("nan"))
            stream.synchronize()
            trial = native(stream,park,graphs[name].replay,round(durations[name]*f))
            gate = trial["gate"]
            require(gate==-1 or 1<=gate<len(variants[name].stops),"unexpected gate")
            require(same(y,ref),"post-pause output mismatch "+name)
            result["schedules"][name].setdefault("trials",[]).append(trial)
    for name in names[1:]:
        schedule = result["schedules"][name]
        hits = [t for t in schedule["trials"] if t["wait_ns"] is not None]
        require(hits,"no observed pause "+name)
        schedule["resume_exact"] = True
        print(rows,name,"parks",len(hits),"max us",max(t["wait_ns"] for t in hits)/1e3,flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--impl",default="bands")
    parser.add_argument("--groups",type=int,nargs="+",default=[1,3,4,5,6,8])
    parser.add_argument("--sizes",type=int,nargs="+",default=[2,15,23,27])
    parser.add_argument("--rounds",type=int,default=31)
    parser.add_argument("--trials",type=int,default=64)
    parser.add_argument("--seed",type=int,default=SEED)
    args = parser.parse_args()
    require(len(args.groups)==len(set(args.groups)) and min(args.groups)>0,"invalid groups")
    require(min(args.rounds,args.trials)>0 and args.impl.isidentifier(),"invalid arguments")
    impl = importlib.import_module(args.impl)
    require(Path(impl.__file__).resolve().parent==HERE,"use a local implementation")
    import sys
    m,files = start(__file__,args.out,args.check,sys.argv[2:],[Path(impl.__file__),*getattr(impl,"FILES",[])])
    batches = Counter(reference()["steps"]["forward"])
    require(set(args.sizes)<=set(batches),"unknown input rows")
    plan = dict(check=args.check,synthetic=True,impl=args.impl,n=37888 if args.check else N,k=K,
                seed=args.seed,rounds=0 if args.check else args.rounds,trials=0 if args.check else args.trials,
                warm_s=0 if args.check else .4,groups=args.groups,sizes=args.sizes,hold_us=HOLD,
                counts={str(r):batches[r] for r in args.sizes})
    stream = torch.cuda.Stream()
    ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
    park = Park(ctl.numpy())
    with torch.cuda.stream(stream):
        x,w = inputs(max(batches),plan["n"],plan["seed"])
        first = [fingerprint(v) for v in (x,w)]
        cases = [measure(x[:n],w,stream,ctl,park,impl,plan) for n in args.sizes]
        require([fingerprint(v) for v in (x,w)]==first,"modified inputs")
    stream.synchronize()
    save(__file__,args.out,m,files,plan=plan,cases=cases,inputs_sha256=first,inputs_exact=True)


if __name__=="__main__":
    main()
