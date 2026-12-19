"""Pair the chosen projection with its ungated TMA loop under the same load."""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

from common import HERE, K, N, fingerprint, inputs, require, save, start
import pipeline
import replay
import row_loop


@triton.jit
def _plain(X,W,Y,n,m,M:tl.constexpr,B:tl.constexpr,D:tl.constexpr):
    pid = tl.program_id(0)
    total = tl.full((B,M),0,tl.float32)
    for part in range(0,5120//D):
        w = W.load([pid*B,part*D])
        x = X.load([0,part*D])
        total = tl.dot(w,tl.trans(x),total)
    j = pid*B+tl.arange(0,B)
    i = tl.arange(0,M)
    tl.store(Y+i[None,:]*n+j[:,None],total,i[None,:]<m)


def measure(x,w,stream,ctl,plan):
    ref = torch.nn.functional.linear(x,w)
    require(bool(torch.isfinite(ref).all()),"reference")
    y = torch.empty_like(ref)
    g = pipeline.Projection(x,w,y,ctl,pipeline.CONFIGS["k"])
    b,d,warps,depth,_ = g.config

    def plain():
        return _plain[(g.tiles,)](g.X,g.W,y,len(w),len(x),g.m,b,d,num_warps=warps,num_stages=depth)

    digests = []
    for label,fn in (("plain",plain),("first",lambda:g.launch(False)),("resume",lambda:g.launch(True))):
        y.fill_(float("nan"))
        if label=="resume":
            # With an empty mask a continuation has no work. Mark the
            # entire vocabulary as pending after poisoning the output.
            g.p[256:].fill_(1)
        binary = fn()
        require(replay.exact(y,ref),"incorrect standalone output "+label)
        digests.append(hashlib.sha256(binary.asm["cubin"]).hexdigest())
    g.capture()
    runners = {"k":g}
    for name in ("stock","control","plain"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            if name=="plain":
                plain()
            else:
                torch.mm(x,w.t(),out=y)
        runners[name] = graph

    def verify():
        for runner in runners.values():
            y.fill_(float("nan"))
            runner.replay()
            require(replay.exact(y,ref),"incorrect replay")
        require(int(g.p[254])==1 and not bool(g.p[256:].any()),"unexpected continuation")

    verify()
    events = [torch.cuda.Event(enable_timing=True) for i in range(9)]
    pairs = {key:[] for key in ("stock/control","stock/plain","stock/k","plain/k")}

    def block(key,reverse):
        left,right = key.split("/")
        runners["stock"].replay()
        events[0].record(stream)
        order = "BAABABBA" if reverse else "ABBABAAB"
        for event,tag in zip(events[1:],order):
            runners[right if tag=="B" else left].replay()
            event.record(stream)
        events[-1].synchronize()
        ns = [round(a.elapsed_time(b)*1e6) for a,b in zip(events,events[1:])]
        return dict(reverse_first=reverse,ns=ns[4:]+ns[:4] if reverse else ns)

    rng = np.random.default_rng(plan["seed"]+len(x))
    for name in pairs:
        block(name,False)
    until = time.monotonic()+plan["warm_s"]
    while time.monotonic()<until:
        for name in pairs:
            block(name,True)
    for _ in range(plan["rounds"]):
        for key in rng.permutation(list(pairs)).tolist():
            pairs[key].append(block(key,bool(rng.integers(2))))
    verify()
    g.close()
    print("verified",len(x),"rows",plan["rounds"],"rounds",flush=True)
    return dict(rows=len(x),ref_sha256=fingerprint(ref),config=g.config,exact=True,
                cubin_sha256=digests,pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    extra = [HERE/"pipeline.py",*pipeline.FILES,HERE/"row_loop.py",*row_loop.FILES,HERE/"replay.py"]
    m,files = start(__file__,args.out,args.check,sys.argv[2:],extra)
    m["triton"] = version("triton")
    m["gate_sha256"] = hashlib.sha256(row_loop.source().encode()).hexdigest()
    plan = dict(synthetic=True,check=args.check,n=37888 if args.check else N,k=K,sizes=[27,2,17,16,23,15],
                seed=7883,rounds=1 if args.check else 121,warm_s=0 if args.check else 1)
    stream = torch.cuda.Stream()
    ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
    with torch.cuda.stream(stream):
        x,w = inputs(max(plan["sizes"]),plan["n"],plan["seed"])
        before = [fingerprint(v) for v in (x,w)]
        cases = [measure(x[:n],w,stream,ctl,plan) for n in plan["sizes"]]
        require(before==[fingerprint(v) for v in (x,w)],"inputs changed")
    stream.synchronize()
    save(__file__,args.out,m,files,plan=plan,cases=cases,inputs_exact=True,inputs_sha256=before)


if __name__=="__main__":
    main()
