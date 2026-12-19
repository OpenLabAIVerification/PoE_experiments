"""Check which kernel a standalone BF16 linear dispatches. No worker or timed trials."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from common import BASE, K, N, inputs, reference, require, save, start
import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    m,files = start(__file__,args.out,False,[],[BASE/"commit_time/collect.py",BASE/"commit_time/trace.cpp"])
    source = reference()
    batches = Counter(source["steps"]["forward"])
    expected = {v["symbol"]:v for v in source["activity"]["variants"] if v["label"].startswith("nvjet_")}
    require(sum(v["n"] for v in expected.values())==sum(batches.values()),"incomplete reference")
    x,w = inputs(max(batches),N)
    lib = collect.build()
    cases = []
    sizes = sorted(batches)
    def run():
        for size in sizes:
            y = torch.nn.functional.linear(x[:size], w)
            require(y.shape==(size,N) and y.dtype==x.dtype, "output shape or dtype")
            torch.mm(x[:size],w.t(),out=y)
    run()
    with tempfile.TemporaryDirectory(dir=os.environ["POE_SCRATCH"]) as name:
        root = Path(name)
        with collect.observe(lib,root):
            run()
        stats = json.loads((root/"activity.json").read_bytes())
        names = dict(line.split("\t") for line in (root/"names.tsv").read_text().splitlines())
        records = np.fromfile(root/"activity.bin",dtype=collect.DTYPE)
        kernels = np.sort(records[records["kind"]==0],order="start")
        require(len(kernels)==len(sizes)*2,"expected one kernel per projection")
        for i,size in enumerate(sizes):
            ops = {}
            for offset,op in enumerate(("linear","mm")):
                r = kernels[2*i+offset]
                digest = hashlib.sha256(names[str(r["name"])].encode()).hexdigest()[:16]
                grid = [int(r[k]) for k in ("x","y","z")]
                block = [int(r[k]) for k in ("bx","by","bz")]
                v = expected.get(digest)
                match = bool(v and grid==v["max_grid"] and block==v["max_block"] and r["graph"]==0)
                ops[op] = dict(symbol=digest,grid=grid,block=block,match=match)
            cases.append(dict(rows=size,count=batches[size],ops=ops))
    for op in ("linear","mm"):
        print(op,Counter(c["ops"][op]["symbol"] for c in cases),
              "matches",sum(c["ops"][op]["match"] for c in cases),len(cases))
    save(__file__,args.out,m,files,shape=[N,K],dtype=str(x.dtype),cases=cases,stats=stats)


if __name__=="__main__":
    main()
