"""Record microbenchmark. Lock the selected build and chunk before using new placements."""
import argparse
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"records"))
import bench
from bench import Case, Staged, Step, measure, metadata, store

SEED2 = 61971
CHUNK = 2112


def placements(run, kind):
    summary = json.loads((run/"summary.json").read_bytes())
    assert summary["unit"]==kind.split("_")[0] and summary["mode"]=="live"
    profile = summary["profile"]
    assert profile["max_num_batched_tokens"]==8192 and profile["kv_cache_dtype"]=="fp8"
    capacity = profile["kv_cache_memory_bytes"]//(64*2048)
    offsets = np.fromfile(run/"index.bin", dtype="<u8")
    held = []
    skip = set(bench.SIZES[kind])
    with (run/"steps.bin").open("rb") as f:
        for i,(a,b) in enumerate(zip(offsets,offsets[1:]),1):
            step = Step.decode(i,f.read(int(b-a)))
            rows = step.rows[:step.ni] if kind.endswith("_import") else step.rows[step.ni:]
            if len(rows) in skip:
                skip.remove(len(rows))
            elif len(rows):
                held.append((i,rows.copy()))
    assert not skip and held
    random.Random(SEED2).shuffle(held)
    return capacity,summary["protocol"]["receipt"],held


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--chunk",type=int,default=CHUNK)
    parser.add_argument("--kind",choices=tuple(bench.SIZES),default="decode_import")
    parser.add_argument("--build",choices=("plain","db"),default="plain")
    args = parser.parse_args()
    args.chunks, args.rounds, args.trials, args.warm_s = [args.chunk],9,6,0.05
    assert args.chunk>0 and not args.out.exists()
    m = metadata(args.out,args.run)
    capacity,receipt,held = placements(args.run,args.kind)
    torch.manual_seed(SEED2)
    db = args.build=="db"
    op = Staged(db)
    kv = torch.randint(0,256,(64,capacity,2048),dtype=torch.uint8,device="cuda")
    cases = []
    for t,rows in held:
        case = Case(kv,rows,args.kind.endswith("_import"))
        # Recompute the reference with a different synthetic key for each placement.
        case.args[-1].random_()
        case.reset()
        case.stock()
        case.reference = [x.clone() for x in (case.rec,case.ledger,case.hid,case.kvd)]
        with patch.object(bench,"SEED",SEED2+t):
            variants = measure(case,{db:op},args)
        cases.append(dict(step=t,rows=len(rows),scratch_bytes=len(rows)*32,
                          runs=1+int(np.count_nonzero(np.diff(rows[:,3])!=1)),variants=variants))
    store(args.out,m,kind=args.kind,source_receipt=receipt,capacity=capacity,rounds=args.rounds,
          trials=args.trials,warm_s=args.warm_s,builds=[dict(db=db,build=op.digest)],
          data_seed=SEED2,cases=cases,match=True)


if __name__=="__main__":
    main()
