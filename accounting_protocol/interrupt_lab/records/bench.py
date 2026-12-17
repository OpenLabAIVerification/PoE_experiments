"""Record staging microbenchmark with real placement, synthetic bytes and native pause requests."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from fixture import Case, SEED, metadata, store
from staged import Staged
from state import Step

SIZES = dict(prefill_import=[8192,24576,36864],decode_import=[8192,12288,16384,24576],prefill_new=[4831,8192])


def sizes(s):
    v = [int(x) for x in s.split(",")]
    if not v or len(set(v)) != len(v) or min(v) < 1:
        raise argparse.ArgumentTypeError("expected distinct positive sizes")
    return v


def placement(run, kind, requested):
    """Use the first matching block of headers from the private demo for each size."""
    summary = json.loads((run/"summary.json").read_bytes())
    profile, protocol = summary["profile"], summary["protocol"]
    assert summary["unit"] == kind.split("_")[0] and summary["mode"] == "live"
    assert profile["max_num_batched_tokens"] == 8192 and profile["kv_cache_dtype"] == "fp8"
    capacity = profile["kv_cache_memory_bytes"] // (64*2048)
    offsets = np.fromfile(run/"index.bin", dtype="<u8")
    headers = {}
    with (run/"steps.bin").open("rb") as src:
        for i,(a,b) in enumerate(zip(offsets,offsets[1:]),1):
            src.seek(int(a))
            step = Step.decode(i,src.read(int(b-a)))
            rows = step.rows[:step.ni] if kind.endswith("_import") else step.rows[step.ni:]
            n = len(rows)
            if n in requested and n not in headers:
                headers[n] = (i,rows.copy())
                if len(headers)==len(requested):
                    break
    if missing := set(requested) - headers.keys():
        raise ValueError(f"{kind} sizes absent from run {sorted(missing)}")
    return protocol["receipt"], capacity, headers


def measure(case, ops, args):
    stream = torch.cuda.current_stream()
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    events = start,stop
    for event in events:
        event.record(stream)
    stream.synchronize()
    rng = random.Random(SEED+case.n)

    def timed(op=None,chunk=None):
        start.record(stream)
        if op is None:
            case.stock()
        else:
            case.stage(op,chunk,numbered=False)
            case.publish(op)
        stop.record(stream)
        stop.synchronize()
        return round(start.elapsed_time(stop)*1e6)

    # Check every launch schedule first. Time both builds separately so each can be
    # paired with its own flanking stock calls at the board's drifting power cap.
    pairs = [(db,c) for db in ops for c in args.chunks]
    results = {}
    for db,c in pairs:
        case.validate(ops[db],c,numbered=False)
        results[db,c] = dict(db=db,chunk=c,gates=(case.n+c-1)//c,abba_ns=[],trials=[])
    deadline = time.monotonic()+args.warm_s
    while time.monotonic() < deadline:
        db,c = rng.choice(pairs)
        timed()
        timed(ops[db],c)
    for _ in range(args.rounds):
        rng.shuffle(pairs)
        for db,c in pairs:
            op = ops[db]
            results[db,c]["abba_ns"].append([timed(),timed(op,c),timed(op,c),timed()])

    for _ in range(args.trials):
        rng.shuffle(pairs)
        for db,c in pairs:
            v = results[db,c]
            median = np.median(np.asarray(v["abba_ns"])[:,1:3])
            # Hold the park for 2 ms, representing the response. Delay is from
            # arming the listener, so no GPU start timestamp is assumed.
            delay_us = int(rng.uniform(0.05,0.85)*median/1000)
            v["trials"].append(case.validate(ops[db],c,delay_us=delay_us))
    for v in results.values():
        abba = np.array(v["abba_ns"])
        diff = 100*((abba[:,1]+abba[:,2])/(abba[:,0]+abba[:,3])-1)
        waits = [p["park_ns"] for p in v["trials"] if p["gate"]>=0]
        print(case.n,"rows",v["chunk"],"chunk","db",v["db"],
              "stock/candidate ms",round(float(np.median(abba[:,[0,3]])/1e6),3),
              round(float(np.median(abba[:,1:3])/1e6),3),
              "paired %",round(float(np.median(diff)),2),
              "parks",len(waits),"maximum us",max(waits,default=0)/1e3,flush=True)
    return list(results.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--kind",choices=tuple(SIZES),default="prefill_import")
    p.add_argument("--sizes",type=sizes)
    p.add_argument("--chunks",type=sizes,default=[1056,1584,2112])
    p.add_argument("--build",choices=("both","plain","db"),default="both")
    p.add_argument("--rounds",type=int,default=15)
    p.add_argument("--trials",type=int,default=16)
    p.add_argument("--warm-s",type=float,default=1.0)
    a = p.parse_args()
    if a.out.exists() or min(a.rounds,a.trials)<1 or a.warm_s<0:
        p.error("need a fresh output, positive rounds and trials, and nonnegative warmup")
    if a.sizes is None:
        a.sizes = SIZES[a.kind]
    m = metadata(a.out,a.run)
    receipt, capacity, headers = placement(a.run,a.kind,a.sizes)
    torch.manual_seed(SEED)
    builds = {"both":(False,True),"plain":(False,),"db":(True,)}[a.build]
    ops = {db:Staged(db) for db in builds}
    kv = torch.randint(0,256,(64,capacity,2048),dtype=torch.uint8,device="cuda")
    cases = []
    for n in a.sizes:
        step,rows = headers[n]
        fixture = Case(kv,rows,a.kind.endswith("_import"))
        variants = measure(fixture,ops,a)
        cases.append(dict(step=step,rows=n,scratch_bytes=n*32,variants=variants))
    store(a.out,m,kind=a.kind,source_receipt=receipt,capacity=capacity,rounds=a.rounds,
          trials=a.trials,warm_s=a.warm_s,builds=[dict(db=db,build=op.digest) for db,op in ops.items()],
          cases=cases,match=True)


if __name__ == "__main__":
    main()
