"""Repeat displacement with authentic bytes and reclaimed space. See docs/real-timing.md."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import pynvml as nv
import torch

from displace import CHALLENGES, LEVELS, MIB, emit, now, quantile, thermal
from hbm32.image import PRIVATE, RESULTS
from hbm32.materialize import materialize, reclaim, responder
from hbm32.memory import Meter
from hbm32.placement import PAGE, MappedImage
from hbm32.window import Pinned,PrivateWindow


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--target",choices=("host","peer"),required=True)
    parser.add_argument("--packet",type=Path,default=RESULTS/"proof/packet.json")
    parser.add_argument("--sha",required=True)
    parser.add_argument("--private",type=Path,default=PRIVATE/"proof/window_1088")
    parser.add_argument("--seed",type=int,default=54129)
    parser.add_argument("--rate-reps",type=int,default=51)
    parser.add_argument("--blocks",type=int,default=20)
    parser.add_argument("--reps",type=int,default=10)
    parser.add_argument("--calibration",type=int,default=400)
    parser.add_argument("--gap-ms",type=float,default=30)
    args=parser.parse_args()
    if min(args.rate_reps,args.reps,args.blocks,args.calibration)<1:
        raise ValueError("trial plan")
    p=Pinned(args.packet,args.sha)
    profile=p.meta['image']
    window=PrivateWindow(p,args.private)
    root=bytes.fromhex(p.cuts[p.end]["root"])
    n=profile['total']
    physical=((n+PAGE-1)//PAGE)*PAGE
    limits=[m*MIB for m in LEVELS]
    meter=Meter()
    handles=[meter.handle]
    peer=args.target=="peer"
    if peer:
        uid=str(torch.cuda.get_device_properties(1).uuid)
        handles.append(nv.nvmlDeviceGetHandleByUUID("GPU-"+uid))
    def check_devices():
        if any(proc.pid!=os.getpid() for h in handles for proc in nv.nvmlDeviceGetComputeRunningProcesses(h)):
            raise RuntimeError("another compute job is present")
    check_devices()
    if torch.cuda.mem_get_info()[0]<physical+200*MIB:
        raise ValueError("insufficient free memory")
    rng=random.Random(args.seed)
    with MappedImage(physical,limits,"dispersed",allow_peer=peer) as image:
        if any(seg.level and seg.offset+seg.size>n for seg in image.parts):
            raise ValueError("shortfall extends into unchecked padding")
        engines={label:responder(image,profile,window.blind,label=="indexed")
                 for label in ("direct","indexed")}
        costs=materialize(image,window,engines["indexed"])
        print("image",costs)
        cache=torch.empty(128*MIB,device="cuda",dtype=torch.uint8)
        cache.zero_()
        torch.cuda.synchronize()
        replay=[]
        with args.out.open("x") as f:
            start=time.perf_counter_ns()
            emit(f,dict(type="plan",time=now(),info=meter.info,root=root.hex(),
                nbytes=n,physical=physical,layout="dispersed",segments=len(image.parts),
                levels=limits,packet=args.sha,validated=costs,
                args={k:v for k,v in vars(args).items() if k not in ("private","packet","out")},
                header={r.label:r.header(n).hex() for r in CHALLENGES},
                peer_index=nv.nvmlDeviceGetIndex(handles[1]) if peer else None,
                telemetry=["sm_MHz","mem_MHz","power_mW","temp_C"],
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
            def measure(mode,recipe,read,phase,block,target,mib):
                cache.fill_(rng.randrange(256))
                torch.cuda.synchronize()
                time.sleep(args.gap_ms/1000)
                before=thermal(meter.handle)
                nonce=os.urandom(32)
                t=time.perf_counter_ns()-start
                r=engines[mode].run(recipe,root,nonce,read=read)
                after=thermal(meter.handle)
                replay.append((mode,recipe,nonce,read,r["answer"]))
                emit(f,dict(type="trial",label=recipe.label,mode=mode,phase=phase,read=read,
                           block=block,target=target,mib=mib,gap_ms=args.gap_ms,
                           pre=before,post=after,t_ns=t,nonce=nonce.hex(),**r))
                return r["elapsed_ns"]

            rates=[(mode,recipe,read) for mode in engines for recipe in CHALLENGES
                   for read in (False,True)]
            for rep in range(-1,args.rate_reps):
                rng.shuffle(rates)
                for mode,recipe,read in rates:
                    measure(mode,recipe,read,"pilot" if rep<0 else "rates",rep,"local",0)
            print(now(),"rates complete")
            def group(mode,target,mib,block,reps,phase):
                check_devices()
                location=image.relocate(target,mib*MIB)
                before=torch.cuda.mem_get_info()[0]
                times={r.label:[] for r in CHALLENGES}
                with reclaim(mib*MIB):
                    after=torch.cuda.mem_get_info()[0]
                    if before-after < mib*MIB:
                        raise ValueError("displacement not reclaimed")
                    emit(f,dict(type="placement",location=location,target=target,mode=mode,
                                 block=block,mib=mib,free=before,free_reclaimed=after))
                    for r in CHALLENGES:
                        measure(mode,r,False,"warmup",block,target,mib)
                    order=list(CHALLENGES)
                    for _ in range(reps):
                        rng.shuffle(order)
                        for r in order:
                            times[r.label].append(measure(mode,r,False,phase,block,target,mib))
                check_devices()
                return times
            deadlines={}
            for mode in engines:
                cal=group(mode,"local",0,-1,args.calibration,"calibration")
                deadlines[mode]={k:quantile(v,.99) for k,v in cal.items()}
            emit(f,dict(type="deadlines",time=now(),deadlines=deadlines))
            print(now(),"frozen",deadlines)
            cells=[(name,"local",0) for name in engines]
            cells.extend(("direct",args.target,x) for x in LEVELS)
            for block in range(args.blocks):
                rng.shuffle(cells)
                for mode,target,mib in cells:
                    group(mode,target,mib,block,args.reps,"heldout")
                print(now(),"block",block)
            if image.relocate("local",0)!={"local":physical}:
                raise ValueError("incomplete restoration")
            check_devices()
            emit(f,dict(type="complete",time=now(),seconds=(time.perf_counter_ns()-start)/1e9))
        # Replay outside the timed interval with the opposite implementation.
        t0=time.monotonic()
        for i,(mode,r,nc,read,expected) in enumerate(replay):
            other="indexed" if mode=="direct" else "direct"
            a=engines[other].run(r,root,nc,read=read,schedule=False)
            if a["answer"]!=expected:
                raise ValueError(f"mismatch at trial {i}")
        summary=dict(sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),trials=len(replay),
                     gpu=dict(matches=len(replay),seconds=time.monotonic()-t0,
                              read_controls=sum(r[3] for r in replay),info=meter.info),
                     replay="opposite address mode, static lanes, local")
        args.out.with_name(args.out.stem+"_replay.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(summary)

if __name__=="__main__":
    main()
