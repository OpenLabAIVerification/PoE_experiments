"""Isolated commitment and challenge handoff. No inference, witness process or network."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from fixture import BASE, HERE, SEED, SOURCES, Fixture, placements
import paths
import responder
import responder_p2
import rowmeta
import seedfill
import staged

KIND = b"lane128".ljust(16, b"\0")
SOURCE = HERE / "sender.cpp"


def sender():
    with tempfile.TemporaryDirectory(dir=paths.build_dir("commit_sender")) as d:
        path = Path(d)/"sender.so"
        subprocess.run(["g++","-std=c++17","-pthread","-shared","-fPIC","-O3",str(SOURCE),"-o",str(path)],check=True)
        so = ct.CDLL(str(path))
    p = ct.c_void_p
    so.arm.argtypes = [p,ct.c_uint32,ct.c_int,ct.c_char_p,ct.c_int64,p]
    so.arm.restype = p
    so.finish.argtypes = [p,p,ct.c_int]
    so.finish.restype = ct.c_int
    return so


def reduced(x, cases):
    # Memcheck may serialize graph launches. Use start-before-launch only here.
    rows = []
    for t,(role,i,step) in enumerate(cases,1):
        step.t = t
        ncpu = x.reference(step)
        x.restore()
        nonce = bytes([t])*32
        assert x.rsp.run(nonce,-1)[0] == x.answer(nonce,-1)
        def probe(site):
            torch.cuda.current_stream().synchronize()
            assert x.words.tolist() == [0,0,t-1,0]
            assert all(torch.equal(a,b) for a,b in zip((x.led,x.hid),x.original))
        x.verify_outputs(step,*x.stage(step,probe))
        assert x.rsp.run(nonce,None)[0] == x.answer(nonce,None)
        rows.append(dict(role=role,source_step=i,rows=len(step.rows),imports=step.ni,cpu_checks=ncpu,
                         precommit_match=True,postcommit_match=True))
    return dict(cases=rows)


class Run:
    def __init__(self,x,rng):
        self.x, self.rng, self.sender = x, rng, sender()
        self.server,self.peer = socket.socketpair()
        self.peer.settimeout(10)
        self.t, self.replies = 0, []
        self.x.rsp.start(self.server.fileno())

    def recv(self,n):
        data = bytearray()
        while len(data)<n:
            part = self.peer.recv(n-len(data))
            if not part:
                raise RuntimeError("local peer closed")
            data.extend(part)
        return bytes(data)

    def packet(self,cid,nonce):
        return struct.pack("<cQ32s16s",b"N",cid,nonce,KIND)

    def frame(self):
        tag = self.recv(1)
        return tag,self.recv({b"R":72,b"C":40}[tag])

    def begin(self,step):
        self.x.restore()
        self.t += 1
        step.t,step.records = self.t,b""
        sched = step.announcement(self.x.kp,self.x.prev)
        self.x.rsp.announce(step.t,sched)
        assert self.recv(45) == struct.pack("<cQI32s",b"S",step.t,0,sched)

    def check(self,step,root,chain,nonces):
        frames = [self.frame() for _ in range(1+len(nonces))]
        self.x.rsp.check()
        self.x.verify_outputs(step,root,chain)
        order = b"".join(tag for tag,_ in frames)
        assert order in (b"C",b"RC",b"CR",b"RRC"), (order,step.t,self.x.rsp.stats())
        c = frames[order.index(b"C")][1]
        assert c == struct.pack("<Q32s",step.t,chain)
        if not nonces:
            return []
        limit = time.monotonic()+1
        while self.x.rsp.stats()["replies"] != len(self.replies)+len(nonces):
            assert time.monotonic() < limit
        expected = []
        late = order == b"CR"
        gate = None if late else -1
        for nonce,(_,f) in zip(nonces,[q for q in frames if q[0]==b"R"],strict=True):
            cid,t,g,kind,digest = struct.unpack("<QQq16s32s",f)
            assert cid == len(self.replies) and kind == KIND
            assert (t,g) == ((step.t,responder.NO_GATE) if late else (step.t-1,-1))
            self.replies.append(dict(cid=cid,branch="post" if late else "pre"))
            expected.append((nonce,digest,self.x.answer(nonce,gate)))
        self.x.restore()
        for nonce,got,post in expected:
            pre = self.x.answer(nonce,gate)
            assert pre != post and got == (post if late else pre)
        return self.replies[-len(nonces):]

    def double(self,step):
        """Force a request at both ends of a single staged commitment."""
        self.begin(step)
        nonces = []
        def probe(site):
            torch.cuda.current_stream().synchronize()
            assert self.x.words.tolist() == [0,0,step.t-1,0]
            assert all(torch.equal(a,b) for a,b in zip((self.x.led,self.x.hid),self.x.original))
            nonce = self.rng.randbytes(32)
            self.peer.sendall(self.packet(len(self.replies)+len(nonces),nonce))
            nonces.append(nonce)
            end = time.monotonic()+1
            while not self.x.words[0]:
                assert time.monotonic() < end
        root,chain = self.x.stage(step,probe)
        self.x.rsp.commit(step.t,chain)
        records = self.check(step,root,chain,nonces)
        assert len(records)==2 and all(r["branch"]=="pre" for r in records)
        return records

    def once(self,step,stage,delay=None):
        self.begin(step)
        nonces = [] if delay is None else [self.rng.randbytes(32)]
        packet = self.packet(len(self.replies),nonces[0]) if nonces else None
        begin,stamp = ct.c_int64(),(ct.c_int64*2)()
        ptr = self.sender.arm(self.x.ctl.data_ptr(),step.t,self.peer.fileno(),packet,delay or 0,ct.byref(begin))
        try:
            root,chain = self.x.stage(step) if stage else self.x.stock(step)
            self.x.rsp.commit(step.t,chain)
            end = time.monotonic_ns()
        except BaseException:
            self.sender.finish(ptr,stamp,1)
            raise
        if not self.sender.finish(ptr,stamp,0):
            raise RuntimeError("observer timeout or failed local nonce send")
        passed,trigger = stamp
        assert passed >= begin.value and end > begin.value
        replies = self.check(step,root,chain,nonces)
        row = dict(total_ns=end-begin.value,pass_ns=passed-begin.value)
        if nonces:
            row.update(target_ns=delay,trigger_ns=trigger-begin.value,reply=replies[0])
            if delay==-1:
                assert trigger == passed and replies[0]["branch"]=="post"
        return row

    def close(self):
        self.x.rsp.stop()
        self.server.close()
        self.peer.close()

    def attach(self):
        stats = self.x.rsp.stats()
        stages = self.x.rsp.stages().tolist()
        assert len(self.replies)==stats["replies"]==len(stages)
        for reply,stage in zip(self.replies,stages):
            cid,pending,gate,t0,t1,t2,t3,t4,t5,gpu,start,park = stage
            assert cid == reply["cid"] and gate == (-1 if reply["branch"]=="pre" else -2)
            assert t0 <= t1 <= t2 <= t3 < t4 <= t5
            reply.update(pending=pending,commit_wait_ns=t2-t1,ready_ns=t3-t0,reply_ns=t5-t0,
                         gpu_ns=gpu,start_ns=start,park_ns=park)
        return stats


def measure(x,cases,args):
    rng = random.Random(SEED)
    rng.shuffle(cases)
    # As in the worker, prewarm both kinds of gate while nothing is armed.
    # A CUDA first launch can otherwise wait for a live challenge to expire.
    x.ext.gate(x.ctl.data_ptr(), 0x7fffffff)
    x.rsp.commit_gate(0)
    torch.cuda.current_stream().synchronize()
    r = Run(x,rng)
    rows = []
    try:
        for i,(role,index,step) in enumerate(cases):
            ncpu = x.reference(step)
            double = r.double(step)
            # Both paths are validated and warmed before collecting pairs.
            r.once(step,False)
            r.once(step,True)
            quiet = []
            for j in range(args.rounds):
                order = (False,True,True,False) if (i+j)%2==0 else (True,False,False,True)
                quiet.append(dict(first="staged" if order[0] else "stock",
                                  calls=[r.once(step,s) for s in order]))
            pre = np.median([call["pass_ns"] for pair in quiet for j,call in enumerate(pair["calls"])
                             if (j in (0,3))==(pair["first"]=="staged")])
            # Compare at the same target offset, sampled over the staged work.
            # Also race near the gate, then force an arrival immediately after it.
            delays = [round(pre*rng.uniform(.05,.9)) for _ in range(args.trials)]
            delays += [round(pre*rng.uniform(.98,1.02)),-1]
            trials = []
            for j,delay in enumerate(delays):
                order = ["stock","staged"] if (i+j)%2==0 else ["staged","stock"]
                trials.append({s:r.once(step,s=="staged",delay) for s in order})
            rows.append(dict(role=role,source_step=index,imports=step.ni,new=len(step.rows)-step.ni,
                             resets=len(step.rs),device_digest=len(step.rows)%32==0 and len(step.rows)>=64,
                             cpu_checks=ncpu,forced_pair=double,quiet=quiet,trials=trials))
            if (i+1)%10==0 or i+1==len(cases):
                print("validated",i+1,"placements",r.x.rsp.stats(),flush=True)
    finally:
        r.close()
    return dict(cases=rows,stats=r.attach(),rounds=args.rounds,trials=args.trials,
                matched_outputs_and_chain=True,all_response_roots_distinguished=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--rounds",type=int,default=9)
    parser.add_argument("--trials",type=int,default=6)
    a = parser.parse_args()
    assert os.environ.get("POE_JOB_ID") and not a.out.exists() and not os.getenv("B3K_DB")
    assert a.rounds>0 and a.trials>0 and not (a.pilot and a.check)
    files = rowmeta.src_files()+[SOURCE,staged.SOURCE,BASE/"live/job.sh",responder_p2.CHAIN,
                                 Path(seedfill.lab.__file__),*seedfill.SOURCES]
    meta = rowmeta.meta(__file__,argv=["<OUT>",*sys.argv[2:]],extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if a.check else ""
    meta.update(board=os.environ["POE_BOARD_LABEL"],job_id=os.environ["POE_JOB_ID"],
                command=prefix+"python -u "+meta["command"],responder_sha256=responder.digest(p2=True),
                nvcc=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1])
    root = Path(os.environ["CT"])
    cases = placements(root,a.check)
    if a.pilot:
        cases = [(role,i,step) for role,i,step in cases
                 if i in ({"prefill":(4,6,60),"decode":(5,28,2721)}[role])]
    x = Fixture(a.check,max(len(step.rows) for _,_,step in cases))
    with torch.cuda.stream(torch.cuda.Stream()):
        data = reduced(x,cases) if a.check else measure(x,cases,a)
    data.update(seed=SEED,slots=x.slot_count,staged_sha256=x.op.digest,chunk=x.chunk,
                check=a.check,pilot=a.pilot,extra_bytes=x.extra.nbytes,lanes=x.ch.nlanes,rounds_per_lane=x.ch.S,
                page_bytes=2<<20,pages=x.ch.pt.numel(),receipts={u:json.loads(
                    (BASE/f"results/commit_time/{s}.json").read_bytes())["receipt"] for u,s in SOURCES.items()},
                meta=rowmeta.recheck(meta,__file__,files))
    with a.out.open("x") as f:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f)
    print("ok",len(data["cases"]),"placements",flush=True)


if __name__=="__main__":
    main()
