"""Private microbenchmark input and exact comparisons against the installed live record kernel."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import b3k
import rowmeta
from staged import HERE, SOURCE

STUDY = HERE.parents[1]
LAB = STUDY / "pause_lab"
sys.path.insert(0,str(LAB))
from pause_host import Park

SEED = 8172
PRESERVED = 193


def metadata(path, run=None, check=False):
    if not os.environ.get("POE_JOB_ID"):
        raise RuntimeError("run inside live/job.sh")
    if os.environ.get("B3K_DB") == "1":
        raise RuntimeError("unset B3K_DB for the stock reference")
    files = rowmeta.src_files() + [SOURCE, STUDY/"live/job.sh", LAB/"park.cpp"]
    argv = ["<OUT>" if x == str(path) else "<RUN>" if run and x == str(run) else x for x in sys.argv[1:]]
    m = rowmeta.meta(sys.argv[0], argv=argv, extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if check else ""
    m.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
             nvcc=subprocess.check_output(["nvcc", "--version"],text=True).splitlines()[-1],
             command=prefix+"python -u "+m["command"])
    return m, files


def store(out, meta_files, **values):
    meta, files = meta_files
    result = dict(meta=rowmeta.recheck(meta, sys.argv[0], files), seed=SEED, **values)
    with out.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",",":")), file=f)


class Case:
    def __init__(self, kv, headers, imported):
        n = len(headers)
        nslots = kv.shape[1]
        assert kv.shape == (64, nslots, 2048) and kv.dtype == torch.uint8 and kv.is_contiguous()
        used = headers[:,3][headers[:,3] >= 0]
        if len(set(used.tolist())) != len(used) or used.max() >= nslots:
            raise ValueError("invalid or duplicate slot")
        self.n = n
        self.kv = kv
        self.prefix = kv.data_ptr(), 2048*nslots
        req, pos, tok, self.slots = [torch.as_tensor(x, dtype=d, device="cuda").contiguous()
                                     for x,d in zip(headers.T,(torch.int32,torch.int64,torch.int32,torch.int64))]
        if imported:
            self.hidden = torch.zeros((1,5120),device="cuda",dtype=torch.bfloat16).expand(n,-1)
        else:
            self.hidden = torch.randn((n,5120),device="cuda",dtype=torch.bfloat16)
        self.args = self.hidden, tok, pos, self.slots, req, b3k.key_tensor(bytes(range(32)))
        self.rec = torch.empty((n,8),dtype=torch.int32,device="cuda")
        self.scratch = torch.empty_like(self.rec)
        self.kvd = torch.empty_like(self.rec)
        self.ledger = torch.empty((nslots,8),dtype=torch.int32,device="cuda")
        self.hid = torch.empty_like(self.ledger)
        self.original = [torch.randint(1<<28,x.shape,dtype=torch.int32,device="cuda") for x in (self.ledger,self.hid)]
        self.ctl = torch.tensor([0,0,PRESERVED,0], dtype=torch.int32, pin_memory=True)
        self.park = Park(self.ctl.numpy())
        self.ext = b3k.ext()
        self.reset()
        self.stock()
        self.reference = [x.clone() for x in (self.rec,self.ledger,self.hid,self.kvd)]
        torch.cuda.current_stream().synchronize()

    def reset(self):
        for x,y in zip((self.ledger,self.hid),self.original):
            x.copy_(y)
        self.rec.zero_()
        self.scratch.zero_()
        self.kvd.zero_()

    def stock(self):
        self.ext.records(*self.prefix,64,2048,*self.args,self.rec,self.ledger,self.hid,self.kvd)

    def stage(self, op, chunk, numbered=True, final_gate=True):
        op.stage(*self.prefix,*self.args,self.rec,self.scratch,self.kvd,self.ctl.data_ptr(),chunk,
                 final_gate=final_gate,gate_base=1 if numbered else None)

    def publish(self, op):
        op.publish(self.slots,self.rec,self.scratch,self.ledger,self.hid)

    def validate(self, op, chunk, delay_us=None, numbered=True, final_gate=True):
        """Check exact staged records, unchanged image before publish, exact image after publish."""
        self.reset()
        stream = torch.cuda.current_stream()
        stream.synchronize()
        pause = None
        if delay_us is not None:
            if not numbered:
                raise ValueError("native park requires a signed positive lab gate ID")
            start = self.park.start(delay_us=delay_us,hold_us=2000)
        try:
            self.stage(op,chunk,numbered,final_gate)
            stream.synchronize()
        finally:
            if delay_us is not None:
                pause = self.park.finish()
        assert self.ctl.tolist() == [0,0,PRESERVED,0]
        assert torch.equal(self.rec,self.reference[0])
        assert torch.equal(self.kvd,self.reference[3])
        valid = self.slots >= 0
        assert torch.equal(self.scratch[valid],self.reference[2][self.slots[valid]])
        assert all(torch.equal(x,y) for x,y in zip((self.ledger,self.hid),self.original))
        self.publish(op)
        assert all(torch.equal(x,y) for x,y in zip((self.rec,self.ledger,self.hid,self.kvd),self.reference))
        if pause is None:
            return
        gate = pause["gate_id"]
        assert gate == -1 or 1 <= gate <= (self.n+chunk-1)//chunk
        return dict(delay_us=delay_us,gate=gate,
                    request_offset_ns=pause["request_ns"]-start if pause["request_ns"] else None,
                    park_ns=pause["parked_ns"]-pause["request_ns"] if gate>=0 else None,
                    hold_ns=pause["release_ns"]-pause["parked_ns"] if gate>=0 else None,
                    cpu_ns=pause["cpu_ns"])
