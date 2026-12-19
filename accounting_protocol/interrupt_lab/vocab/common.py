"""Decode vocabulary projection fixtures, using synthetic BF16 tensors and the demo's dimensions."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path[:0] = [str(BASE/"pause_lab"), str(BASE/"commit_time")]
import b3k
import rowmeta
from pause_host import Park

K, N = 5120, 151936
SEED = 70859
HOLD = 2000


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def fingerprint(tensor):
    return hashlib.sha256(memoryview(tensor.contiguous().view(torch.uint8).cpu().numpy())).hexdigest()


def reference():
    return json.loads((BASE/"results/commit_time/dq2.json").read_bytes())


def start(script, out, check, argv, extra=()):
    require(bool(os.getenv("POE_JOB_ID")) and not out.exists(), "use live/job.sh and a fresh path")
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0), "SM90 required")
    files = [HERE/"common.py",BASE/"live/job.sh", BASE/"pause_lab/park.cpp", BASE/"pause_lab/pause_host.py",
             BASE/"src/b3k.py",BASE/"src/rowmeta.py",BASE/"src/paths.py",*extra]
    m = rowmeta.meta(script,argv=["<OUT>",*argv],extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if check else ""
    m.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
             vllm=version("vllm"), command=prefix+"python -u "+m["command"])
    return m, files


def save(script, out, meta, files, **values):
    meta = rowmeta.recheck(meta, script, files)
    with out.open("x") as f:
        print(json.dumps(dict(meta=meta,source_receipt=reference()["receipt"],**values),
                         separators=(",",":"),allow_nan=False),file=f)


def inputs(m, n, seed=SEED):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m,K),device="cuda",dtype=torch.bfloat16,generator=gen)
    w = torch.randn((n,K),device="cuda",dtype=torch.bfloat16,generator=gen)
    return x,w


def native(stream, park, launch, delay):
    armed = park.start(delay_us=delay/1e3, hold_us=HOLD)
    try:
        launch()
        submitted = time.monotonic_ns()
        stream.synchronize()
    finally:
        r = park.finish()
    hit = r["gate_id"]>=0
    require(not park.words.any(),"uncleared request")
    return dict(delay_ns=delay,request_ns=r["request_ns"]-armed if r["request_ns"] else None,
                submit_ns=submitted-armed, gate=r["gate_id"],
                wait_ns=r["parked_ns"]-r["request_ns"] if hit else None,
                hold_ns=r["release_ns"]-r["parked_ns"] if hit else None, cpu_ns=r["cpu_ns"])
