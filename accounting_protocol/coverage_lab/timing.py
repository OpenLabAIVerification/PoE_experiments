"""Paired stream timing and repeated native requests, shared by isolated operators."""
import ctypes as ct
from functools import cache
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from checks import BASE

PROBE = BASE / "interrupt_lab/live_gemm/probe.cpp"
SENTINELS = [123456, 654321]


@cache
def library():
    with tempfile.TemporaryDirectory(dir=os.environ["POE_SCRATCH"]) as tmp:
        dst = Path(tmp) / "probe.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-pthread", "-fPIC",
                        str(PROBE), "-o", str(dst)], check=True)
        lib = ct.CDLL(str(dst))
    p = ct.c_void_p
    lib.begin_probe.argtypes = [p, p, ct.c_int, ct.c_int64, ct.c_int64]
    lib.begin_probe.restype = p
    lib.arm_probe.argtypes = lib.finish_probe.argtypes = [p]
    lib.arm_probe.restype = lib.finish_probe.restype = None
    return lib


def control():
    return torch.tensor([0, 0, *SENTINELS], dtype=torch.int32, pin_memory=True)


def burst(fn, ctl, gap=12000, count=4, hold=150000, early=False):
    """CPU clock. Arm before invocation or after enqueue, then after each observed release."""
    lib = library()
    stream = torch.cuda.current_stream()
    stream.synchronize()
    events = np.full((count, 6), -1, dtype=np.int64)
    ptr = lib.begin_probe(ctl.data_ptr(), events.ctypes.data, count, gap, hold)
    try:
        if early:
            lib.arm_probe(ptr)
        fn()
        if not early:
            lib.arm_probe(ptr)
        stream.synchronize()
    finally:
        lib.finish_probe(ptr)
    assert ctl.tolist() == [0, 0, *SENTINELS]
    assert all(row[3:5] == SENTINELS for row in events.tolist() if row[1] >= 0)
    return dict(gap_ns=gap, hold_ns=hold, early=early, events=events.tolist())


def paired(fns, rounds, warm=.35):
    """Rotate a full forward and reverse order so each arm appears twice per round."""
    names = list(fns)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2*len(names)+1)]
    stream = torch.cuda.current_stream()

    def run(i):
        j = i % len(names)
        order = names[j:] + names[:j]
        order = order + order[::-1]
        fns[names[0]]()
        ev[0].record()
        host = []
        for k, name in enumerate(order):
            start = time.perf_counter_ns()
            fns[name]()
            host.append(time.perf_counter_ns()-start)
            ev[k+1].record()
        stream.synchronize()
        return dict(order=order, host_ns=host,
                    ns=[round(a.elapsed_time(b)*1e6) for a, b in zip(ev, ev[1:])])

    until = time.perf_counter()+warm
    while time.perf_counter() < until:
        run(0)
    return [run(i) for i in range(rounds)]
