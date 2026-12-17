"""Private CUDA graph binding for the cooperative repeated-resume microbenchmark."""
import ctypes as C
from functools import cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

import resume_ext
from resume_ext import HERE, tile_ext


@cache
def native():
    root = Path(os.environ["POE_SCRATCH"]) / "lab-resume"
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dst = Path(tmp)/"loop.so"
        subprocess.run(["nvcc", "-std=c++17", "-arch=sm_90a", "-O3", "-lineinfo", "-shared",
                        "-Xcompiler", "-fPIC,-pthread", "--cudart", "shared", "-o", str(dst),
                        str(HERE/"loop.cu")], check=True)
        lib = C.CDLL(str(dst))
    p = C.c_void_p
    lib.first_pass.argtypes = [C.POINTER(p),p,p,p,C.c_int]
    lib.resume_pass.argtypes = lib.replay_loop.argtypes = lib.release_loop.argtypes = [p]
    lib.instantiate.argtypes = [p, C.POINTER(C.c_uint)]
    lib.series.argtypes = [p, p, C.c_int, C.c_int64, p]
    return lib


def call(fn,*args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with status {status}")


class Loop:
    """One graph for fixed tensor addresses and dimensions, on a private stream."""
    def __init__(self, problem, gate, first=-1, again=-1):
        p = self.problem = problem
        if not (p.stream == torch.cuda.current_stream() and p.stream.cuda_stream and p.ctl.is_pinned()
                and p.ctl.dtype==torch.int32 and p.ctl.numel()==4 and p.ctl.is_contiguous()):
            raise ValueError("use a non-default stream and four pinned control words")
        if p.steps < 1 or p.m>8192 or p.n>51200:
            raise ValueError("shape outside microbenchmark limits")
        a = (*p.args,1,p.ptr,p.progress)
        one,more = tile_ext.ext().igemm, resume_ext.ext().igemm
        self.lib = native()
        self.graph = C.c_void_p()
        ctas = C.c_uint()
        # The links are added using CUDA graph APIs. Only the two CUTLASS
        # calls are captured. Neither runtime initialization nor allocation
        # is needed in the graph body.
        call(self.lib.first_pass, C.byref(self.graph), p.stream.cuda_stream, p.progress.data_ptr(), p.ptr, gate)
        one(*a,first)
        call(self.lib.resume_pass, self.graph)
        more(*a,again)
        call(self.lib.instantiate, self.graph, C.byref(ctas))
        self.ctas = ctas.value

    def replay(self):
        call(self.lib.replay_loop, self.graph)

    def series(self, delays, hold):
        delays = np.ascontiguousarray(delays, dtype=np.int64)
        if delays.ndim != 1 or np.any(delays < 0) or hold < 0:
            raise ValueError("invalid timings")
        events = np.full((len(delays),6), -1, dtype=np.int64)
        self.problem.ctl[2:] = 0
        call(self.lib.series, self.graph, delays.ctypes.data, len(delays), hold, events.ctypes.data)
        if self.problem.ctl[0] or self.problem.ctl[1]:
            raise RuntimeError("control word still set")
        return events.tolist()

    def close(self):
        call(self.lib.release_loop, self.graph)
