"""One projection per pass with a conditional continuation for unfinished output ranges."""
import ctypes as C
from functools import cache
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from common import BASE, HERE, K, require

RESUME = HERE.parent/"resume"
sys.path.insert(0,str(RESUME))
import loop
from loop import call

FILES = [RESUME/"loop.cu",RESUME/"loop.py",RESUME/"resume_ext.py"]
GATE = 7


def source():
    # Keep the existing CUDA graph builder and native host thread. Each
    # unfinished block writes one mask word and increments the pass total.
    src = (RESUME/"loop.cu").read_text()
    i,j = src.index("    // All producer"),src.index("        p[254] = pass;")
    src = src[:i]+"""    if (threadIdx.x == 0) {
        const int pass = first ? 1 : p[254]+1;
        const int remaining = p[0];
        p[0] = 0;
        p[253] = remaining;
"""+src[j:]
    # The driver launches Triton kernels. The runtime cannot look up a host
    # stub for their CUfunction via cudaGraphKernelNodeGetParams. Pass the
    # launch size from the Python binding and verify the node type instead.
    i,j = src.index("    cudaKernelNodeParams args{};"),src.index("    void* values[]")
    src = src[:i]+"""    cudaGraphNodeType type;
    CHECK(cudaGraphNodeGetType(gemm, &type));
    if (type != cudaGraphNodeTypeKernel || s.n == 0) return -2;
"""+src[j:]
    assert src.count("best != UINT_MAX")==2 and src.count("    s->gate = gate;")==1
    return (src.replace("best != UINT_MAX","remaining != 0")
            .replace("int* ctl, int gate) {","int* ctl, int gate, unsigned blocks) {")
            .replace("    s->gate = gate;","    s->gate = gate;\n    s->n = blocks;"))


@cache
def native():
    with tempfile.TemporaryDirectory(dir=os.environ["POE_SCRATCH"]) as name:
        d = Path(name)
        (d/"loop.cu").write_text(source())
        with patch.object(loop,"HERE",d):
            lib = loop.native.__wrapped__()
            lib.first_pass.argtypes = [*lib.first_pass.argtypes,C.c_uint]
            return lib


@triton.jit
def _project(X, W, Y, ctl, P, n, m, M:tl.constexpr, B:tl.constexpr, D:tl.constexpr,
             LANES:tl.constexpr, MORE:tl.constexpr, POLICY:tl.constexpr):
    pid = tl.program_id(0)
    if MORE:
        if tl.load(P+256+pid)==0:
            return

    # Only lane zero reads the mapped word. Reduce it to one uniform
    # decision before entering any pipelined loop or warp-group dot.
    lane = tl.arange(0,LANES)
    ptr = ctl.to(tl.pointer_type(tl.int32))
    req = tl.max(tl.load(ptr+lane,mask=lane==0,other=0,volatile=True),0)
    # A positive test command greater than one requests a deterministic
    # prefix. Native trials only store 0 or 1 in the request word.
    if req>0 and pid>=req-1:
        tl.store(P+256+pid,1)
        tl.atomic_add(P,1,sem="relaxed")
        return
    if MORE:
        tl.store(P+256+pid,0)
    j = pid*B+tl.arange(0,B)
    i = tl.arange(0,M)
    k = tl.arange(0,D)
    total = tl.full((B,M),0,tl.float32)
    for part in range(0,5120//D):
        if POLICY:
            w = tl.load(W + j[:,None]*5120+part*D+k[None,:],eviction_policy="evict_first")
            x = tl.load(X + i[:,None]*5120+part*D+k[None,:],i[:,None]<m,0,eviction_policy="evict_last")
        else:
            w = tl.load(W + j[:,None]*5120+part*D+k[None,:])
            x = tl.load(X + i[:,None]*5120+part*D+k[None,:],i[:,None]<m,0)
        total = tl.dot(w,tl.trans(x),total)
    tl.store(Y+i[None,:]*n+j[:,None],total,i[None,:]<m)


class Projection(loop.Loop):
    def __init__(self,x,w,y,ctl,config):
        self.x, self.w, self.y = x,w,y
        self.config, self.ctl = config,ctl
        self.problem = self
        self.stream = torch.cuda.current_stream()
        require(bool(self.stream.cuda_stream) and ctl.is_pinned() and ctl.numel()==4,"invalid control or stream")
        require(x.shape[1]==w.shape[1]==K and len(x)<=32 and y.shape==(len(x),len(w)),"unsupported shape")
        require(len(w)%config[0]==0 and all(t.is_cuda and t.is_contiguous() and t.dtype==torch.bfloat16
                                             for t in (x,w,y)), "unsupported matrix layout")
        self.tiles = len(w)//config[0]
        self.p = torch.zeros(256+self.tiles,device="cuda",dtype=torch.int32)
        self.lib = native()

    def launch(self,more):
        b,d,warps,depth,policy = self.config
        return _project[(self.tiles,)](self.x,self.w,self.y,self.ctl.data_ptr(),self.p,len(self.w),len(self.x),
                       16 if len(self.x)<=16 else 32,b,d,warps*32,more,policy,num_warps=warps,num_stages=depth)

    def capture(self):
        self.stream.synchronize()
        self.graph = C.c_void_p()
        ctas = C.c_uint()
        call(self.lib.first_pass, C.byref(self.graph), self.stream.cuda_stream,
             self.p.data_ptr(),self.ctl.data_ptr(),GATE,self.tiles)
        self.launch(False)
        call(self.lib.resume_pass,self.graph)
        self.launch(True)
        call(self.lib.instantiate,self.graph,C.byref(ctas))
        require(ctas.value==self.tiles,"unexpected number of blocks")

    def close(self):
        super().close()
        self.problem = None
