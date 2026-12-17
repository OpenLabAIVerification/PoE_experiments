"""One BF16 GEMM CTA per small vocabulary range. Every call writes final logits."""
import torch
import triton
import triton.language as tl
from common import b3k, require, K

# Vocabulary rows per CTA, reduction width per iteration, warps, pipeline depth.
CONFIG = ((64,64,4,3),(64,128,4,3),(64,128,4,5),(128,64,4,4),
          (128,128,4,3),(128,128,4,5),(128,64,8,4),(256,64,8,4))


@triton.jit
def _project(X, W, Y, n, m, stride, M:tl.constexpr, B:tl.constexpr, D:tl.constexpr):
    j = tl.program_id(0)*B+tl.arange(0,B)
    i = tl.arange(0,M)
    k = tl.arange(0,D)
    total = tl.full((B,M),0,tl.float32)
    for part in range(0,5120//D):
        w = tl.load(W + j[:,None]*5120+part*D+k[None,:],j[:,None]<n,0)
        x = tl.load(X + i[:,None]*5120+part*D+k[None,:],i[:,None]<m,0)
        total = tl.dot(w,tl.trans(x),total)
    tl.store(Y+i[None,:]*stride+j[:,None],total,(j[:,None]<n)&(i[None,:]<m))


class Blocked:
    def __init__(self,x,w,y,ptr,groups,config):
        require(x.shape[1]==K and x.is_contiguous() and w.is_contiguous() and y.is_contiguous(),"invalid stride")
        self.x, self.gate, self.ptr = x, b3k.ext().gate, ptr
        self.config = config
        b = config[0]
        self.stops = [b*round(i*len(w)/(b*groups)) for i in range(groups)] + [len(w)]
        self.pieces = []
        for lo,hi in zip(self.stops,self.stops[1:]):
            require(hi>lo,"invalid stop")
            self.pieces.append((w[lo:hi],y[:,lo:hi]))

    def run(self,check=None):
        b,d,warps,depth = self.config
        m = len(self.x)
        for i,(w,out) in enumerate(self.pieces,1):
            _project[(triton.cdiv(len(w),b),)](self.x,w,out,len(w),m,out.stride(0),
                     16 if m<=16 else 32,b,d,num_warps=warps,num_stages=depth)
            if check:
                check(self.stops[i])
            self.gate(self.ptr,i)


def options(x,w,y,ptr,groups):
    return {f"blk{i}_{g}":Blocked(x,w,y,ptr,g,config)
            for i,config in enumerate(CONFIG) for g in groups}
