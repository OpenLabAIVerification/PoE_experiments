"""Read the host flag sparsely. A device word relays it to later blocks on this pass."""
import torch
import triton
import triton.language as tl
import row_loop

# Vocabulary columns, K per iteration, warps, pipeline depth, polling interval in CTAs.
CONFIGS = {"s32": (64,128,4,3,32),"s64": (64,128,4,3,64),"s128": (64,128,4,3,128),
           "s4": (64,128,4,4,64),"wide": (128,128,4,3,64),"narrow": (64,64,4,4,64)}


@triton.jit
def _flag(ctl,P,pid,LANES:tl.constexpr,STEP:tl.constexpr):
    # A single lane reads a changing flag, then shares its decision across
    # the CTA. All warps follow the same path through the pipeline.
    lane = tl.arange(0,LANES)
    req = tl.max(tl.load(P+255+lane,mask=lane==0,other=0,volatile=True),0)
    if pid%STEP==0 and req==0:
        ptr = ctl.to(tl.pointer_type(tl.int32))
        signal = tl.max(tl.load(ptr+lane,mask=lane==0,other=0,volatile=True),0)
        if signal==1:
            tl.atomic_or(P+255,1,sem="relaxed")
        req = signal
    return req


@triton.jit
def _project(X,W,Y,ctl,P,n,m,M:tl.constexpr,B:tl.constexpr,D:tl.constexpr,
             LANES:tl.constexpr,MORE:tl.constexpr,STEP:tl.constexpr):
    pid = tl.program_id(0)
    if MORE:
        if tl.load(P+256+pid)==0:
            return
    req = _flag(ctl,P,pid,LANES,STEP)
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
        w = tl.load(W + j[:,None]*5120+part*D+k[None,:])
        x = tl.load(X + i[:,None]*5120+part*D+k[None,:],i[:,None]<m,0)
        total = tl.dot(w,tl.trans(x),total)
    tl.store(Y+i[None,:]*n+j[:,None],total,i[None,:]<m)


class Projection(row_loop.Projection):
    def launch(self,more):
        b,d,warps,depth,step = self.config
        if not hasattr(self,"graph"):
            # Direct deterministic prefix checks emulate the gate's relay
            # reset and latch a fixed diagnostic cutoff before every pass.
            self.p[255].fill_(int(self.ctl.numpy()[0]))
        return _project[(self.tiles,)](self.x,self.w,self.y,self.ctl.data_ptr(),self.p,len(self.w),len(self.x),
                       16 if len(self.x)<=16 else 32,b,d,warps*32,more,step,num_warps=warps,num_stages=depth)
