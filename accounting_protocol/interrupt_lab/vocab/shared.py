"""Use one input descriptor load for three adjacent groups of weight rows."""
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from common import HERE,require
import row_loop
from relay import _flag
import bulk

FILES = [HERE/"relay.py",HERE/"bulk.py"]
CONFIGS = {"k": (128,128,4,5,16),
           "g3": (192,128,4,3,16), "g4": (192,128,4,4,16),
           "g6": (192,64,4,6,16), "g7": (192,64,4,7,16),
           "w3": (384,64,4,3,16), "w4": (384,64,4,4,16)}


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
    a = tl.full((B,M),0,tl.float32)
    b = tl.full((B,M),0,tl.float32)
    c = tl.full((B,M),0,tl.float32)
    base = pid*(3*B)
    for part in range(0,5120//D):
        x = X.load([0,part*D])
        wa = W.load([base,part*D])
        wb = W.load([base+B,part*D])
        wc = W.load([base+2*B,part*D])
        a = tl.dot(wa,tl.trans(x),a)
        b = tl.dot(wb,tl.trans(x),b)
        c = tl.dot(wc,tl.trans(x),c)
    # TMA zero-fills out-of-bounds reads at the final vocabulary tile.
    i = tl.arange(0,M)[None,:]
    j = base+tl.arange(0,B)[:,None]
    tl.store(Y+i*n+j,a,(i<m)&(j<n))
    tl.store(Y+i*n+j+B,b,(i<m)&(j+B<n))
    tl.store(Y+i*n+j+2*B,c,(i<m)&(j+2*B<n))


class Shared(row_loop.Projection):
    def __init__(self,x,w,y,ctl,config):
        width,d,_,_,_ = config
        b = width//3
        require(width==3*b and b in (64,128),"unexpected load width")
        super().__init__(x,w,y,ctl,(b,*config[1:]))
        self.config = config
        self.tiles = triton.cdiv(len(w),width)
        self.p = torch.zeros(256+self.tiles,device="cuda",dtype=torch.int32)
        self.m = 16 if len(x)<=16 else 32
        self.X = TensorDescriptor.from_tensor(x,[self.m,d])
        self.W = TensorDescriptor.from_tensor(w,[b,d])

    def launch(self,more):
        width,d,warps,depth,step = self.config
        if not hasattr(self,"graph"):
            self.p[255].fill_(int(self.ctl.numpy()[0]))
        return _project[(self.tiles,)](self.X,self.W,self.y,self.ctl.data_ptr(),self.p,len(self.w),len(self.x),
                       self.m,width//3,d,warps*32,more,step,num_warps=warps,num_stages=depth)


def Projection(x,w,y,ctl,config):
    variant = bulk.Projection if config==CONFIGS["k"] else Shared
    return variant(x,w,y,ctl,config)
