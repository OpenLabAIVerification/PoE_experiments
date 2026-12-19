"""Use Hopper tensor memory accelerator loads for both BF16 operands."""
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from common import HERE
import row_loop
from relay import _flag

FILES = [HERE/"relay.py"]
# Columns, reduction step, warps, pipeline depth, polling stride.
CONFIGS = {"a":(64,64,4,4,32),"b":(64,64,4,6,32),"c":(64,64,4,8,32),
           "d":(64,128,4,4,32),"e":(64,128,4,6,32),"f":(128,64,4,6,16),
           "g":(128,64,4,8,16),"h":(128,128,4,4,16)}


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
    total = tl.full((B,M),0,tl.float32)
    for part in range(0,5120//D):
        w = W.load([pid*B,part*D])
        x = X.load([0,part*D])
        total = tl.dot(w,tl.trans(x),total)
    j = pid*B+tl.arange(0,B)
    i = tl.arange(0,M)
    tl.store(Y+i[None,:]*n+j[:,None],total,i[None,:]<m)


class Projection(row_loop.Projection):
    def __init__(self,x,w,y,ctl,config):
        super().__init__(x,w,y,ctl,config)
        b,d,_,_,_ = config
        self.m = 16 if len(x)<=16 else 32
        self.X = TensorDescriptor.from_tensor(x,[self.m,d])
        self.W = TensorDescriptor.from_tensor(w,[b,d])

    def launch(self,more):
        b,d,warps,depth,step = self.config
        if not hasattr(self,"graph"):
            self.p[255].fill_(int(self.ctl.numpy()[0]))
        return _project[(self.tiles,)](self.X,self.W,self.y,self.ctl.data_ptr(),self.p,len(self.w),len(self.x),
                       self.m,b,d,warps*32,more,step,num_warps=warps,num_stages=depth)
