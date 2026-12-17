"""Write adjacent vocabulary ranges directly at their final row stride."""
import torch

from common import b3k, require


class Bands:
    def __init__(self,x,w,y,ptr,groups):
        self.x, self.gate, self.ptr = x, b3k.ext().gate, ptr
        self.stops = [128*round(i*len(w)/(128*groups)) for i in range(groups+1)]
        require(self.stops[0]==0 and self.stops[-1]==len(w), "invalid split")
        self.pieces = []
        for lo,hi in zip(self.stops,self.stops[1:]):
            require(hi>lo, "empty projection")
            self.pieces.append((w[lo:hi].t(),y[:,lo:hi]))

    def run(self,check=None):
        for i,(w,out) in enumerate(self.pieces,1):
            torch.mm(self.x,w,out=out)
            if check:
                check(self.stops[i])
            self.gate(self.ptr,i)


def options(x,w,y,ptr,groups):
    return {f"bands_{count}":Bands(x,w,y,ptr,count) for count in groups}
