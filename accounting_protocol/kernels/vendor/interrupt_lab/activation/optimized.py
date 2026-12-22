"""Specialized SiLU × up + E4M3 conversion with gates, against the demo cubin (synthetic inputs)."""
import argparse
import ctypes as C
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl
from triton.language.extra.cuda import libdevice

import stock; require = lambda ok, msg: None if ok else (_ for _ in ()).throw(RuntimeError(msg))


@triton.jit
def _activate(g, up):
    # Preserve the division and libdevice exponential of the cached reduction.
    x = g.to(tl.float32)
    return (x / (1.0 + libdevice.exp(-x))) * up.to(tl.float32)


@triton.jit
def _scale(m):
    return tl.maximum(m * (1.0 / 448.0), 1.0 / (512.0 * 448.0), propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _pack(v, inv):
    v = tl.maximum(v*inv, -448.0, propagate_nan=tl.PropagateNan.ALL)
    return tl.minimum(v, 448.0, propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)


@triton.jit
def _absmax(v):
    # Absolute FP32 values have sign bit zero, so integer max has the
    # desired order and compiles to a warp reduction. NaNs sort above +inf.
    return tl.max(tl.abs(v).to(tl.int32, bitcast=True), 0).to(tl.float32, bitcast=True)


@triton.jit
def _row(X, Y, S, EXACT: tl.constexpr):
    r = tl.program_id(0)
    x = X + 51200*r
    y = Y + 25600*r
    if EXACT:
        # Three vectorized spans plus one scalar per thread cover precisely
        # 25,600 output values. Reduce locally before the single block reduction.
        i = tl.arange(0, 8192)
        a = _activate(tl.load(x+i), tl.load(x+i+25600))
        b = _activate(tl.load(x+i+8192), tl.load(x+i+25600+8192))
        c = _activate(tl.load(x+i+16384), tl.load(x+i+25600+16384))
        j = tl.arange(0, 1024)
        d = _activate(tl.load(x+j+24576), tl.load(x+j+25600+24576))
        ab = tl.maximum(tl.abs(a), tl.abs(b), propagate_nan=tl.PropagateNan.ALL)
        abc = tl.maximum(ab, tl.abs(c), propagate_nan=tl.PropagateNan.ALL)
        local = tl.max(tl.reshape(abc.to(tl.int32, bitcast=True), (1024, 8)), 1)
        m = tl.max(tl.maximum(local, tl.abs(d).to(tl.int32, bitcast=True)), 0).to(tl.float32, bitcast=True)
        s = _scale(m)
        inv = 1.0 / s
        tl.store(y+i, _pack(a, inv))
        tl.store(y+i+8192, _pack(b, inv))
        tl.store(y+i+16384, _pack(c, inv))
        tl.store(y+j+24576, _pack(d, inv))
    else:
        # Keep the stock reduction width but retain the activation once.
        i = tl.arange(0, 32768)
        z = _activate(tl.load(x+i, i<25600, 0), tl.load(x+i+25600, i<25600, 0))
        s = _scale(_absmax(z))
        tl.store(y+i, _pack(z, 1.0/s), i<25600)
    tl.store(S+r, s)


def compile_row(exact):
    src = ASTSource(fn=_row, signature={"X":"*bf16", "Y":"*fp8e4nv", "S":"*fp32", "EXACT":"constexpr"},
                    constexprs={"EXACT":exact}, attrs={(i,): [("tt.divisibility",16)] for i in range(3)})
    kernel = triton.compile(src, target=GPUTarget("cuda",90,32),
                            options=dict(num_warps=32, num_stages=1, enable_fp_fusion=True, enable_reflect_ftz=True))
    m, ptx = kernel.metadata, kernel.asm["ptx"]
    params = ptx.split(".visible .entry " + m.name + "(", 1)[1].split(")", 1)[0]
    abi = re.findall(r"\.param\s+\.(u\d+)", params)
    require(abi == ["u64"]*5 and m.num_warps==32 and not m.profile_scratch_size and not m.global_scratch_size,
            "unsupported Triton launch ABI")
    return kernel.asm["cubin"], dict(cubin_sha256=sha256(kernel.asm["cubin"]).hexdigest(),
                                     name=m.name, shared=m.shared, warps=m.num_warps,
                                     exp=ptx.count("ex2.approx.ftz.f32"), div=ptx.count("div.full.f32"))


class Specialized:
    """Use the same CUDA driver launch path as the stock kernel."""
    def __init__(self, base, exact):
        binary, self.info = compile_row(exact)
        api = C.CDLL("libcuda.so.1")
        self.module, self.fun = C.c_void_p(), C.c_void_p()
        stock.check(api.cuModuleLoadData(C.byref(self.module), C.c_char_p(binary)))
        stock.check(api.cuModuleGetFunction(C.byref(self.fun), self.module, self.info["name"].encode()))
        self.launch = base.launch

    def bind(self, tensors, lo, hi, stream):
        args = [C.c_uint64(t.data_ptr() + lo*t.stride(0)*t.element_size()) for t in tensors]
        require(0 <= lo < hi <= len(tensors[0]) and all(v.value%16==0 for v in args), "invalid slice")
        args += [C.c_uint64(0), C.c_uint64(0)]
        ptrs = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
        def issue(_keep=(tensors, args)):
            stock.check(self.launch(self.fun, hi-lo, 1, 1, 1024, 1, 1, self.info["shared"], stream, ptrs, None))
        return issue

