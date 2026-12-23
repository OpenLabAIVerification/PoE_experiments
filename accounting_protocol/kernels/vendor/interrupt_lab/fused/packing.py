"""Three recurring BF16 to FP8 prefill operations and their cached Inductor references."""
import ctypes as C
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl
from triton.language.extra.cuda import libdevice

import qk

# Pack, residual + RMSNorm + pack, and next-layer residual + RMSNorm + pack.
# The two normalizations have distinct output contracts and quantization rounding.
SELECTED = {
    "pack": ("max_mul_reciprocal_unsqueeze_view_0",
             "KCQMQLCQ2KTAJL4AYCEYURQPNSC6XAQLENECVLPSTOP6J2SOL2UA",
             "5aa51b03907d2f0f5340a74d12f8fc22a69c568e329bee47d6745547f083d322"),
    "norm": ("fused_add_rms_norm_max_mul_reciprocal_unsqueeze_1",
             "N3UHWHUSYMOUE7ROFAUZRGPE27OS4JXAGT4SIWWRPNCGJ6QS2PMA",
             "9883a5099866596e10eed9415ca3c09cf123b46671865b3f7f0db210e2ef29c3"),
    "residual": ("fused_add_rms_norm_max_mul_reciprocal_unsqueeze_3",
                 "ZJPSGGSMLXNQ7C55Z4WA7PLEK2LPHBKIXGG2M2KKFRHINBWXS3GQ",
                 "4d1860c0e0d16f0468cddd5231a0aae9923b5a7462cf5b36554cc5f1b93c9708"),
}
# Indices into (X, Y, Z, W, residual, normalized, FP8, scale)
ORIGINAL_ARGS = {"pack":(0,6,7), "norm":(0,1,3,6,7), "residual":tuple(range(8))}


def selected():
    """Match the cubins embedded in the demo worker, without unpickling or executing it."""
    cache = Path(os.environ["XDG_CACHE_HOME"])
    triton_cache = Path(os.environ.get("TRITON_CACHE_DIR", cache/"triton"))
    root = cache/"vllm/poe_gemm_stop/torch_compile_cache/torch_aot_compile"/qk.stock.COMPILE
    out = {}
    with (root/"rank_0_0/model").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as fixture:
        model_sha = sha256(fixture).hexdigest()
        for op,(suffix,directory,digest) in SELECTED.items():
            symbol = "triton_red_fused__to_copy_abs_clamp_cooperative_mm_div_" + suffix
            path = triton_cache/directory/(symbol+".cubin")
            binary = path.read_bytes()
            meta = json.loads(path.with_suffix(".json").read_bytes())
            params = qk.abi(path.with_suffix(".ptx").read_text(),symbol)
            warps, shared = (16,128) if op=="pack" else (8,64)
            if (sha256(binary).hexdigest() != digest or fixture.find(binary)<0 or fixture.find(directory.encode())<0
                    or params != ["u64"]*len(ORIGINAL_ARGS[op]) + ["u32"]*2 + ["u64"]*2
                    or (meta["name"],meta["arch"],meta["num_warps"],meta["shared"]) != (symbol,"sm90",warps,shared)
                    or meta["global_scratch_size"] or meta["profile_scratch_size"]):
                raise RuntimeError(f"unexpected worker binary or ABI for {op}")
            out[op] = binary,dict(worker_compile=qk.stock.COMPILE,artifact_sha256=model_sha,
                                  triton_cache_hash=directory,cubin_sha256=digest,symbol=symbol,
                                  warps=warps,shared=shared,original=True,op=op)
    return out


@triton.jit
def _sum(X, Y, Z, j, EXTRA: tl.constexpr):
    a = tl.load(X+j).to(tl.float32)
    b = tl.load(Y+j).to(tl.float32)
    if EXTRA:
        b = b + tl.load(Z+j).to(tl.float32)
    return a+b


@triton.jit
def _pack(X, Y, Z, W, R, U, FP8, Scale, NORM: tl.constexpr, EXTRA: tl.constexpr):
    row = tl.program_id(0)
    if NORM:
        # Accumulate five 1024-wide bands before the eight-warp reduction,
        # retaining the original order of additions and FP32 square FMAs.
        i = tl.arange(0,1024)
        j = i + row*5120
        values = ()
        ss = tl.full((1024,),0,tl.float32)
        for t in tl.static_range(5):
            x = _sum(X,Y,Z,j+t*1024,EXTRA)
            ss = tl.fma(x,x,ss)
            values += (x,)
            if EXTRA:
                tl.store(R+j+t*1024,x.to(tl.bfloat16))
        # Stock SASS contracts the reciprocal multiply and epsilon add.
        mean_eps = tl.fma(tl.sum(ss,0), 1.0/5120.0, 1.0e-6)
        inv = libdevice.rsqrt(mean_eps)
        normalized = ()
        # Finite absolute values have the same ordering as their bit patterns.
        m = tl.full((1024,),0,tl.int32)
        for t in tl.static_range(5):
            u = (values[t]*inv) * tl.load(W+i+t*1024).to(tl.float32)
            m = tl.maximum(m,tl.abs(u).to(tl.int32,bitcast=True))
            if EXTRA:
                # The stock residual variant reduces FP32, writes BF16, then
                # reloads that rounded BF16 value for quantization.
                rounded = u.to(tl.bfloat16)
                tl.store(U+j+t*1024,rounded)
                normalized += (rounded.to(tl.float32),)
            else:
                normalized += (u,)
        peak = tl.max(m,0).to(tl.float32,bitcast=True)
        s = tl.maximum(peak*(1.0/448.0),1.0/(512.0*448.0))
        factor = 1.0/s
        for t in tl.static_range(5):
            q = tl.clamp(normalized[t]*factor,-448.0,448.0)
            tl.store(FP8+j+t*1024,q.to(tl.float8e4nv))
        tl.store(Scale+row,s)
    else:
        idx = row*8192 + tl.arange(0,8192)
        v = tl.load(X+idx).to(tl.float32)
        bits = tl.abs(v).to(tl.int32,bitcast=True)
        peak = tl.max(bits,0).to(tl.float32,bitcast=True)
        s = tl.maximum(peak*(1.0/448.0),1.0/(512.0*448.0))
        tl.store(FP8+idx,tl.clamp(v*(1.0/s),-448.0,448.0).to(tl.float8e4nv))
        tl.store(Scale+row,s)


def compile_pack(op):
    src = ASTSource(fn=_pack,signature=dict(X="*bf16",Y="*bf16",Z="*bf16",W="*bf16",R="*bf16",U="*bf16",
                                            FP8="*fp8e4nv",Scale="*fp32",NORM="constexpr",EXTRA="constexpr"),
                    constexprs=dict(NORM=op!="pack",EXTRA=op=="residual"),
                    attrs={(i,):[("tt.divisibility",16)] for i in range(8)})
    warps = 16 if op=="pack" else 8
    k = triton.compile(src,target=GPUTarget("cuda",90,32),
                       options=dict(num_warps=warps,num_stages=1,enable_fp_fusion=False,enable_reflect_ftz=True))
    m,ptx = k.metadata,k.asm["ptx"]
    if (qk.abi(ptx,m.name)!=["u64"]*10 or m.profile_scratch_size or m.global_scratch_size or m.num_warps!=warps):
        raise RuntimeError("unexpected packing kernel ABI")
    return k.asm["cubin"],dict(cubin_sha256=sha256(k.asm["cubin"]).hexdigest(),symbol=m.name,warps=m.num_warps,
                               shared=m.shared,original=False,op=op)


class Kernel(qk.Kernel):
    def bind(self,tensors,lo,hi,stream):
        op = self.info["op"]
        indices = ORIGINAL_ARGS[op] if self.info["original"] else range(8)
        args = []
        for i in indices:
            t = tensors[i]
            offset = 0 if i==3 or t is None else lo*t.stride(0)*t.element_size()
            args.append(C.c_uint64(0 if t is None else t.data_ptr()+offset))
        if not 0 <= lo < hi <= len(tensors[0]) or any(v.value%16 for v in args):
            raise ValueError("invalid or unaligned slice")
        if self.info["original"]:
            args += [C.c_uint32(hi-lo),C.c_uint32(tensors[0].shape[1])]
        args += [C.c_uint64(0),C.c_uint64(0)]
        ptrs = (C.c_void_p*len(args))(*(C.addressof(a) for a in args))
        threads,shared = self.info["warps"]*32,self.info["shared"]
        def issue(_keep=(tensors,args)):
            qk.stock.check(self.launch(self.fun,hi-lo,1,1,threads,1,1,shared,stream,ptrs,None))
        return issue
