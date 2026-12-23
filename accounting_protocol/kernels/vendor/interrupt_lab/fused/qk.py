"""SM90 Qwen3 pre-attention. Load the selected demo binaries and build matched specializations."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl
from triton.language.extra.cuda import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "activation"))
import stock

# The first and subsequent layers have separate Inductor selections.
SELECTED = {
    1: ("d7435c74f6b33f3534a2080aff89ad20bad4d5db2a7ea2198a1afd25696e1045",
        "ec693ffd2a48160e01be69b9ad22517cbb099861c6a7fc487b705140f9f649c6"),
    4: ("88e728f598d54766049b6a79de1f3ae33a909174b4e3728f15d4093c14a9d89b",
        "9941b38a8b8185222c661a68f49c334f508f346a6ed3d96b68ad85449beacce7"),
}


def abi(ptx, symbol):
    header = ptx.split(".visible .entry " + symbol + "(", 1)[1].split(")", 1)[0]
    return re.findall(r"\.param\s+\.(u\d+)", header)


def selected(layer):
    cfg_id, digest = SELECTED[layer]
    cache = Path(os.environ["XDG_CACHE_HOME"])
    root = cache / "vllm/poe_gemm_stop/torch_compile_cache/torch_aot_compile" / stock.COMPILE / "inductor_cache"
    best, = root.glob("*/" + cfg_id + ".best_config")
    cfg = json.loads(best.read_bytes())
    symbol = "triton_red_fused_" + str(layer)
    path = Path(os.environ.get("TRITON_CACHE_DIR", cache / "triton")) / cfg["triton_cache_hash"] / (symbol + ".cubin")
    binary = path.read_bytes()
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if (sha256(binary).hexdigest() != digest
            or abi(path.with_suffix(".ptx").read_text(), symbol) != ["u64"]*8 + ["u32"]*2 + ["u64"]*2
            or (cfg["XBLOCK"], cfg["R0_BLOCK"], cfg["num_warps"]) != (64, 64, 16)
            or (meta["name"], meta["arch"], meta["num_warps"], meta["shared"]) != (symbol, "sm90", 16, 0)
            or meta["global_scratch_size"] or meta["profile_scratch_size"]):
        raise RuntimeError(f"unexpected selection or ABI for {symbol}")
    return binary, dict(worker_compile=stock.COMPILE, config=cfg_id, best_config_sha256=sha256(best.read_bytes()).hexdigest(),
                        triton_cache_hash=cfg["triton_cache_hash"], cubin_sha256=digest, symbol=symbol,
                        warps=16, shared=0, heads=64, direct=False, original=True)


@triton.jit
def _rotate(X, W, Positions, Table, token, base, i):
    # Split halves across the same eight lanes per head as the cached cubins.
    # This preserves the FP32 reduction tree, including the second square FMA.
    pos = tl.load(Positions+token).to(tl.int32)
    table = Table + 128*pos[:, None] + i[None, :]
    cos = tl.load(table).to(tl.float32)
    sin = tl.load(table+64).to(tl.float32)
    src = X + base[:, None] + i[None, :]
    a = tl.load(src).to(tl.float32)
    b = tl.load(src+64).to(tl.float32)
    ss = tl.sum(tl.fma(b, b, a*a), 1)
    inv = libdevice.rsqrt(ss/128.0 + 1.0e-6)
    lo = (a*inv[:, None]) * tl.load(W+i)[None, :].to(tl.float32)
    hi = (b*inv[:, None]) * tl.load(W+i+64)[None, :].to(tl.float32)
    # Triton's unary minus lowered to 0 - product, which loses -0 for
    # zero inputs. The stock subtract uses a sign flip before the FMA.
    neg = tl.inline_asm_elementwise("neg.f32 $0, $1;", constraints="=f,f", args=[hi*sin],
                                   dtype=tl.float32, is_pure=True, pack=1)
    return tl.fma(lo, cos, neg), tl.fma(hi, cos, lo*sin)


@triton.jit
def _prefix(X, Wq, Positions, Table, Qscale, Wk, Q, K, Slots, Cache, N, DIRECT: tl.constexpr):
    # A CTA covers eight consecutive heads, exactly one K token or 1/8 Q token.
    pid = tl.program_id(0)
    head = tl.arange(0, 8)
    i = tl.arange(0, 64)
    if pid < 8*N:
        token = pid//8 + head*0
        base = (pid//8)*10240 + (pid%8)*1024 + head*128
        lo, hi = _rotate(X, Wq, Positions, Table, token, base, i)
        inv = 1.0 / tl.load(Qscale)
        out = Q + pid*1024 + head[:, None]*128 + i[None, :]
        tl.store(out, tl.clamp(lo*inv, -448.0, 448.0).to(tl.float8e4nv))
        tl.store(out+64, tl.clamp(hi*inv, -448.0, 448.0).to(tl.float8e4nv))
    else:
        t = pid - 8*N
        token = t + head*0
        base = t*10240 + 8192 + head*128
        lo, hi = _rotate(X, Wk, Positions, Table, token, base, i)
        k0, k1 = lo.to(tl.bfloat16), hi.to(tl.bfloat16)
        k_out = K + t*1024 + head[:, None]*128 + i[None, :]
        tl.store(k_out, k0)
        tl.store(k_out+64, k1)
        if DIRECT:
            # Physical order [block, token, head, K|V]. One writer per unique
            # valid slot, with unit K and V scales as in the served profile.
            slot = tl.load(Slots+t).to(tl.int32)
            v = X + (base[:, None]+1024) + i[None, :]
            cache = Cache + slot*2048 + head[:, None]*256 + i[None, :]
            tl.store(cache, k0.to(tl.float8e4nv))
            tl.store(cache+64, k1.to(tl.float8e4nv))
            tl.store(cache+128, tl.load(v).to(tl.float8e4nv))
            tl.store(cache+192, tl.load(v+64).to(tl.float8e4nv))


def compile_prefix(direct):
    src = ASTSource(fn=_prefix,
                    signature=dict(X="*bf16", Wq="*bf16", Positions="*i64", Table="*bf16", Qscale="*fp32",
                                   Wk="*bf16", Q="*fp8e4nv", K="*bf16", Slots="*i64", Cache="*fp8e4nv",
                                   N="i32", DIRECT="constexpr"),
                    constexprs=dict(DIRECT=direct), attrs={(i,): [("tt.divisibility",16)] for i in range(10)})
    k = triton.compile(src, target=GPUTarget("cuda",90,32),
                       options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False, enable_reflect_ftz=True))
    m, ptx = k.metadata, k.asm["ptx"]
    if (abi(ptx, m.name) != ["u64"]*10 + ["u32"] + ["u64"]*2 or m.global_scratch_size
            or m.profile_scratch_size or m.num_warps != 2 or ptx.count("shfl.sync.bfly") != 6):
        raise RuntimeError("unexpected specialization or ABI")
    return k.asm["cubin"], dict(cubin_sha256=sha256(k.asm["cubin"]).hexdigest(), symbol=m.name,
                                warps=m.num_warps, shared=m.shared, heads=8, direct=direct, original=False)


class Kernel:
    """Bind identical CUDA driver launch paths. Only token-major operands advance."""
    def __init__(self, binary, info):
        self.info = info
        api = C.CDLL("libcuda.so.1")
        self.module, self.fun = C.c_void_p(), C.c_void_p()
        stock.check(api.cuModuleLoadData(C.byref(self.module), C.c_char_p(binary)))
        stock.check(api.cuModuleGetFunction(C.byref(self.fun), self.module, info["symbol"].encode()))
        self.launch = api.cuLaunchKernel
        self.launch.argtypes = [C.c_void_p] + [C.c_uint]*7 + [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]

    def bind(self, tensors, lo, hi, stream):
        n = hi-lo
        original = self.info["original"]
        ts = tensors[:8] if original else tensors
        args = [C.c_uint64(t.data_ptr() + (lo*t.stride(0)*t.element_size() if i in (0,2,6,7,8) else 0))
                for i,t in enumerate(ts)]
        if not 0 <= lo < hi <= len(ts[0]) or any(v.value % 16 for v in args):
            raise ValueError("invalid or unaligned slice")
        args += [C.c_uint32(64*n), C.c_uint32(8*n)] if original else [C.c_uint32(n)]
        args += [C.c_uint64(0), C.c_uint64(0)]
        ptrs = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
        grid = n + (n+7)//8 if original else 9*n
        threads, shared = self.info["warps"]*32, self.info["shared"]
        def issue(_keep=(tensors, args)):
            stock.check(self.launch(self.fun, grid, 1, 1, threads, 1, 1, shared, stream, ptrs, None))
        return issue
