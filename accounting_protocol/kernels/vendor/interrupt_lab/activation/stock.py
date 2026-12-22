"""Load the demonstration's original Triton activation cubin without executing generated Python."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import re

KERNEL = "triton_red_fused__to_copy_abs_clamp_cooperative_mm_div_max_mul_reciprocal_silu_slice_unsqueeze_2"
COMPILE = "01f7c32f8afb8c6cc369238ee1fea74decbc6f907e8bf9d7b9f54a53646fe999"
CONFIG = "c9f358d36a52544572212ed0ac402085e9267b4ce41382e9cfdf37ed87a8ced2"
CUBIN_SHA256 = "e97a84bf12569a8bf2a98c0a931894d2538fda22817e678354a9e0afdb67f640"
WIDTH = 25600


def selected():
    """Require the worker's best_config selection, the binary's pinned digest and its exact ABI."""
    cache = Path(os.environ["XDG_CACHE_HOME"])
    triton = Path(os.environ.get("TRITON_CACHE_DIR", cache / "triton"))
    root = cache / "vllm/poe_gemm_stop/torch_compile_cache/torch_aot_compile" / COMPILE / "inductor_cache"
    best, = root.glob("*/" + CONFIG + ".best_config")
    cfg = json.loads(best.read_bytes())
    path = triton / cfg["triton_cache_hash"] / (KERNEL + ".cubin")
    meta = json.loads(path.with_suffix(".json").read_bytes())
    ptx = path.with_suffix(".ptx").read_text()
    params = ptx.split(".visible .entry " + KERNEL + "(", 1)[1].split(")", 1)[0]
    abi = re.findall(r"\.param\s+\.(u\d+)", params)
    cubin = path.read_bytes()
    if (sha256(cubin).hexdigest() != CUBIN_SHA256
            or abi != ["u64", "u64", "u64", "u32", "u32", "u64", "u64"]
            or (cfg["XBLOCK"], cfg["R0_BLOCK"], cfg["num_warps"]) != (1, 32768, 32)
            or (meta["name"], meta["arch"], meta["num_warps"], meta["shared"]) != (KERNEL, "sm90", 32, 256)
            or meta["global_scratch_size"] or meta["profile_scratch_size"]):
        raise RuntimeError("different Triton kernel or launch contract")
    info = dict(worker_compile=COMPILE, config=CONFIG,
                best_config_sha256=sha256(best.read_bytes()).hexdigest(),
                triton_cache_hash=cfg["triton_cache_hash"], cubin_sha256=sha256(cubin).hexdigest(),
                triton=meta["triton_version"], symbol=KERNEL, xblock=cfg["XBLOCK"],
                rblock=cfg["R0_BLOCK"], num_warps=cfg["num_warps"], dynamic_smem=meta["shared"])
    return cubin, info


def partition(rows, groups, wave):
    """Split at whole waves. Only the last launch can have a partial wave."""
    waves = -(-rows // wave)
    if not 1 <= groups <= waves:
        raise ValueError("too few waves")
    width, extra = divmod(waves, groups)
    ends = [0]
    for i in range(groups):
        ends.append(min(ends[-1] + (width + (i < extra))*wave, rows))
    return list(zip(ends[:-1], ends[1:]))


def check(status):
    if status:
        raise RuntimeError(f"CUDA Driver API status {status}")


class Activation:
    """The existing row-local kernel, with identical contiguous storage and adjusted base pointers."""
    def __init__(self, binary):
        api = C.CDLL("libcuda.so.1")
        self.module, self.fun = C.c_void_p(), C.c_void_p()
        check(api.cuModuleLoadData(C.byref(self.module), C.c_char_p(binary)))
        check(api.cuModuleGetFunction(C.byref(self.fun), self.module, KERNEL.encode()))
        self.launch = api.cuLaunchKernel
        self.launch.argtypes = [C.c_void_p] + [C.c_uint]*7 + [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]
        blocks = C.c_int()
        check(api.cuOccupancyMaxActiveBlocksPerMultiprocessor(C.byref(blocks), self.fun, 1024, C.c_size_t(256)))
        if blocks.value != 1:
            raise RuntimeError("wave size changed")

    def bind(self, tensors, lo, hi, stream):
        # FP8 results and FP32 scales are disjoint by token. The last two
        # parameters are Triton's unused global and profiling scratch pointers.
        n = hi-lo
        args = [C.c_uint64(t.data_ptr() + lo*t.stride(0)*t.element_size()) for t in tensors]
        if not 0 <= lo < hi <= tensors[0].shape[0] or any(v.value % 16 for v in args):
            raise ValueError("invalid or unaligned slice")
        args += [C.c_uint32(n), C.c_uint32(WIDTH), C.c_uint64(0), C.c_uint64(0)]
        ptrs = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
        # Bind the argument storage for the lifetime of the launch thunk.
        def issue(_keep=(tensors, args)):
            check(self.launch(self.fun, n, 1, 1, 1024, 1, 1, 256, stream, ptrs, None))
        return issue
