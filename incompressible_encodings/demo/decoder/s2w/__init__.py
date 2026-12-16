"""S2-64 weight encoding on the GPU: encode_, decode_rows, copy_rows (README.md).

    encode_(w, matrix_id, session_key)                        in place, whole [N, K] matrix (once, at load)
    decode_rows(enc, out, row0, nrows, matrix_id, session_key) rows [row0, row0+nrows) of enc -> out[:nrows*K] (bf16 bytes)
    copy_rows(enc, out, row0, nrows, matrix_id, session_key)   the null decoder: same launch geometry and memory access,
                                                              bytes copied unchanged

Tensors: torch CUDA tensors. w / enc: contiguous 2-D [N, K'] of any dtype whose rows are a multiple of 8 bytes (bf16
[N, K] with K % 4 == 0, or an int16 / int64 / uint8 view of the same bytes); the key is per row of this matrix, word j of
a row = its bytes [8j, 8j+8). out: contiguous, at least nrows * (row bytes) bytes, any dtype; it must not overlap the
source rows. Launches go to torch.cuda.current_stream(); no host synchronization, no allocation (the kernel parameters
live in host memory owned by this module), safe inside CUDA graph capture once the module is loaded (it is loaded on
the first call for a device, or by load()).

Kernels: build/s2w.cubin (nvcc 13.4, sm_90a SASS, see ../build.sh), loaded and launched through the CUDA driver API
(libcuda via ctypes: cuModuleLoadData, cuModuleGetFunction, cuLaunchKernel).
"""
import ctypes
import os
import threading

import torch

__all__ = ["encode_", "decode_rows", "copy_rows", "load", "SESSION_KEY", "cubin_path"]

SESSION_KEY = 0x5332574549474854
_M64 = (1 << 64) - 1
_PHI = 0x9E3779B97F4A7C15
_HERE = os.path.dirname(os.path.abspath(__file__))
cubin_path = os.path.normpath(os.path.join(_HERE, "..", "build", "s2w.cubin"))

# launch geometry (must match kernels/s2w.cu)
_THREADS = 256
_WARPS = 8
_U = 2
_MAX_STEPS = 32          # at most 32 steps per task (4,096 words = 32 KiB with 16-byte loads)

_KERNELS = ["s2w_decode_v2", "s2w_decode_v1", "s2w_copy_v2", "s2w_copy_v1", "s2w_encode_v2", "s2w_encode_v1",
            "s2w_read_v2", "s2w_read_v1", "s2w_decode_v2_clk", "s2w_copy_v2_clk", "s2w_encode_v2_clk",
            "s2w_read_v2_clk", "s2w_words"]

_NAMES = {(k, v, c): f"s2w_{k}_v{v}" + ("_clk" if c else "") for k in ("decode", "copy", "encode", "read")
          for v in (1, 2) for c in (False, True)}
_cuda = None
_lock = threading.Lock()
_dev = {}                # device index -> dict(ctx, module, fns, sms)


def _lib():
    global _cuda
    if _cuda is None:
        lib = ctypes.CDLL("libcuda.so.1")
        vp, u32 = ctypes.c_void_p, ctypes.c_uint
        lib.cuLaunchKernel.argtypes = [vp, u32, u32, u32, u32, u32, u32, u32, vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(vp)]
        lib.cuCtxSetCurrent.argtypes = [vp]
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(vp), ctypes.c_int]
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        _cuda = lib
    return _cuda


def _ck(r, what):
    if r != 0:
        raise RuntimeError(f"s2w: {what} failed (CUresult {r})")


def load(device=None):
    """Load the cubin into the primary context of `device` (default: the current device). Called implicitly on the
    first use of a device; call it explicitly before CUDA graph capture if the first use could be inside a capture."""
    if device is None:
        idx = torch.cuda.current_device()
    else:
        idx = torch.device(device).index
        if idx is None:
            idx = torch.cuda.current_device()
    d = _dev.get(idx)
    if d is not None:
        return d
    with _lock:
        d = _dev.get(idx)
        if d is not None:
            return d
        lib = _lib()
        with torch.cuda.device(idx):
            torch.cuda.init()
            ctx = ctypes.c_void_p()                      # torch's context of the device = the driver's primary context
            dev = ctypes.c_int()
            _ck(lib.cuDeviceGet(ctypes.byref(dev), idx), "cuDeviceGet")
            _ck(lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value), "cuDevicePrimaryCtxRetain")
            _ck(lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            with open(cubin_path, "rb") as f:
                image = f.read()
            mod = ctypes.c_void_p()
            _ck(lib.cuModuleLoadData(ctypes.byref(mod), image), "cuModuleLoadData")
            fns = {}
            for name in _KERNELS:
                fn = ctypes.c_void_p()
                _ck(lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), f"cuModuleGetFunction({name})")
                fns[name] = fn.value
            sms = torch.cuda.get_device_properties(idx).multi_processor_count
        d = dict(ctx=ctx.value, module=mod.value, fns=fns, sms=sms, image=image)
        _dev[idx] = d
        return d


class _Params:
    """Kernel parameter block of the row kernels (host memory, reused; guarded by _lock)."""
    TYPES = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
             ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]

    def __init__(self):
        self.vals = [t() for t in self.TYPES]
        self.ptrs = (ctypes.c_void_p * len(self.vals))(*[ctypes.addressof(v) for v in self.vals])


_P = _Params()


_plans = {}


def _plan(W, nrows, vec, sms, nseg=None):
    """(seg_steps, nseg, blocks) for a launch of nrows rows of W words (cached)."""
    key = (W, nrows, vec, sms, nseg)
    r = _plans.get(key)
    if r is None:
        r = _plans[key] = _plan1(W, nrows, vec, sms, nseg)
        if len(_plans) > 4096:
            _plans.clear()
    return r


def _plan1(W, nrows, vec, sms, nseg):
    """Segments per row: the candidate (segment = 1 .. 32 steps) with the best predicted efficiency
    balance x occupancy / (1 + 0.15 / steps per segment), where balance = (blocks per SM) / ceil(blocks per SM) and
    occupancy = 0.7 for <= 1.5 blocks per SM (8 warps per SM do not hide the latency). Fitted on the 16 MiB-panel sweep
    (K = 5120, 8192, 25600; 8, 16, 32 MiB): 98% of the best segmentation on average, 93% worst case (README.md)."""
    sw = _U * 32 * vec
    steps = -(-W // sw)
    if nseg is None:
        best = None
        for s in range(min(steps, _MAX_STEPS), 0, -1):
            ns = -(-steps // s)
            ss = -(-steps // ns)
            b = -(-nrows * ns // _WARPS) / sms
            sc = b / -(-b // 1) * (1.0 if b > 1.5 else 0.7) / (1 + 0.15 / ss)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, ns)
        nseg = best[1]
    nseg = max(1, min(nseg, steps))
    seg_steps = -(-steps // nseg)
    nseg = -(-steps // seg_steps)
    ntasks = nrows * nseg
    return seg_steps, nseg, -(-ntasks // _WARPS)


try:                                                     # the current stream's cudaStream_t, without a Stream object
    _raw_stream = torch._C._cuda_getCurrentRawStream
except AttributeError:                                   # pragma: no cover
    def _raw_stream(idx):
        return torch.cuda.current_stream(idx).cuda_stream


def _launch(kind, src, dst, row0, nrows, W, base0, stream_tensor_dev, rec=0, vec=None, nseg=None, clk=False):
    """Launch one row kernel. kind: 'decode' | 'copy' | 'encode' | 'read'. src/dst: data pointers of row `row0` and
    of the output (ints). W: 8-byte words per row."""
    idx = stream_tensor_dev
    d = _dev.get(idx) or load(idx)
    if vec is None:
        vec = 2 if (W % 2 == 0 and src % 16 == 0 and dst % 16 == 0) else 1
    name = _NAMES[kind, vec, clk]
    fn = d["fns"][name]
    seg_steps, ns, blocks = _plan(W, nrows, vec, d["sms"], nseg)
    if blocks == 0:
        return
    stream = _raw_stream(idx)
    lib = _cuda
    with _lock:
        v = _P.vals
        v[0].value = src
        v[1].value = dst
        v[2].value = base0
        v[3].value = row0
        v[4].value = nrows
        v[5].value = W
        v[6].value = seg_steps
        v[7].value = ns
        v[8].value = rec
        r = lib.cuLaunchKernel(fn, blocks, 1, 1, _THREADS, 1, 1, 0, stream, _P.ptrs, None)
        if r == 201:                                     # CUDA_ERROR_INVALID_CONTEXT: make the device's context current
            _ck(lib.cuCtxSetCurrent(d["ctx"]), "cuCtxSetCurrent")
            r = lib.cuLaunchKernel(fn, blocks, 1, 1, _THREADS, 1, 1, 0, stream, _P.ptrs, None)
    _ck(r, f"cuLaunchKernel({name})")


def _rows_args(enc, out, row0, nrows):
    if not (enc.is_cuda and out.is_cuda):
        raise ValueError("s2w: enc and out must be CUDA tensors")
    if enc.device != out.device:
        raise ValueError("s2w: enc and out must be on the same device")
    if enc.dim() != 2 or not enc.is_contiguous():
        raise ValueError("s2w: enc must be a contiguous 2-D tensor")
    if not out.is_contiguous():
        raise ValueError("s2w: out must be contiguous")
    rb = enc.shape[1] * enc.element_size()
    if rb % 8:
        raise ValueError(f"s2w: row size {rb} B is not a multiple of 8 (K must be a multiple of 4 BF16)")
    row0, nrows = int(row0), int(nrows)
    if row0 < 0 or nrows < 0 or row0 + nrows > enc.shape[0]:
        raise ValueError(f"s2w: rows [{row0}, {row0 + nrows}) outside [0, {enc.shape[0]})")
    nbytes = nrows * rb
    if out.numel() * out.element_size() < nbytes:
        raise ValueError(f"s2w: out holds {out.numel() * out.element_size()} B, need {nbytes}")
    src = enc.data_ptr() + row0 * rb
    dst = out.data_ptr()
    if nbytes and src < dst + nbytes and dst < src + nbytes:
        raise ValueError("s2w: out overlaps the source rows")
    return src, dst, row0, nrows, rb // 8


def _base0(matrix_id, session_key):
    return (int(session_key) ^ ((int(matrix_id) * _PHI) & _M64)) & _M64


def decode_rows(enc, out, row0, nrows, matrix_id, session_key):
    """Decode rows [row0, row0 + nrows) of the encoded [N, K] matrix enc into the first nrows*K elements of out."""
    src, dst, row0, nrows, W = _rows_args(enc, out, row0, nrows)
    if nrows:
        _launch("decode", src, dst, row0, nrows, W, _base0(matrix_id, session_key), enc.device.index)


def copy_rows(enc, out, row0, nrows, matrix_id, session_key):
    """The null decoder: same launch geometry and memory access as decode_rows, bytes copied unchanged."""
    src, dst, row0, nrows, W = _rows_args(enc, out, row0, nrows)
    if nrows:
        _launch("copy", src, dst, row0, nrows, W, _base0(matrix_id, session_key), enc.device.index)


def encode_(w, matrix_id, session_key):
    """Encode the whole contiguous [N, K] matrix w in place."""
    if not w.is_cuda or w.dim() != 2 or not w.is_contiguous():
        raise ValueError("s2w: w must be a contiguous 2-D CUDA tensor")
    rb = w.shape[1] * w.element_size()
    if rb % 8:
        raise ValueError(f"s2w: row size {rb} B is not a multiple of 8 (K must be a multiple of 4 BF16)")
    if w.shape[0]:
        p = w.data_ptr()
        _launch("encode", p, p, 0, w.shape[0], rb // 8, _base0(matrix_id, session_key), w.device.index)


# ---------------------------------------------------------------- test helper (not part of the API)
class _WParams:
    TYPES = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint64]

    def __init__(self):
        self.vals = [t() for t in self.TYPES]
        self.ptrs = (ctypes.c_void_p * len(self.vals))(*[ctypes.addressof(v) for v in self.vals])


_WP = _WParams()


def _words(inp, key, out, mode, rare_count):
    """out[i] = f(inp[i], key[i]) on int64 tensors; mode 0 = production decode word path (fast + rare fallback),
    1 = exact decode, 2 = exact encode. rare_count: int32 CUDA tensor[1], incremented per rare fallback."""
    n = inp.numel()
    idx = inp.device.index
    d = _dev.get(idx) or load(idx)
    stream = _raw_stream(idx)
    with _lock:
        v = _WP.vals
        v[0].value, v[1].value, v[2].value, v[3].value = inp.data_ptr(), key.data_ptr(), out.data_ptr(), n
        v[4].value, v[5].value = mode, rare_count.data_ptr()
        r = _cuda.cuLaunchKernel(d["fns"]["s2w_words"], -(-n // 256), 1, 1, 256, 1, 1, 0, stream, _WP.ptrs, None)
    _ck(r, "cuLaunchKernel(s2w_words)")
