"""Device-memory bookkeeping for the allocation-free setup: CUDA context limits (driver API), the memory state as
CUDA, PyTorch and NVML see it, and a watch that reports every allocation made after setup.

Terms used below:
  cuda_used  = CUDA-visible total - CUDA free (cudaMemGetInfo): everything this GPU's CUDA memory holds
  nontorch   = cuda_used - PyTorch reserved: the CUDA context and libraries (code of loaded modules, local memory for
               the stack, device-malloc heap, printf FIFO), CUDA graphs, and any cudaMalloc outside PyTorch
  nvml_reserve = NVML total - CUDA-visible total: held by the driver, not addressable by CUDA
"""
import ctypes
import os

import torch

CU_LIMIT_STACK_SIZE, CU_LIMIT_PRINTF_FIFO_SIZE, CU_LIMIT_MALLOC_HEAP_SIZE = 0, 1, 2
LIMIT_NAMES = {CU_LIMIT_STACK_SIZE: "stack", CU_LIMIT_PRINTF_FIFO_SIZE: "printf_fifo", CU_LIMIT_MALLOC_HEAP_SIZE: "malloc_heap"}
# fixed limits for the allocation-free setup (bytes): the CUDA defaults for this driver, set explicitly so that no
# kernel launched later can make the driver grow them (stack: per thread; the driver reserves it for every resident
# thread). Checked in scripts/ctx_floor.py: every kernel the prover uses fits in the 1 KiB stack.
FIXED_LIMITS = {CU_LIMIT_STACK_SIZE: 1024, CU_LIMIT_PRINTF_FIFO_SIZE: 1 << 20, CU_LIMIT_MALLOC_HEAP_SIZE: 8 << 20}

_cu = None


def _libcuda():
    global _cu
    if _cu is None:
        _cu = ctypes.CDLL("libcuda.so.1")
        _cu.cuCtxGetLimit.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        _cu.cuCtxSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
    return _cu


def _ctx():
    """Make sure PyTorch's primary context exists and is current on this thread."""
    torch.cuda.init()
    torch.cuda.synchronize()
    torch.cuda.set_device(torch.cuda.current_device())


def get_limits():
    _ctx()
    out = {}
    for k, name in LIMIT_NAMES.items():
        v = ctypes.c_size_t()
        r = _libcuda().cuCtxGetLimit(ctypes.byref(v), k)
        assert r == 0, f"cuCtxGetLimit({name}) = {r}"
        out[name] = v.value
    return out


def set_limit(which, value):
    _ctx()
    r = _libcuda().cuCtxSetLimit(which, ctypes.c_size_t(value))
    assert r == 0, f"cuCtxSetLimit({LIMIT_NAMES[which]}, {value}) = {r}"


def set_fixed_limits(limits=None):
    for k, v in (FIXED_LIMITS if limits is None else limits).items():
        set_limit(k, v)
    torch.cuda.synchronize()
    return get_limits()


def module_loading():
    return os.environ.get("CUDA_MODULE_LOADING", "(unset)")


_nvml = None


def _nvml_handle():
    global _nvml
    if _nvml is None:
        import pynvml
        pynvml.nvmlInit()
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        _nvml = pynvml.nvmlDeviceGetHandleByUUID(dev) if dev.startswith("GPU-") else pynvml.nvmlDeviceGetHandleByIndex(0)
    return _nvml


def nvml_memory():
    import pynvml
    h = _nvml_handle()
    v1 = pynvml.nvmlDeviceGetMemoryInfo(h)
    out = dict(nvml_total=int(v1.total), nvml_used_v1=int(v1.used), nvml_free=int(v1.free))
    try:
        v2 = pynvml.nvmlDeviceGetMemoryInfo(h, version=pynvml.nvmlMemory_v2)
        out.update(nvml_used_v2=int(v2.used), nvml_reserved_v2=int(v2.reserved))
    except Exception:            # older driver
        pass
    return out


def state(tag="", sync=True):
    """One snapshot of device memory (bytes)."""
    if sync:
        torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    st = torch.cuda.memory_stats()
    res = st.get("reserved_bytes.all.current", 0)
    out = dict(tag=tag, cuda_total=int(total), cuda_free=int(free), cuda_used=int(total - free), torch_reserved=int(res),
               torch_allocated=int(st.get("allocated_bytes.all.current", 0)), nontorch=int(total - free - res),
               device_allocs=int(st.get("num_device_alloc", -1)), device_frees=int(st.get("num_device_free", -1)),
               segments=int(st.get("segment.all.current", 0)), alloc_retries=int(st.get("num_alloc_retries", 0)),
               ooms=int(st.get("num_ooms", 0)))
    out.update(nvml_memory())
    out["nvml_reserve"] = out["nvml_total"] - out["cuda_total"]
    return out


MiB = 1 << 20


class Watch:
    """Allocations after setup. start(): baseline at the end of setup (optionally with PyTorch's allocation history,
    Python stacks); mark(tag): a checkpoint; report(): per checkpoint the growth over the baseline (PyTorch segments
    and bytes, memory outside PyTorch, lowest free), and from the history every PyTorch allocation after the baseline
    grouped by the Python line that made it."""

    def __init__(self, history=True, max_entries=2_000_000):
        self.history, self.max_entries = history, max_entries
        self.base, self.marks, self.min_free = None, [], None

    def start(self, tag="setup end"):
        self.base = state(tag)
        self.min_free = (self.base["cuda_free"], tag)
        if self.history:
            torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python",
                                                     max_entries=self.max_entries)
        return self.base

    def mark(self, tag):
        if self.base is None:
            return None
        s = state(tag)
        d = {k: s[k] - self.base[k] for k in ("cuda_used", "torch_reserved", "nontorch", "device_allocs", "device_frees",
                                               "segments", "alloc_retries", "ooms")}
        d["tag"], d["cuda_free"] = tag, s["cuda_free"]
        self.marks.append(d)
        if s["cuda_free"] < self.min_free[0]:
            self.min_free = (s["cuda_free"], tag)
        return d

    def note_free(self, tag, sync=False):
        """Cheap lowest-free probe (no history), e.g. while a CUDA graph exists."""
        if self.base is None:
            return
        f = torch.cuda.mem_get_info()[0]
        if f < self.min_free[0]:
            self.min_free = (f, tag)

    def sites(self, frames=4):
        """PyTorch allocations recorded since start(), grouped by the innermost frames of our own code."""
        if not self.history:
            return []
        snap = torch.cuda.memory._snapshot()
        torch.cuda.memory._record_memory_history(enabled=None)
        groups = {}
        for dev_trace in snap.get("device_traces", []):
            for e in dev_trace:
                act = e.get("action")
                if act not in ("alloc", "segment_alloc"):
                    continue
                fr = [f for f in e.get("frames", []) if "/alloc/" in f.get("filename", "")]
                key = " <- ".join(f"{os.path.basename(f['filename'])}:{f['line']} {f['name']}" for f in fr[:frames]) or "(no frame in our code)"
                g = groups.setdefault((act, key), dict(action=act, site=key, count=0, bytes=0, max_bytes=0))
                g["count"] += 1
                g["bytes"] += int(e.get("size", 0))
                g["max_bytes"] = max(g["max_bytes"], int(e.get("size", 0)))
        return sorted(groups.values(), key=lambda g: (g["action"] != "segment_alloc", -g["bytes"]))

    def report(self):
        end = state("end")
        return dict(base=self.base, end=end, marks=self.marks, min_free=self.min_free[0], min_free_at=self.min_free[1],
                    peak_use_after_setup=self.base["cuda_free"] - self.min_free[0],
                    torch_reserved_peak=int(torch.cuda.memory_stats().get("reserved_bytes.all.peak", 0)))


def segments(ranges=()):
    """PyTorch's segments at this moment: per segment its size, allocated bytes, pool, and how many of its bytes lie in
    the given (ptr, nbytes) ranges (the challenged layout); blocks larger than 1 MiB listed by size."""
    out = []
    for sg in torch.cuda.memory_snapshot():
        a0, sz = sg["address"], sg["total_size"]
        inside = 0
        for p, n in ranges:
            lo, hi = max(a0, p), min(a0 + sz, p + n)
            inside += max(0, hi - lo)
        out.append(dict(address=a0, size=sz, allocated=sg["allocated_size"], type=sg.get("segment_type"),
                        pool=str(sg.get("segment_pool_id")), stream=sg.get("stream"), in_layout=inside,
                        blocks=[(b["size"], b["state"]) for b in sg["blocks"] if b["size"] >= (1 << 20)]))
    return out
