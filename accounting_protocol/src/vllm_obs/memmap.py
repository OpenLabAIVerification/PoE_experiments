"""The classes of HBM in a live vLLM engine, by tensor (new for the accounting study).

Layout checks: tensor storages do not overlap (sorted intervals) and do not move or change size after setup.
Classification: the blocks of PyTorch's allocator segments, as scripts/vllm_memory.py's startup_report sorts them
(KV, weights, other, reserved free), with the CUDA graph pool (segments of private pools) and a caller's own tensors
as classes of their own, closed against cudaMemGetInfo's total (and NVML's for the board).

Classes of the CUDA-visible total (they sum to it; the check is that PyTorch's segments sum to its reserved bytes):
  weights        allocator blocks that hold the model's parameters and buffers (global pool)
  kv             blocks of the KV cache storage
  tracer         blocks of the caller's own tensors (the tracing run's ledger and buffers)
  other_torch    every other allocated block of the global pool
  reserved_free  free blocks of the global pool (PyTorch holds them, nothing uses them)
  graph_pool     all segments of private pools (CUDA graphs' memory, allocated and free)
  outside_torch  used memory PyTorch did not allocate (CUDA context, libraries, NCCL, cuBLAS workspaces, ...)
  free           cudaMemGetInfo's free memory
The board's total adds NVML's reserve (board total minus CUDA-visible total).
"""
import torch


def storage_ranges(tensors):
    """Sorted, deduplicated (start, end) of the storages behind tensors."""
    out = set()
    for t in tensors:
        s = t.untyped_storage()
        out.add((s.data_ptr(), s.data_ptr() + s.nbytes()))
    return sorted(out)


def check_disjoint(groups):
    """groups: {name: [(start, end), ...]}. Raises if two ranges of different or the same groups overlap."""
    iv = sorted((a, b, g) for g, rs in groups.items() for a, b in rs)
    for (a0, b0, g0), (a1, b1, g1) in zip(iv, iv[1:]):
        if b0 > a1:
            raise ValueError(f"overlap between {g0} and {g1}")
    return {g: sum(b - a for a, b in rs) for g, rs in groups.items()}


class Layout:
    """The storages of the weights and the KV cache at setup; check() raises if any moved or changed size."""

    def __init__(self, weights, kv):
        self.storages = [(t.untyped_storage(), t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                         for t in list(weights) + list(kv)]
        self.sizes = check_disjoint({"weights": storage_ranges(weights), "kv": storage_ranges(kv)})

    def check(self):
        if any(s.data_ptr() != p or s.nbytes() != n for s, p, n in self.storages):
            raise ValueError("storage reallocated")


def _within(ranges, a):
    lo, hi = 0, len(ranges)
    while lo < hi:                       # last range starting at or before a
        mid = (lo + hi) // 2
        if ranges[mid][0] <= a:
            lo = mid + 1
        else:
            hi = mid
    return lo > 0 and a < ranges[lo - 1][1]


def classify(runner, extra=(), nvml_handle=None):
    """HBM classes now. runner: vLLM's model runner (its model and kv_caches, if they exist yet); extra: the caller's
    own tensors. Returns bytes per class, the closing check and the raw counters."""
    torch.cuda.synchronize()
    model = getattr(runner, "model", None)
    wts = [] if model is None else list(model.parameters()) + list(model.buffers())
    wr = storage_ranges([t for t in wts if t.is_cuda])
    kr = storage_ranges([t for t in (getattr(runner, "kv_caches", None) or []) if t is not None])
    xr = storage_ranges(extra)
    check_disjoint({"weights": wr, "kv": kr, "tracer": xr})
    c = dict(weights=0, kv=0, tracer=0, other_torch=0, reserved_free=0, graph_pool=0, graph_pool_allocated=0)
    segs = seg_bytes = 0
    for sgm in torch.cuda.memory_snapshot():
        segs += 1
        seg_bytes += sgm["total_size"]
        if tuple(sgm.get("segment_pool_id", (0, 0))) != (0, 0):
            c["graph_pool"] += sgm["total_size"]
            c["graph_pool_allocated"] += sgm["allocated_size"]
            continue
        for blk in sgm["blocks"]:
            a = blk["address"]
            if blk["state"] != "active_allocated":
                c["reserved_free"] += blk["size"]
            elif _within(kr, a):
                c["kv"] += blk["size"]
            elif _within(wr, a):
                c["weights"] += blk["size"]
            elif _within(xr, a):
                c["tracer"] += blk["size"]
            else:
                c["other_torch"] += blk["size"]
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    c["outside_torch"] = total - free - reserved
    c["free"] = free
    parts = ("weights", "kv", "tracer", "other_torch", "reserved_free", "graph_pool", "outside_torch", "free")
    out = dict(classes=c, cuda_total=total, torch_reserved=reserved, torch_allocated=torch.cuda.memory_allocated(),
               segments=segs, closes=seg_bytes == reserved and sum(c[k] for k in parts) == total,
               param_bytes=sum(t.numel() * t.element_size() for t in (model.parameters() if model is not None else [])),
               kv_storage_bytes=sum(b - a for a, b in kr), tracer_storage_bytes=sum(b - a for a, b in xr))
    if nvml_handle is not None:
        import pynvml
        m = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle, version=pynvml.nvmlMemory_v2)
        out.update(nvml_total=m.total, nvml_reserved=m.reserved, nvml_used=m.used, nvml_free=m.free,
                   board_reserve=m.total - total)
    if not out["closes"]:
        raise ValueError(f"allocator segments {seg_bytes} != reserved {reserved}, or classes {c} do not sum to {total}")
    return out
