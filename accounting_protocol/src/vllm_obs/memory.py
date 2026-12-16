"""Reconcile user capacity at a cut. Unsampled peaks and driver contents stay unknown.

No device index and no model path in the info (the study's rows do not record which GPU; the revision is a
constant). `initialization(classify=...)` also calls classify(runner) at every exit and stores its result under
"classes" (the HBM classes by tensor, src/vllm_obs/memmap.py); `at_load(runner)` runs right after load_model's exit
sample (the weight digests of the loaded model).
"""

import time
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

import pynvml as nv
import torch

from .runner import REVISION, WEIGHT_BYTES


class Meter:
    def __init__(self):
        nv.nvmlInit()
        self.start = time.perf_counter_ns()
        props = torch.cuda.get_device_properties(0)
        self.handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid))
        self.info = dict(
            device=props.name,
            torch=str(torch.__version__),
            vllm=version("vllm"),
            cuda=torch.version.cuda,
            driver=nv.nvmlSystemGetDriverVersion(),
            power_cap_w=nv.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000,
            model_revision=REVISION,
        )
        self.series = []

    def sample(self, label, *, sync=True, detail=False, **data):
        if sync:
            torch.cuda.synchronize()
        free, capacity = torch.cuda.mem_get_info()
        s = torch.cuda.memory_stats()
        count = nv.nvmlDeviceGetMemoryInfo(self.handle, version=nv.nvmlMemory_v2)
        reserved = torch.cuda.memory_reserved()
        active = s.get("active_bytes.all.current", 0)
        allocated = torch.cuda.memory_allocated()
        requested = s.get("requested_bytes.all.current", 0)
        d = dict(
            label=label,
            t_ns=time.perf_counter_ns() - self.start,
            capacity=capacity,
            nvml_total=count.total,
            nvml_reserved=count.reserved,
            nvml_used=count.used,
            nvml_free=count.free,
            driver_or_other=capacity - free - reserved,
            free=free,
            reserved=reserved,
            active=active,
            allocated=allocated,
            requested=requested,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            peak_requested=s.get("requested_bytes.all.peak", 0),
            inactive_split=s.get("inactive_split_bytes.all.current", 0),
            allocations=s.get("allocation.all.current", 0),
            **data,
        )
        if detail:
            alloc = Counter()
            for seg in torch.cuda.memory_snapshot():
                if seg["device"] != 0:
                    continue
                tag = "global" if tuple(seg["segment_pool_id"]) == (0, 0) else "private"
                alloc[f"{tag}_segments"] += 1
                alloc[f"{tag}_reserved"] += seg["total_size"]
                alloc[f"{tag}_requested"] += seg["requested_size"]
                for b in seg["blocks"]:
                    alloc[tag + "_" + b["state"]] += b["size"]
                    if b["state"] == "inactive":
                        alloc[tag + "_largest_inactive"] = max(
                            alloc[tag + "_largest_inactive"], b["size"]
                        )
            d["pools"] = dict(alloc)
        self.series.append(d)
        return d

    @contextmanager
    def initialization(self, classify=None, at_load=None):
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        def instrument(name, fn):
            @wraps(fn)
            def call(runner, *a, **kw):
                self.sample(name + "_enter", detail=True)
                torch.cuda.reset_peak_memory_stats()
                ret = fn(runner, *a, **kw)
                d = self.sample(name + "_exit", detail=True)
                if name == "load_model":
                    n = sum(t.nbytes for t in runner.get_model().parameters())
                    if n != WEIGHT_BYTES:
                        raise ValueError(f"unexpected model size {n}")
                    d["weights"] = n
                if classify is not None:
                    d["classes"] = classify(runner)
                if name == "load_model" and at_load is not None:
                    at_load(runner)                     # after the sample: e.g. weight digests of the loaded model
                return ret

            return call

        old = {}
        try:
            for name in ("load_model", "profile_run", "initialize_kv_cache", "capture_model"):
                old[name] = getattr(GPUModelRunner, name)
                setattr(GPUModelRunner, name, instrument(name, old[name]))
            yield
        finally:
            for name, fn in old.items():
                setattr(GPUModelRunner, name, fn)
