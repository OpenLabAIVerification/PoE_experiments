"""What does an empty CUDA process cost on an idle experimental board?"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def measure(label):
    import pynvml as nv
    from cuda.bindings import driver as cu

    def driver(result):
        error, *rest = result
        if error != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(error)
        return rest[0] if len(rest) == 1 else rest

    nv.nvmlInit()
    driver(cu.cuInit(0))
    dev = driver(cu.cuDeviceGet(0))
    pci = driver(cu.cuDeviceGetPCIBusId(24, dev))
    handle = nv.nvmlDeviceGetHandleByPciBusId(pci.rstrip(b"\x00").decode())
    idx = nv.nvmlDeviceGetIndex(handle)
    total = driver(cu.cuDeviceTotalMem(dev))
    measured = []

    def snapshot(tag, context=True):
        if any(pid.pid != os.getpid() for pid in nv.nvmlDeviceGetComputeRunningProcesses(handle)):
            raise ValueError("device in use")
        m = nv.nvmlDeviceGetMemoryInfo(handle, version=nv.nvmlMemory_v2)
        row = dict(
            label=tag,
            nvml_used=m.used,
            nvml_free=m.free,
            nvml_reserved=m.reserved,
            nvml_total=m.total,
            cuda_total=total,
        )
        if context:
            free, n = driver(cu.cuMemGetInfo())
            if n != total:
                raise ValueError("capacity changed")
            row.update(cuda_free=free, cuda_used=total - free)
        measured.append(row)

    snapshot("device", False)
    if label == "driver":
        ctx = driver(cu.cuDevicePrimaryCtxRetain(dev))
        driver(cu.cuCtxSetCurrent(ctx))
        snapshot("context")
        buf = driver(cu.cuMemAlloc(1))
        snapshot("one_byte")
        driver(cu.cuMemFree(buf))
        driver(cu.cuCtxSynchronize())
        snapshot("released")
        driver(cu.cuDevicePrimaryCtxRelease(dev))
    else:
        import torch

        torch.cuda.init()
        torch.cuda.synchronize()
        snapshot("torch")
        a = torch.ones((16, 5120), device="cuda", dtype=torch.bfloat16)
        b = a @ a.T
        torch.cuda.synchronize()
        snapshot("matmul")
        del a, b
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        snapshot("released")
    return dict(board=idx, profile=label, observations=measured)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--single", choices=("driver", "torch"))
    p.add_argument("--out", type=Path)
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()
    if a.single:
        print(json.dumps(measure(a.single)))
    else:
        if not a.out or a.out.exists() or a.n < 1:
            p.error("positive replicate count and new output path required")
        d = []
        for _ in range(a.n):
            for name in ("driver", "torch"):
                cmd = [sys.executable, __file__, "--single", name]
                row = json.loads(subprocess.check_output(cmd))
                print(row["board"], name, [r.get("cuda_used") for r in row["observations"]])
                d.append(row)
        a.out.write_text(json.dumps(d, indent=2) + "\n")
