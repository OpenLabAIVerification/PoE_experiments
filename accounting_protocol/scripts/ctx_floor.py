"""CUDA context + library footprint of the prover's software stack, without the 92 GB image: a light process that
loads the same libraries (torch 2.13 + CUDA 13.0, cuBLAS, the b3k / chal / chal_kb extensions) and runs the same
kernel types on small inputs (src/warmup.py, which the image's allocation-free setup also runs), with the forward
stand-in's real GEMM shapes on random weights of the real size.

  CUDA_MODULE_LOADING=EAGER|LAZY python ctx_floor.py OUT.json [--style prealloc|default] [--limits]
      [--stack-bytes N] [--heap-extra-mib N] [--no-gemm-sweep]

Context footprint = cuda_used - PyTorch reserved (cudaMemGetInfo; this process makes no cudaMalloc outside PyTorch;
pinned host memory is not device memory). Measured after every stage.
style prealloc (as prover.Image(prealloc=True)): eager cuBLAS on the current stream only, the largest step's graph
  (8,192 tokens, 64 layers) captured into a persistent pool, then later captures checked for new allocations.
style default (as the default image): cuBLAS on three streams, a small graph through torch.cuda.graph().
"""
import argparse
import json
import os
import sys
import time

t_start = time.time()
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import devmem  # noqa: E402
import rowmeta  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--style", default="prealloc", choices=["prealloc", "default"])
ap.add_argument("--limits", action="store_true", help="set stack / malloc heap / printf FIFO limits explicitly (devmem.FIXED_LIMITS)")
ap.add_argument("--stack-bytes", type=int, default=0, help="then set this stack size")
ap.add_argument("--heap-extra-mib", type=int, default=0, help="raise the device-malloc heap by this much (probe)")
ap.add_argument("--no-gemm-sweep", action="store_true")
ap.add_argument("--load-shard", action="store_true", help="first load one weight shard to the GPU (safetensors, as the image)")
a = ap.parse_args()

stages = []


def stage(name, **kw):
    s = devmem.state(name)
    s.update(kw)
    s["limits"] = devmem.get_limits()
    stages.append(s)
    print(f"{name:34s} outside PyTorch {s['nontorch'] / 2**20:9.2f} MiB  PyTorch reserved {s['torch_reserved'] / 2**20:8.2f} MiB  "
          f"cudaMalloc {s['device_allocs']:4d}  limits {s['limits']}" + (f"  {kw}" if kw else ""), flush=True)
    return s


torch.cuda.init()
x = torch.zeros(1, device="cuda")
stage("context")
if a.limits:
    devmem.set_fixed_limits()
    stage("limits set")
if a.stack_bytes:
    devmem.set_limit(devmem.CU_LIMIT_STACK_SIZE, a.stack_bytes)
    stage(f"stack {a.stack_bytes}")
if a.heap_extra_mib:
    cur = devmem.get_limits()["malloc_heap"]
    devmem.set_limit(devmem.CU_LIMIT_MALLOC_HEAP_SIZE, cur + (a.heap_extra_mib << 20))
    stage(f"heap +{a.heap_extra_mib} MiB")
if a.load_shard:
    import glob
    from safetensors import safe_open
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    import paths
    f = sorted(glob.glob(f"{paths.model_snapshot()}/*.safetensors"))[0]
    with safe_open(f, "pt", device="cuda") as sf:
        shard = [sf.get_tensor(k) for k in sf.keys()]
    torch.cuda.synchronize()
    stage("one weight shard loaded", info=dict(tensors=len(shard)))
    del shard
    torch.cuda.empty_cache()
import b3k  # noqa: E402
import chal  # noqa: E402
import chal_kb  # noqa: E402
import warmup  # noqa: E402
b3k.ext(); chal.ext(); chal_kb.ext()
torch.cuda.synchronize()
stage("extensions loaded")
lo, hi = torch.cuda.Stream.priority_range()
sA, sB = torch.cuda.Stream(priority=lo), torch.cuda.Stream(priority=hi)
cur = torch.cuda.current_stream()
eager_streams = (cur,) if a.style == "prealloc" else (cur, sA, sB)
a_ = torch.zeros(64, 64, dtype=torch.bfloat16, device="cuda")
for st in eager_streams:
    with torch.cuda.stream(st):
        torch.mm(a_, a_)
torch.cuda.synchronize()
del a_
stage(f"cuBLAS on {len(eager_streams)} stream(s)")
ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
info = warmup.kernels(ctl, () if a.style == "prealloc" else (sA, sB))
stage("custom + PyTorch kernels", info=info)
Wg = torch.randn(25600, 5120, dtype=torch.bfloat16, device="cuda")
Wd = torch.randn(5120, 25600, dtype=torch.bfloat16, device="cuda")
if not a.no_gemm_sweep:
    for st in eager_streams[:1] if a.style == "prealloc" else (cur, sA):
        info = warmup.gemms(Wg, Wd, st)
        stage("GEMM sweep (16..8192 rows)", info=info)
checks = []
if a.style == "prealloc":
    pool = torch.cuda.MemPool()
    keep = warmup.anchor(pool, ctl, sA)
    info = warmup.graph(Wg, Wd, ctl, sA, n=8192, layers=64, pool=pool, replay=False)
    s = stage("largest graph captured, deleted", info=info)
    floor = s["nontorch"]
    # later captures (as the harness's mid-step challenges): nothing new allocated?
    for n in (8192, 1036, 25, 5424):
        info = warmup.graph(Wg, Wd, ctl, sA, n=n, layers=64, pool=pool, replay=True)
        s2 = stage(f"graph of {n} tokens (replayed)", info=info)
        checks.append(dict(n=n, capture_cudamalloc=info["capture_cudamalloc"], nontorch_growth=s2["nontorch"] - floor))
else:
    info = warmup.graph(Wg, Wd, ctl, sA)
    stage("graph (16 tokens, 1 layer)", info=info)
del Wg, Wd
torch.cuda.empty_cache()
s = stage("end (weights freed)")
res = dict(module_loading=devmem.module_loading(), style=a.style, limits_set=a.limits, stack_bytes=a.stack_bytes,
           torch=torch.__version__, cuda=torch.version.cuda, context_floor=s["nontorch"], nvml_reserve=s["nvml_reserve"],
           nvml_total=s["nvml_total"], cuda_total=s["cuda_total"], reuse_checks=checks, stages=stages,
           seconds=round(time.time() - t_start, 1))
try:
    import pynvml
    res["driver"] = pynvml.nvmlSystemGetDriverVersion()
except Exception:
    pass
res["meta"] = rowmeta.meta(__file__, extra_files=rowmeta.src_files())
json.dump(res, open(a.out, "w"), indent=1, default=str)
print(f"context floor {res['context_floor'] / 2**20:.2f} MiB, NVML reserve {res['nvml_reserve'] / 2**20:.2f} MiB, "
      f"{res['seconds']} s; reuse checks {checks}")
