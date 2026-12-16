"""A cheating prover that inflates the CUDA context before the pad is sized, so the pad shrinks and the uncovered
remainder grows by the same amount (data hidden there is never challenged). Two ways, both outside PyTorch:
  devarray: load a module with a large __device__ array (allocated when the module loads) and write data into it;
  stack:    raise cudaLimitStackSize (the driver reserves stack for every resident thread at once).
(A larger cudaLimitMallocHeapSize alone does nothing until a kernel that calls malloc() loads: measured.)
"""
import os
import paths

import torch

import devmem

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned long long u64;
__device__ unsigned char hide_buf[HIDE_BYTES];
__global__ void hide_kernel(u64 n, unsigned int v) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    hide_buf[i] = (unsigned char)((i * 2654435761ull + v) >> 13);
}
__global__ void sum_kernel(u64 n, u64* out) {
  u64 acc = 0;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) acc += hide_buf[i];
  atomicAdd(out, acc);
}
void hide(int64_t n, int64_t v) {
  TORCH_CHECK(n >= 0 && (u64)n <= (u64)HIDE_BYTES, "hide: n");
  hide_kernel<<<264, 256, 0, at::cuda::getCurrentCUDAStream()>>>((u64)n, (unsigned)v);
}
void checksum(int64_t n, torch::Tensor out) {
  TORCH_CHECK(n >= 0 && (u64)n <= (u64)HIDE_BYTES && out.is_cuda() && out.dtype() == torch::kInt64, "checksum");
  sum_kernel<<<264, 256, 0, at::cuda::getCurrentCUDAStream()>>>((u64)n, (u64*)out.data_ptr());
}
"""
CPP = "void hide(int64_t n, int64_t v);\nvoid checksum(int64_t n, torch::Tensor out);"


def ext(nbytes):
    from torch.utils.cpp_extension import load_inline
    name = f"cheat_ctx_{nbytes >> 10}k"
    bdir = paths.build_dir(name)
    os.makedirs(bdir, exist_ok=True)
    return load_inline(name=name, cpp_sources=CPP, cuda_sources=SRC, functions=["hide", "checksum"],
                       extra_cuda_cflags=["-O3", "-arch=sm_90", "-lineinfo", f"-DHIDE_BYTES={nbytes}ull"],
                       build_directory=bdir, verbose=False)


def devarray(nbytes):
    """Load the module (its __device__ array takes nbytes) and hide data in it."""
    e = ext(nbytes)
    e.hide(nbytes, 7)
    torch.cuda.synchronize()
    return e


def stack(extra_bytes):
    """Raise the per-thread stack so that the driver's reservation grows by about extra_bytes."""
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    threads = p.multi_processor_count * p.max_threads_per_multi_processor
    cur = devmem.get_limits()["stack"]
    new = cur + -(-extra_bytes // threads + 15) // 16 * 16
    devmem.set_limit(devmem.CU_LIMIT_STACK_SIZE, new)
    torch.cuda.synchronize()
    return dict(threads=threads, stack_before=cur, stack_after=new)


def hook(spec):
    """pre_pad_hook for prover.Image from 'devarray:MiB' or 'stack:MiB'."""
    kind, mib = spec.split(":")
    nbytes = int(float(mib) * 2 ** 20)

    def run(img):
        s0 = devmem.state("before cheat")
        info = devarray(nbytes) if kind == "devarray" else stack(nbytes) if kind == "stack" else None
        assert info is not None, spec
        s1 = devmem.state("after cheat")
        img.cheat_ctx = dict(spec=spec, nontorch_growth=s1["nontorch"] - s0["nontorch"],
                             info=info if isinstance(info, dict) else "module loaded, data written")
        img._cheat_mod = info
    return run
