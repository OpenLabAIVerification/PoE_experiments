// Accounting Protocol v3 — Standalone UVA pause gate & commit gate CUDA kernels.
#include <cuda_runtime.h>
#include <stdint.h>

typedef uint32_t u32;
#define RSP_COMMIT_PARK_V3 0x80000000u

// Only rsp3_wait writes this hint. The mapped request still authorizes a
// park, and only its owner on the host can release one.
__device__ __forceinline__ u32 waiting(const u32* armed) {
  u32 v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(armed) : "memory");
  return v;
}

__global__ void __launch_bounds__(32) gate_v3_kernel(volatile u32* ctl, u32 id, const u32* armed) {
  if (threadIdx.x == 0 && (!armed || waiting(armed)) && ctl[0]) {
    ctl[1] = id + 1u;
    __threadfence_system();
    while (ctl[0]) __nanosleep(2000);
    ctl[1] = 0u;
    __threadfence_system();
  }
}

__global__ void __launch_bounds__(32) commit_gate_v3_kernel(volatile u32* ctl, u32 step) {
  if (threadIdx.x == 0) {
    if (ctl[0]) {
      ctl[1] = RSP_COMMIT_PARK_V3;
      __threadfence_system();
      while (ctl[0]) __nanosleep(2000);
      ctl[1] = 0u;
      __threadfence_system();
    }
    ctl[2] = step;
    __threadfence_system();
  }
}

extern "C" int launch_gate_v3(void* ctl, u32 id, const u32* armed, cudaStream_t stream) {
  gate_v3_kernel<<<1, 32, 0, stream>>>((volatile u32*)ctl, id, armed);
  return (int)cudaGetLastError();
}

extern "C" int launch_commit_gate_v3(void* ctl, u32 step, cudaStream_t stream) {
  commit_gate_v3_kernel<<<1, 32, 0, stream>>>((volatile u32*)ctl, step);
  return (int)cudaGetLastError();
}
