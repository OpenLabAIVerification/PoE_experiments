// The stop decision of the interruptible GEMM (pause_lab/igemm.cu): one decision per tile iteration, made by the
// mainloop producer of the cluster's first CTA and published to every CTA of the cluster through shared memory, so
// that every warp of the cluster stops before the same iteration (or none does).
//
// Shared words per CTA: s[0] = the last iteration decided (kDone once a stop was decided), s[1] = the iteration the
// CTA stops before (kDone: no stop). The producer decides iteration `it` before it issues any load of that tile;
// consumers wait for the decision of their iteration before they wait for its data, so a stopped tile is never
// waited for. Tiles before the stop run to completion; the CTA saves its stop iteration in progress[cta].
//
// The request word is in host memory (the live demo's pinned control word). The deciding producers do not read it:
// one read over PCIe per cluster and tile, all clusters at once, stalled the producers (measured: about twice the
// pingpong GEMM's time; pause_lab/igemm_test.py bench, int0 against int0dev). Instead the idle scheduler warp of CTA 0
// polls the host word and copies a request into a device word (relay), which the producers read.
#pragma once
#include <cstdint>

namespace pause_lab {

constexpr int kDone = 0x7fffffff;

struct PauseArgs {
  int const* flag = nullptr;   // nonzero: stop at the next tile boundary (host-mapped or device word, read volatile)
  int* progress = nullptr;     // per CTA: the first iteration not computed; kDone when the CTA has no tile left
  int mode = 0;                // 1 interruptible from iteration 0; 2 interruptible from progress; 3 from progress, no stop
  int sleep_ns = 0;            // waits for a decision sleep this long between reads (0: tight spin)
  int* relay = nullptr;        // device word the producers read; CTA 0 copies a request from *flag into it
                               // (nullptr: the producers read *flag themselves)
};

__device__ __forceinline__ uint32_t smem_addr(void const* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int ld_shared_volatile(uint32_t a) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

__device__ __forceinline__ void st_shared_cluster(uint32_t local, uint32_t rank, int v) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(rank));
  asm volatile("st.shared::cluster.s32 [%0], %1;" ::"r"(remote), "r"(v) : "memory");
}

__device__ __forceinline__ void fence_cluster() { asm volatile("fence.acq_rel.cluster;" ::: "memory"); }

// At kernel start, by one thread of each CTA, before the kernel's first cluster barrier. s[2]: the mainloop producer
// has left its loop (ends the relay's polling). CTA 0 clears the relay word: a sequence (mode 1, gate, mode 3) leaves
// it clear, as mode 3 runs after the gate's release.
__device__ __forceinline__ void latch_init(int* s, int start_iter, PauseArgs const& p, int cta) {
  s[0] = start_iter - 1;
  s[1] = kDone;
  s[2] = 0;
  if (cta == 0 && p.relay != nullptr && p.mode != 0) *reinterpret_cast<int volatile*>(p.relay) = 0;
  fence_cluster();
}
// CTA 0's idle scheduler warp (lane 0), modes 1 and 2: poll the host request word until the mainloop producer has
// left its loop; copy a request into the relay word.
__device__ __forceinline__ void relay_poll(PauseArgs const& p, int* s, int cta, int lane) {
  if ((p.mode != 1 && p.mode != 2) || p.relay == nullptr || cta != 0 || lane != 0) return;
  uint32_t a2 = smem_addr(&s[2]);
  while (ld_shared_volatile(a2) == 0) {
    int v = *reinterpret_cast<int const volatile*>(p.flag);
    if (v != 0) {
      *reinterpret_cast<int volatile*>(p.relay) = v;
      __threadfence();
      return;
    }
    __nanosleep(500);
  }
}

// The cluster's first CTA's mainloop producer warp (all lanes), at the top of iteration `it`; the other CTAs'
// producer warps wait for it. Returns true: stop before tile `it`.
template <int ClusterSize>
__device__ __forceinline__ bool latch_decide(PauseArgs const& p, int it, int* s, int lane, uint32_t rank) {
  if (p.mode != 1 && p.mode != 2) return false;
  uint32_t a0 = smem_addr(&s[0]), a1 = smem_addr(&s[1]);
  if (rank == 0) {
    if (lane == 0) {
      if (*reinterpret_cast<int const volatile*>(p.relay != nullptr ? p.relay : p.flag) != 0) {
        for (uint32_t r = 0; r < ClusterSize; ++r) st_shared_cluster(a1, r, it);
        fence_cluster();
        for (uint32_t r = 0; r < ClusterSize; ++r) st_shared_cluster(a0, r, kDone);
      } else {
        for (uint32_t r = 0; r < ClusterSize; ++r) st_shared_cluster(a0, r, it);
      }
    }
  } else if (lane == 0) {
    while (ld_shared_volatile(a0) < it) {
      if (p.sleep_ns) __nanosleep(32);
    }
  }
  __syncwarp();
  fence_cluster();
  return ld_shared_volatile(a1) <= it;
}

// Consumer warp groups (and the epilogue load warp): wait for the decision of iteration `it`; true: stop.
// In the pingpong kernel the waiting consumer waits here for most of the other consumer's tile; with sleep_ns > 0 it
// reads the word once per sleep instead of in a tight loop that competes with the computing warp group for issue
// slots and shared memory (pause_lab/igemm_test.py bench measures both).
__device__ __forceinline__ bool latch_wait(PauseArgs const& p, int it, int* s) {
  if (p.mode != 1 && p.mode != 2) return false;
  uint32_t a0 = smem_addr(&s[0]), a1 = smem_addr(&s[1]);
  while (ld_shared_volatile(a0) < it) {
    if (p.sleep_ns) __nanosleep(p.sleep_ns);
  }
  fence_cluster();
  return ld_shared_volatile(a1) <= it;
}

__device__ __forceinline__ int latch_start(PauseArgs const& p, int cta) {
  return (p.mode == 2 || p.mode == 3) ? p.progress[cta] : 0;
}

__device__ __forceinline__ int cta_linear() {
  return int(blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y);
}

// After the producer's loop (lane 0): the CTA's resume point; the end of the relay's polling.
__device__ __forceinline__ void latch_save(PauseArgs const& p, int* s, int cta) {
  if (p.mode == 0) return;
  p.progress[cta] = ld_shared_volatile(smem_addr(&s[1]));
  asm volatile("st.volatile.shared.s32 [%0], %1;" ::"r"(smem_addr(&s[2])), "r"(1) : "memory");
}

}  // namespace pause_lab
