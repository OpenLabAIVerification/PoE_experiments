// One cumulative count per CTA, for this 2x1x1 cluster of full-K tiles. A grant
// authorizes exactly one TMA stage and its matching MMA. A stop freezes the count,
// including any grants still in flight. Data readiness is CUTLASS's pipeline's job.
#pragma once
#include "pause_latch.cuh"

namespace tile_step {

__device__ __forceinline__ void publish(int* s, int rank, int token) {
  uint32_t dest;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(dest) : "r"(pause_lab::smem_addr(s + 3)), "r"(rank));
  asm volatile("st.relaxed.cluster.shared::cluster.s32 [%0], %1;"
               :: "r"(dest), "r"(token) : "memory");
}

// A late observer can skip counts. Even after a stop it must service steps
// [0, final_count). All observers get the same answer for a given step.
__device__ __forceinline__ bool allowed(int* s, int step) {
  for (;;) {
    int token;
    asm volatile("ld.relaxed.cluster.shared::cta.s32 %0, [%1];"
                 : "=r"(token) : "r"(pause_lab::smem_addr(s + 3)) : "memory");
    if (token > step) return true;
    if (token < 0) return ~token > step;
    __nanosleep(64);
  }
}

// Only the elected TMA issuer in each CTA calls this. The two CTAs multicast
// through the same pipeline stages, so only rank zero decides.
__device__ __forceinline__ bool decide(pause_lab::PauseArgs const& p, int* s, int rank, int step) {
  if (rank != 0) return allowed(s, step);
  bool stop = *reinterpret_cast<int const volatile*>(p.relay) != 0 ||
              (p.force_after >= 0 && step >= p.force_after);
  int token = stop ? ~step : step + 1;
  publish(s, 1, token);
  publish(s, 0, token);
  return !stop;
}

// progress[cta] is the original resume ABI, in whole output tiles. Preserve
// the pre-resume count in a separate area, including whether the CTA stopped.
__device__ __forceinline__ void finish(pause_lab::PauseArgs const& p, int* s,
                                       int cta, int resume, int issued) {
  p.progress[cta] = resume;
  p.progress[256 + cta] = resume == pause_lab::kDone ? issued : ~issued;
  asm volatile("st.volatile.shared.s32 [%0], %1;"
               :: "r"(pause_lab::smem_addr(s + 2)), "r"(1) : "memory");
}

}  // namespace tile_step
