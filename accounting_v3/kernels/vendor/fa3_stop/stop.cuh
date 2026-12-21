// Device-side interrupt for one wave of SM90 paged prefill.
// A token grants a prefix of K/V steps to ALL warps. On denial its
// complement freezes the prefix. Consumers can lag by multiple steps.
#pragma once
#include <cuda_runtime.h>

namespace fa3stop {
constexpr int MAX_TILES = 128;
enum { DONE=MAX_TILES, RELAY, TIMEOUT, WORDS };
struct Args {
    int const* mapped;
    int* work;
    int blocks_m, mask, force;
};

__device__ __forceinline__ int read_token(int const& token) {
    int v;
    asm volatile("ld.relaxed.cta.shared.s32 %0, [%1];"
                 : "=r"(v) : "r"((unsigned)__cvta_generic_to_shared(&token)) : "memory");
    return v;
}

__device__ __forceinline__ void publish(int& token, int v) {
    asm volatile("st.relaxed.cta.shared.s32 [%0], %1;"
                 :: "r"((unsigned)__cvta_generic_to_shared(&token)), "r"(v) : "memory");
}

__device__ __forceinline__ int gpu_load(int const* p) {
    int v;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long timer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Only the relay polls the mapped word. No other CTA depends on it
// being scheduled, even when the GPU is busy. DONE counts producers.
__device__ __forceinline__ void relay(Args const& s) {
    auto t = timer();
    while (gpu_load(s.work + DONE) < 8 * s.blocks_m) {
        int flag;
        asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(flag) : "l"(s.mapped) : "memory");
        if (flag) {
            asm volatile("st.relaxed.gpu.global.s32 [%0], %1;"
                         :: "l"(s.work + RELAY), "r"(1) : "memory");
            return;
        }
        if (timer() - t > 2000000000ull) {
            s.work[TIMEOUT] = 1;
            return;
        }
    }
}

// The per-step policy uses the existing descending key index directly.
// A nonnegative token grants down to that index inclusive. A negative
// one freezes the lowest approved key index in complemented form.
__device__ __forceinline__ bool key_granted(int const& token, int key) {
    for (;;) {
        int const bound = read_token(token);
        if (bound < 0) return key >= ~bound;
        if (key >= bound) return true;
    }
}

__device__ __forceinline__ bool producer_key(Args const& s, int& token, int next, int key) {
    if (threadIdx.x == 0) {
        bool const stop = gpu_load(s.work + RELAY) || (s.force > 0 && next >= s.force);
        publish(token, stop ? ~(key + 1) : key);
    }
    __syncwarp();
    return key_granted(token, key);
}

__device__ __forceinline__ bool allowed(int const& token, int next) {
    for (;;) {
        int const n = read_token(token);
        if (n > next) return true;
        if (n < 0) return ~n > next;
    }
}

__device__ __forceinline__ bool producer(Args const& s, int& token, int next, int mask) {
    if (next & mask) return true;
    if (threadIdx.x == 0) {
        bool const stop = gpu_load(s.work + RELAY) || (s.force > 0 && next >= s.force);
        publish(token, stop ? ~next : next + 1 + mask);
    }
    __syncwarp();
    return allowed(token, next);
}

__device__ __forceinline__ bool consumer(int const& token, int next, int mask) {
    return (next & mask) || allowed(token, next);
}
} // namespace fa3stop
