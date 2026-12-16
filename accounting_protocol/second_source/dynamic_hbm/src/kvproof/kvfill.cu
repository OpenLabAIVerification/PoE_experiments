// Specialization of keyed BLAKE3 XOF for an eight-byte little-endian
// block ID. Uses kvhash_core.h's G function and round permutation.
// See that file, docs/kvhash-APACHE-2.0.txt and docs/kvhash-ISC.txt.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define KVF_FN __device__ __forceinline__
#else
#define KVF_FN inline
#endif
#include "kvhash_core.h"

namespace kvfill {
using namespace kvhash;
constexpr U32 LAYERS = 36;
constexpr U32 OUTPUTS_PER_LAYER = 65536 / 64;
constexpr U32 OUTPUTS_PER_BLOCK = LAYERS * OUTPUTS_PER_LAYER;
constexpr U32 THREADS = 128;
constexpr U32 CTAS_PER_BLOCK = OUTPUTS_PER_BLOCK / THREADS;

// The message fits in one BLAKE3 compression. Every 64-byte XOF output
// starts with the same key and message, and its own output-block counter.
KVF_FN void expand(U64 id, U32 counter, const U32 *key, U32 out[16]) {
    U32 s[16] = {key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
                 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                 counter, 0, 8, CHUNK_START | CHUNK_END | ROOT | KEYED};
    U32 m[16] = {U32(id), U32(id >> 32)};
    constexpr int perm[] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        mix(s[0], s[4], s[8],  s[12], m[0],  m[1]);
        mix(s[1], s[5], s[9],  s[13], m[2],  m[3]);
        mix(s[2], s[6], s[10], s[14], m[4],  m[5]);
        mix(s[3], s[7], s[11], s[15], m[6],  m[7]);
        mix(s[0], s[5], s[10], s[15], m[8],  m[9]);
        mix(s[1], s[6], s[11], s[12], m[10], m[11]);
        mix(s[2], s[7], s[8],  s[13], m[12], m[13]);
        mix(s[3], s[4], s[9],  s[14], m[14], m[15]);
        U32 next[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) next[i] = m[perm[i]];
        #pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = next[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ key[i];
    }
}

#ifdef __CUDACC__
__global__ void __launch_bounds__(THREADS) fill(
        const U64 *bases, U64 capacity, const int64_t *blocks, const U32 *key,
        U32 *invalid) {
    const U64 id = U64(blocks[blockIdx.x / CTAS_PER_BLOCK]);
    const U32 part = blockIdx.x % CTAS_PER_BLOCK;
    if (id >= capacity) {
        if (part == 0 && threadIdx.x == 0) atomicExch(invalid, 1u);
        return;
    }
    const U32 ctr = part * THREADS + threadIdx.x;
    const U32 layer = ctr / OUTPUTS_PER_LAYER;
    const U32 local = ctr % OUTPUTS_PER_LAYER;
    U32 words[16];
    expand(id, ctr, key, words);
    uint4 *dst = reinterpret_cast<uint4 *>(bases[layer])
               + (id * OUTPUTS_PER_LAYER + local) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[j] = make_uint4(words[4*j], words[4*j+1], words[4*j+2], words[4*j+3]);
}
#endif
} // namespace kvfill

#ifdef __CUDACC__
extern "C" const char *kvfill_run(const uint64_t *bases, uint64_t capacity,
        const int64_t *blocks, uint32_t count, const uint32_t *key,
        uint32_t *invalid, cudaStream_t stream) {
    using namespace kvfill;
    fill<<<count * CTAS_PER_BLOCK, THREADS, 0, stream>>>(bases, capacity, blocks, key, invalid);
    auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
#else
// The CPU-only test compiles the same expansion function with a host compiler.
extern "C" void kvfill_test(uint64_t id, const uint32_t *key, uint32_t *out) {
    for (uint32_t j = 0; j < kvfill::OUTPUTS_PER_BLOCK; ++j)
        kvfill::expand(id, j, key, out + 16 * j);
}
#endif
