// Adapted from NaciCankaya/hardware_rounding_error_zkp_poc@1da0205,
// poc/b3gpu.py (Apache-2.0). Changes include the strided KV gather,
// a portable compression function, and a different tree reduction.
// BLAKE3 round order and permutation follow Pearl Research Labs
// (ISC, copyright 2025-2026 Pearl Research Labs, 2015-2016 The Decred
// developers). See docs/kvhash-APACHE-2.0.txt and docs/kvhash-ISC.txt.
#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define KV_INLINE __device__ __forceinline__
#else
#define KV_INLINE inline
#endif

namespace kvhash {
using U16 = uint16_t;
using U32 = uint32_t;
using U64 = uint64_t;

constexpr U32 CHUNK_START = 1, CHUNK_END = 2, PARENT = 4, ROOT = 8, KEYED = 16;
constexpr U32 CHUNKS_PER_TOKEN = 36 * 4;
constexpr U32 LEAVES = 128;
constexpr U32 PARENTS = 512;

KV_INLINE U32 rotate(U32 x, int n) {
    return (x >> n) | (x << (32 - n));
}

KV_INLINE void mix(U32 &a, U32 &b, U32 &c, U32 &d, U32 x, U32 y) {
    a += b + x;
    d = rotate(d ^ a, 16);
    c += d;
    b = rotate(b ^ c, 12);
    a += b + y;
    d = rotate(d ^ a, 8);
    c += d;
    b = rotate(b ^ c, 7);
}

// Every chunk is full, so every compression consumes exactly 64 bytes.
// The caller limits the chunk count to 32 bits.
KV_INLINE void compress(U32 m[16], U32 cv[8], U32 counter, U32 flags) {
    U32 s[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                 counter, 0, 64, flags | KEYED};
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
    for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

KV_INLINE void join(const U32 *left, const U32 *right, const U32 *key,
                    U32 *out, bool root) {
    U32 m[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m[j] = left[j];
        m[j + 8] = right[j];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = key[j];
    compress(m, out, 0, PARENT | (root ? ROOT : 0));
}

template <bool Vectorized>
KV_INLINE void read_block(const U16 *base, U64 head, U64 dim, int block, U32 *m) {
    const U16 *p = base + (block / 4) * head + (block % 4) * 32 * dim;
#ifdef __CUDACC__
    if constexpr (Vectorized) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 v = reinterpret_cast<const uint4 *>(p)[i];
            m[4*i] = v.x;
            m[4*i + 1] = v.y;
            m[4*i + 2] = v.z;
            m[4*i + 3] = v.w;
        }
    } else
#endif
    {
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            m[i] = U32(p[(2*i) * dim]) | (U32(p[(2*i + 1) * dim]) << 16);
    }
}

// Each token has 144 chunks, four per layer (K[0:4], K[4:8],
// V[0:4], V[4:8]). The table contains one pointer followed by five
// element strides per layer. The caller checks slot before any pointer math.
template <bool Vectorized>
KV_INLINE void leaf(const U64 *views, U64 slot, U32 c, const U32 *key, U32 *cv) {
    const U64 *v = views + 6 * ((c % CHUNKS_PER_TOKEN) / 4);
    const U16 *p = reinterpret_cast<const U16 *>(v[0])
                 + (slot / 16) * v[1] + (slot % 16) * v[2]
                 + ((c / 2) % 2) * v[3] + (c % 2) * 4 * v[4];
    const U64 head = v[4], dim = Vectorized ? 1 : v[5];
    #pragma unroll
    for (int j = 0; j < 8; ++j) cv[j] = key[j];
    U32 a[16], b[16];
    read_block<Vectorized>(p, head, dim, 0, a);
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        read_block<Vectorized>(p, head, dim, 2*i + 1, b);
        compress(a, cv, c, i == 0 ? CHUNK_START : 0);
        if (i < 7) read_block<Vectorized>(p, head, dim, 2*i + 2, a);
        compress(b, cv, c, i == 7 ? CHUNK_END : 0);
    }
}
} // namespace kvhash
#undef KV_INLINE
