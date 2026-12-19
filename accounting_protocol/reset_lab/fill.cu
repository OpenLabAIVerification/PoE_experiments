// Compiled after the full BLAKE3 compression function from src/b3k.py and, for Sloth leaves, the exact S2-64
// arithmetic of incompressible_encodings/demo/decoder/kernels/s2w.cu (filler.py splices both in).
// The pool is [64, slots, 2048] bytes in the live worker's physical order.
// A slot's logical cell IDs (64-byte cells) are consecutive, including across layer boundaries.
// Methods (filler.py, METHODS): L = 0 is the plain keyed XOF; otherwise a block of T = 2^L cells is a butterfly of
// P passes of L stages of BLAKE3 nodes over leaves H(id), optionally with S2-64 applied to every leaf word.
// The 2-cell "tree" construction of the earlier attempt is gone: its warp reduced to one 32-byte root per 2 KiB.
constexpr u32 C = 2048, TAG = 0x4B56464C;
constexpr u32 FLAGS = F_KEYED | F_CHUNK_START | F_CHUNK_END | F_ROOT;
struct Seed { u32 k[8]; };
using Cell = u32[16];

__device__ __forceinline__ u64 physical(u32 index, u32 slots) {
    return ((u64)((index % C) >> 5) * slots + index / C) * 32 + index % 32;
}

__device__ __forceinline__ u32 logical(u32 line, u32 slots) {
    u32 row = line / 16;
    return row % slots * C + row / slots * 32 + line % 16 * 2;
}

__device__ __forceinline__ void put(uint4* p, const Cell& x, int n = 4) {
    #pragma unroll
    for (int j = 0; j < n; ++j)
        p[j] = make_uint4(x[4*j], x[4*j+1], x[4*j+2], x[4*j+3]);
}

__device__ __forceinline__ void page(Cell& x, const Seed& key, u64 p) {
    Cell m = {TAG, 0, (u32)(p >> 6), (u32)(p >> 38)};
    compress16(m, key.k, p % 64, 16, FLAGS, x);
}

__device__ __forceinline__ void leaf(Cell& x, const Seed& key, u32 id) {
    Cell m = {id};
    compress16(m, key.k, 0, 4, FLAGS, x);
}

// Leaves of the NC cells cell0 .. cell0+NC-1, in x of threads 0 .. NC-1. With S2-64 (SL), the block has 8 NC
// threads: threads < NC compute the leaves, then every thread applies y = sigma_inv(pi(sigma_inv(x))) to one
// little-endian 64-bit word (two roots, in series), through shared memory. Every thread of the block must call it.
template<bool SL, int NC>
__device__ __forceinline__ void start(Cell& x, const Seed& key, u32 cell0, u32 (*sh)[17]) {
    u32 t = threadIdx.x;
    if constexpr (!SL) {
        leaf(x, key, cell0 + t);
    } else {
        if (t < NC) {
            leaf(x, key, cell0 + t);
            #pragma unroll
            for (int w = 0; w < 16; ++w) sh[t][w] = x[w];
        }
        __syncthreads();
        u32 c = t / 8, w = t % 8;
        u64 v = ((u64)sh[c][2*w+1] << 32) | sh[c][2*w];
        v = sigma_inv_exact(pi_fwd(sigma_inv_exact(v)));
        sh[c][2*w] = (u32)v;
        sh[c][2*w+1] = (u32)(v >> 32);
        __syncthreads();
        if (t < NC) {
            #pragma unroll
            for (int w = 0; w < 16; ++w) x[w] = sh[t][w];
        }
    }
}

// Global stage s (0 .. P*L-1) of the cell `id`; the stage pairs cells that differ in bit s % L.
__device__ __forceinline__ void node(Cell& x, const Seed& key, u32 s, u32 id) {
    compress16(x, key.k, ((u64)(s+1) << 32) | id, 64, FLAGS, x);
}

// For pair (a,b) differing in bit d, exchange a.high with b.low, then hash.
// Every byte of the input stage is consumed once across the output stage.
__device__ __forceinline__ void exchange(Cell& x, u32 d) {
    bool hi = threadIdx.x & d;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        u32 y = __shfl_xor_sync(~0u, hi ? x[w] : x[w+8], d);
        if (hi) x[w] = y;
        else x[w+8] = y;
    }
}

// The same exchange for any d < B; d >= 32 goes through shared memory. d is uniform over the block.
template<int B>
__device__ __forceinline__ void exchange_any(Cell& x, u32 d, u32 (*buf)[B]) {
    u32 j = threadIdx.x;
    if (d < 32) {
        exchange(x, d);
    } else {
        bool hi = j & d;
        #pragma unroll
        for (int w = 0; w < 8; ++w)
            buf[w][j] = hi ? x[w] : x[w+8];
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            u32 y = buf[w][j ^ d];
            if (hi) x[w] = y;
            else x[w+8] = y;
        }
        __syncthreads();
    }
}

// B cells per block; with S2-64 leaves 8 B threads, of which threads < B go on (L <= 5: no barrier after the leaves).
template<int L, int P, bool SL, int B>
__global__ void fill(uint4* out, const u32* ids, u32 slots, Seed key, uint4* saved) {
    static_assert(!SL || L <= 5, "S2-64 leaves: one warp per butterfly");
    u32 j = threadIdx.x;
    u32 cell0 = ids[blockIdx.x / (C/B)] * C + (blockIdx.x % (C/B)) * B;
    Cell x;
    if constexpr (L == 0) {
        u64 p = physical(cell0 + j, slots);
        page(x, key, p);
        put(out + p * 4, x);
    } else {
        constexpr u32 T = 1u << L;
        __shared__ u32 buf[8][B];
        __shared__ u32 sh[SL ? B : 1][17];
        start<SL, B>(x, key, cell0, sh);
        if (j >= B) return;
        u32 id = cell0 + j;
        #pragma unroll 1
        for (u32 s = 0; s < P*L; ++s) {
            exchange_any<B>(x, 1u << (s % L), buf);
            node(x, key, s, id);
            // Optional experiment (one pass only): store the upper half before the last stage.
            if (P == 1 && saved && s == L-2 && (id & (T/2)))
                put(saved + ((u64)(id / T) * (T/2) + id % (T/2)) * 4, x);
        }
        put(out + physical(id, slots) * 4, x);
    }
}

__global__ void gather(uint4* out, const u32* lines, u32 n, const uint4* data) {
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j / 8 < n) out[j] = __ldcg(data + (u64)lines[j/8] * 8 + j % 8);
}

__global__ void direct(uint4* out, const u32* lines, u32 n, Seed key) {
    u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j / 2 >= n) return;
    Cell x;
    page(x, key, (u64)lines[j/2] * 2 + j % 2);
    put(out + j * 4, x);
}

// Reconstruct just the requested two cells. All passes but the last are computed in full (every cell of the last
// pass's first stage needs all of them); in the last pass, pack the surviving DAG nodes after each stage. The last
// pass's first stage needs both descendants of each pair. A saved half-stage (one pass only) cuts the recomputed
// subtree in half.
template<int L, int P, bool SL, bool Cached>
__global__ void sparse(uint4* out, const u32* lines, u32 slots, Seed key, const uint4* saved) {
    constexpr u32 T = 1u << L, B = Cached ? T/2 : T, O = (P-1) * L;
    static_assert(!Cached || P == 1, "saved half-stage: one pass only");
    static_assert(!SL || P == 1, "S2-64 leaves: one pass");
    __shared__ u32 buf[16][B];
    __shared__ u32 sh[SL ? B : 1][17];
    u32 k = blockIdx.x, j = threadIdx.x;
    u32 target = logical(lines[k], slots), base = target & ~(T-1);
    Cell x;
    // With S2-64 leaves the block has 8 B threads; threads >= B only take part in the barriers below.
    start<SL, B>(x, key, base, sh);
    #pragma unroll 1
    for (u32 s = 0; s < O; ++s) {
        exchange_any<B>(x, 1u << (s % L), (u32 (*)[B])buf);
        node(x, key, s, base + j);
    }
    // For B==16 the only active lanes are 0..15.
    constexpr u32 mask = B == 16 ? 0xffffu : ~0u;
    if (j < B) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            u32 y = __shfl_xor_sync(mask, (j & 1) ? x[w] : x[w+8], 1);
            if (j & 1) x[w] = y;
            else x[w+8] = y;
        }
        node(x, key, O, base + j);
    }
    #pragma unroll 1
    for (u32 s = 1; s < L - (int)Cached; ++s) {
        u32 count = B >> s;
        if (j < 2*count) {
            #pragma unroll
            for (int w = 0; w < 16; ++w) buf[w][j] = x[w];
        }
        __syncthreads();
        if (j < count) {
            u32 lo = (j/2)*4 + j%2, h = ((target >> s) & 1) * 8;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                x[w] = buf[w+h][lo];
                x[w+8] = buf[w+h][lo+2];
            }
            u32 id = base | ((j/2) << (s+1)) | (target & ((2u << s) - 2)) | j%2;
            node(x, key, O + s, id);
        }
        __syncthreads();
    }
    if (j < 2) {
        if constexpr (Cached) {
            u32 id = target + j;
            u64 pos = ((u64)(base / T) * (T/2) + id % (T/2)) * 16;   // 64-bit: past 2^32 words in a full pool
            u32 h = (id & (T/2)) ? 8 : 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                x[w] = x[w+h];
                x[w+8] = ((const u32*)saved)[pos+h+w];
            }
            node(x, key, L-1, id);
        }
        put(out + k * 8 + j * 4, x);
    }
}

template<int L, int P, bool SL>
void dispatch(int op, uint4* out, const u32* ids, u32 n, u32 slots,
              const Seed& key, uint4* aux, cudaStream_t stream) {
    // Cells per block; with S2-64 leaves, 8 threads per cell for the roots.
    constexpr int B = SL ? 32 : L > 8 ? (1 << L) : 256, W = SL ? 8 : 1;
    if (op == 0) {
        fill<L, P, SL, B><<<n * (C/B), B * W, 0, stream>>>(out, ids, slots, key, aux);
    } else if constexpr (L == 0) {
        direct<<<(2*n+255)/256, 256, 0, stream>>>(out, ids, n, key);
    } else {
        if (op == 1) sparse<L, P, SL, false><<<n, (1<<L) * W, 0, stream>>>(out, ids, slots, key, nullptr);
        else if constexpr (P == 1) sparse<L, 1, SL, true><<<n, (1<<(L-1)) * W, 0, stream>>>(out, ids, slots, key, aux);
    }
}

// method: 0 xof, 1 bf32, 2 bf128, 3 bf512, 4 sbf32, 5 sbf512, 6 s2bf32 (filler.py, METHODS).
// op: 0 fill the listed slots, 1 rebuild the listed lines from the seed, 2 the same from a saved half-stage,
// 3 gather the listed lines from a resident copy.
extern "C" int run(int op, int method, uint4* out, const u32* ids, u32 n, u32 slots,
                   const Seed* key, uint4* aux, cudaStream_t stream) {
    if (!n) return 0;
    if (op == 3) {
        gather<<<(8*n+255)/256, 256, 0, stream>>>(out, ids, n, aux);
    } else {
        if (op == 2 && (method == 0 || method == 4 || method == 5)) return -2;
        switch (method) {
#define CASE(m, l, p, sl) case m: dispatch<l, p, sl>(op, out, ids, n, slots, *key, aux, stream); break
            CASE(0, 0, 1, false); CASE(1, 5, 1, false); CASE(2, 7, 1, false); CASE(3, 9, 1, false);
            CASE(4, 5, 2, false); CASE(5, 9, 2, false); CASE(6, 5, 1, true);
#undef CASE
            default: return -1;
        }
    }
    return cudaGetLastError();
}
