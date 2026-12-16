// See kvhash_core.h for source provenance and licenses.
#include <cuda_runtime.h>
#include "kvhash_core.h"

namespace kvhash {

// A token row contains nine 16-chunk groups. Decompose each row into
// maximal aligned power-of-two intervals of groups. A pattern spans eight
// rows (72 groups). Each nonzero entry is (output rank << 4) | group count
// at the start of the corresponding interval, in ascending group order.
// For example, the first two rows split as [8,1] and [1,2,4,2].
// The same pattern works for the last, partial set of eight rows.
static_assert(LEAVES == 128 && CHUNKS_PER_TOKEN == 144);
__device__ __constant__ uint16_t ROW_NODES[72] = {
      8,   0,   0,   0,   0,   0,   0,   0,  17,
     33,  50,   0,  68,   0,   0,   0,  82,   0,
     98,   0, 116,   0,   0,   0, 130,   0, 145,
    161, 180,   0,   0,   0, 196,   0,   0,   0,
    212,   0,   0,   0, 228,   0,   0,   0, 241,
    257, 274,   0, 292,   0,   0,   0, 306,   0,
    322,   0, 340,   0,   0,   0, 354,   0, 369,
    385, 408,   0,   0,   0,   0,   0,   0,   0,
};

__device__ __forceinline__ void save_node(
        U32 *index, U32 chunk, U32 size, const U32 *cv) {
    U32 group = chunk / 16;
    U32 entry = ROW_NODES[group % 72];
    if ((entry & 15u) == size / 16) {
        U64 rank = U64(group / 72) * 26 + (entry >> 4);
        #pragma unroll
        for (int j = 0; j < 8; ++j) index[8 * rank + j] = cv[j];
    }
}

// In-place, left-balanced BLAKE3 reduction. At each level an unpaired
// rightmost node survives unchanged. All but the last group are complete
// powers of two. The root flag is set once, in the final group.
template <bool Indexed = false>
__device__ __forceinline__ void reduce(U32 *tree, U32 count, const U32 *key,
                                        U32 *out, bool top, U32 *index = nullptr) {
    const U32 t = threadIdx.x;
    for (U32 stride = 1; stride < count; stride *= 2) {
        __syncthreads();
        U32 pos = t * 2 * stride;
        if (pos + stride < count) {
            U32 cv[8];
            join(tree + pos * 9, tree + (pos + stride) * 9, key, cv,
                 top && 2 * stride >= count);
            if constexpr (Indexed) {
                if (stride >= 8 && pos + 2 * stride <= count)
                    save_node(index, blockIdx.x * LEAVES + pos, 2 * stride, cv);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) tree[pos * 9 + j] = cv[j];
        }
    }
    // Thread zero computed the final pair, or supplied the only node.
    if (!t) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = tree[j];
    }
}

template <bool Vectorized, bool Indexed>
__global__ void __launch_bounds__(LEAVES) gather(
        const U64 *views, U64 capacity, const int64_t *slots, U32 chunks,
        const U32 *key, U32 *groups, U32 *invalid, U32 *index) {
    __shared__ U32 tree[LEAVES * 9];
    const U32 base = blockIdx.x * LEAVES;
    const U32 c = base + threadIdx.x;
    if (c < chunks) {
        // Casting negative slot values to unsigned rejects them too.
        const U64 slot = U64(slots[c / CHUNKS_PER_TOKEN]);
        U32 cv[8] = {};
        if (slot < capacity)
            leaf<Vectorized>(views, slot, c, key, cv);
        else if (c % CHUNKS_PER_TOKEN == 0)
            atomicExch(invalid, 1u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) tree[threadIdx.x * 9 + j] = cv[j];
    }
    reduce<Indexed>(tree, min(LEAVES, chunks - base), key,
                    groups + U64(blockIdx.x) * 8, false, index);
}

__global__ void __launch_bounds__(PARENTS) merge(
        const U32 *in, U32 n, const U32 *key, U32 *out) {
    __shared__ U32 tree[PARENTS * 9];
    const U32 base = blockIdx.x * PARENTS;
    const U32 pos = base + threadIdx.x;
    if (pos < n) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tree[threadIdx.x * 9 + j] = in[U64(pos) * 8 + j];
    }
    reduce(tree, min(PARENTS, n - base), key, out + U64(blockIdx.x) * 8, gridDim.x == 1);
}
} // namespace kvhash

// Host ABI. All buffers are supplied by torch. No driver-owned allocations,
// synchronization, or copies of KV outside the selected rows.
extern "C" const char *kvhash_run(
        const uint64_t *views, uint64_t capacity, const int64_t *slots,
        uint32_t tokens, const uint32_t *key, uint32_t *scratch,
        uint32_t *out, uint32_t *invalid, cudaStream_t stream, int vectorized, int indexed) {
    using namespace kvhash;
    const U32 chunks = tokens * CHUNKS_PER_TOKEN;
    // At least 144 leaves for nonempty input, hence more than one group.
    U32 n = 1 + (chunks - 1) / LEAVES;
    auto collect = indexed ? (vectorized ? gather<true,true> : gather<false,true>)
                           : (vectorized ? gather<true,false> : gather<false,false>);
    collect<<<n, LEAVES, 0, stream>>>(views, capacity, slots, chunks, key,
                                     scratch, invalid, indexed ? out + 8 : nullptr);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return cudaGetErrorString(err);
    U32 *next = scratch + U64(n) * 8;
    while (n > 1) {
        const U32 groups = 1 + (n - 1) / PARENTS;
        const U32 threads = groups > 1 ? PARENTS : ((n + 31) / 32) * 32;
        merge<<<groups, threads, 0, stream>>>(scratch, n, key, groups == 1 ? out : next);
        err = cudaGetLastError();
        if (err != cudaSuccess) return cudaGetErrorString(err);
        U32 *swap = scratch;
        scratch = next;
        next = swap;
        n = groups;
    }
    return nullptr;
}
