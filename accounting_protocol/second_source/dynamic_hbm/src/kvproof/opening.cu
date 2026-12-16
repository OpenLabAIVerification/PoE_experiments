// Export one non-root CV per 16 BLAKE3 chunks on the replay path.
// See kvhash_core.h for provenance and license references.
#include <cuda_runtime.h>
#include "kvhash_core.h"

namespace kvhash {
__global__ void export_groups(const U64 *views, U64 capacity,
        const int64_t *slots, U32 total_chunks, const U32 *key,
        U32 *output, U32 *invalid) {
    constexpr U32 threads = 128;
    __shared__ U32 tree[threads][9];
    const U32 t = threadIdx.x;
    const U32 c = blockIdx.x * threads + t;
    const bool active = c < total_chunks;
    if (active) {
        const U64 slot = U64(slots[c / CHUNKS_PER_TOKEN]);
        U32 cv[8] = {};
        if (slot < capacity)
            leaf<true>(views,slot,c,key,cv);
        else
            atomicExch(invalid,1u);
        #pragma unroll
        for (int j=0; j<8; ++j) tree[t][j] = cv[j];
    }
    // Every group is full because 16 divides 144.
    #pragma unroll
    for (U32 s=1; s<16; s*=2) {
        __syncthreads();
        if (active && t%(s*2)==0) {
            U32 cv[8];
            join(tree[t],tree[t+s],key,cv,false);
            #pragma unroll
            for (int j=0; j<8; ++j) tree[t][j]=cv[j];
        }
    }
    if (active && t%16==0) {
        #pragma unroll
        for (int j=0; j<8; ++j) output[U64(c/16)*8+j] = tree[t][j];
    }
}
} // namespace kvhash

extern "C" const char *groups_cuda(const uint64_t *views, uint64_t capacity,
        const int64_t *slots, uint32_t rows, const uint32_t *key,
        uint32_t *out, uint32_t *invalid, cudaStream_t stream) {
    uint32_t chunks = rows * kvhash::CHUNKS_PER_TOKEN;
    kvhash::export_groups<<<1+(chunks-1)/128,128,0,stream>>>(
        views,capacity,slots,chunks,key,out,invalid);
    auto error = cudaGetLastError();
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
