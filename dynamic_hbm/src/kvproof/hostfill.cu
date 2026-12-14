// Copy [physical block, layer, byte] from a mapped, pinned host allocation
// into the selected physical pages of 36 independent GPU layer allocations.
#include <cuda_runtime.h>
#include <stdint.h>

namespace hostfill {
using U32 = uint32_t;
using U64 = uint64_t;
constexpr U32 LAYERS = 36;
constexpr U32 VECTORS_PER_LAYER = 65536 / sizeof(uint4);
constexpr U32 THREADS = 256;
constexpr U32 VECTORS_PER_THREAD = 4;
constexpr U32 VECTORS_PER_CTA = THREADS * VECTORS_PER_THREAD;
constexpr U32 CTAS_PER_LAYER = VECTORS_PER_LAYER / VECTORS_PER_CTA;
constexpr U32 CTAS_PER_BLOCK = LAYERS * CTAS_PER_LAYER;
static_assert(VECTORS_PER_LAYER % VECTORS_PER_CTA == 0);

__global__ void __launch_bounds__(THREADS) copy_pages(
        const U64 *bases, U64 capacity, const int64_t *ids,
        const uint4 *corpus, U32 *invalid) {
    const U64 id = U64(ids[blockIdx.x / CTAS_PER_BLOCK]);
    const U32 part = blockIdx.x % CTAS_PER_BLOCK;
    // Negative signed indices compare out of bounds after the cast.
    if (id >= capacity) {
        if (part == 0 && threadIdx.x == 0) atomicExch(invalid, 1u);
        return;
    }
    const U32 layer = part / CTAS_PER_LAYER;
    const U32 index = (part % CTAS_PER_LAYER) * VECTORS_PER_CTA + threadIdx.x;
    const uint4 *src = corpus + (id * LAYERS + layer) * VECTORS_PER_LAYER + index;
    uint4 *dst = reinterpret_cast<uint4 *>(bases[layer]) + id * VECTORS_PER_LAYER + index;

    uint4 values[VECTORS_PER_THREAD];
    #pragma unroll
    for (U32 j = 0; j < VECTORS_PER_THREAD; ++j)
        values[j] = __ldcv(src + j * THREADS);
    #pragma unroll
    for (U32 j = 0; j < VECTORS_PER_THREAD; ++j)
        dst[j * THREADS] = values[j];
}
} // namespace hostfill

// CUDA can assign a different device-visible address to a host allocation.
extern "C" const char *hostfill_map(void *host, void **mapped) {
    cudaPointerAttributes attrs{};
    auto err = cudaPointerGetAttributes(&attrs, host);
    if (err != cudaSuccess) return cudaGetErrorString(err);
    if (attrs.type != cudaMemoryTypeHost)
        return "expected CUDA-pinned host memory";
    *mapped = attrs.devicePointer;
    if (*mapped == nullptr) {
        err = cudaHostGetDevicePointer(mapped, host, 0);
        if (err != cudaSuccess) return cudaGetErrorString(err);
    }
    if (!*mapped || reinterpret_cast<uintptr_t>(*mapped) % alignof(uint4))
        return "host mapping is missing or not 16-byte aligned";
    return nullptr;
}

extern "C" const char *hostfill_run(
        const uint64_t *bases, uint64_t capacity, const int64_t *ids,
        uint32_t count, const uint4 *mapped, uint32_t *invalid, cudaStream_t stream) {
    using namespace hostfill;
    copy_pages<<<count * CTAS_PER_BLOCK, THREADS, 0, stream>>>(
        bases, capacity, ids, mapped, invalid);
    auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
