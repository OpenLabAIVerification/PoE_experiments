// Synthetic connector experiment. Pull a whole group directly from mapped
// pinned memory. A separate existing live gate kernel follows on this stream.
#include <cstdint>
#include <cuda_runtime.h>

constexpr int Layers = 64, Bytes = 2048, Rows = 16, Tile = Rows * Bytes;
constexpr int Threads = 128, MaxBlocks = 8;
struct Block {
    const uint8_t* src;
    unsigned src_pitch;
    unsigned dst_slot;
};
struct Group { Block blocks[MaxBlocks]; };

template<int Stripes>
__global__ void pull(uint8_t* __restrict__ dst, size_t pitch, const __grid_constant__ Group group) {
    // Each CTA handles one contiguous stripe of one 32 KiB layer block.
    constexpr int Vectors = Tile / Stripes / sizeof(uint4);
    static_assert(Vectors % Threads == 0);
    const int block = blockIdx.x / (Layers * Stripes);
    const int layer = blockIdx.x / Stripes % Layers;
    const int off = (blockIdx.x % Stripes) * (Tile / Stripes);
    const Block b = group.blocks[block];
    const auto* src = reinterpret_cast<const uint4*>(b.src + size_t(layer) * b.src_pitch + off);
    auto* out = reinterpret_cast<uint4*>(dst + size_t(layer) * pitch + b.dst_slot * Bytes + off);
    #pragma unroll
    for (int i = threadIdx.x; i < Vectors; i += Threads)
        out[i] = src[i];
}

extern "C" int mapped(void* host, void** device) {
    return cudaHostGetDevicePointer(device, host, 0);
}

extern "C" int bus_id(char* out, int len) {
    int dev;
    auto rc = cudaGetDevice(&dev);
    return rc == cudaSuccess ? cudaDeviceGetPCIBusId(out, len, dev) : rc;
}

// The demo has at most two incoming requests per step. Their independent
// host tensors have different layer strides. Each destination is a vector
// of consecutive whole slots, validated before the group is launched.
extern "C" int launch(uint8_t* dst, size_t pitch, const uint8_t* first, int n0,
                      const uint8_t* second, int n1, const int64_t* slots,
                      int start, int rows, int stripes, cudaStream_t stream) {
    if (!dst || !first || !slots || (n1 && !second) || n0 <= 0 || n1 < 0 ||
        n0 % Rows || n1 % Rows || start < 0 || start % Rows || rows <= 0 ||
        rows > Rows * MaxBlocks || rows % Rows || start + rows > n0 + n1)
        return -1;
    Group group{};
    int n = rows / Rows;
    for (int j = 0; j < n; ++j) {
        const int row = start + j * Rows;
        const int64_t slot = slots[row];
        if (slot < Rows || slot % Rows || size_t(slot + Rows) * Bytes > pitch)
            return -2;
        for (int k = 1; k < Rows; ++k)
            if (slots[row + k] != slot + k) return -3;
        const auto* src = row < n0 ? first + row * Bytes : second + (row - n0) * Bytes;
        group.blocks[j] = Block{src, unsigned(row < n0 ? n0 : n1) * Bytes, unsigned(slot)};
    }
    const int tiles = n * Layers * stripes;
    switch (stripes) {
        case 1: pull<1><<<tiles, Threads, 0, stream>>>(dst, pitch, group); break;
        case 2: pull<2><<<tiles, Threads, 0, stream>>>(dst, pitch, group); break;
        case 4: pull<4><<<tiles, Threads, 0, stream>>>(dst, pitch, group); break;
        case 8: pull<8><<<tiles, Threads, 0, stream>>>(dst, pitch, group); break;
        default: return -4;
    }
    return cudaGetLastError();
}
