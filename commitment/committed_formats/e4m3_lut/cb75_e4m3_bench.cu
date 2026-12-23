#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nvml.h>

// 1. Standalone cb75 -> E4M3 HBM unpack pass (for drop-in prefill with unchanged cuBLAS FP8!)
// Lane-banked 32x256 uint8 LUT in SMEM (8 KiB -> 0 bank conflicts!) or 1-byte per bank (sT[code*32 + lane] -> 8 KiB)
// Actually even simpler: uint32_t sT[256][32] = 32 KiB, 100% bank-conflict-free!
__global__ void cb75_to_e4m3_hbm(const uint4* __restrict__ in_u4, uint4* __restrict__ out_u4,
                                const uint8_t* __restrict__ lut256, size_t n_u4) {
    __shared__ uint32_t sT[256][32];
    for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {
        sT[i >> 5][i & 31] = (uint32_t)lut256[i >> 5];
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 w = in_u4[i];
        uint32_t words[4] = {w.x, w.y, w.z, w.w};
        uint32_t out_w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t v = words[k];
            uint32_t b0 = sT[v & 255][lane];
            uint32_t b1 = sT[(v >> 8) & 255][lane];
            uint32_t b2 = sT[(v >> 16) & 255][lane];
            uint32_t b3 = sT[v >> 24][lane];
            out_w[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        out_u4[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

// 2. Read-only fused cb75 -> E4M3 streaming + LUT (lower bound for fused FP8 GEMV/WGMMA!)
__global__ void cb75_to_e4m3_ro(const uint4* __restrict__ in_u4, uint32_t* __restrict__ sink,
                                const uint8_t* __restrict__ lut256, size_t n_u4) {
    __shared__ uint32_t sT[256][32];
    for (int i = threadIdx.x; i < 256 * 32; i += blockDim.x) {
        sT[i >> 5][i & 31] = (uint32_t)lut256[i >> 5];
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 w = in_u4[i];
        uint32_t words[4] = {w.x, w.y, w.z, w.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t v = words[k];
            uint32_t b0 = sT[v & 255][lane];
            uint32_t b1 = sT[(v >> 8) & 255][lane];
            uint32_t b2 = sT[(v >> 16) & 255][lane];
            uint32_t b3 = sT[v >> 24][lane];
            acc ^= (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    if (acc == 0x12345678u) sink[idx & 1023] = acc;
}

// 3. Fused cb75 -> E4M3 + native FP8 Tensor Core mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32
//    Compare identical plain FP8 mma.sync.m16n8k32 vs cb75->E4M3 LUT mma.sync.m16n8k32 at M=64, 256 on gate_up [51200, 5120]!
//    Each CTA (8 warps = 256 threads) owns 8x16 = 128 output rows N, M_TILE = 64 tokens (8 n-tiles of 8), K step = 64 (2x k=32).
template<bool USE_LUT, int NT>
__global__ void fp8_mma_gemm(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X,
                             __nv_bfloat16* __restrict__ Y, const uint8_t* __restrict__ lut256,
                             int M, int N, int K) {
    // sT: 32 KiB bank-conflict-free LUT (only loaded if USE_LUT)
    // sX: NT*8 x 64 bytes = 4 KiB (for NT=8, M=64)
    __shared__ uint32_t sT[256][32];
    __shared__ uint8_t  sX[NT * 8][64];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if constexpr (USE_LUT) {
        for (int i = tid; i < 256 * 32; i += blockDim.x)
            sT[i >> 5][i & 31] = (uint32_t)lut256[i >> 5];
    }
    __syncthreads();

    int row_base = blockIdx.x * 128 + warp * 16;
    int m_base   = blockIdx.y * (NT * 8);
    if (row_base >= N) return;

    float d[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f;

    int g = lane >> 2, t = lane & 3; // m16n8k32 layout: row0=g, row1=g+8, k0=t*4..t*4+3, k1=t*4+16..t*4+19
    for (int k0 = 0; k0 < K; k0 += 64) {
        // Load sX [NT*8, 64] coalesced (uint4 = 16B -> 4 threads per row)
        int x_total_u4 = (NT * 8) * 4;
        for (int i = tid; i < x_total_u4; i += blockDim.x) {
            int mr = i >> 2, kc = (i & 3) << 4;
            uint4 xv = (m_base + mr < M) ? *reinterpret_cast<const uint4*>(X + (size_t)(m_base + mr) * K + k0 + kc)
                                         : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&sX[mr][kc]) = xv;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            // Load 4 uint32 of A (weights: 16 rows x 32 cols = 16 B per lane)
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(W + (size_t)(row_base + g)     * K + k0 + ks + t * 4);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(W + (size_t)(row_base + g + 8) * K + k0 + ks + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(W + (size_t)(row_base + g)     * K + k0 + ks + t * 4 + 16);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(W + (size_t)(row_base + g + 8) * K + k0 + ks + t * 4 + 16);
            if constexpr (USE_LUT) {
                auto map4 = [&](uint32_t v) -> uint32_t {
                    return sT[v & 255][lane] | (sT[(v >> 8) & 255][lane] << 8)
                         | (sT[(v >> 16) & 255][lane] << 16) | (sT[v >> 24][lane] << 24);
                };
                a0 = map4(a0); a1 = map4(a1); a2 = map4(a2); a3 = map4(a3);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                // B operand: 8 cols (tokens nt*8+g) x 32 k -> b0 = k0..15, b1 = k16..31
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[nt * 8 + g][ks + t * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[nt * 8 + g][ks + t * 4 + 16]);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }
    // Store Y [M, N]
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int c0 = m_base + nt * 8 + t * 2;
        if (c0 + 1 < M) {
            Y[(size_t)c0 * N + row_base + g]     = __float2bfloat16(d[nt][0]);
            Y[(size_t)(c0+1) * N + row_base + g] = __float2bfloat16(d[nt][1]);
            Y[(size_t)c0 * N + row_base + g + 8]     = __float2bfloat16(d[nt][2]);
            Y[(size_t)(c0+1) * N + row_base + g + 8] = __float2bfloat16(d[nt][3]);
        }
    }
}

nvmlDevice_t nvdev;

template<typename F>
void bench_cap(const char* name, F fn, double bytes_logical, double dur_s = 1.5) {
    for (int i = 0; i < 6; ++i) fn();
    cudaDeviceSynchronize();
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (true) {
        fn();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if ((t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec)*1e-9 >= 0.5) break;
    }
    cudaDeviceSynchronize();
    unsigned long long e0 = 0, e1 = 0;
    nvmlDeviceGetTotalEnergyConsumption(nvdev, &e0);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int n = 0;
    while (true) {
        fn(); n++;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if ((t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec)*1e-9 >= dur_s) break;
    }
    cudaDeviceSynchronize();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    nvmlDeviceGetTotalEnergyConsumption(nvdev, &e1);
    unsigned int clk = 0; nvmlDeviceGetClockInfo(nvdev, NVML_CLOCK_SM, &clk);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec)*1e-9;
    double ms = dt * 1e3 / n;
    double pwr = (double)(e1 - e0) / (dt * 1000.0);
    double gbps = (bytes_logical / (ms * 1e-3)) / 1e9;
    double pj_b = (pwr / (gbps * 1e9)) * 1e12;
    printf("%-28s | %6.3f ms | %5.0f GB/s | %5.1f W @ %4u MHz | %5.1f pJ/B\n",
           name, ms, gbps, pwr, clk, pj_b);
}

int main() {
    nvmlInit();
    nvmlDeviceGetHandleByIndex(0, &nvdev);

    // 3 cold copies of gate_up [51200, 5120] = 262.144 MB each (786 MB > 15x L2)
    int N = 51200, K = 5120;
    size_t sz = (size_t)N * K;
    uint8_t *W[3], *Out, *lut; uint32_t *sink;
    for (int i = 0; i < 3; ++i) { cudaMalloc(&W[i], sz); cudaMemset(W[i], 0x3C + i, sz); }
    cudaMalloc(&Out, sz); cudaMalloc(&lut, 256); cudaMalloc(&sink, 4096);
    uint8_t h_lut[256]; for (int i = 0; i < 256; ++i) h_lut[i] = (uint8_t)(0x38 + (i & 7));
    cudaMemcpy(lut, h_lut, 256, cudaMemcpyHostToDevice);

    printf("=== 1. Streaming cb75 -> E4M3 LUT (400 W NVL Cap, gate_up 262 MB, 3 cold copies) ===\n");
    int idx = 0;
    bench_cap("cb75->E4M3 read-only LUT", [&](){
        cb75_to_e4m3_ro<<<132*4, 256>>>((uint4*)W[idx++%3], sink, lut, sz/16);
    }, (double)sz);
    bench_cap("cb75->E4M3 HBM unpack pass", [&](){
        cb75_to_e4m3_hbm<<<132*4, 256>>>((uint4*)W[idx++%3], (uint4*)Out, lut, sz/16);
    }, (double)sz);

    printf("\n=== 2. Fused Plain FP8 vs cb75->E4M3 FP8 mma.sync.m16n8k32 (400 W Cap, gate_up [51200,5120]) ===\n");
    uint8_t *X; __nv_bfloat16 *Y;
    cudaMalloc(&X, (size_t)256 * K); cudaMemset(X, 0x38, (size_t)256 * K);
    cudaMalloc(&Y, (size_t)256 * N * 2);

    // M=64 (NT=8, grid=(400, 1))
    bench_cap("M=64  Plain FP8 m16n8k32", [&](){
        fp8_mma_gemm<false, 8><<<dim3(N/128, 1), 256>>>(W[idx++%3], X, Y, lut, 64, N, K);
    }, (double)sz);
    bench_cap("M=64  cb75->E4M3 m16n8k32", [&](){
        fp8_mma_gemm<true, 8><<<dim3(N/128, 1), 256>>>(W[idx++%3], X, Y, lut, 64, N, K);
    }, (double)sz);

    // M=256 (NT=8, grid=(400, 4))
    bench_cap("M=256 Plain FP8 m16n8k32", [&](){
        fp8_mma_gemm<false, 8><<<dim3(N/128, 4), 256>>>(W[idx++%3], X, Y, lut, 256, N, K);
    }, (double)sz);
    bench_cap("M=256 cb75->E4M3 m16n8k32", [&](){
        fp8_mma_gemm<true, 8><<<dim3(N/128, 4), 256>>>(W[idx++%3], X, Y, lut, 256, N, K);
    }, (double)sz);
    return 0;
}
