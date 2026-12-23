// Final targeted ablations:
//   1. k_copy_full_peak: 528 CTAs (4 CTAs/SM), 4x unrolled LDG.E.128 + STG.E.128 (true H100 NVL copy ceiling)
//   2. k_philox_init_only: measure exact us of Philox4x32-10 128 KiB ring init (256t and 512t)
//   3. k_t512_gemv_b1_amortized: fused B=1 GEMV with persistent ring across N_LAYERS=16 weight passes
//      (or 1-time Philox init amortized across 64 layers like Qwen3-32B!) -> isolates true per-byte decode overhead in GEMV!
//   4. k_t512_gemm_b8_opt: B=8 fused GEMM with bank-conflict-free padded X_smem (stride 2564) and lag=9 (sync every 2 blocks!)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

static constexpr uint32_t PHILOX_M0  = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1  = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0  = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1  = 0xBB67AE85u;
static constexpr uint32_t SRP_DOMAIN = 0x53525031u;
static constexpr uint32_t SRP_WEYL   = 0x9E3779B9u;

__device__ __forceinline__ uint64_t read_globaltimer() {
    uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(PHILOX_M0, c0), lo0 = PHILOX_M0 * c0;
        uint32_t hi1 = __umulhi(PHILOX_M1, c2), lo1 = PHILOX_M1 * c2;
        uint32_t nc0 = lop3_xor3(hi1, c1, k0), nc1 = lo1;
        uint32_t nc2 = lop3_xor3(hi0, c3, k1), nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += PHILOX_W0; k1 += PHILOX_W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__global__ void k_copy_full_peak(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                 size_t total_u4, uint64_t* __restrict__ times) {
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();
    size_t idx = (size_t)bid * 256ull + tid;
    size_t stride = (size_t)gridDim.x * 256ull;
    for (; idx + 3ull * stride < total_u4; idx += 4ull * stride) {
        uint4 v0 = src[idx], v1 = src[idx + stride], v2 = src[idx + 2ull * stride], v3 = src[idx + 3ull * stride];
        dst[idx] = v0; dst[idx + stride] = v1; dst[idx + 2ull * stride] = v2; dst[idx + 3ull * stride] = v3;
    }
    for (; idx < total_u4; idx += stride) dst[idx] = src[idx];
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

template <int THREADS>
__global__ __launch_bounds__(THREADS, 1)
void k_philox_init_only(uint32_t* __restrict__ sink, uint32_t k0, uint32_t k1, uint64_t* __restrict__ times) {
    constexpr uint32_t N_BLK4 = (THREADS == 256) ? 32u : 16u;
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[THREADS] = reinterpret_cast<uint4 (*)[THREADS]>(smem_u4);
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();
    #pragma unroll 4
    for (uint32_t q = 0; q < N_BLK4; ++q) R4[q][tid] = philox4x32_10(tid, q, bid, SRP_DOMAIN, k0, k1);
    __syncthreads();
    sink[bid * THREADS + tid] = R4[0][tid].x ^ R4[N_BLK4 - 1][tid].w;
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

__device__ __forceinline__ uint32_t tfunc_step(uint32_t r_old, uint32_t r_prev, uint32_t r_tap, uint32_t sc_odd) {
    uint32_t x = r_old + r_prev + r_tap;
    x = __funnelshift_r(x, x, 13);
    return x * (x + x + sc_odd) + r_old;
}

__device__ __forceinline__ float dot8_bf16(uint4 w_u4, uint4 x_u4, float acc) {
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_u4);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(wp[i]), xf = __bfloat1622float2(xp[i]);
        acc = fmaf(wf.x, xf.x, acc); acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

// Persistent multi-matrix B=1 GEMV (amortizes 128 KiB ring init across `n_reps` = 8 x 500 MiB = 4 GiB,
// modeling 1 persistent stream per SM across layers!) AND uses lag=9 (1 __syncthreads() per 2 blocks = 16 KiB!)
template <bool DECODE>
__global__ __launch_bounds__(512, 1)
void k_t512_gemv_b1_lag9(const uint4* __restrict__ W_stream, const uint4* __restrict__ X_bf16,
                         __nv_bfloat16* __restrict__ Y_bf16, uint32_t M, uint32_t K, uint32_t n_reps,
                         uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_all[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_all);
    uint4* X_smem = DECODE ? (smem_all + 16 * 512) : smem_all;

    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    const uint32_t K_u4 = K >> 3;
    const uint32_t K_tiles = K_u4 >> 5; // 20 (multiple of 4)
    for (uint32_t i = tid; i < K_u4; i += 512u) X_smem[i] = X_bf16[i];

    uint32_t tap_tid = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t tap_carry = 0, sc_acc = SRP_WEYL;
    uint4 prev4 = make_uint4(0,0,0,0);
    if constexpr (DECODE) {
        for (uint32_t q = 0; q < 16u; ++q) R4[q][tid] = philox4x32_10(tid, q, bid, SRP_DOMAIN, key0, key1);
        __syncthreads();
        prev4 = R4[15][tid];
        tap_carry = R4[13][tap_tid].w; // lag=9 -> block k-3's .w!
    } else {
        __syncthreads();
    }

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    uint32_t total_groups = M >> 4;
    uint32_t g_start = (uint32_t)(((uint64_t)bid * total_groups) / gridDim.x);
    uint32_t g_end   = (uint32_t)(((uint64_t)(bid + 1u) * total_groups) / gridDim.x);
    uint32_t k_srp = 0;

    for (uint32_t rep = 0; rep < n_reps; ++rep) {
        const uint4* w_ptr = W_stream + (size_t)(rep & 1u) * ((size_t)M * K / 8ull)
                             + (size_t)g_start * (size_t)K_tiles * 512ull + tid;
        for (uint32_t g = g_start; g < g_end; ++g) {
            float acc = 0.0f;
            for (uint32_t kt = 0; kt < K_tiles; kt += 4u) {
                uint4 ws[4] = {
                    w_ptr[(size_t)(kt + 0u) * 512ull], w_ptr[(size_t)(kt + 1u) * 512ull],
                    w_ptr[(size_t)(kt + 2u) * 512ull], w_ptr[(size_t)(kt + 3u) * 512ull]
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 x4 = X_smem[(kt + (uint32_t)j) * 32u + lane];
                    uint4 wp = ws[j];
                    if constexpr (DECODE) {
                        uint32_t o_cur  = (k_srp & 15u) << 9;
                        uint32_t o_half = ((k_srp ^ 8u) & 15u) << 9;
                        uint32_t o_tap  = ((k_srp - 2u) & 15u) << 9; // lag=9!
                        uint4 old4 = base_tid[o_cur], half4 = base_tid[o_half], tap4 = base_tap[o_tap];
                        uint32_t rp0 = __shfl_sync(0xffffffffu, prev4.x, prev_lane);
                        uint32_t rp1 = __shfl_sync(0xffffffffu, prev4.y, prev_lane);
                        uint32_t rp2 = __shfl_sync(0xffffffffu, prev4.z, prev_lane);
                        uint32_t rp3 = __shfl_sync(0xffffffffu, prev4.w, prev_lane);
                        uint32_t sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
                        uint32_t sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
                        uint32_t sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
                        uint32_t sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;
                        uint32_t nw0 = tfunc_step(old4.x, rp0, tap_carry, sc0);
                        uint32_t nw1 = tfunc_step(old4.y, rp1, tap4.x, sc1);
                        uint32_t nw2 = tfunc_step(old4.z, rp2, tap4.y, sc2);
                        uint32_t nw3 = tfunc_step(old4.w, rp3, tap4.z, sc3);
                        prev4 = make_uint4(nw0, nw1, nw2, nw3);
                        tap_carry = tap4.w;
                        base_tid[o_cur] = prev4;
                        wp.x = lop3_xor3(ws[j].x, nw0, half4.x);
                        wp.y = lop3_xor3(ws[j].y, nw1, half4.y);
                        wp.z = lop3_xor3(ws[j].z, nw2, half4.z);
                        wp.w = lop3_xor3(ws[j].w, nw3, half4.w);
                        ++k_srp;
                        if ((j & 1) == 1) __syncthreads(); // ONLY 1 sync per 2 blocks (8 steps = 16 KiB!)
                    }
                    acc = dot8_bf16(wp, x4, acc);
                }
            }
            w_ptr += (size_t)K_tiles * 512ull;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) Y_bf16[g * 16u + warp] = __float2bfloat16(acc);
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

extern "C" {
int launch_copy_full_peak(const void* src, void* dst, uint32_t n_ctas, size_t total_u4, void* times, cudaStream_t s) {
    k_copy_full_peak<<<n_ctas, 256, 0, s>>>((const uint4*)src, (uint4*)dst, total_u4, (uint64_t*)times);
    return (int)cudaGetLastError();
}
int launch_philox_init_only(void* sink, uint32_t n_ctas, int threads, uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    if (threads == 256) {
        cudaFuncSetAttribute((const void*)k_philox_init_only<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 128*1024);
        k_philox_init_only<256><<<n_ctas, 256, 128*1024, s>>>((uint32_t*)sink, k0, k1, (uint64_t*)times);
    } else {
        cudaFuncSetAttribute((const void*)k_philox_init_only<512>, cudaFuncAttributeMaxDynamicSharedMemorySize, 128*1024);
        k_philox_init_only<512><<<n_ctas, 512, 128*1024, s>>>((uint32_t*)sink, k0, k1, (uint64_t*)times);
    }
    return (int)cudaGetLastError();
}
int launch_t512_gemv_b1_lag9(const void* W2, const void* X, void* Y, uint32_t M, uint32_t K, uint32_t n_reps,
                             uint32_t n_ctas, int decode, uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    int xb = (int)(K * 2u);
    if (decode) {
        cudaFuncSetAttribute((const void*)k_t512_gemv_b1_lag9<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 128*1024 + xb);
        k_t512_gemv_b1_lag9<true><<<n_ctas, 512, 128*1024 + xb, s>>>((const uint4*)W2, (const uint4*)X, (__nv_bfloat16*)Y, M, K, n_reps, k0, k1, (uint64_t*)times);
    } else {
        cudaFuncSetAttribute((const void*)k_t512_gemv_b1_lag9<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, xb);
        k_t512_gemv_b1_lag9<false><<<n_ctas, 512, xb, s>>>((const uint4*)W2, (const uint4*)X, (__nv_bfloat16*)Y, M, K, n_reps, k0, k1, (uint64_t*)times);
    }
    return (int)cudaGetLastError();
}
}
