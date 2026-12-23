#include "oftm_bcf_common.cuh"
#include <cooperative_groups.h>
#include <stdio.h>

namespace cg = cooperative_groups;

// ============================================================================
// HONEST OFTM-BCF CUDA KERNELS (sm_90a, H100 NVL, ZERO SMEM BANK CONFLICTS!)
//
// Chunked involutive permutations Pi_r^2 = I (C = 4 or C = 8 elements/chunk):
//   - chunk_pairs: uint32_t[D, (L/C)/2] packing a | (b << 16), interleaved by bank class!
//   - C=4: preserves chunk_idx % 16 -> 0 conflicts for LDS.64 (16b), LDS.128 (half2), LDS.128 (FP32)
//   - C=8: preserves chunk_idx % 8  -> 0 conflicts for LDS.128 (16b)
// ============================================================================

// Helper: Zero-bank-conflict chunk swap in SMEM for 16-bit buffer (C=4 -> uint2, C=8 -> uint4)
template <int C_CHUNK, int T_TOK, int THREADS>
static __device__ __forceinline__ void smem_swap_chunks_16b(
    void* smem_base, const uint32_t* __restrict__ pairs_r, int L, int tid)
{
    const int n_pairs = (L / C_CHUNK) >> 1;
    if constexpr (C_CHUNK == 4) {
        // 4 x 16b = 8 bytes = uint2 (LDS.64 / STS.64, 0 bank conflicts via chunk_idx % 16!)
        uint2* base = reinterpret_cast<uint2*>(smem_base);
        const int stride_u2 = L >> 2;
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                uint2* sp = base + t * stride_u2;
                uint2 va = sp[a];
                uint2 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
    } else {
        // C_CHUNK == 8: 8 x 16b = 16 bytes = uint4 (LDS.128 / STS.128, 0 bank conflicts via chunk_idx % 8!)
        uint4* base = reinterpret_cast<uint4*>(smem_base);
        const int stride_u4 = L >> 3;
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                uint4* sp = base + t * stride_u4;
                uint4 va = sp[a];
                uint4 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
    }
}

// Helper: Zero-bank-conflict chunk swap in SMEM for 32-bit buffer (half2 or float)
// C=4 -> 16 bytes = uint4 (LDS.128, 0 conflicts!); C=8 -> 2 x uint4
template <int C_CHUNK, int N_VEC, int THREADS>
static __device__ __forceinline__ void smem_swap_chunks_32b(
    void* smem_base, const uint32_t* __restrict__ pairs_r, int L, int tid)
{
    const int n_pairs = (L / C_CHUNK) >> 1;
    uint4* base = reinterpret_cast<uint4*>(smem_base);
    const int stride_u4 = L >> 2; // 4 x 32b per uint4
    if constexpr (C_CHUNK == 4) {
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_VEC; ++g) {
                uint4* sp = base + g * stride_u4;
                uint4 va = sp[a];
                uint4 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
    } else {
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a2 = (ab & 0xFFFFu) << 1;
            uint32_t b2 = (ab >> 16) << 1;
            #pragma unroll
            for (int g = 0; g < N_VEC; ++g) {
                uint4* sp = base + g * stride_u4;
                uint4 va0 = sp[a2],     vb0 = sp[b2];
                uint4 va1 = sp[a2 + 1], vb1 = sp[b2 + 1];
                sp[a2]     = vb0; sp[b2]     = va0;
                sp[a2 + 1] = vb1; sp[b2 + 1] = va1;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1. oftm_bcf_qt_bf16: BF16 SMEM + FP32-acc LDS.128 H_256 + BCF chunk swaps
// ----------------------------------------------------------------------------
template <int C_CHUNK, int T_TOK, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) oftm_bcf_qt_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const uint32_t* __restrict__ chunk_pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ __nv_bfloat16 smem_bf16[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok0 = blockIdx.x * T_TOK;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;

    #pragma unroll
    for (int t = 0; t < T_TOK; ++t) {
        if (tok0 + t < M) {
            const __nv_bfloat16* src = X + (size_t)(tok0 + t) * L;
            __nv_bfloat16* dst = smem_bf16 + t * L;
            for (int i = tid; i < (L >> 3); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        }
    }
    __syncthreads();

    for (int r = D - 1; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                warp_h256_vec128_16b_f32acc<__nv_bfloat16, true, false>(smem_bf16 + t * L + base, lane, sb);
            }
        }
        __syncthreads();

        smem_swap_chunks_16b<C_CHUNK, T_TOK, THREADS>(smem_bf16, pairs_r, L, tid);
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < T_TOK; ++t) {
        if (tok0 + t < M) {
            __nv_bfloat16* dst = Y + (size_t)(tok0 + t) * L;
            const __nv_bfloat16* src = smem_bf16 + t * L;
            for (int i = tid; i < (L >> 3); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. oftm_bcf_qt_fp16_h2: Interleaved half2 SIMD SMEM + LDS.128 H_256 + LDS.128 swaps!
// ----------------------------------------------------------------------------
template <int C_CHUNK, int N_H2, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) oftm_bcf_qt_fp16_h2_kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    const uint32_t* __restrict__ chunk_pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ __half2 smem_h2[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok_base = blockIdx.x * (2 * N_H2);
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;

    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int t0 = tok_base + 2 * g;
        int t1 = t0 + 1;
        bool has0 = (t0 < M), has1 = (t1 < M);
        const __half* s0 = has0 ? (X + (size_t)t0 * L) : nullptr;
        const __half* s1 = has1 ? (X + (size_t)t1 * L) : nullptr;
        __half2* dst = smem_h2 + g * L;
        for (int i = tid; i < (L >> 3); i += THREADS) {
            uint4 v0 = has0 ? reinterpret_cast<const uint4*>(s0)[i] : make_uint4(0, 0, 0, 0);
            uint4 v1 = has1 ? reinterpret_cast<const uint4*>(s1)[i] : make_uint4(0, 0, 0, 0);
            const __half* p0 = reinterpret_cast<const __half*>(&v0);
            const __half* p1 = reinterpret_cast<const __half*>(&v1);
            uint4 o0, o1;
            __half2* q0 = reinterpret_cast<__half2*>(&o0);
            __half2* q1 = reinterpret_cast<__half2*>(&o1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                q0[k] = __halves2half2(p0[k],     p1[k]);
                q1[k] = __halves2half2(p0[k + 4], p1[k + 4]);
            }
            reinterpret_cast<uint4*>(dst)[2 * i]     = o0;
            reinterpret_cast<uint4*>(dst)[2 * i + 1] = o1;
        }
    }
    __syncthreads();

    for (int r = D - 1; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                warp_h256_vec128_h2<true, false>(smem_h2 + g * L + base, lane, sb);
            }
        }
        __syncthreads();

        smem_swap_chunks_32b<C_CHUNK, N_H2, THREADS>(smem_h2, pairs_r, L, tid);
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int t0 = tok_base + 2 * g;
        int t1 = t0 + 1;
        bool has0 = (t0 < M), has1 = (t1 < M);
        __half* d0 = has0 ? (Y + (size_t)t0 * L) : nullptr;
        __half* d1 = has1 ? (Y + (size_t)t1 * L) : nullptr;
        const __half2* src = smem_h2 + g * L;
        for (int i = tid; i < (L >> 3); i += THREADS) {
            uint4 u0 = reinterpret_cast<const uint4*>(src)[2 * i];
            uint4 u1 = reinterpret_cast<const uint4*>(src)[2 * i + 1];
            const __half2* q0 = reinterpret_cast<const __half2*>(&u0);
            const __half2* q1 = reinterpret_cast<const __half2*>(&u1);
            uint4 o0, o1;
            __half* p0 = reinterpret_cast<__half*>(&o0);
            __half* p1 = reinterpret_cast<__half*>(&o1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                p0[k]     = __low2half(q0[k]); p1[k]     = __high2half(q0[k]);
                p0[k + 4] = __low2half(q1[k]); p1[k + 4] = __high2half(q1[k]);
            }
            if (has0) reinterpret_cast<uint4*>(d0)[i] = o0;
            if (has1) reinterpret_cast<uint4*>(d1)[i] = o1;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. oftm_bcf_qt_fp32: Exact FP32 SMEM + LDS.128 H_256 + LDS.128 chunk swaps
// ----------------------------------------------------------------------------
template <int C_CHUNK, int T_TOK, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) oftm_bcf_qt_fp32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    const uint32_t* __restrict__ chunk_pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ float smem_f32[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok0 = blockIdx.x * T_TOK;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;

    #pragma unroll
    for (int t = 0; t < T_TOK; ++t) {
        if (tok0 + t < M) {
            const float* src = X + (size_t)(tok0 + t) * L;
            float* dst = smem_f32 + t * L;
            for (int i = tid; i < (L >> 2); i += THREADS) {
                reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
            }
        }
    }
    __syncthreads();

    for (int r = D - 1; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                warp_h256_vec128_f32<true, false>(smem_f32 + t * L + base, lane, sb);
            }
        }
        __syncthreads();

        smem_swap_chunks_32b<C_CHUNK, T_TOK, THREADS>(smem_f32, pairs_r, L, tid);
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < T_TOK; ++t) {
        if (tok0 + t < M) {
            float* dst = Y + (size_t)(tok0 + t) * L;
            const float* src = smem_f32 + t * L;
            for (int i = tid; i < (L >> 2); i += THREADS) {
                reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Cooperative L2 BCF Q^T (for M=1, 8, 64 head-to-head vs single-CTA BCF SMEM!)
//    Scatters entire uint2 (C=4) or uint4 (C=8) chunks -> 4-8x fewer L2 writes!
// ----------------------------------------------------------------------------
template <int C_CHUNK>
__global__ void oftm_bcf_qt_l2_coop_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    __nv_bfloat16* __restrict__ buf0,
    __nv_bfloat16* __restrict__ buf1,
    const uint16_t* __restrict__ chunk_perms, // [D, L/C_CHUNK]
    const uint32_t* __restrict__ signs,       // [D, L/32]
    int M, int L, int D)
{
    cg::grid_group grid = cg::this_grid();
    const int n_blk = L >> 8;
    const int total_blks = M * n_blk;
    const int warps_per_cta = blockDim.x >> 5;
    const int global_wid = blockIdx.x * warps_per_cta + (threadIdx.x >> 5);
    const int total_warps = gridDim.x * warps_per_cta;
    const int lane = threadIdx.x & 31;
    const int sign_stride = L >> 5;
    const int n_chunks = L / C_CHUNK;

    for (int r = D - 1; r >= 0; --r) {
        const bool first = (r == D - 1);
        const bool last = (r == 0);
        const __nv_bfloat16* src = first ? X : (((D - 1 - r) & 1) ? buf0 : buf1);
        __nv_bfloat16* dst = last ? Y : (((D - 1 - r) & 1) ? buf1 : buf0);
        const uint16_t* cperm_r = chunk_perms + (size_t)r * n_chunks;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        for (int gb = global_wid; gb < total_blks; gb += total_warps) {
            int tok = gb / n_blk;
            int blk = gb - tok * n_blk;
            int base = blk << 8;
            const __nv_bfloat16* s_tok = src + (size_t)tok * L + base;
            __nv_bfloat16* d_tok = dst + (size_t)tok * L;
            const uint32_t* sb = signs_r + (blk << 3);

            // Vectorized 128-bit load: 8 consecutive bf16 per lane -> j = 8*lane + k
            uint4 u = reinterpret_cast<const uint4*>(s_tok)[lane];
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&u);
            uint8_t sbyte = reinterpret_cast<const uint8_t*>(sb)[lane];
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(p[k]);
            warp_fwht8_f32_core(v, lane);

            uint4 out;
            __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(&out);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t sbit = ((uint32_t)((sbyte >> k) & 1u)) << 31;
                op[k] = __float2bfloat16_rn(v[k] * bcf_u2f(0x3D800000u ^ sbit));
            }
            if constexpr (C_CHUNK == 8) {
                // 1 single 128-bit scatter per lane!
                uint32_t dst_c = cperm_r[(blk << 5) + lane];
                reinterpret_cast<uint4*>(d_tok)[dst_c] = out;
            } else {
                // C_CHUNK == 4: 2 x 64-bit scatters per lane!
                const uint2* out2 = reinterpret_cast<const uint2*>(&out);
                uint32_t dc0 = cperm_r[(blk << 6) + (lane << 1)];
                uint32_t dc1 = cperm_r[(blk << 6) + (lane << 1) + 1];
                reinterpret_cast<uint2*>(d_tok)[dc0] = out2[0];
                reinterpret_cast<uint2*>(d_tok)[dc1] = out2[1];
            }
        }
        if (!last) grid.sync();
    }
}

// ----------------------------------------------------------------------------
// 5. Slim Sparse Mask B x Kernels (CSR / specialized K=1, K=2, general CSR)
//    Direct (M=1, 8) and Token-Coalesced vec4 (M=64..8192)
// ----------------------------------------------------------------------------
template <int T_TILE>
__global__ void bcf_bx_csr_direct_kernel(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ rowptr,
    const uint16_t* __restrict__ colidx,
    const __nv_bfloat16* __restrict__ vals,
    int M, int m, int n)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * T_TILE;
    if (row >= m) return;
    int s = rowptr[row], e = rowptr[row + 1];

    #pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        int t = t0 + dt;
        if (t < M) {
            const __nv_bfloat16* xt = X + (size_t)t * n;
            float dot = 0.0f;
            for (int p = s; p < e; ++p) {
                dot = fmaf(__bfloat162float(vals[p]), __bfloat162float(__ldg(&xt[colidx[p]])), dot);
            }
            __nv_bfloat16* yp = &Y[(size_t)t * m + row];
            *yp = __float2bfloat16_rn(__bfloat162float(*yp) - dot);
        }
    }
}

// Fast specialized K=1 (gate_up!) and K=2 (qkv!) token-coalesced vec4 (128 tokens/warp!)
__global__ void bcf_bx_k1_tok_vec4_kernel(
    __nv_bfloat16* __restrict__ Y_T,
    const __nv_bfloat16* __restrict__ X_T,
    const uint16_t* __restrict__ colidx,
    const __nv_bfloat16* __restrict__ vals,
    int M, int m)
{
    int t4 = blockIdx.x * 32 + (threadIdx.x & 31);
    int row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t4 >= (M >> 2) || row >= m) return;

    uint16_t c0 = colidx[row];
    float v0 = __bfloat162float(vals[row]);
    uint2 x0 = reinterpret_cast<const uint2*>(X_T + (size_t)c0 * M)[t4];
    uint2 yv = reinterpret_cast<const uint2*>(Y_T + (size_t)row * M)[t4];
    const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
    __nv_bfloat16* py = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        py[k] = __float2bfloat16_rn(__bfloat162float(py[k]) - v0 * __bfloat162float(p0[k]));
    }
    reinterpret_cast<uint2*>(Y_T + (size_t)row * M)[t4] = yv;
}

__global__ void bcf_bx_csr_tok_vec4_kernel(
    __nv_bfloat16* __restrict__ Y_T,
    const __nv_bfloat16* __restrict__ X_T,
    const int32_t* __restrict__ rowptr,
    const uint16_t* __restrict__ colidx,
    const __nv_bfloat16* __restrict__ vals,
    int M, int m)
{
    int t4 = blockIdx.x * 32 + (threadIdx.x & 31);
    int row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t4 >= (M >> 2) || row >= m) return;

    int s = rowptr[row], e = rowptr[row + 1];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = s; p < e; ++p) {
        uint16_t c = colidx[p];
        float v = __bfloat162float(vals[p]);
        uint2 xv = reinterpret_cast<const uint2*>(X_T + (size_t)c * M)[t4];
        const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] = fmaf(v, __bfloat162float(px[k]), acc[k]);
    }
    uint2 yv = reinterpret_cast<const uint2*>(Y_T + (size_t)row * M)[t4];
    __nv_bfloat16* py = reinterpret_cast<__nv_bfloat16*>(&yv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) py[k] = __float2bfloat16_rn(__bfloat162float(py[k]) - acc[k]);
    reinterpret_cast<uint2*>(Y_T + (size_t)row * M)[t4] = yv;
}

__global__ void bcf_bx_csr_tok_scalar_kernel(
    __nv_bfloat16* __restrict__ Y_T,
    const __nv_bfloat16* __restrict__ X_T,
    const int32_t* __restrict__ rowptr,
    const uint16_t* __restrict__ colidx,
    const __nv_bfloat16* __restrict__ vals,
    int M, int m)
{
    int t = blockIdx.x * 32 + (threadIdx.x & 31);
    int row = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= M || row >= m) return;
    int s = rowptr[row], e = rowptr[row + 1];
    float dot = 0.0f;
    for (int p = s; p < e; ++p) {
        dot = fmaf(__bfloat162float(vals[p]), __bfloat162float(X_T[(size_t)colidx[p] * M + t]), dot);
    }
    __nv_bfloat16* yp = &Y_T[(size_t)row * M + t];
    *yp = __float2bfloat16_rn(__bfloat162float(*yp) - dot);
}

static inline void set_smem_bcf(const void* func, size_t bytes) {
    if (bytes > 48 * 1024) {
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    }
}

extern "C" {

int launch_bcf_qt_bf16(const void* X, void* Y, const uint32_t* chunk_pairs, const uint32_t* signs,
                       int M, int L, int D, int chunk_size, int t_tok, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (t_tok <= 0) {
        if (M < 128) t_tok = 1;
        else if (L == 51200) t_tok = 2;
        else t_tok = 4;
    }
    size_t smem = (size_t)t_tok * L * sizeof(__nv_bfloat16);
    int grid = (M + t_tok - 1) / t_tok;
    #define DISPATCH_BF(C, T) do { \
        set_smem_bcf((const void*)oftm_bcf_qt_bf16_kernel<C, T, THREADS>, smem); \
        oftm_bcf_qt_bf16_kernel<C, T, THREADS><<<grid, THREADS, smem, stream>>>( \
            (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, chunk_pairs, signs, M, L, D); \
    } while (0)
    if (chunk_size == 4) {
        if (t_tok == 1) DISPATCH_BF(4, 1);
        else if (t_tok == 2) DISPATCH_BF(4, 2);
        else DISPATCH_BF(4, 4);
    } else {
        if (t_tok == 1) DISPATCH_BF(8, 1);
        else if (t_tok == 2) DISPATCH_BF(8, 2);
        else DISPATCH_BF(8, 4);
    }
    #undef DISPATCH_BF
    return (int)cudaGetLastError();
}

int launch_bcf_qt_fp16_h2(const void* X, void* Y, const uint32_t* chunk_pairs, const uint32_t* signs,
                          int M, int L, int D, int chunk_size, int n_h2, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (n_h2 <= 0) {
        if (M < 256 || L == 51200) n_h2 = 1;
        else n_h2 = 2;
    }
    size_t smem = (size_t)n_h2 * L * sizeof(__half2);
    int grid = (M + 2 * n_h2 - 1) / (2 * n_h2);
    #define DISPATCH_H2(C, N) do { \
        set_smem_bcf((const void*)oftm_bcf_qt_fp16_h2_kernel<C, N, THREADS>, smem); \
        oftm_bcf_qt_fp16_h2_kernel<C, N, THREADS><<<grid, THREADS, smem, stream>>>( \
            (const __half*)X, (__half*)Y, chunk_pairs, signs, M, L, D); \
    } while (0)
    if (chunk_size == 4) {
        if (n_h2 == 1) DISPATCH_H2(4, 1);
        else DISPATCH_H2(4, 2);
    } else {
        if (n_h2 == 1) DISPATCH_H2(8, 1);
        else DISPATCH_H2(8, 2);
    }
    #undef DISPATCH_H2
    return (int)cudaGetLastError();
}

int launch_bcf_qt_fp32(const float* X, float* Y, const uint32_t* chunk_pairs, const uint32_t* signs,
                       int M, int L, int D, int chunk_size, int t_tok, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (t_tok <= 0) {
        if (M < 128 || L == 51200) t_tok = 1;
        else if (L == 25600) t_tok = 2;
        else t_tok = 4;
    }
    size_t smem = (size_t)t_tok * L * sizeof(float);
    int grid = (M + t_tok - 1) / t_tok;
    #define DISPATCH_F32(C, T) do { \
        set_smem_bcf((const void*)oftm_bcf_qt_fp32_kernel<C, T, THREADS>, smem); \
        oftm_bcf_qt_fp32_kernel<C, T, THREADS><<<grid, THREADS, smem, stream>>>( \
            X, Y, chunk_pairs, signs, M, L, D); \
    } while (0)
    if (chunk_size == 4) {
        if (t_tok == 1) DISPATCH_F32(4, 1);
        else if (t_tok == 2) DISPATCH_F32(4, 2);
        else DISPATCH_F32(4, 4);
    } else {
        if (t_tok == 1) DISPATCH_F32(8, 1);
        else if (t_tok == 2) DISPATCH_F32(8, 2);
        else DISPATCH_F32(8, 4);
    }
    #undef DISPATCH_F32
    return (int)cudaGetLastError();
}

int launch_bcf_qt_l2_coop(const void* X, void* Y, void* buf0, void* buf1,
                          const uint16_t* chunk_perms, const uint32_t* signs,
                          int M, int L, int D, int chunk_size, cudaStream_t stream)
{
    constexpr int THREADS = 256;
    int total_blks = M * (L >> 8);
    int num_ctas = min(132, max(1, (total_blks + 7) / 8));
    void* args[] = {
        (void*)&X, (void*)&Y, (void*)&buf0, (void*)&buf1,
        (void*)&chunk_perms, (void*)&signs, (void*)&M, (void*)&L, (void*)&D
    };
    const void* fn = (chunk_size == 4)
        ? (const void*)oftm_bcf_qt_l2_coop_bf16_kernel<4>
        : (const void*)oftm_bcf_qt_l2_coop_bf16_kernel<8>;
    return (int)cudaLaunchCooperativeKernel(fn, dim3(num_ctas), dim3(THREADS), args, 0, stream);
}

int launch_bcf_bx_direct(void* Y, const void* X, const int32_t* rowptr,
                         const uint16_t* colidx, const void* vals,
                         int M, int m, int n, cudaStream_t stream)
{
    constexpr int THREADS = 256;
    int gx = (m + THREADS - 1) / THREADS;
    if (M == 1) {
        bcf_bx_csr_direct_kernel<1><<<dim3(gx, 1), THREADS, 0, stream>>>(
            (__nv_bfloat16*)Y, (const __nv_bfloat16*)X, rowptr, colidx, (const __nv_bfloat16*)vals, M, m, n);
    } else {
        bcf_bx_csr_direct_kernel<8><<<dim3(gx, (M + 7) / 8), THREADS, 0, stream>>>(
            (__nv_bfloat16*)Y, (const __nv_bfloat16*)X, rowptr, colidx, (const __nv_bfloat16*)vals, M, m, n);
    }
    return (int)cudaGetLastError();
}

int launch_bcf_bx_tok_coal(void* Y_T, const void* X_T, const int32_t* rowptr,
                           const uint16_t* colidx, const void* vals,
                           int M, int m, int is_k1, cudaStream_t stream)
{
    constexpr int THREADS = 256;
    int gy = (m + 7) / 8;
    if ((M & 3) == 0 && M >= 128) {
        int gx = ((M >> 2) + 31) / 32;
        if (is_k1) {
            bcf_bx_k1_tok_vec4_kernel<<<dim3(gx, gy), THREADS, 0, stream>>>(
                (__nv_bfloat16*)Y_T, (const __nv_bfloat16*)X_T, colidx, (const __nv_bfloat16*)vals, M, m);
        } else {
            bcf_bx_csr_tok_vec4_kernel<<<dim3(gx, gy), THREADS, 0, stream>>>(
                (__nv_bfloat16*)Y_T, (const __nv_bfloat16*)X_T, rowptr, colidx, (const __nv_bfloat16*)vals, M, m);
        }
    } else {
        int gx = (M + 31) / 32;
        bcf_bx_csr_tok_scalar_kernel<<<dim3(gx, gy), THREADS, 0, stream>>>(
            (__nv_bfloat16*)Y_T, (const __nv_bfloat16*)X_T, rowptr, colidx, (const __nv_bfloat16*)vals, M, m);
    }
    return (int)cudaGetLastError();
}

} // extern "C"
