#include "oftm_common.cuh"
#include <stdio.h>

// ============================================================================
// HONEST OFTM CUDA KERNELS (sm_90a, H100 NVL)
//
// 1. oftm_qt_fp32          : FP32 SMEM in-place Q^T (involutive Pi_r, T tokens/CTA)
// 2. oftm_qt_bf16_f32acc   : BF16 SMEM + FP32 reg H_256 Q^T (T tokens/CTA)
// 3. oftm_qt_fp16_h2       : FP16 SMEM half2 SIMD Q^T (2 tokens interleaved/CTA)
// 4. oftm_qt_tc_h16        : FP16 SMEM + Tensor-Core H_16 x H_16 Q^T
// 5. oftm_bx               : Sparse Y -= B @ X (k_B = 4 nnz/row, direct + SMEM-X)
// 6. oftm_cb75_gemv        : Fused cb75 LUT dequant + GEMV (M = 1, 8)
// 7. oftm_cb75_gemm_m64    : Fused cb75 LUT dequant + BF16 TC MMA GEMM (M = 64, split-K)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. oftm_qt_fp32: FP32 SMEM in-place Q^T (T tokens per CTA, amortizes pairs_r)
//    X, Y: float[M, L] row-major
//    pairs: uint32_t[D, L/2] where each entry packs a | (b << 16)
//    signs: uint32_t[D, L/32] packed bitmask (bit 1 -> -1)
// ----------------------------------------------------------------------------
template <int T_TOK, int THREADS>
__global__ void oftm_qt_fp32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ float smem_f32[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok0 = blockIdx.x * T_TOK;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;

    // Load T_TOK tokens into SMEM [T_TOK][L]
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

    // Q^T = F_0^T ... F_{D-1}^T, where F_r^T(v) = Pi_r(s_r * H_256(v))
    for (int r = D - 1; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;

        // Step A: H_256 + sign for all T_TOK tokens
        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                float* bp = smem_f32 + t * L + base;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = bp[(k << 5) + lane];
                warp_h256_f32<true>(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = v[k];
            }
        }
        __syncthreads();

        // Step B: In-place involutive pair swap Pi_r across all T_TOK tokens (1 pair load -> T_TOK swaps!)
        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                float* sp = smem_f32 + t * L;
                float va = sp[a];
                float vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();
    }

    // Store T_TOK tokens back to HBM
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
// 2. oftm_qt_bf16_f32acc: BF16 SMEM storage + FP32 register H_256 accumulation
//    Half the SMEM of FP32 -> supports T=2 for L=51200 (200 KiB), T=4 for L<=25600!
// ----------------------------------------------------------------------------
template <int T_TOK, int THREADS>
__global__ void oftm_qt_bf16_f32acc_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ __nv_bfloat16 smem_bf16[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok0 = blockIdx.x * T_TOK;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;

    // Load T_TOK tokens (uint4 = 8 bf16 = 16 bytes)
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
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                __nv_bfloat16* bp = smem_bf16 + t * L + base;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(bp[(k << 5) + lane]);
                warp_h256_f32<true>(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = __float2bfloat16_rn(v[k]);
            }
        }
        __syncthreads();

        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                __nv_bfloat16* sp = smem_bf16 + t * L;
                __nv_bfloat16 va = sp[a];
                __nv_bfloat16 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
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
// 3. oftm_qt_fp16_h2: Interleaved half2 SIMD SMEM Q^T!
//    Packs 2 tokens into each __half2 element (smem[j] = (tok0[j], tok1[j])).
//    - Pair swap Pi_r swaps BOTH tokens in a SINGLE 32-bit SMEM read/write!
//    - H_256 runs BOTH tokens simultaneously via half2 HADD2/HSUB2 SIMD!
//    - Zero SMEM bank conflicts on H_256 loads/stores (4-byte elements, stride 32)!
//    Supports N_H2 = 1 (2 tokens/CTA, 200 KiB for L=51200) or N_H2 = 2 (4 tokens/CTA for L<=25600)!
// ----------------------------------------------------------------------------
template <int N_H2, int THREADS>
__global__ void oftm_qt_fp16_h2_kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ __half2 smem_h2[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok_base = blockIdx.x * (2 * N_H2);
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;

    // Load 2*N_H2 tokens and interleave into half2[N_H2][L]
    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int t0 = tok_base + 2 * g;
        int t1 = t0 + 1;
        bool has0 = (t0 < M);
        bool has1 = (t1 < M);
        const __half* s0 = has0 ? (X + (size_t)t0 * L) : nullptr;
        const __half* s1 = has1 ? (X + (size_t)t1 * L) : nullptr;
        __half2* dst = smem_h2 + g * L;
        // Vectorized 8-half (16B) loads -> 8 half2 interleaved stores
        for (int i = tid; i < (L >> 3); i += THREADS) {
            uint4 v0 = has0 ? reinterpret_cast<const uint4*>(s0)[i] : make_uint4(0, 0, 0, 0);
            uint4 v1 = has1 ? reinterpret_cast<const uint4*>(s1)[i] : make_uint4(0, 0, 0, 0);
            const __half* p0 = reinterpret_cast<const __half*>(&v0);
            const __half* p1 = reinterpret_cast<const __half*>(&v1);
            int base = i << 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst[base + k] = __halves2half2(p0[k], p1[k]);
            }
        }
    }
    __syncthreads();

    for (int r = D - 1; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                __half2* bp = smem_h2 + g * L + base;
                __half2 v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = bp[(k << 5) + lane];
                warp_h256_h2<true>(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = v[k];
            }
        }
        __syncthreads();

        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                __half2* sp = smem_h2 + g * L;
                __half2 va = sp[a];
                __half2 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();
    }

    // De-interleave and store back to HBM
    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int t0 = tok_base + 2 * g;
        int t1 = t0 + 1;
        bool has0 = (t0 < M);
        bool has1 = (t1 < M);
        __half* d0 = has0 ? (Y + (size_t)t0 * L) : nullptr;
        __half* d1 = has1 ? (Y + (size_t)t1 * L) : nullptr;
        const __half2* src = smem_h2 + g * L;
        for (int i = tid; i < (L >> 3); i += THREADS) {
            int base = i << 3;
            uint4 o0, o1;
            __half* p0 = reinterpret_cast<__half*>(&o0);
            __half* p1 = reinterpret_cast<__half*>(&o1);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                __half2 h = src[base + k];
                p0[k] = __low2half(h);
                p1[k] = __high2half(h);
            }
            if (has0) reinterpret_cast<uint4*>(d0)[i] = o0;
            if (has1) reinterpret_cast<uint4*>(d1)[i] = o1;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. oftm_qt_tc_h16: FP16 SMEM + Tensor-Core H_16 x H_16 (mma.sync.m16n8k16)
//    T_TOK tokens/CTA in FP16 SMEM (100 KiB/tok for L=51200 -> T=2 fits in 228 KiB!).
// ----------------------------------------------------------------------------
template <int T_TOK, int THREADS>
__global__ void oftm_qt_tc_h16_kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ signs,
    int M, int L, int D)
{
    extern __shared__ __half smem_f16[];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int tok0 = blockIdx.x * T_TOK;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;

    H16TCFragments h16;
    h16.init(lane);

    #pragma unroll
    for (int t = 0; t < T_TOK; ++t) {
        if (tok0 + t < M) {
            const __half* src = X + (size_t)(tok0 + t) * L;
            __half* dst = smem_f16 + t * L;
            for (int i = tid; i < (L >> 3); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        }
    }
    __syncthreads();

    for (int r = D - 1; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                warp_h256_tc_f16<true, false>(smem_f16 + t * L + base, lane, h16, sb);
            }
        }
        __syncthreads();

        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int t = 0; t < T_TOK; ++t) {
                __half* sp = smem_f16 + t * L;
                __half va = sp[a];
                __half vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < T_TOK; ++t) {
        if (tok0 + t < M) {
            __half* dst = Y + (size_t)(tok0 + t) * L;
            const __half* src = smem_f16 + t * L;
            for (int i = tid; i < (L >> 3); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. oftm_bx: Sparse Y[t, i] -= sum_{j=0}^3 B_val[i, j] * X[t, B_col[i, j]]
//    B_cols: uint16_t[m, 4] (packed as uint2 per row -> 8 B/row)
//    B_vals: __nv_bfloat16[m, 4] (packed as uint2 per row -> 8 B/row)
//    X: __nv_bfloat16[M, n], Y: __nv_bfloat16[M, m] (in-place subtract!)
// ----------------------------------------------------------------------------
// Path A: Direct L2/HBM gather, tiles T_TILE tokens per thread to reuse B in registers!
template <int T_TILE>
__global__ void oftm_bx_direct_kernel(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ X,
    const uint2* __restrict__ B_cols,
    const uint2* __restrict__ B_vals,
    int M, int m, int n)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * T_TILE;
    if (row >= m) return;

    uint2 bc = B_cols[row];
    uint2 bv = B_vals[row];
    uint16_t c0 = bc.x & 0xFFFFu, c1 = bc.x >> 16;
    uint16_t c2 = bc.y & 0xFFFFu, c3 = bc.y >> 16;
    const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&bv);
    float v0 = __bfloat162float(vp[0]);
    float v1 = __bfloat162float(vp[1]);
    float v2 = __bfloat162float(vp[2]);
    float v3 = __bfloat162float(vp[3]);

    #pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        int t = t0 + dt;
        if (t < M) {
            const __nv_bfloat16* xt = X + (size_t)t * n;
            float dot = v0 * __bfloat162float(__ldg(&xt[c0]))
                      + v1 * __bfloat162float(__ldg(&xt[c1]))
                      + v2 * __bfloat162float(__ldg(&xt[c2]))
                      + v3 * __bfloat162float(__ldg(&xt[c3]));
            __nv_bfloat16* yp = &Y[(size_t)t * m + row];
            *yp = __float2bfloat16_rn(__bfloat162float(*yp) - dot);
        }
    }
}

// Path B: SMEM-cached X (for large M when n <= 8192 and 4*m >= n, e.g., gate_up & qkv!)
// One CTA loads T_TILE tokens of X into SMEM, then streams over a stripe of rows (or all rows).
template <int T_TILE, int THREADS>
__global__ void oftm_bx_smemx_kernel(
    __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ X,
    const uint2* __restrict__ B_cols,
    const uint2* __restrict__ B_vals,
    int M, int m, int n, int rows_per_cta)
{
    extern __shared__ __nv_bfloat16 smem_x[];  // [T_TILE][n]
    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * T_TILE;
    const int row0 = blockIdx.x * rows_per_cta;
    const int row1 = min(row0 + rows_per_cta, m);

    // Coalesced load of T_TILE tokens of X into SMEM
    #pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        int t = t0 + dt;
        if (t < M) {
            const __nv_bfloat16* src = X + (size_t)t * n;
            __nv_bfloat16* dst = smem_x + dt * n;
            for (int i = tid; i < (n >> 3); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        }
    }
    __syncthreads();

    // Stream rows [row0, row1), reusing SMEM X across all rows and registers B across T_TILE tokens
    for (int row = row0 + tid; row < row1; row += THREADS) {
        uint2 bc = B_cols[row];
        uint2 bv = B_vals[row];
        uint16_t c0 = bc.x & 0xFFFFu, c1 = bc.x >> 16;
        uint16_t c2 = bc.y & 0xFFFFu, c3 = bc.y >> 16;
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&bv);
        float v0 = __bfloat162float(vp[0]);
        float v1 = __bfloat162float(vp[1]);
        float v2 = __bfloat162float(vp[2]);
        float v3 = __bfloat162float(vp[3]);

        #pragma unroll
        for (int dt = 0; dt < T_TILE; ++dt) {
            int t = t0 + dt;
            if (t < M) {
                const __nv_bfloat16* xt = smem_x + dt * n;
                float dot = v0 * __bfloat162float(xt[c0])
                          + v1 * __bfloat162float(xt[c1])
                          + v2 * __bfloat162float(xt[c2])
                          + v3 * __bfloat162float(xt[c3]);
                __nv_bfloat16* yp = &Y[(size_t)t * m + row];
                *yp = __float2bfloat16_rn(__bfloat162float(*yp) - dot);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. oftm_cb75_gemv: Fused cb75 LUT dequant + GEMV (M = 1 or M = 8)
//    C: uint8_t[N, K] row-major, scales: float[N/128, K/128], lut: float[256]
//    X: __nv_bfloat16[M, K], Y: __nv_bfloat16[M, N]
//    Design: 1 warp per output row, 4 warps/CTA (128 threads).
//    Each thread loads uint4 (16 bytes = 16 codes). 8 consecutive lanes = 128 codes = 1 exact scale tile!
//    LUT (1 KiB) + X (<= 50 KiB for M=1) held in SMEM for ultra-low latency!
// ----------------------------------------------------------------------------
template <int M_BATCH>
__global__ void oftm_cb75_gemv_kernel(
    const uint8_t* __restrict__ C,
    const float* __restrict__ scales,
    const float* __restrict__ lut,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int N, int K)
{
    extern __shared__ char smem_raw[];
    float* s_lut = reinterpret_cast<float*>(smem_raw);                    // 256 floats = 1 KiB
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(s_lut + 256);   // M_BATCH * K bf16

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + wid;

    // Load LUT (256 floats)
    for (int i = tid; i < 256; i += blockDim.x) {
        s_lut[i] = lut[i];
    }
    // Load X [M_BATCH, K] into SMEM if M_BATCH == 1 (10 KiB for gate_up, 50 KiB for down)
    // For M_BATCH > 1 when M_BATCH*K*2 > 160 KiB, stream X from L2 via __ldg
    const bool use_smem_x = (M_BATCH == 1) || (M_BATCH * K * 2 <= 160 * 1024);
    if (use_smem_x) {
        int tot_u4 = (M_BATCH * K) >> 3;
        for (int i = tid; i < tot_u4; i += blockDim.x) {
            reinterpret_cast<uint4*>(s_x)[i] = reinterpret_cast<const uint4*>(X)[i];
        }
    }
    __syncthreads();

    if (row >= N) return;

    const int n_tile = row >> 7;
    const int num_kt = K >> 7;
    const float* sc_row = scales + (size_t)n_tile * num_kt;
    const uint8_t* c_row = C + (size_t)row * K;

    float acc[M_BATCH];
    #pragma unroll
    for (int b = 0; b < M_BATCH; ++b) acc[b] = 0.0f;

    // 32 lanes * 16 bytes = 512 weights per iteration = 4 scale tiles of 128!
    // Group g = lane >> 3 (0..3) handles tile kt + g; sub = lane & 7 handles 16 weights at offset sub*16.
    const int g = lane >> 3;
    const int sub = lane & 7;
    for (int kt_base = 0; kt_base < num_kt; kt_base += 4) {
        int kt = kt_base + g;
        if (kt < num_kt) {
            int k0 = (kt << 7) + (sub << 4);
            uint4 c4 = *reinterpret_cast<const uint4*>(c_row + k0);
            const uint8_t* cb = reinterpret_cast<const uint8_t*>(&c4);
            float sc = sc_row[kt];

            float w[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                w[j] = s_lut[cb[j]];
            }

            #pragma unroll
            for (int b = 0; b < M_BATCH; ++b) {
                const __nv_bfloat16* xp = use_smem_x ? (s_x + b * K + k0) : (X + (size_t)b * K + k0);
                uint4 x0 = *reinterpret_cast<const uint4*>(xp);
                uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
                const __nv_bfloat16* xh0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
                const __nv_bfloat16* xh1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
                float t_acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) t_acc = fmaf(w[j], __bfloat162float(xh0[j]), t_acc);
                #pragma unroll
                for (int j = 0; j < 8; ++j) t_acc = fmaf(w[j + 8], __bfloat162float(xh1[j]), t_acc);
                acc[b] = fmaf(t_acc, sc, acc[b]);
            }
        }
    }

    // Warp reduction across all 32 lanes
    #pragma unroll
    for (int b = 0; b < M_BATCH; ++b) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[b] += __shfl_down_sync(0xFFFFFFFFu, acc[b], off);
        }
        if (lane == 0) {
            Y[(size_t)b * N + row] = __float2bfloat16_rn(acc[b]);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. oftm_cb75_gemm_m64: Fused cb75 LUT dequant + Tensor-Core BF16 MMA GEMM
//    Y[M, N] = X[M, K] @ dequant(C[N, K], scales[N/128, K/128], lut_bf16[256])^T
//    Tile: BM = 64, BN = 64 (inside 1 scale tile of 128!), BK = 64 (2 steps = 128 K-tile).
//    8 warps (256 threads): 2 warps along M (32 each), 4 warps along N (16 each).
//    Double-buffered SMEM, zero per-weight scale mul (scales tile_acc once per K=128!).
//    Supports split-K (atomicAdd into FP32 workspace or direct BF16 store when split_k == 1).
// ----------------------------------------------------------------------------
static __device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

template <bool USE_SPLIT_K>
__global__ void __launch_bounds__(256, 2) oftm_cb75_gemm_m64_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint8_t* __restrict__ C,             // [N, K]
    const float* __restrict__ scales,          // [N/128, K/128]
    const __nv_bfloat16* __restrict__ lut_bf16,// [256]
    __nv_bfloat16* __restrict__ Y_bf16,        // [M, N] (used if !USE_SPLIT_K)
    float* __restrict__ Y_f32_ws,              // [M, N] (atomicAdd target if USE_SPLIT_K)
    int M, int N, int K, int split_k)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STRIDE = 72; // 64 + 8 padding to avoid SMEM bank conflicts

    __shared__ __nv_bfloat16 s_lut[256];
    __shared__ __nv_bfloat16 s_A[2][BM][STRIDE];
    __shared__ __nv_bfloat16 s_B[2][BN][STRIDE];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int warp_m = wid >> 2; // 0..1 -> M offset 0 or 32
    const int warp_n = wid & 3;  // 0..3 -> N offset 0, 16, 32, 48

    const int block_n = blockIdx.x * BN;
    const int block_m = blockIdx.y * BM;
    const int sk_id = blockIdx.z;

    // Load 256-entry BF16 LUT into SMEM
    s_lut[tid] = lut_bf16[tid];
    __syncthreads();

    const int num_kt = K >> 7; // number of 128-element K scale tiles
    const int kt_per_split = (num_kt + split_k - 1) / split_k;
    const int kt_start = sk_id * kt_per_split;
    const int kt_end = min(kt_start + kt_per_split, num_kt);
    if (kt_start >= kt_end) return;

    const int n_tile = block_n >> 7;
    const float* sc_row = scales + (size_t)n_tile * num_kt;

    // Accumulators: 2 M-tiles x 2 N-tiles x 4 floats = 16 floats total + 16 floats per K=128 tile
    float total_c[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) total_c[i][j][e] = 0.0f;

    // Helper lambda to load a [64 x 64] tile of A and LUT-dequantized [64 x 64] tile of B into stage `st`
    // 256 threads:
    //   A: 64 rows * 64 bf16 = 4096 bf16 = 512 uint4 -> 2 uint4 per thread!
    //   B: 64 rows * 64 uint8 = 4096 uint8 = 256 uint4 -> 1 uint4 (16 bytes) per thread!
    auto load_stage = [&](int st, int k_base) {
        // Load A: 2 uint4 (8 bf16 each) per thread
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256; // 0..511
            int r = idx >> 3;        // 0..63
            int c8 = (idx & 7) << 3; // 0, 8, ..., 56
            int gm = block_m + r;
            uint4 v = (gm < M) ? *reinterpret_cast<const uint4*>(X + (size_t)gm * K + k_base + c8)
                               : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_A[st][r][c8]) = v;
        }
        // Load & dequantize B: 1 uint4 (16 uint8 codes) per thread -> 2 uint4 (16 bf16) into s_B
        int br = tid >> 2;         // 0..63
        int bc16 = (tid & 3) << 4; // 0, 16, 32, 48
        uint4 c4 = *reinterpret_cast<const uint4*>(C + (size_t)(block_n + br) * K + k_base + bc16);
        const uint8_t* cb = reinterpret_cast<const uint8_t*>(&c4);
        uint4 out0, out1;
        __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(&out0);
        __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(&out1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) p0[j] = s_lut[cb[j]];
        #pragma unroll
        for (int j = 0; j < 8; ++j) p1[j] = s_lut[cb[j + 8]];
        *reinterpret_cast<uint4*>(&s_B[st][br][bc16])     = out0;
        *reinterpret_cast<uint4*>(&s_B[st][br][bc16 + 8]) = out1;
    };

    auto compute_stage = [&](int st, float tile_c[2][2][4]) {
        const int wm0 = warp_m * 32;
        const int wn0 = warp_n * 16;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[2][2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr = wm0 + mi * 16;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&s_A[st][mr + g][kk + 2 * t]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&s_A[st][mr + g + 8][kk + 2 * t]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&s_A[st][mr + g][kk + 2 * t + 8]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&s_A[st][mr + g + 8][kk + 2 * t + 8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn0 + ni * 8;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&s_B[st][nr + g][kk + 2 * t]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&s_B[st][nr + g][kk + 2 * t + 8]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    mma_m16n8k16_bf16_f32(tile_c[mi][ni], a_frag[mi], b_frag[ni], tile_c[mi][ni]);
                }
            }
        }
    };

    // Main loop over 128-element K tiles (each tile = 2 stages of BK=64)
    load_stage(0, kt_start * 128);
    __syncthreads();

    for (int kt = kt_start; kt < kt_end; ++kt) {
        float tile_c[2][2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) tile_c[i][j][e] = 0.0f;

        // First half (k_base + 0..63) in stage 0, prefetch second half (k_base + 64..127) into stage 1
        load_stage(1, kt * 128 + 64);
        compute_stage(0, tile_c);
        __syncthreads();

        // Second half in stage 1, prefetch next kt's first half into stage 0
        if (kt + 1 < kt_end) {
            load_stage(0, (kt + 1) * 128);
        }
        compute_stage(1, tile_c);

        // Apply tile scale ONCE per 128 K-elements!
        float sc = sc_row[kt];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) total_c[i][j][e] = fmaf(tile_c[i][j][e], sc, total_c[i][j][e]);

        if (kt + 1 < kt_end) {
            __syncthreads();
        }
    }

    // Write output
    const int wm0 = block_m + warp_m * 32;
    const int wn0 = block_n + warp_n * 16;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = wm0 + mi * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn0 + ni * 8 + 2 * t;
            int c1 = c0 + 1;
            if constexpr (!USE_SPLIT_K) {
                if (r0 < M) {
                    Y_bf16[(size_t)r0 * N + c0] = __float2bfloat16_rn(total_c[mi][ni][0]);
                    Y_bf16[(size_t)r0 * N + c1] = __float2bfloat16_rn(total_c[mi][ni][1]);
                }
                if (r1 < M) {
                    Y_bf16[(size_t)r1 * N + c0] = __float2bfloat16_rn(total_c[mi][ni][2]);
                    Y_bf16[(size_t)r1 * N + c1] = __float2bfloat16_rn(total_c[mi][ni][3]);
                }
            } else {
                if (r0 < M) {
                    atomicAdd(&Y_f32_ws[(size_t)r0 * N + c0], total_c[mi][ni][0]);
                    atomicAdd(&Y_f32_ws[(size_t)r0 * N + c1], total_c[mi][ni][1]);
                }
                if (r1 < M) {
                    atomicAdd(&Y_f32_ws[(size_t)r1 * N + c0], total_c[mi][ni][2]);
                    atomicAdd(&Y_f32_ws[(size_t)r1 * N + c1], total_c[mi][ni][3]);
                }
            }
        }
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] = __float2bfloat16_rn(src[idx]);
}

// ============================================================================
// C API Wrappers for Python / C++ Harnesses
// ============================================================================
static inline void set_smem(const void* func, size_t bytes) {
    if (bytes > 48 * 1024) {
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    }
}

extern "C" {

int launch_oftm_qt_fp32(const float* X, float* Y, const uint32_t* pairs, const uint32_t* signs,
                        int M, int L, int D, int t_tok, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (t_tok <= 0) {
        if (M < 128 || L == 51200) t_tok = 1;
        else if (L == 25600) t_tok = 2;
        else t_tok = 4;
    }
    size_t smem = (size_t)t_tok * L * sizeof(float);
    int grid = (M + t_tok - 1) / t_tok;
    if (t_tok == 1) {
        set_smem((const void*)oftm_qt_fp32_kernel<1, THREADS>, smem);
        oftm_qt_fp32_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(X, Y, pairs, signs, M, L, D);
    } else if (t_tok == 2) {
        set_smem((const void*)oftm_qt_fp32_kernel<2, THREADS>, smem);
        oftm_qt_fp32_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(X, Y, pairs, signs, M, L, D);
    } else {
        set_smem((const void*)oftm_qt_fp32_kernel<4, THREADS>, smem);
        oftm_qt_fp32_kernel<4, THREADS><<<grid, THREADS, smem, stream>>>(X, Y, pairs, signs, M, L, D);
    }
    return (int)cudaGetLastError();
}

int launch_oftm_qt_bf16_f32acc(const void* X, void* Y, const uint32_t* pairs, const uint32_t* signs,
                               int M, int L, int D, int t_tok, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (t_tok <= 0) {
        if (M < 128) t_tok = 1;
        else if (L == 51200) t_tok = 2;
        else if (L == 25600) t_tok = 4;
        else t_tok = 4;
    }
    size_t smem = (size_t)t_tok * L * sizeof(__nv_bfloat16);
    int grid = (M + t_tok - 1) / t_tok;
    if (t_tok == 1) {
        set_smem((const void*)oftm_qt_bf16_f32acc_kernel<1, THREADS>, smem);
        oftm_qt_bf16_f32acc_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, pairs, signs, M, L, D);
    } else if (t_tok == 2) {
        set_smem((const void*)oftm_qt_bf16_f32acc_kernel<2, THREADS>, smem);
        oftm_qt_bf16_f32acc_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, pairs, signs, M, L, D);
    } else {
        set_smem((const void*)oftm_qt_bf16_f32acc_kernel<4, THREADS>, smem);
        oftm_qt_bf16_f32acc_kernel<4, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, pairs, signs, M, L, D);
    }
    return (int)cudaGetLastError();
}

int launch_oftm_qt_fp16_h2(const void* X, void* Y, const uint32_t* pairs, const uint32_t* signs,
                           int M, int L, int D, int n_h2, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (n_h2 <= 0) {
        if (M < 256 || L == 51200) n_h2 = 1;
        else n_h2 = 2; // 4 tokens/CTA for L <= 25600
    }
    size_t smem = (size_t)n_h2 * L * sizeof(__half2);
    int tok_per_cta = 2 * n_h2;
    int grid = (M + tok_per_cta - 1) / tok_per_cta;
    if (n_h2 == 1) {
        set_smem((const void*)oftm_qt_fp16_h2_kernel<1, THREADS>, smem);
        oftm_qt_fp16_h2_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __half*)X, (__half*)Y, pairs, signs, M, L, D);
    } else {
        set_smem((const void*)oftm_qt_fp16_h2_kernel<2, THREADS>, smem);
        oftm_qt_fp16_h2_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __half*)X, (__half*)Y, pairs, signs, M, L, D);
    }
    return (int)cudaGetLastError();
}

int launch_oftm_qt_tc_h16(const void* X, void* Y, const uint32_t* pairs, const uint32_t* signs,
                          int M, int L, int D, int t_tok, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (t_tok <= 0) {
        if (M < 128) t_tok = 1;
        else if (L == 51200) t_tok = 2;
        else t_tok = 4;
    }
    size_t smem = (size_t)t_tok * L * sizeof(__half);
    int grid = (M + t_tok - 1) / t_tok;
    if (t_tok == 1) {
        set_smem((const void*)oftm_qt_tc_h16_kernel<1, THREADS>, smem);
        oftm_qt_tc_h16_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __half*)X, (__half*)Y, pairs, signs, M, L, D);
    } else if (t_tok == 2) {
        set_smem((const void*)oftm_qt_tc_h16_kernel<2, THREADS>, smem);
        oftm_qt_tc_h16_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __half*)X, (__half*)Y, pairs, signs, M, L, D);
    } else {
        set_smem((const void*)oftm_qt_tc_h16_kernel<4, THREADS>, smem);
        oftm_qt_tc_h16_kernel<4, THREADS><<<grid, THREADS, smem, stream>>>(
            (const __half*)X, (__half*)Y, pairs, signs, M, L, D);
    }
    return (int)cudaGetLastError();
}

int launch_oftm_bx(void* Y, const void* X, const void* B_cols, const void* B_vals,
                   int M, int m, int n, cudaStream_t stream)
{
    if (M <= 8) {
        constexpr int THREADS = 256;
        int gx = (m + THREADS - 1) / THREADS;
        if (M == 1) {
            oftm_bx_direct_kernel<1><<<dim3(gx, 1), THREADS, 0, stream>>>(
                (__nv_bfloat16*)Y, (const __nv_bfloat16*)X,
                (const uint2*)B_cols, (const uint2*)B_vals, M, m, n);
        } else {
            oftm_bx_direct_kernel<8><<<dim3(gx, (M + 7) / 8), THREADS, 0, stream>>>(
                (__nv_bfloat16*)Y, (const __nv_bfloat16*)X,
                (const uint2*)B_cols, (const uint2*)B_vals, M, m, n);
        }
    } else if (n <= 8192 && m >= n) {
        // SMEM-cached X path (great for gate_up 51200x5120 and qkv 10240x5120!)
        constexpr int T_TILE = 8;
        constexpr int THREADS = 256;
        size_t smem = (size_t)T_TILE * n * sizeof(__nv_bfloat16);
        int rows_per_cta = (m >= 20480) ? 4096 : 2560;
        int gx = (m + rows_per_cta - 1) / rows_per_cta;
        int gy = (M + T_TILE - 1) / T_TILE;
        set_smem((const void*)oftm_bx_smemx_kernel<T_TILE, THREADS>, smem);
        oftm_bx_smemx_kernel<T_TILE, THREADS><<<dim3(gx, gy), THREADS, smem, stream>>>(
            (__nv_bfloat16*)Y, (const __nv_bfloat16*)X,
            (const uint2*)B_cols, (const uint2*)B_vals, M, m, n, rows_per_cta);
    } else {
        constexpr int T_TILE = 8;
        constexpr int THREADS = 256;
        int gx = (m + THREADS - 1) / THREADS;
        int gy = (M + T_TILE - 1) / T_TILE;
        oftm_bx_direct_kernel<T_TILE><<<dim3(gx, gy), THREADS, 0, stream>>>(
            (__nv_bfloat16*)Y, (const __nv_bfloat16*)X,
            (const uint2*)B_cols, (const uint2*)B_vals, M, m, n);
    }
    return (int)cudaGetLastError();
}

int launch_oftm_cb75_gemv(const uint8_t* C, const float* scales, const float* lut,
                          const void* X, void* Y, int M, int N, int K, cudaStream_t stream)
{
    int grid = (N + 3) / 4;
    if (M == 1) {
        size_t smem = 256 * sizeof(float) + (size_t)K * sizeof(__nv_bfloat16);
        set_smem((const void*)oftm_cb75_gemv_kernel<1>, smem);
        oftm_cb75_gemv_kernel<1><<<grid, 128, smem, stream>>>(
            C, scales, lut, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, N, K);
    } else if (M == 8) {
        size_t smem = 256 * sizeof(float) + ((8 * K * 2 <= 160 * 1024) ? (size_t)8 * K * sizeof(__nv_bfloat16) : 0);
        set_smem((const void*)oftm_cb75_gemv_kernel<8>, smem);
        oftm_cb75_gemv_kernel<8><<<grid, 128, smem, stream>>>(
            C, scales, lut, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, N, K);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int launch_oftm_cb75_gemm_m64(const void* X, const uint8_t* C, const float* scales,
                              const void* lut_bf16, void* Y_bf16, float* Y_f32_ws,
                              int M, int N, int K, int split_k, cudaStream_t stream)
{
    int gx = (N + 63) / 64;
    int gy = (M + 63) / 64;
    if (split_k <= 1) {
        oftm_cb75_gemm_m64_kernel<false><<<dim3(gx, gy, 1), 256, 0, stream>>>(
            (const __nv_bfloat16*)X, C, scales, (const __nv_bfloat16*)lut_bf16,
            (__nv_bfloat16*)Y_bf16, nullptr, M, N, K, 1);
    } else {
        cudaMemsetAsync(Y_f32_ws, 0, (size_t)M * N * sizeof(float), stream);
        oftm_cb75_gemm_m64_kernel<true><<<dim3(gx, gy, split_k), 256, 0, stream>>>(
            (const __nv_bfloat16*)X, C, scales, (const __nv_bfloat16*)lut_bf16,
            nullptr, Y_f32_ws, M, N, K, split_k);
        int tot = M * N;
        f32_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(Y_f32_ws, (__nv_bfloat16*)Y_bf16, tot);
    }
    return (int)cudaGetLastError();
}

} // extern "C"
