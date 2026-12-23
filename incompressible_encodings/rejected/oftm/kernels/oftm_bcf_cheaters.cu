#include "oftm_bcf_common.cuh"
#include <stdio.h>

// ============================================================================
// STRONGEST BCF-AWARE ADVERSARIAL CHEATER CUDA KERNELS (sm_90a, H100 NVL)
//
// Gives the cheater EVERY BCF advantage:
//   - Zero-bank-conflict LDS.128/STS.128 chunked involutive swaps Pi_r
//   - Zero-bank-conflict LDS.128/STS.128 warp H_256
//   - Exact O(256) Round-0 sparse scatter AND exact Round-1 active-block pruning!
//   - Slim B CSC dot product (W=0 zero-read best case + stored exact tile scales!)
// ============================================================================

// Shared swap helpers (same zero-bank-conflict layout as honest!)
template <int C_CHUNK, int N_VEC, int THREADS>
static __device__ __forceinline__ void ch_swap_32b(
    void* smem_base, const uint32_t* __restrict__ pairs_r, int L, int tid)
{
    const int n_pairs = (L / C_CHUNK) >> 1;
    uint4* base = reinterpret_cast<uint4*>(smem_base);
    const int stride_u4 = L >> 2;
    if constexpr (C_CHUNK == 4) {
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_VEC; ++g) {
                uint4* sp = base + g * stride_u4;
                uint4 va = sp[a], vb = sp[b];
                sp[a] = vb; sp[b] = va;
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

template <int C_CHUNK, int N_VEC, int THREADS>
static __device__ __forceinline__ void ch_swap_16b(
    void* smem_base, const uint32_t* __restrict__ pairs_r, int L, int tid)
{
    const int n_pairs = (L / C_CHUNK) >> 1;
    if constexpr (C_CHUNK == 4) {
        uint2* base = reinterpret_cast<uint2*>(smem_base);
        const int stride_u2 = L >> 2;
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu, b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_VEC; ++g) {
                uint2* sp = base + g * stride_u2;
                uint2 va = sp[a], vb = sp[b];
                sp[a] = vb; sp[b] = va;
            }
        }
    } else {
        uint4* base = reinterpret_cast<uint4*>(smem_base);
        const int stride_u4 = L >> 3;
        for (int p = tid; p < n_pairs; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu, b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_VEC; ++g) {
                uint4* sp = base + g * stride_u4;
                uint4 va = sp[a], vb = sp[b];
                sp[a] = vb; sp[b] = va;
            }
        }
    }
}

// ============================================================================
// PART A: BCF-AWARE SPARSE 128-B PROBE CHEATERS
// ============================================================================

// A1. Exact FP32 SMEM BCF Probe Cheater (with R0 O(256) scatter + R1 active-block prune!)
template <int C_CHUNK, int P_CTA, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) bcf_probe_fp32_kernel(
    const int32_t* __restrict__ probe_rows,
    const int32_t* __restrict__ probe_ctiles,
    const uint32_t* __restrict__ chunk_pairs,  // [D, (L/C)/2]
    const uint16_t* __restrict__ cperm_last,   // [L/C] = Pi_{D-1}
    const uint32_t* __restrict__ signs,        // [D, L/32]
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ out_codes,
    int N_probes, int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);           // 1024 B
    uint32_t* s_act = reinterpret_cast<uint32_t*>(s_mids + 256);  // 32 B (up to 256 blocks)
    float* s_q = reinterpret_cast<float*>(s_act + 8);             // [P_CTA][L], 16-byte aligned!

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int p0 = blockIdx.x * P_CTA;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;
    const int n_ctiles = n >> 7;
    constexpr int C_SHIFT = (C_CHUNK == 4) ? 2 : 3;

    if (tid < 256) s_mids[tid] = mids[tid];
    if (tid < 8) s_act[tid] = 0u;
    for (int i = tid; i < ((P_CTA * L) >> 2); i += THREADS) {
        reinterpret_cast<float4*>(s_q)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    // Round 0 (r = D - 1): O(256) scatter of chunks of F_{D-1}^T e_{row_i}
    const uint32_t* signs_last = signs + (size_t)(D - 1) * sign_stride;
    if (tid < 256) {
        #pragma unroll
        for (int p = 0; p < P_CTA; ++p) {
            int pid = p0 + p;
            if (pid < N_probes) {
                int row_i = probe_rows[pid];
                int blk0 = row_i >> 8;
                int off0 = row_i & 255;
                int idx = (blk0 << 8) + tid;
                int h_neg = __popc(off0 & tid) & 1;
                int s_neg = (signs_last[idx >> 5] >> (idx & 31)) & 1;
                float val = ((h_neg ^ s_neg) ? -0.0625f : 0.0625f);
                uint32_t src_chunk = idx >> C_SHIFT;
                uint32_t dst_chunk = cperm_last[src_chunk];
                uint32_t dst_idx = (dst_chunk << C_SHIFT) + (tid & (C_CHUNK - 1));
                s_q[p * L + dst_idx] = val;
                if ((tid & (C_CHUNK - 1)) == 0) {
                    uint32_t dblk = dst_idx >> 8;
                    atomicOr(&s_act[dblk >> 5], 1u << (dblk & 31));
                }
            }
        }
    }
    __syncthreads();

    // Rounds D - 2 down to 0 (with exact Round-1 active-block pruning!)
    for (int r = D - 2; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;
        const bool check_active = (r == D - 2);

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            if (check_active && (((s_act[blk >> 5] >> (blk & 31)) & 1u) == 0u)) continue;
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int p = 0; p < P_CTA; ++p) {
                warp_h256_vec128_f32<true, false>(s_q + p * L + base, lane, sb);
            }
        }
        __syncthreads();

        ch_swap_32b<C_CHUNK, P_CTA, THREADS>(s_q, pairs_r, L, tid);
        __syncthreads();
    }

    if (tid < 128) {
        #pragma unroll
        for (int p = 0; p < P_CTA; ++p) {
            int pid = p0 + p;
            if (pid < N_probes) {
                int row_i = probe_rows[pid];
                int ct = probe_ctiles[pid];
                int col = (ct << 7) + tid;
                int s = B_colptr[col], e = B_colptr[col + 1];
                const float* qp = s_q + p * L;
                float dot = 0.0f;
                for (int k = s; k < e; ++k) dot = fmaf(B_vals[k], qp[B_rowidx[k]], dot);
                float inv_sc = 1.0f / scales[(row_i >> 7) * n_ctiles + ct];
                out_codes[(size_t)pid * 128 + tid] = bcf_bucketize_smem(dot * inv_sc, s_mids);
            }
        }
    }
}

// A2. Fastest Interleaved half2 SIMD SMEM BCF Probe Cheater (2*N_H2 probes/CTA)
template <int C_CHUNK, int N_H2, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) bcf_probe_fp16_h2_kernel(
    const int32_t* __restrict__ probe_rows,
    const int32_t* __restrict__ probe_ctiles,
    const uint32_t* __restrict__ chunk_pairs,
    const uint16_t* __restrict__ cperm_last,
    const uint32_t* __restrict__ signs,
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ out_codes,
    int N_probes, int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);
    uint32_t* s_act = reinterpret_cast<uint32_t*>(s_mids + 256);
    __half2* s_q = reinterpret_cast<__half2*>(s_act + 8); // [N_H2][L], 16B aligned

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int p0 = blockIdx.x * (2 * N_H2);
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;
    const int n_ctiles = n >> 7;
    constexpr int C_SHIFT = (C_CHUNK == 4) ? 2 : 3;

    if (tid < 256) s_mids[tid] = mids[tid];
    if (tid < 8) s_act[tid] = 0u;
    for (int i = tid; i < ((N_H2 * L) >> 2); i += THREADS) {
        reinterpret_cast<uint4*>(s_q)[i] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const uint32_t* signs_last = signs + (size_t)(D - 1) * sign_stride;
    if (tid < 256) {
        #pragma unroll
        for (int g = 0; g < N_H2; ++g) {
            int pid0 = p0 + 2 * g;
            if (pid0 < N_probes) {
                int row_i = probe_rows[pid0];
                int idx = ((row_i >> 8) << 8) + tid;
                int neg = (__popc((row_i & 255) & tid) ^ (signs_last[idx >> 5] >> (idx & 31))) & 1;
                uint32_t dst_idx = ((uint32_t)cperm_last[idx >> C_SHIFT] << C_SHIFT) + (tid & (C_CHUNK - 1));
                reinterpret_cast<__half*>(&s_q[g * L + dst_idx])[0] = __float2half(neg ? -0.0625f : 0.0625f);
                if ((tid & (C_CHUNK - 1)) == 0) atomicOr(&s_act[(dst_idx >> 8) >> 5], 1u << ((dst_idx >> 8) & 31));
            }
        }
    }
    __syncthreads();
    if (tid < 256) {
        #pragma unroll
        for (int g = 0; g < N_H2; ++g) {
            int pid1 = p0 + 2 * g + 1;
            if (pid1 < N_probes) {
                int row_i = probe_rows[pid1];
                int idx = ((row_i >> 8) << 8) + tid;
                int neg = (__popc((row_i & 255) & tid) ^ (signs_last[idx >> 5] >> (idx & 31))) & 1;
                uint32_t dst_idx = ((uint32_t)cperm_last[idx >> C_SHIFT] << C_SHIFT) + (tid & (C_CHUNK - 1));
                reinterpret_cast<__half*>(&s_q[g * L + dst_idx])[1] = __float2half(neg ? -0.0625f : 0.0625f);
                if ((tid & (C_CHUNK - 1)) == 0) atomicOr(&s_act[(dst_idx >> 8) >> 5], 1u << ((dst_idx >> 8) & 31));
            }
        }
    }
    __syncthreads();

    for (int r = D - 2; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;
        const bool check_active = (r == D - 2);

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            if (check_active && (((s_act[blk >> 5] >> (blk & 31)) & 1u) == 0u)) continue;
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                warp_h256_vec128_h2<true, false>(s_q + g * L + base, lane, sb);
            }
        }
        __syncthreads();

        ch_swap_32b<C_CHUNK, N_H2, THREADS>(s_q, pairs_r, L, tid);
        __syncthreads();
    }

    if (tid < 128) {
        #pragma unroll
        for (int g = 0; g < N_H2; ++g) {
            for (int hi = 0; hi < 2; ++hi) {
                int pid = p0 + 2 * g + hi;
                if (pid < N_probes) {
                    int row_i = probe_rows[pid];
                    int ct = probe_ctiles[pid];
                    int col = (ct << 7) + tid;
                    int s = B_colptr[col], e = B_colptr[col + 1];
                    const __half2* qp = s_q + g * L;
                    float dot = 0.0f;
                    for (int k = s; k < e; ++k) {
                        __half2 h = qp[B_rowidx[k]];
                        dot = fmaf(B_vals[k], (hi == 0) ? __low2float(h) : __high2float(h), dot);
                    }
                    float inv_sc = 1.0f / scales[(row_i >> 7) * n_ctiles + ct];
                    out_codes[(size_t)pid * 128 + tid] = bcf_bucketize_smem(dot * inv_sc, s_mids);
                }
            }
        }
    }
}

// A3. FP16-SMEM + FP32-acc LDS.128 BCF Probe Cheater (optimal for C=8 LDS.128!)
template <int C_CHUNK, int P_CTA, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) bcf_probe_fp16_f32acc_kernel(
    const int32_t* __restrict__ probe_rows,
    const int32_t* __restrict__ probe_ctiles,
    const uint32_t* __restrict__ chunk_pairs,
    const uint16_t* __restrict__ cperm_last,
    const uint32_t* __restrict__ signs,
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ out_codes,
    int N_probes, int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);
    uint32_t* s_act = reinterpret_cast<uint32_t*>(s_mids + 256);
    __half* s_q = reinterpret_cast<__half*>(s_act + 8); // [P_CTA][L], 16B aligned

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int p0 = blockIdx.x * P_CTA;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;
    const int n_ctiles = n >> 7;
    constexpr int C_SHIFT = (C_CHUNK == 4) ? 2 : 3;

    if (tid < 256) s_mids[tid] = mids[tid];
    if (tid < 8) s_act[tid] = 0u;
    for (int i = tid; i < ((P_CTA * L) >> 3); i += THREADS) {
        reinterpret_cast<uint4*>(s_q)[i] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const uint32_t* signs_last = signs + (size_t)(D - 1) * sign_stride;
    if (tid < 256) {
        #pragma unroll
        for (int p = 0; p < P_CTA; ++p) {
            int pid = p0 + p;
            if (pid < N_probes) {
                int row_i = probe_rows[pid];
                int idx = ((row_i >> 8) << 8) + tid;
                int neg = (__popc((row_i & 255) & tid) ^ (signs_last[idx >> 5] >> (idx & 31))) & 1;
                uint32_t dst_idx = ((uint32_t)cperm_last[idx >> C_SHIFT] << C_SHIFT) + (tid & (C_CHUNK - 1));
                s_q[p * L + dst_idx] = __float2half(neg ? -0.0625f : 0.0625f);
                if ((tid & (C_CHUNK - 1)) == 0) atomicOr(&s_act[(dst_idx >> 8) >> 5], 1u << ((dst_idx >> 8) & 31));
            }
        }
    }
    __syncthreads();

    for (int r = D - 2; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;
        const bool check_active = (r == D - 2);

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            if (check_active && (((s_act[blk >> 5] >> (blk & 31)) & 1u) == 0u)) continue;
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int p = 0; p < P_CTA; ++p) {
                warp_h256_vec128_16b_f32acc<__half, true, false>(s_q + p * L + base, lane, sb);
            }
        }
        __syncthreads();

        ch_swap_16b<C_CHUNK, P_CTA, THREADS>(s_q, pairs_r, L, tid);
        __syncthreads();
    }

    if (tid < 128) {
        #pragma unroll
        for (int p = 0; p < P_CTA; ++p) {
            int pid = p0 + p;
            if (pid < N_probes) {
                int row_i = probe_rows[pid];
                int ct = probe_ctiles[pid];
                int col = (ct << 7) + tid;
                int s = B_colptr[col], e = B_colptr[col + 1];
                const __half* qp = s_q + p * L;
                float dot = 0.0f;
                for (int k = s; k < e; ++k) dot = fmaf(B_vals[k], __half2float(qp[B_rowidx[k]]), dot);
                float inv_sc = 1.0f / scales[(row_i >> 7) * n_ctiles + ct];
                out_codes[(size_t)pid * 128 + tid] = bcf_bucketize_smem(dot * inv_sc, s_mids);
            }
        }
    }
}

// ============================================================================
// PART B: BCF-AWARE BULK / TIME-SHARED REGENERATION CHEATERS (W=0 BEST CASE!)
// ============================================================================

// B1. Exact FP32 SMEM BCF Bulk Regeneration Cheater
template <int C_CHUNK, int C_CTA, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) bcf_bulk_fp32_kernel(
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const uint32_t* __restrict__ chunk_pairs,
    const uint32_t* __restrict__ signs,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ C_out,
    int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);
    float* s_col = reinterpret_cast<float*>(s_mids + 256);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int col0 = blockIdx.x * C_CTA;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];
    for (int i = tid; i < ((C_CTA * L) >> 2); i += THREADS) {
        reinterpret_cast<float4*>(s_col)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        if (col < n) {
            int s = B_colptr[col], e = B_colptr[col + 1];
            float* dst = s_col + c * L;
            for (int k = s + tid; k < e; k += THREADS) dst[B_rowidx[k]] = B_vals[k];
        }
    }
    __syncthreads();

    for (int r = 0; r < D; ++r) {
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        ch_swap_32b<C_CHUNK, C_CTA, THREADS>(s_col, pairs_r, L, tid);
        __syncthreads();

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int c = 0; c < C_CTA; ++c) {
                warp_h256_vec128_f32<false, true>(s_col + c * L + base, lane, sb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        if (col < n) {
            int ct = col >> 7;
            const float* src = s_col + c * L;
            uint8_t* dst = C_out + (size_t)col * L;
            for (int i = tid; i < (L >> 2); i += THREADS) {
                int r0 = i << 2;
                float inv_sc = 1.0f / scales[(r0 >> 7) * n_ctiles + ct];
                float4 v = reinterpret_cast<const float4*>(src)[i];
                uint32_t packed =
                    ((uint32_t)bcf_bucketize_smem(v.x * inv_sc, s_mids)) |
                    ((uint32_t)bcf_bucketize_smem(v.y * inv_sc, s_mids) << 8) |
                    ((uint32_t)bcf_bucketize_smem(v.z * inv_sc, s_mids) << 16) |
                    ((uint32_t)bcf_bucketize_smem(v.w * inv_sc, s_mids) << 24);
                reinterpret_cast<uint32_t*>(dst)[i] = packed;
            }
        }
    }
}

// B2. Fastest Interleaved half2 SIMD SMEM BCF Bulk Regeneration Cheater
template <int C_CHUNK, int N_H2, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) bcf_bulk_fp16_h2_kernel(
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const uint32_t* __restrict__ chunk_pairs,
    const uint32_t* __restrict__ signs,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ C_out,
    int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);
    __half2* s_col = reinterpret_cast<__half2*>(s_mids + 256);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int col0 = blockIdx.x * (2 * N_H2);
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];
    for (int i = tid; i < ((N_H2 * L) >> 2); i += THREADS) {
        reinterpret_cast<uint4*>(s_col)[i] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int c0 = col0 + 2 * g;
        if (c0 < n) {
            int s = B_colptr[c0], e = B_colptr[c0 + 1];
            __half2* dst = s_col + g * L;
            for (int k = s + tid; k < e; k += THREADS)
                reinterpret_cast<__half*>(&dst[B_rowidx[k]])[0] = __float2half(B_vals[k]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int c1 = col0 + 2 * g + 1;
        if (c1 < n) {
            int s = B_colptr[c1], e = B_colptr[c1 + 1];
            __half2* dst = s_col + g * L;
            for (int k = s + tid; k < e; k += THREADS)
                reinterpret_cast<__half*>(&dst[B_rowidx[k]])[1] = __float2half(B_vals[k]);
        }
    }
    __syncthreads();

    for (int r = 0; r < D; ++r) {
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        ch_swap_32b<C_CHUNK, N_H2, THREADS>(s_col, pairs_r, L, tid);
        __syncthreads();

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                warp_h256_vec128_h2<false, true>(s_col + g * L + base, lane, sb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int c0 = col0 + 2 * g, c1 = c0 + 1;
        bool has0 = (c0 < n), has1 = (c1 < n);
        int ct0 = c0 >> 7, ct1 = c1 >> 7;
        const __half2* src = s_col + g * L;
        uint8_t* d0 = has0 ? (C_out + (size_t)c0 * L) : nullptr;
        uint8_t* d1 = has1 ? (C_out + (size_t)c1 * L) : nullptr;
        for (int i = tid; i < (L >> 2); i += THREADS) {
            int r0 = i << 2, rt = r0 >> 7;
            float is0 = has0 ? (1.0f / scales[rt * n_ctiles + ct0]) : 0.f;
            float is1 = has1 ? (1.0f / scales[rt * n_ctiles + ct1]) : 0.f;
            uint4 u = reinterpret_cast<const uint4*>(src)[i];
            const __half2* hp = reinterpret_cast<const __half2*>(&u);
            uint32_t p0 = 0, p1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(hp[k]);
                if (has0) p0 |= ((uint32_t)bcf_bucketize_smem(f.x * is0, s_mids) << (k * 8));
                if (has1) p1 |= ((uint32_t)bcf_bucketize_smem(f.y * is1, s_mids) << (k * 8));
            }
            if (has0) reinterpret_cast<uint32_t*>(d0)[i] = p0;
            if (has1) reinterpret_cast<uint32_t*>(d1)[i] = p1;
        }
    }
}

// B3. FP16-SMEM + FP32-acc LDS.128 BCF Bulk Regeneration Cheater (optimal for C=8 LDS.128!)
template <int C_CHUNK, int C_CTA, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) bcf_bulk_fp16_f32acc_kernel(
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const uint32_t* __restrict__ chunk_pairs,
    const uint32_t* __restrict__ signs,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ C_out,
    int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);
    __half* s_col = reinterpret_cast<__half*>(s_mids + 256);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int col0 = blockIdx.x * C_CTA;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int pair_stride = (L / C_CHUNK) >> 1;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];
    for (int i = tid; i < ((C_CTA * L) >> 3); i += THREADS) {
        reinterpret_cast<uint4*>(s_col)[i] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        if (col < n) {
            int s = B_colptr[col], e = B_colptr[col + 1];
            __half* dst = s_col + c * L;
            for (int k = s + tid; k < e; k += THREADS) dst[B_rowidx[k]] = __float2half(B_vals[k]);
        }
    }
    __syncthreads();

    for (int r = 0; r < D; ++r) {
        const uint32_t* pairs_r = chunk_pairs + (size_t)r * pair_stride;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        ch_swap_16b<C_CHUNK, C_CTA, THREADS>(s_col, pairs_r, L, tid);
        __syncthreads();

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int c = 0; c < C_CTA; ++c) {
                warp_h256_vec128_16b_f32acc<__half, false, true>(s_col + c * L + base, lane, sb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        if (col < n) {
            int ct = col >> 7;
            const __half* src = s_col + c * L;
            uint8_t* dst = C_out + (size_t)col * L;
            for (int i = tid; i < (L >> 2); i += THREADS) {
                int r0 = i << 2;
                float inv_sc = 1.0f / scales[(r0 >> 7) * n_ctiles + ct];
                uint2 u = reinterpret_cast<const uint2*>(src)[i];
                const __half* hp = reinterpret_cast<const __half*>(&u);
                uint32_t packed = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    packed |= ((uint32_t)bcf_bucketize_smem(__half2float(hp[k]) * inv_sc, s_mids) << (k * 8));
                }
                reinterpret_cast<uint32_t*>(dst)[i] = packed;
            }
        }
    }
}

static inline void set_smem_chbcf(const void* func, size_t bytes) {
    if (bytes > 48 * 1024) {
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    }
}

extern "C" {

int launch_bcf_probe_fp32(
    const int32_t* probe_rows, const int32_t* probe_ctiles,
    const uint32_t* chunk_pairs, const uint16_t* cperm_last, const uint32_t* signs,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const float* scales, const float* mids, uint8_t* out_codes,
    int N_probes, int L, int n, int D, int chunk_size, int p_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (p_cta <= 0) p_cta = (L == 51200) ? 1 : ((L == 25600) ? 2 : 4);
    size_t smem = 1056 + (size_t)p_cta * L * sizeof(float);
    int grid = (N_probes + p_cta - 1) / p_cta;
    #define DISPATCH_PF32(C, P) do { \
        set_smem_chbcf((const void*)bcf_probe_fp32_kernel<C, P, THREADS>, smem); \
        bcf_probe_fp32_kernel<C, P, THREADS><<<grid, THREADS, smem, stream>>>( \
            probe_rows, probe_ctiles, chunk_pairs, cperm_last, signs, B_colptr, B_rowidx, B_vals, \
            scales, mids, out_codes, N_probes, L, n, D); \
    } while (0)
    if (chunk_size == 4) {
        if (p_cta == 1) DISPATCH_PF32(4, 1);
        else if (p_cta == 2) DISPATCH_PF32(4, 2);
        else DISPATCH_PF32(4, 4);
    } else {
        if (p_cta == 1) DISPATCH_PF32(8, 1);
        else if (p_cta == 2) DISPATCH_PF32(8, 2);
        else DISPATCH_PF32(8, 4);
    }
    #undef DISPATCH_PF32
    return (int)cudaGetLastError();
}

int launch_bcf_probe_fp16_h2(
    const int32_t* probe_rows, const int32_t* probe_ctiles,
    const uint32_t* chunk_pairs, const uint16_t* cperm_last, const uint32_t* signs,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const float* scales, const float* mids, uint8_t* out_codes,
    int N_probes, int L, int n, int D, int chunk_size, int n_h2, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (n_h2 <= 0) n_h2 = (L == 51200) ? 1 : ((L == 25600) ? 2 : 4);
    size_t smem = 1056 + (size_t)n_h2 * L * sizeof(__half2);
    int grid = (N_probes + 2 * n_h2 - 1) / (2 * n_h2);
    #define DISPATCH_PH2(C, N) do { \
        set_smem_chbcf((const void*)bcf_probe_fp16_h2_kernel<C, N, THREADS>, smem); \
        bcf_probe_fp16_h2_kernel<C, N, THREADS><<<grid, THREADS, smem, stream>>>( \
            probe_rows, probe_ctiles, chunk_pairs, cperm_last, signs, B_colptr, B_rowidx, B_vals, \
            scales, mids, out_codes, N_probes, L, n, D); \
    } while (0)
    if (chunk_size == 4) {
        if (n_h2 == 1) DISPATCH_PH2(4, 1);
        else if (n_h2 == 2) DISPATCH_PH2(4, 2);
        else DISPATCH_PH2(4, 4);
    } else {
        if (n_h2 == 1) DISPATCH_PH2(8, 1);
        else if (n_h2 == 2) DISPATCH_PH2(8, 2);
        else DISPATCH_PH2(8, 4);
    }
    #undef DISPATCH_PH2
    return (int)cudaGetLastError();
}

int launch_bcf_probe_fp16_f32acc(
    const int32_t* probe_rows, const int32_t* probe_ctiles,
    const uint32_t* chunk_pairs, const uint16_t* cperm_last, const uint32_t* signs,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const float* scales, const float* mids, uint8_t* out_codes,
    int N_probes, int L, int n, int D, int chunk_size, int p_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (p_cta <= 0) p_cta = (L == 51200) ? 2 : 4;
    size_t smem = 1056 + (size_t)p_cta * L * sizeof(__half);
    int grid = (N_probes + p_cta - 1) / p_cta;
    #define DISPATCH_PF16(C, P) do { \
        set_smem_chbcf((const void*)bcf_probe_fp16_f32acc_kernel<C, P, THREADS>, smem); \
        bcf_probe_fp16_f32acc_kernel<C, P, THREADS><<<grid, THREADS, smem, stream>>>( \
            probe_rows, probe_ctiles, chunk_pairs, cperm_last, signs, B_colptr, B_rowidx, B_vals, \
            scales, mids, out_codes, N_probes, L, n, D); \
    } while (0)
    if (chunk_size == 4) {
        if (p_cta == 2) DISPATCH_PF16(4, 2);
        else DISPATCH_PF16(4, 4);
    } else {
        if (p_cta == 2) DISPATCH_PF16(8, 2);
        else DISPATCH_PF16(8, 4);
    }
    #undef DISPATCH_PF16
    return (int)cudaGetLastError();
}

int launch_bcf_bulk_fp32(
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint32_t* chunk_pairs, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int chunk_size, int c_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (c_cta <= 0) c_cta = (L == 51200) ? 1 : ((L == 25600) ? 2 : 4);
    size_t smem = 1024 + (size_t)c_cta * L * sizeof(float);
    int grid = (n + c_cta - 1) / c_cta;
    #define DISPATCH_BF32(C, K) do { \
        set_smem_chbcf((const void*)bcf_bulk_fp32_kernel<C, K, THREADS>, smem); \
        bcf_bulk_fp32_kernel<C, K, THREADS><<<grid, THREADS, smem, stream>>>( \
            B_colptr, B_rowidx, B_vals, chunk_pairs, signs, scales, mids, C_out, L, n, D); \
    } while (0)
    if (chunk_size == 4) {
        if (c_cta == 1) DISPATCH_BF32(4, 1);
        else if (c_cta == 2) DISPATCH_BF32(4, 2);
        else DISPATCH_BF32(4, 4);
    } else {
        if (c_cta == 1) DISPATCH_BF32(8, 1);
        else if (c_cta == 2) DISPATCH_BF32(8, 2);
        else DISPATCH_BF32(8, 4);
    }
    #undef DISPATCH_BF32
    return (int)cudaGetLastError();
}

int launch_bcf_bulk_fp16_h2(
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint32_t* chunk_pairs, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int chunk_size, int n_h2, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (n_h2 <= 0) n_h2 = (L == 51200) ? 1 : ((L == 25600) ? 2 : 4);
    size_t smem = 1024 + (size_t)n_h2 * L * sizeof(__half2);
    int grid = (n + 2 * n_h2 - 1) / (2 * n_h2);
    #define DISPATCH_BH2(C, N) do { \
        set_smem_chbcf((const void*)bcf_bulk_fp16_h2_kernel<C, N, THREADS>, smem); \
        bcf_bulk_fp16_h2_kernel<C, N, THREADS><<<grid, THREADS, smem, stream>>>( \
            B_colptr, B_rowidx, B_vals, chunk_pairs, signs, scales, mids, C_out, L, n, D); \
    } while (0)
    if (chunk_size == 4) {
        if (n_h2 == 1) DISPATCH_BH2(4, 1);
        else if (n_h2 == 2) DISPATCH_BH2(4, 2);
        else DISPATCH_BH2(4, 4);
    } else {
        if (n_h2 == 1) DISPATCH_BH2(8, 1);
        else if (n_h2 == 2) DISPATCH_BH2(8, 2);
        else DISPATCH_BH2(8, 4);
    }
    #undef DISPATCH_BH2
    return (int)cudaGetLastError();
}

int launch_bcf_bulk_fp16_f32acc(
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint32_t* chunk_pairs, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int chunk_size, int c_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (c_cta <= 0) c_cta = (L == 51200) ? 2 : 4;
    size_t smem = 1024 + (size_t)c_cta * L * sizeof(__half);
    int grid = (n + c_cta - 1) / c_cta;
    #define DISPATCH_BF16(C, K) do { \
        set_smem_chbcf((const void*)bcf_bulk_fp16_f32acc_kernel<C, K, THREADS>, smem); \
        bcf_bulk_fp16_f32acc_kernel<C, K, THREADS><<<grid, THREADS, smem, stream>>>( \
            B_colptr, B_rowidx, B_vals, chunk_pairs, signs, scales, mids, C_out, L, n, D); \
    } while (0)
    if (chunk_size == 4) {
        if (c_cta == 2) DISPATCH_BF16(4, 2);
        else DISPATCH_BF16(4, 4);
    } else {
        if (c_cta == 2) DISPATCH_BF16(8, 2);
        else DISPATCH_BF16(8, 4);
    }
    #undef DISPATCH_BF16
    return (int)cudaGetLastError();
}

} // extern "C"
