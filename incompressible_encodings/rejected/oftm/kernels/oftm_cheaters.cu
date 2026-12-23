#include "oftm_common.cuh"
#include <stdio.h>

// ============================================================================
// ADVERSARIAL CHEATER CUDA KERNELS (sm_90a, H100 NVL)
//
// Part A: Sparse 128-B Probe Cheaters (compute q_i = Q^T e_i + dot 128 cols of B + cb75)
//   1. cheater_probe_fp32_smem    : Exact FP32 SMEM (round-0 O(256) shortcut + R1 active-blk prune)
//   2. cheater_probe_fp16_h2_smem : Interleaved half2 SIMD SMEM (2 or 4 probes/CTA)
//   3. cheater_probe_tc_h16_smem  : Tensor-Core H_16 x H_16 FP16 SMEM
//
// Part B: Bulk / Time-Shared Regeneration Cheaters (compute C = cb75(Q(W + B)))
//   1. cheater_bulk_smem_fp32     : Exact FP32 SMEM-blocked columns (W=0 or W_read)
//   2. cheater_bulk_smem_fp16_h2  : Interleaved half2 SIMD SMEM-blocked columns (W=0 or W_read)
//   3. cheater_bulk_smem_tc_h16   : Tensor-Core H_16 x H_16 SMEM-blocked columns (W=0 or W_read)
//   4. cheater_bulk_l2_fp16       : Fused gather-Pi + H_256 L2-blocked FP16 (64-col tile in 50MB L2)
//   5. cheater_bulk_l2_fp32       : Fused gather-Pi + H_256 L2-blocked FP32 (64-col tile in 50MB L2)
// ============================================================================

// Helper: pre-sign warp_h256 (for forward Q: F_r(v) = H_256(s_r * Pi_r v))
static __device__ __forceinline__ void warp_h256_f32_presign(
    float v[8], int lane, const uint32_t* __restrict__ signs_blk)
{
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t sw = signs_blk[k];
        uint32_t sbit = ((sw >> lane) & 1u) << 31;
        v[k] = u32_as_f32(f32_as_u32(v[k]) ^ sbit);
    }
    warp_h256_f32<false>(v, lane, nullptr);
}

static __device__ __forceinline__ void warp_h256_h2_presign(
    __half2 v[8], int lane, const uint32_t* __restrict__ signs_blk)
{
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t sw = signs_blk[k];
        uint32_t sbit = ((sw >> lane) & 1u) ? 0x80008000u : 0u;
        v[k] = u32_as_h2(h2_as_u32(v[k]) ^ sbit);
    }
    warp_h256_h2<false>(v, lane, nullptr);
}

// ============================================================================
// PART A: SPARSE 128-B PROBE CHEATERS
// ============================================================================

// ----------------------------------------------------------------------------
// A1. Exact FP32 SMEM Probe Cheater (P_CTA probes per CTA)
//     Gives cheater BOTH Round-0 O(256) sparse init AND Round-1 active-block mask!
// ----------------------------------------------------------------------------
template <int P_CTA, int THREADS>
__global__ void cheater_probe_fp32_smem_kernel(
    const int32_t* __restrict__ probe_rows,   // [N_probes]
    const int32_t* __restrict__ probe_ctiles, // [N_probes]
    const uint32_t* __restrict__ pairs,       // [D, L/2]
    const uint16_t* __restrict__ perm_last,   // [L] = Pi_{D-1}
    const uint32_t* __restrict__ signs,       // [D, L/32]
    const int32_t* __restrict__ B_colptr,     // [n + 1]
    const uint16_t* __restrict__ B_rowidx,    // [nnz]
    const float* __restrict__ B_vals,         // [nnz]
    const float* __restrict__ scales,         // [L/128, n/128]
    const float* __restrict__ mids,           // [256]
    uint8_t* __restrict__ out_codes,          // [N_probes, 128]
    int N_probes, int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);           // 256 floats = 1 KiB
    uint32_t* s_act = reinterpret_cast<uint32_t*>(s_mids + 256);  // 8 uint32 (up to 256 blocks)
    float* s_q = reinterpret_cast<float*>(s_act + 8);             // [P_CTA][L]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int p0 = blockIdx.x * P_CTA;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];
    if (tid < 8) s_act[tid] = 0u;
    // Zero s_q
    for (int i = tid; i < (P_CTA * L >> 2); i += THREADS) {
        reinterpret_cast<float4*>(s_q)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    // Round 0 (r = D - 1): O(256) sparse init of F_{D-1}^T e_{row_i} = Pi_{D-1}(s_{D-1} * H_256(e_{row_i}))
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
                uint32_t dst = perm_last[idx];
                s_q[p * L + dst] = val;
                if constexpr (P_CTA == 1) {
                    uint32_t dblk = dst >> 8;
                    atomicOr(&s_act[dblk >> 5], 1u << (dblk & 31));
                }
            }
        }
    }
    __syncthreads();

    // Rounds r = D - 2 down to 0
    for (int r = D - 2; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;
        const bool check_active = (P_CTA == 1) && (r == D - 2);

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            if (check_active && (((s_act[blk >> 5] >> (blk & 31)) & 1u) == 0u)) {
                continue;
            }
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int p = 0; p < P_CTA; ++p) {
                float* bp = s_q + p * L + base;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = bp[(k << 5) + lane];
                warp_h256_f32<true>(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = v[k];
            }
        }
        __syncthreads();

        for (int pair_i = tid; pair_i < half_L; pair_i += THREADS) {
            uint32_t ab = pairs_r[pair_i];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int p = 0; p < P_CTA; ++p) {
                float* sp = s_q + p * L;
                float va = sp[a];
                float vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();
    }

    // Dot q_i with 128 columns of B (CSC) + cb75 bucketize
    if (tid < 128) {
        #pragma unroll
        for (int p = 0; p < P_CTA; ++p) {
            int pid = p0 + p;
            if (pid < N_probes) {
                int row_i = probe_rows[pid];
                int ct = probe_ctiles[pid];
                int col = (ct << 7) + tid;
                int start = B_colptr[col];
                int end = B_colptr[col + 1];
                const float* qp = s_q + p * L;
                float dot = 0.0f;
                for (int e = start; e < end; ++e) {
                    dot = fmaf(B_vals[e], qp[B_rowidx[e]], dot);
                }
                float inv_sc = 1.0f / scales[(row_i >> 7) * n_ctiles + ct];
                out_codes[(size_t)pid * 128 + tid] = cb75_bucketize_smem(dot * inv_sc, s_mids);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// A2. Fast FP16 half2 SIMD SMEM Probe Cheater (2*N_H2 probes per CTA)
// ----------------------------------------------------------------------------
template <int N_H2, int THREADS>
__global__ void cheater_probe_fp16_h2_smem_kernel(
    const int32_t* __restrict__ probe_rows,
    const int32_t* __restrict__ probe_ctiles,
    const uint32_t* __restrict__ pairs,
    const uint16_t* __restrict__ perm_last,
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
    float* s_mids = reinterpret_cast<float*>(smem_raw);          // 256 floats = 1 KiB
    __half2* s_q = reinterpret_cast<__half2*>(s_mids + 256);     // [N_H2][L]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int p0 = blockIdx.x * (2 * N_H2);
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];
    for (int i = tid; i < (N_H2 * L >> 2); i += THREADS) {
        reinterpret_cast<uint4*>(s_q)[i] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // Round 0 sparse scatter for both halves of each half2 lane (sequential half0 then half1 avoids race!)
    const uint32_t* signs_last = signs + (size_t)(D - 1) * sign_stride;
    if (tid < 256) {
        #pragma unroll
        for (int g = 0; g < N_H2; ++g) {
            int pid0 = p0 + 2 * g;
            if (pid0 < N_probes) {
                int row_i = probe_rows[pid0];
                int idx = ((row_i >> 8) << 8) + tid;
                int neg = (__popc((row_i & 255) & tid) ^ (signs_last[idx >> 5] >> (idx & 31))) & 1;
                __half val = __float2half(neg ? -0.0625f : 0.0625f);
                uint32_t dst = perm_last[idx];
                reinterpret_cast<__half*>(&s_q[g * L + dst])[0] = val;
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
                __half val = __float2half(neg ? -0.0625f : 0.0625f);
                uint32_t dst = perm_last[idx];
                reinterpret_cast<__half*>(&s_q[g * L + dst])[1] = val;
            }
        }
    }
    __syncthreads();

    // Rounds D - 2 down to 0 in half2 SIMD
    for (int r = D - 2; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                __half2* bp = s_q + g * L + base;
                __half2 v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = bp[(k << 5) + lane];
                warp_h256_h2<true>(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = v[k];
            }
        }
        __syncthreads();

        for (int pair_i = tid; pair_i < half_L; pair_i += THREADS) {
            uint32_t ab = pairs_r[pair_i];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                __half2* sp = s_q + g * L;
                __half2 va = sp[a];
                __half2 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();
    }

    // Dot with 128 columns of B + cb75 bucketize
    if (tid < 128) {
        #pragma unroll
        for (int g = 0; g < N_H2; ++g) {
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                int pid = p0 + 2 * g + half_idx;
                if (pid < N_probes) {
                    int row_i = probe_rows[pid];
                    int ct = probe_ctiles[pid];
                    int col = (ct << 7) + tid;
                    int start = B_colptr[col];
                    int end = B_colptr[col + 1];
                    const __half2* qp = s_q + g * L;
                    float dot = 0.0f;
                    for (int e = start; e < end; ++e) {
                        __half2 h = qp[B_rowidx[e]];
                        float qv = (half_idx == 0) ? __low2float(h) : __high2float(h);
                        dot = fmaf(B_vals[e], qv, dot);
                    }
                    float inv_sc = 1.0f / scales[(row_i >> 7) * n_ctiles + ct];
                    out_codes[(size_t)pid * 128 + tid] = cb75_bucketize_smem(dot * inv_sc, s_mids);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// A3. Tensor-Core H_16 x H_16 SMEM Probe Cheater (P_CTA probes per CTA in FP16 SMEM)
// ----------------------------------------------------------------------------
template <int P_CTA, int THREADS>
__global__ void cheater_probe_tc_h16_smem_kernel(
    const int32_t* __restrict__ probe_rows,
    const int32_t* __restrict__ probe_ctiles,
    const uint32_t* __restrict__ pairs,
    const uint16_t* __restrict__ perm_last,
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
    float* s_mids = reinterpret_cast<float*>(smem_raw);       // 1 KiB
    __half* s_q = reinterpret_cast<__half*>(s_mids + 256);    // [P_CTA][L]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int p0 = blockIdx.x * P_CTA;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int n_ctiles = n >> 7;

    H16TCFragments h16;
    h16.init(lane);

    if (tid < 256) s_mids[tid] = mids[tid];
    for (int i = tid; i < (P_CTA * L >> 3); i += THREADS) {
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
                uint32_t dst = perm_last[idx];
                s_q[p * L + dst] = __float2half(neg ? -0.0625f : 0.0625f);
            }
        }
    }
    __syncthreads();

    for (int r = D - 2; r >= 0; --r) {
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int p = 0; p < P_CTA; ++p) {
                warp_h256_tc_f16<true, false>(s_q + p * L + base, lane, h16, sb);
            }
        }
        __syncthreads();

        for (int pair_i = tid; pair_i < half_L; pair_i += THREADS) {
            uint32_t ab = pairs_r[pair_i];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int p = 0; p < P_CTA; ++p) {
                __half* sp = s_q + p * L;
                __half va = sp[a];
                __half vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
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
                int start = B_colptr[col];
                int end = B_colptr[col + 1];
                const __half* qp = s_q + p * L;
                float dot = 0.0f;
                for (int e = start; e < end; ++e) {
                    dot = fmaf(B_vals[e], __half2float(qp[B_rowidx[e]]), dot);
                }
                float inv_sc = 1.0f / scales[(row_i >> 7) * n_ctiles + ct];
                out_codes[(size_t)pid * 128 + tid] = cb75_bucketize_smem(dot * inv_sc, s_mids);
            }
        }
    }
}

// ============================================================================
// PART B: BULK / TIME-SHARED REGENERATION CHEATERS (C = cb75(Q(W + B)))
// Column-major C_out[n, L] gives 100% coalesced HBM writes (best case for cheater!).
// READ_W == false: W=0 worst-case upper bound (zero W HBM read, only adds sparse B).
// READ_W == true : reads 1B/wt uint8/FP8 W_col[n, L] (dequantized via float scale) + adds B.
// ============================================================================

// ----------------------------------------------------------------------------
// B1. Exact FP32 SMEM-Blocked Bulk Regeneration Cheater
// ----------------------------------------------------------------------------
template <int C_CTA, bool READ_W, int THREADS>
__global__ void cheater_bulk_smem_fp32_kernel(
    const uint8_t* __restrict__ W_in,         // [n, L] col-major (used if READ_W; 1B/wt)
    const int32_t* __restrict__ B_colptr,     // [n + 1]
    const uint16_t* __restrict__ B_rowidx,    // [nnz]
    const float* __restrict__ B_vals,         // [nnz]
    const uint32_t* __restrict__ pairs,       // [D, L/2]
    const uint32_t* __restrict__ signs,       // [D, L/32]
    const float* __restrict__ scales,         // [L/128, n/128]
    const float* __restrict__ mids,           // [256]
    uint8_t* __restrict__ C_out,              // [n, L] col-major
    int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);       // 1 KiB
    float* s_col = reinterpret_cast<float*>(s_mids + 256);    // [C_CTA][L]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int col0 = blockIdx.x * C_CTA;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];

    // Initialize SMEM columns from W (or 0) + sparse B
    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        float* dst = s_col + c * L;
        if constexpr (READ_W) {
            if (col < n) {
                const uint8_t* wsrc = W_in + (size_t)col * L;
                for (int i = tid; i < (L >> 2); i += THREADS) {
                    uint32_t w4 = reinterpret_cast<const uint32_t*>(wsrc)[i];
                    float4 f4;
                    f4.x = ((int)(w4 & 0xFF) - 128) * 1e-4f;
                    f4.y = ((int)((w4 >> 8) & 0xFF) - 128) * 1e-4f;
                    f4.z = ((int)((w4 >> 16) & 0xFF) - 128) * 1e-4f;
                    f4.w = ((int)((w4 >> 24) & 0xFF) - 128) * 1e-4f;
                    reinterpret_cast<float4*>(dst)[i] = f4;
                }
            }
        } else {
            for (int i = tid; i < (L >> 2); i += THREADS) {
                reinterpret_cast<float4*>(dst)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }
    __syncthreads();

    // Scatter sparse B into SMEM columns (no collisions within a column since rows are distinct!)
    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        if (col < n) {
            int start = B_colptr[col];
            int end = B_colptr[col + 1];
            float* dst = s_col + c * L;
            for (int e = start + tid; e < end; e += THREADS) {
                dst[B_rowidx[e]] += B_vals[e];
            }
        }
    }
    __syncthreads();

    // Forward Q = F_{D-1} ... F_0 where F_r(v) = H_256(s_r * Pi_r v)
    for (int r = 0; r < D; ++r) {
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int c = 0; c < C_CTA; ++c) {
                float* sp = s_col + c * L;
                float va = sp[a];
                float vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int c = 0; c < C_CTA; ++c) {
                float* bp = s_col + c * L + base;
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = bp[(k << 5) + lane];
                warp_h256_f32_presign(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = v[k];
            }
        }
        __syncthreads();
    }

    // Quantize to cb75 using stored tile scales and write coalesced uint8_t C_out[col, row]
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
                    ((uint32_t)cb75_bucketize_smem(v.x * inv_sc, s_mids)) |
                    ((uint32_t)cb75_bucketize_smem(v.y * inv_sc, s_mids) << 8) |
                    ((uint32_t)cb75_bucketize_smem(v.z * inv_sc, s_mids) << 16) |
                    ((uint32_t)cb75_bucketize_smem(v.w * inv_sc, s_mids) << 24);
                reinterpret_cast<uint32_t*>(dst)[i] = packed;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// B2. Fast Interleaved FP16 half2 SIMD SMEM-Blocked Bulk Regeneration Cheater
//     Packs 2 columns into each half2 (N_H2 = 1 -> 2 cols/CTA = 200 KiB for L=51200;
//     N_H2 = 2 -> 4 cols/CTA for L=25600; N_H2 = 4 -> 8 cols/CTA for L<=10240!)
// ----------------------------------------------------------------------------
template <int N_H2, bool READ_W, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) cheater_bulk_smem_fp16_h2_kernel(
    const uint8_t* __restrict__ W_in,
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ signs,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ C_out,
    int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);       // 1 KiB
    __half2* s_col = reinterpret_cast<__half2*>(s_mids + 256);// [N_H2][L]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int col0 = blockIdx.x * (2 * N_H2);
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int n_ctiles = n >> 7;

    if (tid < 256) s_mids[tid] = mids[tid];

    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        __half2* dst = s_col + g * L;
        if constexpr (READ_W) {
            int c0 = col0 + 2 * g;
            int c1 = c0 + 1;
            const uint8_t* w0 = (c0 < n) ? (W_in + (size_t)c0 * L) : nullptr;
            const uint8_t* w1 = (c1 < n) ? (W_in + (size_t)c1 * L) : nullptr;
            for (int i = tid; i < (L >> 2); i += THREADS) {
                uint32_t a4 = w0 ? reinterpret_cast<const uint32_t*>(w0)[i] : 0u;
                uint32_t b4 = w1 ? reinterpret_cast<const uint32_t*>(w1)[i] : 0u;
                int base = i << 2;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float fa = ((int)((a4 >> (k * 8)) & 0xFF) - 128) * 1e-4f;
                    float fb = ((int)((b4 >> (k * 8)) & 0xFF) - 128) * 1e-4f;
                    dst[base + k] = __float22half2_rn(make_float2(fa, fb));
                }
            }
        } else {
            for (int i = tid; i < (L >> 2); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = make_uint4(0, 0, 0, 0);
            }
        }
    }
    __syncthreads();

    // Scatter sparse B (sequential half0 then half1 avoids any 2-byte race on same half2!)
    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int c0 = col0 + 2 * g;
        if (c0 < n) {
            int s = B_colptr[c0], e = B_colptr[c0 + 1];
            __half2* dst = s_col + g * L;
            for (int idx = s + tid; idx < e; idx += THREADS) {
                __half* hp = reinterpret_cast<__half*>(&dst[B_rowidx[idx]]);
                hp[0] = __float2half(__half2float(hp[0]) + B_vals[idx]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int c1 = col0 + 2 * g + 1;
        if (c1 < n) {
            int s = B_colptr[c1], e = B_colptr[c1 + 1];
            __half2* dst = s_col + g * L;
            for (int idx = s + tid; idx < e; idx += THREADS) {
                __half* hp = reinterpret_cast<__half*>(&dst[B_rowidx[idx]]);
                hp[1] = __float2half(__half2float(hp[1]) + B_vals[idx]);
            }
        }
    }
    __syncthreads();

    // Forward Q in half2 SIMD
    for (int r = 0; r < D; ++r) {
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                __half2* sp = s_col + g * L;
                __half2 va = sp[a];
                __half2 vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int g = 0; g < N_H2; ++g) {
                __half2* bp = s_col + g * L + base;
                __half2 v[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = bp[(k << 5) + lane];
                warp_h256_h2_presign(v, lane, sb);
                #pragma unroll
                for (int k = 0; k < 8; ++k) bp[(k << 5) + lane] = v[k];
            }
        }
        __syncthreads();
    }

    // Quantize both columns of each half2 and write coalesced uint32_t (4 bytes)
    #pragma unroll
    for (int g = 0; g < N_H2; ++g) {
        int c0 = col0 + 2 * g;
        int c1 = c0 + 1;
        bool has0 = (c0 < n), has1 = (c1 < n);
        int ct0 = c0 >> 7, ct1 = c1 >> 7;
        const __half2* src = s_col + g * L;
        uint8_t* d0 = has0 ? (C_out + (size_t)c0 * L) : nullptr;
        uint8_t* d1 = has1 ? (C_out + (size_t)c1 * L) : nullptr;
        for (int i = tid; i < (L >> 2); i += THREADS) {
            int r0 = i << 2;
            int rt = r0 >> 7;
            float is0 = has0 ? (1.0f / scales[rt * n_ctiles + ct0]) : 0.f;
            float is1 = has1 ? (1.0f / scales[rt * n_ctiles + ct1]) : 0.f;
            uint32_t p0 = 0, p1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(src[r0 + k]);
                if (has0) p0 |= ((uint32_t)cb75_bucketize_smem(f.x * is0, s_mids) << (k * 8));
                if (has1) p1 |= ((uint32_t)cb75_bucketize_smem(f.y * is1, s_mids) << (k * 8));
            }
            if (has0) reinterpret_cast<uint32_t*>(d0)[i] = p0;
            if (has1) reinterpret_cast<uint32_t*>(d1)[i] = p1;
        }
    }
}

// ----------------------------------------------------------------------------
// B3. Tensor-Core H_16 x H_16 SMEM-Blocked Bulk Regeneration Cheater
// ----------------------------------------------------------------------------
template <int C_CTA, bool READ_W, int THREADS>
__global__ void __launch_bounds__(THREADS, 1) cheater_bulk_smem_tc_h16_kernel(
    const uint8_t* __restrict__ W_in,
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    const uint32_t* __restrict__ pairs,
    const uint32_t* __restrict__ signs,
    const float* __restrict__ scales,
    const float* __restrict__ mids,
    uint8_t* __restrict__ C_out,
    int L, int n, int D)
{
    extern __shared__ char smem_raw[];
    float* s_mids = reinterpret_cast<float*>(smem_raw);       // 1 KiB
    __half* s_col = reinterpret_cast<__half*>(s_mids + 256);  // [C_CTA][L]

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = THREADS >> 5;
    const int col0 = blockIdx.x * C_CTA;
    const int half_L = L >> 1;
    const int n_blk = L >> 8;
    const int sign_stride = L >> 5;
    const int n_ctiles = n >> 7;

    H16TCFragments h16;
    h16.init(lane);

    if (tid < 256) s_mids[tid] = mids[tid];

    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        __half* dst = s_col + c * L;
        if constexpr (READ_W) {
            if (col < n) {
                const uint8_t* wsrc = W_in + (size_t)col * L;
                for (int i = tid; i < (L >> 2); i += THREADS) {
                    uint32_t w4 = reinterpret_cast<const uint32_t*>(wsrc)[i];
                    int base = i << 2;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dst[base + k] = __float2half(((int)((w4 >> (k * 8)) & 0xFF) - 128) * 1e-4f);
                    }
                }
            }
        } else {
            for (int i = tid; i < (L >> 3); i += THREADS) {
                reinterpret_cast<uint4*>(dst)[i] = make_uint4(0, 0, 0, 0);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int c = 0; c < C_CTA; ++c) {
        int col = col0 + c;
        if (col < n) {
            int s = B_colptr[col], e = B_colptr[col + 1];
            __half* dst = s_col + c * L;
            for (int idx = s + tid; idx < e; idx += THREADS) {
                dst[B_rowidx[idx]] = __float2half(__half2float(dst[B_rowidx[idx]]) + B_vals[idx]);
            }
        }
    }
    __syncthreads();

    for (int r = 0; r < D; ++r) {
        const uint32_t* pairs_r = pairs + (size_t)r * half_L;
        const uint32_t* signs_r = signs + (size_t)r * sign_stride;

        for (int p = tid; p < half_L; p += THREADS) {
            uint32_t ab = pairs_r[p];
            uint32_t a = ab & 0xFFFFu;
            uint32_t b = ab >> 16;
            #pragma unroll
            for (int c = 0; c < C_CTA; ++c) {
                __half* sp = s_col + c * L;
                __half va = sp[a];
                __half vb = sp[b];
                sp[a] = vb;
                sp[b] = va;
            }
        }
        __syncthreads();

        for (int blk = wid; blk < n_blk; blk += n_warps) {
            const uint32_t* sb = signs_r + (blk << 3);
            const int base = blk << 8;
            #pragma unroll
            for (int c = 0; c < C_CTA; ++c) {
                warp_h256_tc_f16<false, true>(s_col + c * L + base, lane, h16, sb);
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
                uint32_t packed = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    packed |= ((uint32_t)cb75_bucketize_smem(__half2float(src[r0 + k]) * inv_sc, s_mids) << (k * 8));
                }
                reinterpret_cast<uint32_t*>(dst)[i] = packed;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// B4 & B5. L2-Blocked Bulk Regeneration Cheater (FP16 and FP32!)
//   Processes a tile of `B_COLS` (e.g. 64) columns in a ping-pong L2-resident
//   buffer `buf[2][B_COLS, L]` (~6.4-12.8 MB << 50 MB L2!).
//   Each round fuses gather(Pi_r) + sign(s_r) + H_256 + coalesced store (or cb75 quantize on last round)!
// ----------------------------------------------------------------------------
template <typename T>
__global__ void bulk_l2_init_b_kernel(
    T* __restrict__ buf,
    const int32_t* __restrict__ B_colptr,
    const uint16_t* __restrict__ B_rowidx,
    const float* __restrict__ B_vals,
    int col_start, int b_cols, int L)
{
    int c = blockIdx.x;
    if (c >= b_cols) return;
    int col = col_start + c;
    T* dst = buf + (size_t)c * L;
    // Note: buf is zeroed via cudaMemsetAsync or explicit zero kernel before scatter
    int s = B_colptr[col], e = B_colptr[col + 1];
    for (int idx = s + threadIdx.x; idx < e; idx += blockDim.x) {
        if constexpr (sizeof(T) == 4) {
            dst[B_rowidx[idx]] = B_vals[idx];
        } else {
            dst[B_rowidx[idx]] = __float2half(B_vals[idx]);
        }
    }
}

template <typename T, bool LAST_ROUND>
__global__ void bulk_l2_round_kernel(
    const T* __restrict__ src,               // [b_cols, L]
    T* __restrict__ dst,                     // [b_cols, L] (unused if LAST_ROUND)
    uint8_t* __restrict__ C_out,             // [n, L] col-major (used if LAST_ROUND)
    const uint16_t* __restrict__ perm_r,     // [L]
    const uint32_t* __restrict__ signs_r,    // [L/32]
    const float* __restrict__ scales,        // [L/128, n/128]
    const float* __restrict__ mids,          // [256]
    int col_start, int b_cols, int L, int n)
{
    __shared__ float s_mids[256];
    if constexpr (LAST_ROUND) {
        if (threadIdx.x < 256) s_mids[threadIdx.x] = mids[threadIdx.x];
        __syncthreads();
    }

    // 1 warp per 256-element block (blockIdx.x = blk_group, blockIdx.y = c in [0, b_cols))
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int blk = blockIdx.x * n_warps + wid;
    const int c = blockIdx.y;
    if (blk >= (L >> 8) || c >= b_cols) return;

    const int base = blk << 8;
    const T* s_row = src + (size_t)c * L;
    const uint32_t* sb = signs_r + (blk << 3);

    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int j = base + (k << 5) + lane;
        uint32_t src_idx = perm_r[j];
        if constexpr (sizeof(T) == 4) {
            v[k] = __ldg(&s_row[src_idx]);
        } else {
            v[k] = __half2float(__ldg(&s_row[src_idx]));
        }
    }

    warp_h256_f32_presign(v, lane, sb);

    if constexpr (!LAST_ROUND) {
        T* d_row = dst + (size_t)c * L + base;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if constexpr (sizeof(T) == 4) {
                d_row[(k << 5) + lane] = v[k];
            } else {
                d_row[(k << 5) + lane] = __float2half(v[k]);
            }
        }
    } else {
        int col = col_start + c;
        int ct = col >> 7;
        int n_ctiles = n >> 7;
        // 256-element block spans TWO 128-row scale tiles: rt0 = blk*2 (k=0..3), rt1 = blk*2+1 (k=4..7)!
        float inv_sc0 = 1.0f / scales[(blk * 2) * n_ctiles + ct];
        float inv_sc1 = 1.0f / scales[(blk * 2 + 1) * n_ctiles + ct];
        uint8_t* out_row = C_out + (size_t)col * L + base;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_row[(k << 5) + lane] = cb75_bucketize_smem(v[k] * inv_sc0, s_mids);
        }
        #pragma unroll
        for (int k = 4; k < 8; ++k) {
            out_row[(k << 5) + lane] = cb75_bucketize_smem(v[k] * inv_sc1, s_mids);
        }
    }
}

// ============================================================================
// C API Launch Wrappers
// ============================================================================
static inline void set_smem_ch(const void* func, size_t bytes) {
    if (bytes > 48 * 1024) {
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    }
}

extern "C" {

int launch_cheater_probe_fp32(
    const int32_t* probe_rows, const int32_t* probe_ctiles,
    const uint32_t* pairs, const uint16_t* perm_last, const uint32_t* signs,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const float* scales, const float* mids, uint8_t* out_codes,
    int N_probes, int L, int n, int D, int p_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (p_cta <= 0) {
        if (L == 51200) p_cta = 1;
        else if (L == 25600) p_cta = 2;
        else p_cta = 4;
    }
    size_t smem = 256 * sizeof(float) + 8 * sizeof(uint32_t) + (size_t)p_cta * L * sizeof(float);
    int grid = (N_probes + p_cta - 1) / p_cta;
    if (p_cta == 1) {
        set_smem_ch((const void*)cheater_probe_fp32_smem_kernel<1, THREADS>, smem);
        cheater_probe_fp32_smem_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    } else if (p_cta == 2) {
        set_smem_ch((const void*)cheater_probe_fp32_smem_kernel<2, THREADS>, smem);
        cheater_probe_fp32_smem_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    } else {
        set_smem_ch((const void*)cheater_probe_fp32_smem_kernel<4, THREADS>, smem);
        cheater_probe_fp32_smem_kernel<4, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    }
    return (int)cudaGetLastError();
}

int launch_cheater_probe_fp16_h2(
    const int32_t* probe_rows, const int32_t* probe_ctiles,
    const uint32_t* pairs, const uint16_t* perm_last, const uint32_t* signs,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const float* scales, const float* mids, uint8_t* out_codes,
    int N_probes, int L, int n, int D, int n_h2, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (n_h2 <= 0) {
        if (L == 51200) n_h2 = 1;
        else if (L == 25600) n_h2 = 2;
        else n_h2 = 4;
    }
    size_t smem = 256 * sizeof(float) + (size_t)n_h2 * L * sizeof(__half2);
    int grid = (N_probes + 2 * n_h2 - 1) / (2 * n_h2);
    if (n_h2 == 1) {
        set_smem_ch((const void*)cheater_probe_fp16_h2_smem_kernel<1, THREADS>, smem);
        cheater_probe_fp16_h2_smem_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    } else if (n_h2 == 2) {
        set_smem_ch((const void*)cheater_probe_fp16_h2_smem_kernel<2, THREADS>, smem);
        cheater_probe_fp16_h2_smem_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    } else {
        set_smem_ch((const void*)cheater_probe_fp16_h2_smem_kernel<4, THREADS>, smem);
        cheater_probe_fp16_h2_smem_kernel<4, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    }
    return (int)cudaGetLastError();
}

int launch_cheater_probe_tc_h16(
    const int32_t* probe_rows, const int32_t* probe_ctiles,
    const uint32_t* pairs, const uint16_t* perm_last, const uint32_t* signs,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const float* scales, const float* mids, uint8_t* out_codes,
    int N_probes, int L, int n, int D, int p_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (p_cta <= 0) {
        if (L == 51200) p_cta = 2;
        else p_cta = 4;
    }
    size_t smem = 256 * sizeof(float) + (size_t)p_cta * L * sizeof(__half);
    int grid = (N_probes + p_cta - 1) / p_cta;
    if (p_cta == 1) {
        set_smem_ch((const void*)cheater_probe_tc_h16_smem_kernel<1, THREADS>, smem);
        cheater_probe_tc_h16_smem_kernel<1, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    } else if (p_cta == 2) {
        set_smem_ch((const void*)cheater_probe_tc_h16_smem_kernel<2, THREADS>, smem);
        cheater_probe_tc_h16_smem_kernel<2, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    } else {
        set_smem_ch((const void*)cheater_probe_tc_h16_smem_kernel<4, THREADS>, smem);
        cheater_probe_tc_h16_smem_kernel<4, THREADS><<<grid, THREADS, smem, stream>>>(
            probe_rows, probe_ctiles, pairs, perm_last, signs, B_colptr, B_rowidx, B_vals,
            scales, mids, out_codes, N_probes, L, n, D);
    }
    return (int)cudaGetLastError();
}

int launch_cheater_bulk_smem_fp32(
    const uint8_t* W_in, int read_w,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint32_t* pairs, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int c_cta, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (c_cta <= 0) {
        if (L == 51200) c_cta = 1;
        else if (L == 25600) c_cta = 2;
        else c_cta = 4;
    }
    size_t smem = 256 * sizeof(float) + (size_t)c_cta * L * sizeof(float);
    int grid = (n + c_cta - 1) / c_cta;
    #define DISPATCH_BF32(CVAL, RW) do { \
        set_smem_ch((const void*)cheater_bulk_smem_fp32_kernel<CVAL, RW, THREADS>, smem); \
        cheater_bulk_smem_fp32_kernel<CVAL, RW, THREADS><<<grid, THREADS, smem, stream>>>( \
            W_in, B_colptr, B_rowidx, B_vals, pairs, signs, scales, mids, C_out, L, n, D); \
    } while (0)
    if (!read_w) {
        if (c_cta == 1) DISPATCH_BF32(1, false);
        else if (c_cta == 2) DISPATCH_BF32(2, false);
        else DISPATCH_BF32(4, false);
    } else {
        if (c_cta == 1) DISPATCH_BF32(1, true);
        else if (c_cta == 2) DISPATCH_BF32(2, true);
        else DISPATCH_BF32(4, true);
    }
    #undef DISPATCH_BF32
    return (int)cudaGetLastError();
}

int launch_cheater_bulk_smem_fp16_h2(
    const uint8_t* W_in, int read_w,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint32_t* pairs, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int n_h2, cudaStream_t stream)
{
    constexpr int THREADS = 1024;
    if (n_h2 <= 0) {
        if (L == 51200) n_h2 = 1;
        else if (L == 25600) n_h2 = 2;
        else n_h2 = 4;
    }
    size_t smem = 256 * sizeof(float) + (size_t)n_h2 * L * sizeof(__half2);
    int grid = (n + 2 * n_h2 - 1) / (2 * n_h2);
    #define DISPATCH_BH2(NVAL, RW) do { \
        set_smem_ch((const void*)cheater_bulk_smem_fp16_h2_kernel<NVAL, RW, THREADS>, smem); \
        cheater_bulk_smem_fp16_h2_kernel<NVAL, RW, THREADS><<<grid, THREADS, smem, stream>>>( \
            W_in, B_colptr, B_rowidx, B_vals, pairs, signs, scales, mids, C_out, L, n, D); \
    } while (0)
    if (!read_w) {
        if (n_h2 == 1) DISPATCH_BH2(1, false);
        else if (n_h2 == 2) DISPATCH_BH2(2, false);
        else DISPATCH_BH2(4, false);
    } else {
        if (n_h2 == 1) DISPATCH_BH2(1, true);
        else if (n_h2 == 2) DISPATCH_BH2(2, true);
        else DISPATCH_BH2(4, true);
    }
    #undef DISPATCH_BH2
    return (int)cudaGetLastError();
}

int launch_cheater_bulk_smem_tc_h16(
    const uint8_t* W_in, int read_w,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint32_t* pairs, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int c_cta, cudaStream_t stream)
{
    constexpr int THREADS = 512;
    if (c_cta <= 0) {
        if (L == 51200) c_cta = 2;
        else c_cta = 4;
    }
    size_t smem = 256 * sizeof(float) + (size_t)c_cta * L * sizeof(__half);
    int grid = (n + c_cta - 1) / c_cta;
    #define DISPATCH_BTC(CVAL, RW) do { \
        set_smem_ch((const void*)cheater_bulk_smem_tc_h16_kernel<CVAL, RW, THREADS>, smem); \
        cheater_bulk_smem_tc_h16_kernel<CVAL, RW, THREADS><<<grid, THREADS, smem, stream>>>( \
            W_in, B_colptr, B_rowidx, B_vals, pairs, signs, scales, mids, C_out, L, n, D); \
    } while (0)
    if (!read_w) {
        if (c_cta == 2) DISPATCH_BTC(2, false);
        else DISPATCH_BTC(4, false);
    } else {
        if (c_cta == 2) DISPATCH_BTC(2, true);
        else DISPATCH_BTC(4, true);
    }
    #undef DISPATCH_BTC
    return (int)cudaGetLastError();
}

int launch_cheater_bulk_l2(
    void* buf0, void* buf1, int is_fp32,
    const int32_t* B_colptr, const uint16_t* B_rowidx, const float* B_vals,
    const uint16_t* perms, const uint32_t* signs,
    const float* scales, const float* mids, uint8_t* C_out,
    int L, int n, int D, int b_cols, cudaStream_t stream)
{
    const int sign_stride = L >> 5;
    const int n_blk = L >> 8;
    constexpr int THREADS = 256; // 8 warps/CTA
    const int warps_per_cta = THREADS >> 5;
    const int gx = (n_blk + warps_per_cta - 1) / warps_per_cta;

    for (int col_start = 0; col_start < n; col_start += b_cols) {
        int cur = (col_start + b_cols <= n) ? b_cols : (n - col_start);
        size_t buf_bytes = (size_t)cur * L * (is_fp32 ? sizeof(float) : sizeof(__half));
        cudaMemsetAsync(buf0, 0, buf_bytes, stream);
        if (is_fp32) {
            bulk_l2_init_b_kernel<float><<<cur, 256, 0, stream>>>(
                (float*)buf0, B_colptr, B_rowidx, B_vals, col_start, cur, L);
        } else {
            bulk_l2_init_b_kernel<__half><<<cur, 256, 0, stream>>>(
                (__half*)buf0, B_colptr, B_rowidx, B_vals, col_start, cur, L);
        }
        void* src = buf0;
        void* dst = buf1;
        for (int r = 0; r < D; ++r) {
            const uint16_t* perm_r = perms + (size_t)r * L;
            const uint32_t* signs_r = signs + (size_t)r * sign_stride;
            bool last = (r == D - 1);
            if (is_fp32) {
                if (!last) {
                    bulk_l2_round_kernel<float, false><<<dim3(gx, cur), THREADS, 0, stream>>>(
                        (const float*)src, (float*)dst, nullptr, perm_r, signs_r, scales, mids, col_start, cur, L, n);
                } else {
                    bulk_l2_round_kernel<float, true><<<dim3(gx, cur), THREADS, 0, stream>>>(
                        (const float*)src, nullptr, C_out, perm_r, signs_r, scales, mids, col_start, cur, L, n);
                }
            } else {
                if (!last) {
                    bulk_l2_round_kernel<__half, false><<<dim3(gx, cur), THREADS, 0, stream>>>(
                        (const __half*)src, (__half*)dst, nullptr, perm_r, signs_r, scales, mids, col_start, cur, L, n);
                } else {
                    bulk_l2_round_kernel<__half, true><<<dim3(gx, cur), THREADS, 0, stream>>>(
                        (const __half*)src, nullptr, C_out, perm_r, signs_r, scales, mids, col_start, cur, L, n);
                }
            }
            void* tmp = src; src = dst; dst = tmp;
        }
    }
    return (int)cudaGetLastError();
}

} // extern "C"
