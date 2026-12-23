#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ============================================================================
// OFTM-BCF Common Device Primitives (sm_90a, H100 NVL)
//
// ZERO SMEM BANK CONFLICTS on BOTH:
//   1. Vectorized LDS.128 / STS.128 warp H_256 (BF16->FP32, FP16->FP32, half2 SIMD, FP32, TC H16xH16)
//   2. Bank-preserving chunked involutive swaps Pi_r:
//      - C=4 (uint2 for 16-bit single tok, uint4 for half2 & FP32): preserves chunk_idx % 16
//      - C=8 (uint4 for 16-bit single tok): preserves chunk_idx % 8
// ============================================================================

static __device__ __forceinline__ uint32_t bcf_f2u(float x) { return __float_as_uint(x); }
static __device__ __forceinline__ float bcf_u2f(uint32_t u) { return __uint_as_float(u); }
static __device__ __forceinline__ uint32_t bcf_h2u(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
static __device__ __forceinline__ __half2 bcf_u2h2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }

// Core 8-stage FWHT on 8 FP32 registers across 32 warp lanes (commuting bit order)
static __device__ __forceinline__ void warp_fwht8_f32_core(float v[8], int lane) {
    // 3 register stages
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        float a = v[k], b = v[k + 1];
        v[k] = a + b; v[k + 1] = a - b;
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        float a0 = v[k], b0 = v[k + 2]; v[k] = a0 + b0; v[k + 2] = a0 - b0;
        float a1 = v[k + 1], b1 = v[k + 3]; v[k + 1] = a1 + b1; v[k + 3] = a1 - b1;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k], b = v[k + 4];
        v[k] = a + b; v[k + 4] = a - b;
    }
    // 5 warp-shuffle stages (zero divergence via XOR sign-flip)
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        uint32_t neg_mask = (lane & mask) ? 0x80000000u : 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = bcf_u2f(bcf_f2u(v[k]) ^ neg_mask) + other;
        }
    }
}

// Core 8-stage FWHT on 8 half2 registers across 32 warp lanes
static __device__ __forceinline__ void warp_fwht8_h2_core(__half2 v[8], int lane) {
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        __half2 a = v[k], b = v[k + 1];
        v[k] = __hadd2(a, b); v[k + 1] = __hsub2(a, b);
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        __half2 a0 = v[k], b0 = v[k + 2]; v[k] = __hadd2(a0, b0); v[k + 2] = __hsub2(a0, b0);
        __half2 a1 = v[k + 1], b1 = v[k + 3]; v[k + 1] = __hadd2(a1, b1); v[k + 3] = __hsub2(a1, b1);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        __half2 a = v[k], b = v[k + 4];
        v[k] = __hadd2(a, b); v[k + 4] = __hsub2(a, b);
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        uint32_t neg_mask = (lane & mask) ? 0x80008000u : 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t vu = bcf_h2u(v[k]);
            uint32_t ou = __shfl_xor_sync(0xFFFFFFFFu, vu, mask);
            v[k] = __hadd2(bcf_u2h2(vu ^ neg_mask), bcf_u2h2(ou));
        }
    }
}

// ----------------------------------------------------------------------------
// 1. Vectorized LDS.128/STS.128 H_256 for BF16/FP16 SMEM (0 bank conflicts!)
//    1 LDS.128 + 1 STS.128 per lane (8 consecutive elements j = 8*lane + k).
//    SIGN_POST=true (Q^T: H_256 then sign), SIGN_PRE=true (Q: sign then H_256).
// ----------------------------------------------------------------------------
template <typename T16, bool SIGN_POST, bool SIGN_PRE>
static __device__ __forceinline__ void warp_h256_vec128_16b_f32acc(
    T16* __restrict__ blk_ptr, int lane, const uint32_t* __restrict__ signs_blk)
{
    uint4 u = reinterpret_cast<const uint4*>(blk_ptr)[lane];
    const T16* p = reinterpret_cast<const T16*>(&u);
    uint8_t sb = reinterpret_cast<const uint8_t*>(signs_blk)[lane];

    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float val;
        if constexpr (sizeof(T16) == 2 && __is_same(T16, __nv_bfloat16)) {
            val = __bfloat162float(p[k]);
        } else {
            val = __half2float(p[k]);
        }
        if constexpr (SIGN_PRE) {
            uint32_t sbit = ((uint32_t)((sb >> k) & 1u)) << 31;
            val = bcf_u2f(bcf_f2u(val) ^ sbit);
        }
        v[k] = val;
    }

    warp_fwht8_f32_core(v, lane);

    uint4 out;
    T16* op = reinterpret_cast<T16*>(&out);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sc;
        if constexpr (SIGN_POST) {
            uint32_t sbit = ((uint32_t)((sb >> k) & 1u)) << 31;
            sc = bcf_u2f(0x3D800000u ^ sbit); // +/- 0.0625f
        } else {
            sc = 0.0625f;
        }
        float r = v[k] * sc;
        if constexpr (__is_same(T16, __nv_bfloat16)) {
            op[k] = __float2bfloat16_rn(r);
        } else {
            op[k] = __float2half_rn(r);
        }
    }
    reinterpret_cast<uint4*>(blk_ptr)[lane] = out;
}

// ----------------------------------------------------------------------------
// 2. Vectorized LDS.128/STS.128 H_256 for FP32 SMEM (0 bank conflicts!)
//    v[0..3] = blk[4*lane + 0..3], v[4..7] = blk[128 + 4*lane + 0..3].
// ----------------------------------------------------------------------------
template <bool SIGN_POST, bool SIGN_PRE>
static __device__ __forceinline__ void warp_h256_vec128_f32(
    float* __restrict__ blk_ptr, int lane, const uint32_t* __restrict__ signs_blk)
{
    float4 f0 = reinterpret_cast<const float4*>(blk_ptr)[lane];
    float4 f1 = reinterpret_cast<const float4*>(blk_ptr)[32 + lane];
    int w0 = lane >> 3;
    int sh = (lane & 7) << 2;
    uint32_t n0 = (signs_blk[w0] >> sh) & 0xFu;
    uint32_t n1 = (signs_blk[4 + w0] >> sh) & 0xFu;

    float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    if constexpr (SIGN_PRE) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = bcf_u2f(bcf_f2u(v[k])     ^ (((n0 >> k) & 1u) << 31));
            v[k + 4] = bcf_u2f(bcf_f2u(v[k + 4]) ^ (((n1 >> k) & 1u) << 31));
        }
    }

    warp_fwht8_f32_core(v, lane);

    if constexpr (SIGN_POST) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     *= bcf_u2f(0x3D800000u ^ (((n0 >> k) & 1u) << 31));
            v[k + 4] *= bcf_u2f(0x3D800000u ^ (((n1 >> k) & 1u) << 31));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= 0.0625f;
    }

    reinterpret_cast<float4*>(blk_ptr)[lane]      = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(blk_ptr)[32 + lane] = make_float4(v[4], v[5], v[6], v[7]);
}

// ----------------------------------------------------------------------------
// 3. Vectorized LDS.128/STS.128 H_256 for interleaved half2 SMEM (0 bank conflicts!)
//    v[0..3] = blk[4*lane + 0..3], v[4..7] = blk[128 + 4*lane + 0..3].
// ----------------------------------------------------------------------------
template <bool SIGN_POST, bool SIGN_PRE>
static __device__ __forceinline__ void warp_h256_vec128_h2(
    __half2* __restrict__ blk_ptr, int lane, const uint32_t* __restrict__ signs_blk)
{
    uint4 u0 = reinterpret_cast<const uint4*>(blk_ptr)[lane];
    uint4 u1 = reinterpret_cast<const uint4*>(blk_ptr)[32 + lane];
    int w0 = lane >> 3;
    int sh = (lane & 7) << 2;
    uint32_t n0 = (signs_blk[w0] >> sh) & 0xFu;
    uint32_t n1 = (signs_blk[4 + w0] >> sh) & 0xFu;

    __half2 v[8];
    const __half2* p0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* p1 = reinterpret_cast<const __half2*>(&u1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = p0[k];
        v[k + 4] = p1[k];
    }
    if constexpr (SIGN_PRE) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t s0 = ((n0 >> k) & 1u) ? 0x80008000u : 0u;
            uint32_t s1 = ((n1 >> k) & 1u) ? 0x80008000u : 0u;
            v[k]     = bcf_u2h2(bcf_h2u(v[k])     ^ s0);
            v[k + 4] = bcf_u2h2(bcf_h2u(v[k + 4]) ^ s1);
        }
    }

    warp_fwht8_h2_core(v, lane);

    if constexpr (SIGN_POST) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t s0 = ((n0 >> k) & 1u) ? 0x80008000u : 0u;
            uint32_t s1 = ((n1 >> k) & 1u) ? 0x80008000u : 0u;
            v[k]     = __hmul2(v[k],     bcf_u2h2(0x2C002C00u ^ s0));
            v[k + 4] = __hmul2(v[k + 4], bcf_u2h2(0x2C002C00u ^ s1));
        }
    } else {
        __half2 sc = bcf_u2h2(0x2C002C00u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __hmul2(v[k], sc);
    }

    uint4 o0, o1;
    __half2* q0 = reinterpret_cast<__half2*>(&o0);
    __half2* q1 = reinterpret_cast<__half2*>(&o1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) { q0[k] = v[k]; q1[k] = v[k + 4]; }
    reinterpret_cast<uint4*>(blk_ptr)[lane]      = o0;
    reinterpret_cast<uint4*>(blk_ptr)[32 + lane] = o1;
}

// ----------------------------------------------------------------------------
// 4. Branchless 8-step binary search for cb75/cb50 quantization
// ----------------------------------------------------------------------------
static __device__ __forceinline__ uint8_t bcf_bucketize_smem(
    float z, const float* __restrict__ mids)
{
    int lo = 0;
    lo += (z > mids[lo + 127]) ? 128 : 0;
    lo += (z > mids[lo + 63])  ? 64  : 0;
    lo += (z > mids[lo + 31])  ? 32  : 0;
    lo += (z > mids[lo + 15])  ? 16  : 0;
    lo += (z > mids[lo + 7])   ? 8   : 0;
    lo += (z > mids[lo + 3])   ? 4   : 0;
    lo += (z > mids[lo + 1])   ? 2   : 0;
    lo += (z > mids[lo])       ? 1   : 0;
    return static_cast<uint8_t>(lo);
}
