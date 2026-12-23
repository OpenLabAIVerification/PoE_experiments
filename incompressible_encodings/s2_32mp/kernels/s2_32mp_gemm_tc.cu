// High-efficiency Fused BF16 Tensor Core GEMM (ldmatrix + mma.sync.m16n8k16) for B=8 and B=64 on sm_90a.
//
// Designed so PLAIN matches cuBLAS (~2.5-3.0 TB/s on Qwen3-32B gate_up [51200, 5120]), giving a rock-solid
// apples-to-apples measurement of fused S2-32-MP and S2-32-MP-W512 decode overhead at 400 W cap!
//
// Architecture:
//   - Block: 4 warps (128 threads), BM = 64 rows of W (16 rows per warp), BK = 256 BF16 (= 512 B = 1 W512 block/row!).
//   - sW[64][256] BF16 (32 KiB, XOR-swizzled 16-B chunks -> bank-conflict free for both stores & ldmatrix.x4!).
//   - sX:
//       * B=8:  sX[8][256] BF16 (4 KiB, XOR-swizzled) -> total SMEM = 36 KiB (5 blocks/SM -> 20 warps/SM!).
//       * B=64: sX[64][64] BF16 (8 KiB, staged 4x per BK=256) -> total SMEM = 40 KiB (5 blocks/SM -> 20 warps/SM!).
//   - Every warp computes its 16 rows x B cols using ldmatrix.sync.aligned.m8n8.x4 / x2 + mma.sync.m16n8k16!

#include <stdint.h>
#include <cuda_bf16.h>

typedef unsigned long long u64;
typedef unsigned int u32;

#define PHI   0x9E3779B97F4A7C15ull
#define ROWC  0xD1B54A32D192ED03ull
#define TSALT 0x5DEECE66Dull
#define PI_C0 0x9E3779B9u
#define PI_C1 0x7F4A7C15u

__device__ __forceinline__ u64 splitmix64(u64 z) {
    z += PHI;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ u32 sigma_32_bl(u32 r, u32 c, u32 p) {
    u32 out;
    asm("{\n\t"
        ".reg .u64 P, Q;\n\t"
        ".reg .u32 L, H, Q0, Q1, T0, T1, u, v0, cy, odd;\n\t"
        ".reg .pred p_cy, p_odd, p_ge;\n\t"
        "mul.wide.u32 P, %1, %1;\n\t"
        "mov.b64 {L, H}, P;\n\t"
        "mul.wide.u32 Q, H, %2;\n\t"
        "mov.b64 {Q0, Q1}, Q;\n\t"
        "add.cc.u32 T0, L, Q0;\n\t"
        "addc.u32 T1, Q1, 1;\n\t"
        "mul.lo.u32 u, T1, %2;\n\t"
        "add.cc.u32 v0, T0, u;\n\t"
        "addc.u32 cy, 0, 0;\n\t"
        "setp.eq.u32 p_cy, cy, 0;\n\t"
        "@p_cy add.u32 v0, v0, %3;\n\t"
        "and.b32 odd, %1, 1;\n\t"
        "setp.ne.u32 p_odd, odd, 0;\n\t"
        "@p_odd sub.u32 v0, %3, v0;\n\t"
        "setp.ge.u32 p_ge, %1, %3;\n\t"
        "selp.u32 %0, %1, v0, p_ge;\n\t"
        "}" : "=r"(out) : "r"(r), "r"(c), "r"(p));
    return out;
}

__device__ __forceinline__ void pi_inv_32(u32& a, u32& b) {
    b ^= a; b = __funnelshift_r(b, b, 3);
    a = (a ^ PI_C1) - b; a = __funnelshift_l(a, a, 8);
    b ^= a; b = __funnelshift_r(b, b, 3);
    a = (a ^ PI_C0) - b; a = __funnelshift_l(a, a, 8);
}

__device__ __forceinline__ u64 s2_32_dec_word(u64 y, u64 k, u32 c, u32 p) {
    u32 y1 = (u32)y, y0 = (u32)(y >> 32);
    u32 w0 = sigma_32_bl(y0, c, p);
    u32 w1 = sigma_32_bl(y1, c, p);
    pi_inv_32(w0, w1);
    u32 u0 = sigma_32_bl(w0, c, p);
    u32 u1 = sigma_32_bl(w1, c, p);
    return (((u64)u0 << 32) | (u64)u1) ^ k;
}

__device__ __forceinline__ void intra_inv_4(u32& x0, u32& x1, u32& x2, u32& x3) {
    x0 -= __funnelshift_l(x3, x3, 17);
    x3 ^= __funnelshift_l(x2, x2, 13);
    x2 -= __funnelshift_l(x1, x1, 11);
    x1 ^= __funnelshift_l(x0, x0, 7);
}
__device__ __forceinline__ u32 bfly_inv_1(u32 x, u32 mask, u32 r, u32 hi) {
    u32 p = __shfl_xor_sync(0xFFFFFFFFu, x, mask);
    u32 b = x ^ p;
    u32 rot = __funnelshift_l(b, b, r);
    return hi ? b : (x - rot);
}
__device__ __forceinline__ void d_w512_inv_warp(u32& x0, u32& x1, u32& x2, u32& x3, u32 lane) {
    constexpr u32 R[5] = {7, 13, 19, 23, 11};
#pragma unroll
    for (int s = 4; s >= 0; --s) {
        if (s == 2) intra_inv_4(x0, x1, x2, x3);
        u32 m = 1u << s;
        u32 hi = (lane >> s) & 1u;
        x0 = bfly_inv_1(x0, m, R[s], hi);
        x1 = bfly_inv_1(x1, m, R[s], hi);
        x2 = bfly_inv_1(x2, m, R[s], hi);
        x3 = bfly_inv_1(x3, m, R[s], hi);
    }
    intra_inv_4(x0, x1, x2, x3);
}

__device__ __forceinline__ u32 smem_u32_ptr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

// ------------------------------------------------------------------ Fast Tensor Core B=8 (BM=64, BN=8, BK=256)
// 4 warps/CTA (128 threads). Each warp owns 16 rows of W and computes 16 x 8 output using m16n8k16 + ldmatrix!
// Total SMEM = 36 KiB -> high occupancy, ZERO redundant X loads across 64 rows, pure HBM speed for plain!
template <int ENC_MODE>
__device__ __forceinline__ void tc_b8_body(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr,
                                           __nv_bfloat16* __restrict__ Y_ptr, u64 base0,
                                           u32 N, u32 K, u32 c, u32 p) {
    __shared__ __align__(16) uint4 sW[64][32]; // 32 KiB: [row][chunk16]
    __shared__ __align__(16) uint4 sX[8][32];  // 4 KiB:  [b][chunk16]

    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31;
    const u32 warp = tid >> 5;   // 0..3
    const u32 m0 = blockIdx.x * 64;
    const u32 W_u64 = K >> 2;

    // Precompute keys for this warp's 16 rows on the fly? 16 rows * 2 u64 = 32 u64 would use 64 regs!
    // Instead compute (S, T) per row in shared memory (only 64 * 16 B = 1 KiB SMEM!) ONCE before K loop!
    __shared__ u64 sS[64], sT[64];
    if (ENC_MODE != 0 && tid < 64) {
        u32 gr = m0 + tid;
        u64 base = base0 ^ ((u64)gr * ROWC);
        sS[tid] = splitmix64(base) | 1ull;
        sT[tid] = splitmix64(base ^ TSALT);
    }
    if (ENC_MODE != 0) __syncthreads();

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (u32 kt = 0; kt < W_u64; kt += 64) {
        // 1. Load sX[8][32] (8 rows x 32 uint4 = 256 uint4, 128 threads -> 2 uint4 per thread!)
        {
            u32 b0 = tid >> 5;           // 0..3
            u32 c0 = tid & 31;
            u64 x0, x1;
            asm volatile("ld.global.ca.v2.u64 {%0, %1}, [%2];" : "=l"(x0), "=l"(x1)
                         : "l"(X_ptr + (u64)b0 * W_u64 + kt + c0 * 2));
            sX[b0][c0 ^ (b0 & 7)] = make_uint4((u32)x0, (u32)(x0 >> 32), (u32)x1, (u32)(x1 >> 32));
            u32 b1 = b0 + 4;             // 4..7
            asm volatile("ld.global.ca.v2.u64 {%0, %1}, [%2];" : "=l"(x0), "=l"(x1)
                         : "l"(X_ptr + (u64)b1 * W_u64 + kt + c0 * 2));
            sX[b1][c0 ^ (b1 & 7)] = make_uint4((u32)x0, (u32)(x0 >> 32), (u32)x1, (u32)(x1 >> 32));
        }

        // 2. Each warp loads & decodes its own 16 rows into sW[warp*16 + r] (no cross-warp dependency!)
#pragma unroll 4
        for (u32 r = 0; r < 16; ++r) {
            u32 lr = warp * 16 + r;
            u32 gr = m0 + lr;
            u64 w0 = 0, w1 = 0;
            if (gr < N) {
                asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w0), "=l"(w1)
                             : "l"(W_ptr + (u64)gr * W_u64 + kt + lane * 2));
                if (ENC_MODE == 2) {
                    u32 x0 = (u32)w0, x1 = (u32)(w0 >> 32), x2 = (u32)w1, x3 = (u32)(w1 >> 32);
                    d_w512_inv_warp(x0, x1, x2, x3, lane);
                    w0 = ((u64)x1 << 32) | x0;
                    w1 = ((u64)x3 << 32) | x2;
                }
                if (ENC_MODE != 0) {
                    u64 S = sS[lr];
                    u64 K_cur = sT[lr] + S * (u64)(kt + lane * 2 + 1);
                    w0 = s2_32_dec_word(w0, K_cur, c, p);
                    w1 = s2_32_dec_word(w1, K_cur + S, c, p);
                }
            }
            sW[lr][lane ^ (lr & 7)] = make_uint4((u32)w0, (u32)(w0 >> 32), (u32)w1, (u32)(w1 >> 32));
        }
        __syncthreads();

        // 3. 16 MMA steps over BK = 256 using ldmatrix.sync.aligned.m8n8.x4 (A) and x2 (B)!
        // For m16n8k16 row.col:
        //   ldmatrix.x4 takes 32 row pointers (lanes 0..7 = M0..7 K0..7, lanes 8..15 = M8..15 K0..7,
        //                                       lanes 16..23 = M0..7 K8..15, lanes 24..31 = M8..15 K8..15)!
        //   ldmatrix.x2 takes 16 row pointers (lanes 0..7 = N0..7 K0..7, lanes 8..15 = N0..7 K8..15)!
        const u32 a_row = warp * 16 + (lane & 15);
        const u32 a_koff = (lane >> 4); // 0 or 1 (chunk16 offset within the 16-BF16 step!)
        const u32 b_row = lane & 7;
        const u32 b_koff = (lane >> 3) & 1;

#pragma unroll
        for (u32 ks = 0; ks < 16; ++ks) {
            u32 a0, a1, a2, a3, b0, b1;
            u32 addrA = smem_u32_ptr(&sW[a_row][(ks * 2 + a_koff) ^ (a_row & 7)]);
            u32 addrB = smem_u32_ptr(&sX[b_row][(ks * 2 + b_koff) ^ (b_row & 7)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addrA));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                         : "=r"(b0), "=r"(b1) : "r"(addrB));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    const u32 groupID = lane >> 2;
    const u32 tid_in_grp = lane & 3;
    u32 r0 = m0 + warp * 16 + groupID;
    u32 r1 = r0 + 8;
    u32 c0 = tid_in_grp * 2;
    if (r0 < N) {
        Y_ptr[(u64)(c0 + 0) * N + r0] = __float2bfloat16(acc[0]);
        Y_ptr[(u64)(c0 + 1) * N + r0] = __float2bfloat16(acc[1]);
    }
    if (r1 < N) {
        Y_ptr[(u64)(c0 + 0) * N + r1] = __float2bfloat16(acc[2]);
        Y_ptr[(u64)(c0 + 1) * N + r1] = __float2bfloat16(acc[3]);
    }
}

// ------------------------------------------------------------------ Fast Tensor Core B=64 (BM=64, BN=64, BK=256)
// 4 warps/CTA (128 threads). Each warp owns 16 rows x 64 cols (8 m16n8k16 tiles -> 32 FP32 accumulators!).
// sW[64][32] = 32 KiB; sX[64][8] = 8 KiB (staged 4x per BK=256); sS/sT = 1 KiB -> Total = 41 KiB!
template <int ENC_MODE>
__device__ __forceinline__ void tc_b64_body(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr,
                                            __nv_bfloat16* __restrict__ Y_ptr, u64 base0,
                                            u32 N, u32 K, u32 c, u32 p) {
    __shared__ __align__(16) uint4 sW[64][32]; // 32 KiB: [row][chunk16 0..31]
    __shared__ __align__(16) uint4 sX[64][8];  // 8 KiB:  [b 0..63][chunk16 0..7] (64 BF16 sub-tile!)
    __shared__ u64 sS[64], sT[64];

    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31;
    const u32 warp = tid >> 5;   // 0..3
    const u32 m0 = blockIdx.x * 64;
    const u32 W_u64 = K >> 2;

    if (ENC_MODE != 0 && tid < 64) {
        u32 gr = m0 + tid;
        u64 base = base0 ^ ((u64)gr * ROWC);
        sS[tid] = splitmix64(base) | 1ull;
        sT[tid] = splitmix64(base ^ TSALT);
    }
    if (ENC_MODE != 0) __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const u32 a_row = warp * 16 + (lane & 15);
    const u32 a_koff = (lane >> 4);
    const u32 b_row_in8 = lane & 7;
    const u32 b_koff = (lane >> 3) & 1;

    for (u32 kt = 0; kt < W_u64; kt += 64) {
        // 1. Each warp loads & decodes its 16 rows x 512 B into sW[warp*16 + r]
#pragma unroll 4
        for (u32 r = 0; r < 16; ++r) {
            u32 lr = warp * 16 + r;
            u32 gr = m0 + lr;
            u64 w0 = 0, w1 = 0;
            if (gr < N) {
                asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w0), "=l"(w1)
                             : "l"(W_ptr + (u64)gr * W_u64 + kt + lane * 2));
                if (ENC_MODE == 2) {
                    u32 x0 = (u32)w0, x1 = (u32)(w0 >> 32), x2 = (u32)w1, x3 = (u32)(w1 >> 32);
                    d_w512_inv_warp(x0, x1, x2, x3, lane);
                    w0 = ((u64)x1 << 32) | x0;
                    w1 = ((u64)x3 << 32) | x2;
                }
                if (ENC_MODE != 0) {
                    u64 S = sS[lr];
                    u64 K_cur = sT[lr] + S * (u64)(kt + lane * 2 + 1);
                    w0 = s2_32_dec_word(w0, K_cur, c, p);
                    w1 = s2_32_dec_word(w1, K_cur + S, c, p);
                }
            }
            sW[lr][lane ^ (lr & 7)] = make_uint4((u32)w0, (u32)(w0 >> 32), (u32)w1, (u32)(w1 >> 32));
        }

        // 2. Process BK=256 in 4 sub-tiles of 64 BF16 (8 uint4 chunks): load sX[64][8], run 4x8 MMAs!
#pragma unroll
        for (u32 sub = 0; sub < 4; ++sub) {
            // 64 rows x 8 uint4 = 512 uint4 / 128 threads = 4 uint4 per thread!
            u32 col = tid & 7;
            u32 row0 = tid >> 3; // 0..15
#pragma unroll
            for (u32 rr = 0; rr < 4; ++rr) {
                u32 b = row0 + rr * 16;
                u64 x0, x1;
                asm volatile("ld.global.ca.v2.u64 {%0, %1}, [%2];" : "=l"(x0), "=l"(x1)
                             : "l"(X_ptr + (u64)b * W_u64 + kt + sub * 16 + col * 2));
                sX[b][col ^ (b & 7)] = make_uint4((u32)x0, (u32)(x0 >> 32), (u32)x1, (u32)(x1 >> 32));
            }
            __syncthreads();

#pragma unroll
            for (u32 ks = 0; ks < 4; ++ks) {
                u32 a0, a1, a2, a3;
                u32 k_ch = sub * 8 + ks * 2 + a_koff;
                u32 addrA = smem_u32_ptr(&sW[a_row][k_ch ^ (a_row & 7)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addrA));
#pragma unroll
                for (u32 nt = 0; nt < 8; ++nt) {
                    u32 b0, b1;
                    u32 br = nt * 8 + b_row_in8;
                    u32 addrB = smem_u32_ptr(&sX[br][(ks * 2 + b_koff) ^ (br & 7)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(addrB));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                                 : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
        }
    }

    const u32 groupID = lane >> 2;
    const u32 tid_in_grp = lane & 3;
    u32 r0 = m0 + warp * 16 + groupID;
    u32 r1 = r0 + 8;
#pragma unroll
    for (u32 nt = 0; nt < 8; ++nt) {
        u32 c0 = nt * 8 + tid_in_grp * 2;
        if (r0 < N) {
            Y_ptr[(u64)(c0 + 0) * N + r0] = __float2bfloat16(acc[nt][0]);
            Y_ptr[(u64)(c0 + 1) * N + r0] = __float2bfloat16(acc[nt][1]);
        }
        if (r1 < N) {
            Y_ptr[(u64)(c0 + 0) * N + r1] = __float2bfloat16(acc[nt][2]);
            Y_ptr[(u64)(c0 + 1) * N + r1] = __float2bfloat16(acc[nt][3]);
        }
    }
}

#define DEF_TC(name, fn, ENC_MODE) \
    extern "C" __global__ void __launch_bounds__(128) name(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr, \
        __nv_bfloat16* __restrict__ Y_ptr, u64 base0, u32 N, u32 K, u32 c, u32 p) { \
        fn<ENC_MODE>(W_ptr, X_ptr, Y_ptr, base0, N, K, c, p); }

DEF_TC(tc_b8_plain,  tc_b8_body,  0)
DEF_TC(tc_b8_s2,     tc_b8_body,  1)
DEF_TC(tc_b8_w512,   tc_b8_body,  2)
DEF_TC(tc_b64_plain, tc_b64_body, 0)
DEF_TC(tc_b64_s2,    tc_b64_body, 1)
DEF_TC(tc_b64_w512,  tc_b64_body, 2)
