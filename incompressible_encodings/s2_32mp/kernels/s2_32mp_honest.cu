// S2-32-MP and S2-32-MP-W512 Honest CUDA Kernels for sm_90a (H100 NVL).
//
// Scheme:
//   Multi-prime family: p = 2^32 - c, p == 3 (mod 4), c < 2^14 (362 primes).
//   Each 64-bit word (4 BF16, little-endian) = (hi32=a, lo32=b):
//     sigma_p(r):      for r < p, (r^2 mod p) if r even, p - (r^2 mod p) if r odd; r >= p unchanged.
//     sigma_p^-1(x):   for x < p, r = x^((p+1)/4) mod p; choose even/odd root matching parity rule.
//     pi(a, b):        2 Speck-like ARX rounds (PI_C0 = 0x9E3779B9, PI_C1 = 0x7F4A7C15).
//     K_j = T + S*(j+1), (S, T) from splitmix64 of per-row/per-token base.
//   S2-32-MP encode:   (u0,u1)=split(x^K_j) -> (v0,v1)=sigma_inv(u) -> (w0,w1)=pi(v) -> (y0,y1)=sigma_inv(w).
//   S2-32-MP decode:   (w0,w1)=sigma(y) -> (v0,v1)=pi_inv(w) -> (u0,u1)=sigma(v) -> join(u)^K_j.
//   S2-32-MP-W512:     5-stage 1-warp (512 B = 32 lanes x 16 B) register-shuffle ARX/Feistel butterfly D
//                      (__shfl_xor_sync, ZERO SMEM) applied after outer root layer; D^-1 before decode.
//
// Kernels included:
//   1. Streaming row kernels (identical launch geometry to S2-64 s2w.cu: 256 threads = 8 warps, U=2, VEC=2):
//      copy, read, dec_s2, dec_w512, dec_s2_ro (read+decode+XOR sink), dec_w512_ro, enc_s2, enc_w512 (+ _clk twins)
//   2. Fused BF16 GEMV (B=1, B=8) and BF16 Tensor Core GEMM (B=64, mma.sync m16n8k16): plain, S2-32-MP, S2-32-MP-W512
//   3. Fused KV decode-attention (D=128 BF16, G=1 and G=5 GQA): plain, S2-32-MP, S2-32-MP-W512
//   4. KV write-encode kernel (256 KiB/token = 512 blocks of 512 B): S2-32-MP, S2-32-MP-W512
//   5. Unit-test kernels for bit-exact CPU cross-checking.

#include <stdint.h>
#include <cuda_bf16.h>

typedef unsigned long long u64;
typedef unsigned int u32;

#define PHI   0x9E3779B97F4A7C15ull
#define ROWC  0xD1B54A32D192ED03ull
#define TSALT 0x5DEECE66Dull
#define PI_C0 0x9E3779B9u
#define PI_C1 0x7F4A7C15u

enum {
    M_COPY = 0,
    M_READ = 1,
    M_DEC_S2 = 2,
    M_DEC_W512 = 3,
    M_DEC_S2_RO = 4,
    M_DEC_W512_RO = 5,
    M_ENC_S2 = 6,
    M_ENC_W512 = 7
};

constexpr int U = 2;
constexpr int WARPS = 8;

// ------------------------------------------------------------------ PRF keys
__device__ __forceinline__ u64 splitmix64(u64 z) {
    z += PHI;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ------------------------------------------------------------------ 32-bit modular arithmetic
// Exact branchless sigma_p(r) in 11 sm_90a SASS instructions (2 IMAD.WIDE, 1 IMAD, 8 ALU/SEL).
// Valid for ALL r in [0, 2^32) and ALL primes p = 2^32 - c with c < 2^14, p = 0u - c.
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

// Fast-path sigma_p(r) with rare flag (only 10 SASS instrs: 1 ISETP.GE.U32.OR, 0 SEL!).
// Exact whenever r < p (prob > 1 - 3.8e-6 per half); caller falls back to sigma_32_bl if rare != 0.
__device__ __forceinline__ u32 sigma_32_fast(u32 r, u32 c, u32 p, bool& rare) {
    rare |= (r >= p);
    u32 out;
    asm("{\n\t"
        ".reg .u64 P, Q;\n\t"
        ".reg .u32 L, H, Q0, Q1, T0, T1, u, v0, cy, odd;\n\t"
        ".reg .pred p_cy, p_odd;\n\t"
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
        "mov.u32 %0, v0;\n\t"
        "}" : "=r"(out) : "r"(r), "r"(c), "r"(p));
    return out;
}

// Compute -p^{-1} mod 2^32 = c^{-1} mod 2^32 (exact for odd c).
__device__ __forceinline__ u32 mont_pinv(u32 c) {
    u32 inv = c;
    inv *= 2u - c * inv;
    inv *= 2u - c * inv;
    inv *= 2u - c * inv;
    inv *= 2u - c * inv;
    inv *= 2u - c * inv;
    return inv;
}

// Lazy 32-bit Montgomery multiplication: 6 SASS instructions!
// Input a, b in [0, 2^32), output in [0, 2^32) congruent to a*b*2^-32 (mod p).
__device__ __forceinline__ u32 mont_mul_lazy(u32 a, u32 b, u32 p, u32 pinv, u32 c) {
    u32 res;
    asm("{\n\t"
        ".reg .u64 P, Q;\n\t"
        ".reg .u32 lo, hi, m, qlo, qhi, dummy, cy;\n\t"
        ".reg .pred p_cy;\n\t"
        "mul.wide.u32 P, %1, %2;\n\t"
        "mov.b64 {lo, hi}, P;\n\t"
        "mul.lo.u32 m, lo, %4;\n\t"
        "mul.wide.u32 Q, m, %3;\n\t"
        "mov.b64 {qlo, qhi}, Q;\n\t"
        "add.cc.u32 dummy, lo, qlo;\n\t"
        "addc.cc.u32 %0, hi, qhi;\n\t"
        "addc.u32 cy, 0, 0;\n\t"
        "setp.ne.u32 p_cy, cy, 0;\n\t"
        "@p_cy add.u32 %0, %0, %5;\n\t"
        "}" : "=r"(res) : "r"(a), "r"(b), "r"(p), "r"(pinv), "r"(c));
    return res;
}

__device__ __forceinline__ u32 mont_sqn(u32 a, int n, u32 p, u32 pinv, u32 c) {
#pragma unroll
    for (int i = 0; i < n; ++i) a = mont_mul_lazy(a, a, p, pinv, c);
    return a;
}

// Runtime Montgomery sigma_p^-1(x) for ANY of the 362 primes p = 2^32 - c (c < 2^14, p == 3 mod 4).
// e = (p + 1) / 4 = (2^18 - 1) * 2^12 + tail_12 (warp-uniform tail_12 -> 0 branch divergence!).
__device__ __forceinline__ u32 sigma_32_inv_mont(u32 x, u32 c, u32 p, u32 pinv) {
    if (x >= p) return x;
    u32 r2 = c * c;  // 2^64 mod p == c^2 < 2^28 < p
    u32 xm = mont_mul_lazy(x, r2, p, pinv, c);
    u32 x2 = mont_mul_lazy(xm, xm, p, pinv, c);
    u32 a2 = mont_mul_lazy(x2, xm, p, pinv, c);           // x^3 = 2^2 - 1
    u32 a4 = mont_mul_lazy(mont_sqn(a2, 2, p, pinv, c), a2, p, pinv, c);   // 2^4 - 1
    u32 a8 = mont_mul_lazy(mont_sqn(a4, 4, p, pinv, c), a4, p, pinv, c);   // 2^8 - 1
    u32 a16 = mont_mul_lazy(mont_sqn(a8, 8, p, pinv, c), a8, p, pinv, c);  // 2^16 - 1
    u32 cur = mont_mul_lazy(mont_sqn(a16, 2, p, pinv, c), a2, p, pinv, c); // 2^18 - 1

    u32 e = (p >> 2) + 1u;  // (p + 1) / 4 since p == 3 mod 4
    u32 tail = e & 0xFFFu;
#pragma unroll
    for (int sh = 10; sh >= 0; sh -= 2) {
        cur = mont_mul_lazy(cur, cur, p, pinv, c);
        cur = mont_mul_lazy(cur, cur, p, pinv, c);
        u32 nib = (tail >> sh) & 3u;
        if (nib == 1u) cur = mont_mul_lazy(cur, xm, p, pinv, c);
        else if (nib == 2u) cur = mont_mul_lazy(cur, x2, p, pinv, c);
        else if (nib == 3u) cur = mont_mul_lazy(cur, a2, p, pinv, c);
    }

    // Check cur^2 == xm in Montgomery domain or convert out first
    u32 r = mont_mul_lazy(cur, 1u, p, pinv, c);
    if (r >= p) r -= p;
    // Exact check r^2 mod p == x:
    u32 r2_mod = mont_mul_lazy(mont_mul_lazy(cur, cur, p, pinv, c), 1u, p, pinv, c);
    if (r2_mod >= p) r2_mod -= p;
    if (r2_mod == x) {
        return (r & 1u) ? (p - r) : r;   // x QR (or 0): even root (r==0 is even -> 0)
    } else {
        return (r & 1u) ? r : (p - r);   // x QNR: odd root (r != 0)
    }
}

// ------------------------------------------------------------------ pi and word encode/decode
__device__ __forceinline__ void pi_fwd_32(u32& a, u32& b) {
    a = (__funnelshift_r(a, a, 8) + b) ^ PI_C0;
    b = __funnelshift_l(b, b, 3) ^ a;
    a = (__funnelshift_r(a, a, 8) + b) ^ PI_C1;
    b = __funnelshift_l(b, b, 3) ^ a;
}

__device__ __forceinline__ void pi_inv_32(u32& a, u32& b) {
    b ^= a; b = __funnelshift_r(b, b, 3);
    a = (a ^ PI_C1) - b; a = __funnelshift_l(a, a, 8);
    b ^= a; b = __funnelshift_r(b, b, 3);
    a = (a ^ PI_C0) - b; a = __funnelshift_l(a, a, 8);
}

__device__ __forceinline__ u64 s2_32_dec_word_fast(u64 y, u64 k, u32 c, u32 p, bool& rare) {
    u32 y1 = (u32)y;
    u32 y0 = (u32)(y >> 32);
    u32 w0 = sigma_32_fast(y0, c, p, rare);
    u32 w1 = sigma_32_fast(y1, c, p, rare);
    pi_inv_32(w0, w1);
    u32 u0 = sigma_32_fast(w0, c, p, rare);
    u32 u1 = sigma_32_fast(w1, c, p, rare);
    return (((u64)u0 << 32) | (u64)u1) ^ k;
}

__device__ __forceinline__ u64 s2_32_dec_word(u64 y, u64 k, u32 c, u32 p) {
    u32 y1 = (u32)y;
    u32 y0 = (u32)(y >> 32);
    u32 w0 = sigma_32_bl(y0, c, p);
    u32 w1 = sigma_32_bl(y1, c, p);
    pi_inv_32(w0, w1);
    u32 u0 = sigma_32_bl(w0, c, p);
    u32 u1 = sigma_32_bl(w1, c, p);
    return (((u64)u0 << 32) | (u64)u1) ^ k;
}

__device__ __forceinline__ u64 s2_32_enc_word(u64 x, u64 k, u32 c, u32 p, u32 pinv) {
    u64 u = x ^ k;
    u32 u1 = (u32)u;
    u32 u0 = (u32)(u >> 32);
    u32 v0 = sigma_32_inv_mont(u0, c, p, pinv);
    u32 v1 = sigma_32_inv_mont(u1, c, p, pinv);
    pi_fwd_32(v0, v1);
    u32 y0 = sigma_32_inv_mont(v0, c, p, pinv);
    u32 y1 = sigma_32_inv_mont(v1, c, p, pinv);
    return ((u64)y0 << 32) | (u64)y1;
}

// ------------------------------------------------------------------ W512 1-warp shuffle butterfly D (ZERO SMEM!)
__device__ __forceinline__ void intra_fwd_4(u32& x0, u32& x1, u32& x2, u32& x3) {
    x1 ^= __funnelshift_l(x0, x0, 7);
    x2 += __funnelshift_l(x1, x1, 11);
    x3 ^= __funnelshift_l(x2, x2, 13);
    x0 += __funnelshift_l(x3, x3, 17);
}

__device__ __forceinline__ void intra_inv_4(u32& x0, u32& x1, u32& x2, u32& x3) {
    x0 -= __funnelshift_l(x3, x3, 17);
    x3 ^= __funnelshift_l(x2, x2, 13);
    x2 -= __funnelshift_l(x1, x1, 11);
    x1 ^= __funnelshift_l(x0, x0, 7);
}

__device__ __forceinline__ u32 bfly_fwd_1(u32 x, u32 mask, u32 r, u32 hi) {
    u32 p = __shfl_xor_sync(0xFFFFFFFFu, x, mask);
    u32 a = hi ? p : x;
    u32 b = hi ? x : p;
    u32 ap = a + __funnelshift_l(b, b, r);
    return hi ? (b ^ ap) : ap;
}

// 4-instruction inverse stage: SHFL.BFLY, LOP3, SHF.L, predicated IADD3!
__device__ __forceinline__ u32 bfly_inv_1(u32 x, u32 mask, u32 r, u32 hi) {
    u32 p = __shfl_xor_sync(0xFFFFFFFFu, x, mask);
    u32 b = x ^ p;
    u32 rot = __funnelshift_l(b, b, r);
    return hi ? b : (x - rot);
}

__device__ __forceinline__ void d_w512_fwd_warp(u32& x0, u32& x1, u32& x2, u32& x3, u32 lane) {
    intra_fwd_4(x0, x1, x2, x3);
    constexpr u32 R[5] = {7, 13, 19, 23, 11};
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        u32 m = 1u << s;
        u32 hi = (lane >> s) & 1u;
        x0 = bfly_fwd_1(x0, m, R[s], hi);
        x1 = bfly_fwd_1(x1, m, R[s], hi);
        x2 = bfly_fwd_1(x2, m, R[s], hi);
        x3 = bfly_fwd_1(x3, m, R[s], hi);
        if (s == 2) intra_fwd_4(x0, x1, x2, x3);
    }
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

// ------------------------------------------------------------------ Streaming row kernels (same geometry as S2-64)
struct V2 {
    u64 w[2];
    __device__ __forceinline__ void ld(const u64* p) {
        asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w[0]), "=l"(w[1]) : "l"(p));
    }
    __device__ __forceinline__ void st(u64* p) const {
        *reinterpret_cast<ulonglong2*>(p) = make_ulonglong2(w[0], w[1]);
    }
    __device__ __forceinline__ void zero() { w[0] = 0; w[1] = 0; }
};

template <int MODE>
__device__ __forceinline__ void step_v2(const V2 (&in)[U], V2 (&out)[U], u64 K, u64 S, u64 Sc,
                                        u32 c, u32 p, u32 pinv, u32 lane, u64& fold) {
    if (MODE == M_DEC_S2 || MODE == M_DEC_S2_RO) {
        bool rare = false;
        u64 ku = K;
        u64 tmp0[U], tmp1[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            tmp0[u] = s2_32_dec_word_fast(in[u].w[0], ku, c, p, rare);
            tmp1[u] = s2_32_dec_word_fast(in[u].w[1], ku + S, c, p, rare);
            ku += Sc;
        }
        if (rare) {
            ku = K;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                tmp0[u] = s2_32_dec_word(in[u].w[0], ku, c, p);
                tmp1[u] = s2_32_dec_word(in[u].w[1], ku + S, c, p);
                ku += Sc;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (MODE == M_DEC_S2) {
                out[u].w[0] = tmp0[u];
                out[u].w[1] = tmp1[u];
            } else {
                fold ^= tmp0[u] ^ tmp1[u];
            }
        }
    } else if (MODE == M_DEC_W512 || MODE == M_DEC_W512_RO) {
        bool rare = false;
        u64 ku = K;
        u64 y0s[U], y1s[U], tmp0[U], tmp1[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            u32 x0 = (u32)in[u].w[0], x1 = (u32)(in[u].w[0] >> 32);
            u32 x2 = (u32)in[u].w[1], x3 = (u32)(in[u].w[1] >> 32);
            d_w512_inv_warp(x0, x1, x2, x3, lane);
            y0s[u] = ((u64)x1 << 32) | x0;
            y1s[u] = ((u64)x3 << 32) | x2;
            tmp0[u] = s2_32_dec_word_fast(y0s[u], ku, c, p, rare);
            tmp1[u] = s2_32_dec_word_fast(y1s[u], ku + S, c, p, rare);
            ku += Sc;
        }
        if (rare) {
            ku = K;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                tmp0[u] = s2_32_dec_word(y0s[u], ku, c, p);
                tmp1[u] = s2_32_dec_word(y1s[u], ku + S, c, p);
                ku += Sc;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (MODE == M_DEC_W512) {
                out[u].w[0] = tmp0[u];
                out[u].w[1] = tmp1[u];
            } else {
                fold ^= tmp0[u] ^ tmp1[u];
            }
        }
    } else if (MODE == M_ENC_S2) {
        u64 ku = K;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            out[u].w[0] = s2_32_enc_word(in[u].w[0], ku, c, p, pinv);
            out[u].w[1] = s2_32_enc_word(in[u].w[1], ku + S, c, p, pinv);
            ku += Sc;
        }
    } else if (MODE == M_ENC_W512) {
        u64 ku = K;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            u64 y0 = s2_32_enc_word(in[u].w[0], ku, c, p, pinv);
            u64 y1 = s2_32_enc_word(in[u].w[1], ku + S, c, p, pinv);
            u32 x0 = (u32)y0, x1 = (u32)(y0 >> 32);
            u32 x2 = (u32)y1, x3 = (u32)(y1 >> 32);
            d_w512_fwd_warp(x0, x1, x2, x3, lane);
            out[u].w[0] = ((u64)x1 << 32) | x0;
            out[u].w[1] = ((u64)x3 << 32) | x2;
            ku += Sc;
        }
    } else if (MODE == M_COPY) {
#pragma unroll
        for (int u = 0; u < U; ++u) out[u] = in[u];
    } else {
#pragma unroll
        for (int u = 0; u < U; ++u) fold ^= in[u].w[0] ^ in[u].w[1];
    }
}

template <int MODE, bool CLK>
__device__ __forceinline__ void rows_body(const u64* src, u64* dst, u64 base0, u64 row0, u32 nrows, u32 W,
                                          u32 seg_steps, u32 nseg, u32 c, u32 p, u64* rec) {
    u64 t0 = 0, c0 = 0;
    if (CLK && threadIdx.x == 0) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        c0 = clock64();
    }
    constexpr u32 CW = 64;      // 32 lanes * 2 words = 512 B
    constexpr u32 SW = U * CW;  // 128 words = 1024 B
    constexpr bool WRITES = (MODE == M_COPY || MODE == M_DEC_S2 || MODE == M_DEC_W512 ||
                             MODE == M_ENC_S2 || MODE == M_ENC_W512);
    constexpr bool USES_KEY = (MODE != M_COPY && MODE != M_READ);

    const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const u64 ntasks = (u64)nrows * nseg;
    const u64 tfirst = (u64)blockIdx.x * WARPS;
    const u64 t = tfirst + warp;
    const bool active = t < ntasks;
    u32 rl = 0, seg = 0;
    if (active) { rl = (u32)(t / nseg); seg = (u32)(t - (u64)rl * nseg); }
    const u32 jt0 = seg * seg_steps * SW;
    const u32 jt1 = active ? min(W, jt0 + seg_steps * SW) : jt0;
    const u32 nfull = (jt1 - jt0) / SW;
    const u32 jl = jt0 + lane * 2;
    const u64 off = (u64)rl * W + jl;
    const u64* s = src + off;
    u64* d = dst + off;

    V2 cur[U], nxt[U], o[U];
    if (nfull > 0) {
#pragma unroll
        for (int u = 0; u < U; ++u) cur[u].ld(s + u * CW);
    }

    u64 K = 0, S = 0;
    if (USES_KEY) {
        __shared__ u64 sS[WARPS], sT[WARPS];
        const u32 rf = (u32)(tfirst / nseg);
        if (warp == 0 && lane < WARPS) {
            u64 base = base0 ^ ((row0 + rf + lane) * ROWC);
            sS[lane] = splitmix64(base) | 1ull;
            sT[lane] = splitmix64(base ^ TSALT);
        }
        __syncthreads();
        const u32 i = active ? rl - rf : 0;
        S = sS[i];
        K = sT[i] + S * (u64)(jl + 1);
    }
    const u64 Sc = S * CW, Ss = S * SW;
    const u32 pinv = (MODE == M_ENC_S2 || MODE == M_ENC_W512) ? mont_pinv(c) : 0u;
    u64 fold = 0;

    u32 i = 0;
    for (; i + 2 <= nfull; i += 2) {
#pragma unroll
        for (int u = 0; u < U; ++u) nxt[u].ld(s + SW + u * CW);
        step_v2<MODE>(cur, o, K, S, Sc, c, p, pinv, lane, fold);
        if (WRITES) {
#pragma unroll
            for (int u = 0; u < U; ++u) o[u].st(d + u * CW);
        }
        K += Ss;
        if (i + 2 < nfull) {
#pragma unroll
            for (int u = 0; u < U; ++u) cur[u].ld(s + 2 * SW + u * CW);
        }
        step_v2<MODE>(nxt, o, K, S, Sc, c, p, pinv, lane, fold);
        if (WRITES) {
#pragma unroll
            for (int u = 0; u < U; ++u) o[u].st(d + SW + u * CW);
        }
        K += Ss;
        s += 2 * SW;
        d += 2 * SW;
    }
    if (i < nfull) {
        step_v2<MODE>(cur, o, K, S, Sc, c, p, pinv, lane, fold);
        if (WRITES) {
#pragma unroll
            for (int u = 0; u < U; ++u) o[u].st(d + u * CW);
        }
        K += Ss;
        s += SW;
        d += SW;
    }
    if (jt0 + nfull * SW < jt1) {
        const u32 jb = jl + nfull * SW;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (jb + u * CW < jt1) cur[u].ld(s + u * CW); else cur[u].zero();
        }
        step_v2<MODE>(cur, o, K, S, Sc, c, p, pinv, lane, fold);
        if (WRITES) {
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (jb + u * CW < jt1) o[u].st(d + u * CW);
        }
    }
    if (!WRITES && fold == 0x5332574549474854ull && active) dst[0] = fold;

    if (CLK) {
        __syncthreads();
        if (threadIdx.x == 0) {
            u64 t1;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            u64 c1 = clock64();
            atomicMin(rec + 0, t0);
            atomicMax(rec + 1, t1);
            atomicAdd(rec + 2, c1 - c0);
            atomicAdd(rec + 3, t1 - t0);
        }
    }
}

#define RARGS const u64* __restrict__ src, u64* __restrict__ dst, u64 base0, u64 row0, u32 nrows, u32 W, \
              u32 seg_steps, u32 nseg, u32 c, u32 p, u64* rec
#define RARGS_IP const u64* src, u64* dst, u64 base0, u64 row0, u32 nrows, u32 W, \
                 u32 seg_steps, u32 nseg, u32 c, u32 p, u64* rec
#define RPASS src, dst, base0, row0, nrows, W, seg_steps, nseg, c, p, rec

#define DEF_R(name, MODE, CLK) extern "C" __global__ void __launch_bounds__(256) name(RARGS) { rows_body<MODE, CLK>(RPASS); }
#define DEF_IP(name, MODE, CLK) extern "C" __global__ void __launch_bounds__(256, 2) name(RARGS_IP) { rows_body<MODE, CLK>(RPASS); }

DEF_R(s2mp_copy_v2,        M_COPY,        false)
DEF_R(s2mp_read_v2,        M_READ,        false)
DEF_R(s2mp_dec_s2_v2,      M_DEC_S2,      false)
DEF_R(s2mp_dec_w512_v2,    M_DEC_W512,    false)
DEF_R(s2mp_dec_s2_ro_v2,   M_DEC_S2_RO,   false)
DEF_R(s2mp_dec_w512_ro_v2, M_DEC_W512_RO, false)
DEF_IP(s2mp_enc_s2_v2,     M_ENC_S2,      false)
DEF_IP(s2mp_enc_w512_v2,   M_ENC_W512,    false)

DEF_R(s2mp_copy_v2_clk,        M_COPY,        true)
DEF_R(s2mp_read_v2_clk,        M_READ,        true)
DEF_R(s2mp_dec_s2_v2_clk,      M_DEC_S2,      true)
DEF_R(s2mp_dec_w512_v2_clk,    M_DEC_W512,    true)
DEF_R(s2mp_dec_s2_ro_v2_clk,   M_DEC_S2_RO,   true)
DEF_R(s2mp_dec_w512_ro_v2_clk, M_DEC_W512_RO, true)
DEF_IP(s2mp_enc_s2_v2_clk,     M_ENC_S2,      true)
DEF_IP(s2mp_enc_w512_v2_clk,   M_ENC_W512,    true)

// ------------------------------------------------------------------ Fused BF16 GEMV (B=1 and B=8)
// W: [N, K] BF16 (encoded or plain), K multiple of 256 (512 B = 1 W512 block).
// X: [B, K] BF16 (row-major). Y: [B, N] BF16 (row-major).
// 8 warps/block, 1 warp per output row. X is staged in SMEM in tiles of 1024 BF16 (B*2 KiB <= 16 KiB).
__device__ __forceinline__ void unpack_bf16x8_fma(u64 w0, u64 w1, const u64* xp, float& acc) {
    u64 x0 = xp[0], x1 = xp[1];
    __nv_bfloat162 wa = *reinterpret_cast<const __nv_bfloat162*>(&w0);
    __nv_bfloat162 wb = *(reinterpret_cast<const __nv_bfloat162*>(&w0) + 1);
    __nv_bfloat162 wc = *reinterpret_cast<const __nv_bfloat162*>(&w1);
    __nv_bfloat162 wd = *(reinterpret_cast<const __nv_bfloat162*>(&w1) + 1);
    __nv_bfloat162 xa = *reinterpret_cast<const __nv_bfloat162*>(&x0);
    __nv_bfloat162 xb = *(reinterpret_cast<const __nv_bfloat162*>(&x0) + 1);
    __nv_bfloat162 xc = *reinterpret_cast<const __nv_bfloat162*>(&x1);
    __nv_bfloat162 xd = *(reinterpret_cast<const __nv_bfloat162*>(&x1) + 1);
    float2 fwa = __bfloat1622float2(wa), fxa = __bfloat1622float2(xa);
    float2 fwb = __bfloat1622float2(wb), fxb = __bfloat1622float2(xb);
    float2 fwc = __bfloat1622float2(wc), fxc = __bfloat1622float2(xc);
    float2 fwd = __bfloat1622float2(wd), fxd = __bfloat1622float2(xd);
    acc = fmaf(fwa.x, fxa.x, acc);
    acc = fmaf(fwa.y, fxa.y, acc);
    acc = fmaf(fwb.x, fxb.x, acc);
    acc = fmaf(fwb.y, fxb.y, acc);
    acc = fmaf(fwc.x, fxc.x, acc);
    acc = fmaf(fwc.y, fxc.y, acc);
    acc = fmaf(fwd.x, fxd.x, acc);
    acc = fmaf(fwd.y, fxd.y, acc);
}

template <int ENC_MODE, int B>
__device__ __forceinline__ void gemv_body(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr,
                                          __nv_bfloat16* __restrict__ Y_ptr, u64 base0,
                                          u32 N, u32 K, u32 c, u32 p) {
    // K is in BF16 elements (multiple of 1024; for Qwen3-32B gate_up K=5120 -> 5 tiles of 1024 BF16 = 256 u64)
    constexpr u32 KT_U64 = 256; // 1024 BF16 = 256 u64 = 4 warp-tiles of 64 u64 (512 B)
    __shared__ u64 sX[B][KT_U64];

    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31;
    const u32 warp = tid >> 5;
    const u32 row = blockIdx.x * WARPS + warp;
    const u32 W_u64 = K >> 2;
    const bool valid = row < N;

    u64 S = 0, K_cur = 0, Sc = 0;
    if (ENC_MODE != 0 && valid) {
        u64 base = base0 ^ ((u64)row * ROWC);
        S = splitmix64(base) | 1ull;
        u64 T = splitmix64(base ^ TSALT);
        K_cur = T + S * (u64)(lane * 2 + 1);
        Sc = S * 64ull;
    }

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    const u64* w_row = W_ptr + (u64)row * W_u64 + lane * 2;
    for (u32 kt = 0; kt < W_u64; kt += KT_U64) {
        // Cooperative load of X[:, kt .. kt+KT_U64) into sX
        for (u32 idx = tid; idx < B * KT_U64; idx += 256) {
            u32 b = idx / KT_U64;
            u32 j = idx - b * KT_U64;
            sX[b][j] = X_ptr[(u64)b * W_u64 + kt + j];
        }
        __syncthreads();

        if (valid) {
#pragma unroll
            for (u32 sub = 0; sub < 4; ++sub) {
                u64 w0, w1;
                asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];"
                             : "=l"(w0), "=l"(w1) : "l"(w_row + kt + sub * 64));
                if (ENC_MODE == 2) {
                    u32 x0 = (u32)w0, x1 = (u32)(w0 >> 32), x2 = (u32)w1, x3 = (u32)(w1 >> 32);
                    d_w512_inv_warp(x0, x1, x2, x3, lane);
                    w0 = ((u64)x1 << 32) | x0;
                    w1 = ((u64)x3 << 32) | x2;
                }
                if (ENC_MODE != 0) {
                    w0 = s2_32_dec_word(w0, K_cur, c, p);
                    w1 = s2_32_dec_word(w1, K_cur + S, c, p);
                    K_cur += Sc;
                }
                u32 xoff = sub * 64 + lane * 2;
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    unpack_bf16x8_fma(w0, w1, &sX[b][xoff], acc[b]);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float v = acc[b];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) Y_ptr[(u64)b * N + row] = __float2bfloat16(v);
        }
    }
}

#define DEF_GEMV(name, ENC_MODE, B) \
    extern "C" __global__ void __launch_bounds__(256, 4) name(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr, \
        __nv_bfloat16* __restrict__ Y_ptr, u64 base0, u32 N, u32 K, u32 c, u32 p) { \
        gemv_body<ENC_MODE, B>(W_ptr, X_ptr, Y_ptr, base0, N, K, c, p); }

DEF_GEMV(gemv_b1_plain,  0, 1)
DEF_GEMV(gemv_b1_s2,     1, 1)
DEF_GEMV(gemv_b1_w512,   2, 1)
DEF_GEMV(gemv_b8_plain,  0, 8)
DEF_GEMV(gemv_b8_s2,     1, 8)
DEF_GEMV(gemv_b8_w512,   2, 8)

// ------------------------------------------------------------------ Fused BF16 Tensor Core GEMM for B=64
// Computes Y[B=64, N] = X[B=64, K] @ W[N, K]^T (stored Y[b, row] or Y_T[row, b], we write Y[b, row] row-major).
// Block tile: M_TILE = 32 rows of W, N_TILE = 64 (full B=64), K_TILE = 256 BF16 (exact 1 W512 block per row!).
// 8 warps = 256 threads: 2 warp-rows (16 rows each) x 4 warp-cols (16 cols each = 2 x m16n8k16).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32!
__device__ __forceinline__ u32 pick_u32(uint4 q, u32 idx) {
    u32 lo = (idx & 1u) ? q.y : q.x;
    u32 hi = (idx & 1u) ? q.w : q.z;
    return (idx & 2u) ? hi : lo;
}

// Clean exact-48-KiB swizzled Tensor Core GEMM for B=64 (M=32, N=64, K_tile=256 BF16 = 1 W512 block/row)
template <int ENC_MODE>
__device__ __forceinline__ void gemm_b64_body(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr,
                                              __nv_bfloat16* __restrict__ Y_ptr, u64 base0,
                                              u32 N, u32 K, u32 c, u32 p) {
    // 16-byte swizzled SMEM: 32 rows x 32 chunks of 16B = 16 KiB; 64 rows x 32 chunks of 16B = 32 KiB; total = 48 KiB!
    // Actually 48 KiB static SMEM fits directly in standard 48 KiB limit (49,152 B)!
    __shared__ __align__(16) uint4 sW[32][32];  // [row][chunk16] -> 16,384 B
    __shared__ __align__(16) uint4 sX[64][32];  // [b][chunk16]   -> 32,768 B (total = 49,152 B == 48 KiB!)

    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31;
    const u32 warp = tid >> 5;
    const u32 m0 = blockIdx.x * 32;
    const u32 W_u64 = K >> 2;

    // Precompute per-row (S, T) for the 4 rows owned by this warp during W load (rows m0 + warp*4 + 0..3)
    u64 S4[4], K4[4];
    if (ENC_MODE != 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            u32 row = m0 + warp * 4 + r;
            if (row < N) {
                u64 base = base0 ^ ((u64)row * ROWC);
                u64 S = splitmix64(base) | 1ull;
                u64 T = splitmix64(base ^ TSALT);
                S4[r] = S;
                K4[r] = T + S * (u64)(lane * 2 + 1);
            } else {
                S4[r] = 0; K4[r] = 0;
            }
        }
    }

    // Each warp computes a 16x16 output tile: warp_m in {0,1} (rows 0..15 or 16..31), warp_n in {0..3} (cols 0..15, 16..31, 32..47, 48..63)
    const u32 wm = warp >> 2;   // 0..1
    const u32 wn = warp & 3;    // 0..3
    // 2 m16n8k16 tiles along N -> 2 x 4 = 8 float accumulators per thread
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const u32 groupID = lane >> 2;      // 0..7
    const u32 tid_in_grp = lane & 3;    // 0..3

    for (u32 kt = 0; kt < W_u64; kt += 64) {
        // 1. Load & decode 32 rows x 512 B of W (4 rows per warp, 1 W512 block per row!)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            u32 lr = warp * 4 + r;
            u32 gr = m0 + lr;
            u64 w0 = 0, w1 = 0;
            if (gr < N) {
                asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];"
                             : "=l"(w0), "=l"(w1) : "l"(W_ptr + (u64)gr * W_u64 + kt + lane * 2));
                if (ENC_MODE == 2) {
                    u32 x0 = (u32)w0, x1 = (u32)(w0 >> 32), x2 = (u32)w1, x3 = (u32)(w1 >> 32);
                    d_w512_inv_warp(x0, x1, x2, x3, lane);
                    w0 = ((u64)x1 << 32) | x0;
                    w1 = ((u64)x3 << 32) | x2;
                }
                if (ENC_MODE != 0) {
                    w0 = s2_32_dec_word(w0, K4[r], c, p);
                    w1 = s2_32_dec_word(w1, K4[r] + S4[r], c, p);
                    K4[r] += S4[r] * 64ull;
                }
            }
            // Store into swizzled SMEM: swizzled col = lane ^ (lr & 7)
            uint4 q;
            q.x = (u32)w0; q.y = (u32)(w0 >> 32); q.z = (u32)w1; q.w = (u32)(w1 >> 32);
            sW[lr][lane ^ (lr & 7)] = q;
        }

        // 2. Load 64 rows x 512 B of X (8 rows per warp, 16 B per lane)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            u32 b = warp * 8 + r;
            u64 x0, x1;
            asm volatile("ld.global.ca.v2.u64 {%0, %1}, [%2];"
                         : "=l"(x0), "=l"(x1) : "l"(X_ptr + (u64)b * W_u64 + kt + lane * 2));
            uint4 q;
            q.x = (u32)x0; q.y = (u32)(x0 >> 32); q.z = (u32)x1; q.w = (u32)(x1 >> 32);
            sX[b][lane ^ (b & 7)] = q;
        }
        __syncthreads();

        // 3. 16 MMA steps over BK = 256 (each step k_step = 0..15 consumes 16 BF16 = 2 chunks of 16B)
#pragma unroll
        for (u32 ks = 0; ks < 16; ++ks) {
            // Load A fragment (16x16 BF16 from sW[wm*16 + 0..15][ks*2 .. ks*2+1])
            // mma.sync m16n8k16 row-major A fragment mapping per thread:
            //   a0: (row = groupID,     col = tid_in_grp*2,   +1) -> chunk = ks*2 + (tid_in_grp >> 2? no, tid_in_grp*2 in [0..7] -> chunk ks*2!)
            //   a1: (row = groupID + 8, col = tid_in_grp*2,   +1) -> chunk ks*2
            //   a2: (row = groupID,     col = tid_in_grp*2+8, +9) -> chunk ks*2 + 1
            //   a3: (row = groupID + 8, col = tid_in_grp*2+8, +9) -> chunk ks*2 + 1
            u32 rA0 = wm * 16 + groupID;
            u32 rA1 = rA0 + 8;
            u32 c0 = ks * 2;
            u32 c1 = c0 + 1;
            uint4 wA0_0 = sW[rA0][c0 ^ (rA0 & 7)];
            uint4 wA1_0 = sW[rA1][c0 ^ (rA1 & 7)];
            uint4 wA0_1 = sW[rA0][c1 ^ (rA0 & 7)];
            uint4 wA1_1 = sW[rA1][c1 ^ (rA1 & 7)];
            u32 a0 = pick_u32(wA0_0, tid_in_grp);
            u32 a1 = pick_u32(wA1_0, tid_in_grp);
            u32 a2 = pick_u32(wA0_1, tid_in_grp);
            u32 a3 = pick_u32(wA1_1, tid_in_grp);

            u32 nB0 = wn * 16 + groupID;
            uint4 xB0_0 = sX[nB0][c0 ^ (nB0 & 7)];
            uint4 xB0_1 = sX[nB0][c1 ^ (nB0 & 7)];
            u32 b0 = pick_u32(xB0_0, tid_in_grp);
            u32 b1 = pick_u32(xB0_1, tid_in_grp);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            u32 nB1 = nB0 + 8;
            uint4 xB1_0 = sX[nB1][c0 ^ (nB1 & 7)];
            uint4 xB1_1 = sX[nB1][c1 ^ (nB1 & 7)];
            u32 b2 = pick_u32(xB1_0, tid_in_grp);
            u32 b3 = pick_u32(xB1_1, tid_in_grp);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(acc1[0]), "+f"(acc1[1]), "+f"(acc1[2]), "+f"(acc1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }
        __syncthreads();
    }

    // Store C (m16n8k16 D fragment layout: d0=(r, c), d1=(r, c+1), d2=(r+8, c), d3=(r+8, c+1),
    // where r = groupID, c = tid_in_grp*2) into Y[b, row] (row-major [64, N])
    u32 r0 = m0 + wm * 16 + groupID;
    u32 r1 = r0 + 8;
    u32 c0 = wn * 16 + tid_in_grp * 2;
    u32 c1 = c0 + 8;
    if (r0 < N) {
        Y_ptr[(u64)(c0 + 0) * N + r0] = __float2bfloat16(acc0[0]);
        Y_ptr[(u64)(c0 + 1) * N + r0] = __float2bfloat16(acc0[1]);
        Y_ptr[(u64)(c1 + 0) * N + r0] = __float2bfloat16(acc1[0]);
        Y_ptr[(u64)(c1 + 1) * N + r0] = __float2bfloat16(acc1[1]);
    }
    if (r1 < N) {
        Y_ptr[(u64)(c0 + 0) * N + r1] = __float2bfloat16(acc0[2]);
        Y_ptr[(u64)(c0 + 1) * N + r1] = __float2bfloat16(acc0[3]);
        Y_ptr[(u64)(c1 + 0) * N + r1] = __float2bfloat16(acc1[2]);
        Y_ptr[(u64)(c1 + 1) * N + r1] = __float2bfloat16(acc1[3]);
    }
}

#define DEF_GEMM64(name, ENC_MODE) \
    extern "C" __global__ void __launch_bounds__(256) name(const u64* __restrict__ W_ptr, const u64* __restrict__ X_ptr, \
        __nv_bfloat16* __restrict__ Y_ptr, u64 base0, u32 N, u32 K, u32 c, u32 p) { \
        gemm_b64_body<ENC_MODE>(W_ptr, X_ptr, Y_ptr, base0, N, K, c, p); }

DEF_GEMM64(gemm_b64_plain, 0)
DEF_GEMM64(gemm_b64_s2,    1)
DEF_GEMM64(gemm_b64_w512,  2)

// ------------------------------------------------------------------ Fused KV Decode-Attention (D=128 BF16)
// Each KV block = 1 token x 1 KV head x (K[128], V[128]) = 512 B = 64 u64 = 1 W512 block (ZERO plain tail!).
// Layout of KV cache: [N_HEAD_GROUPS, CTX, 64] u64, where N_HEAD_GROUPS = B * H_kv (each has G query heads).
// In each 512-B block (32 lanes x 16 B): lanes 0..15 hold K[0..127] (8 BF16/lane), lanes 16..31 hold V[0..127].
// Split-K FlashDecoding: each warp processes a slice [t0, t1) of tokens for one (seq, kv_head) and writes
// partial (O[G, 128], m[G], l[G]) — isolates pure streaming KV read + decode + online softmax + V accum with
// ZERO SMEM in the inner loop!
template <int ENC_MODE, int G>
__device__ __forceinline__ void kv_attn_body(const u64* __restrict__ KV, const __nv_bfloat16* __restrict__ Q,
                                             float* __restrict__ Out_O, float* __restrict__ Out_ml,
                                             u64 base0, u32 n_groups, u32 ctx_len, u32 splits,
                                             u32 c, u32 p, float scale) {
    const u32 lane = threadIdx.x & 31;
    const u32 warp = threadIdx.x >> 5;
    const u32 task = blockIdx.x * WARPS + warp;
    const u32 total_tasks = n_groups * splits;
    if (task >= total_tasks) return;

    const u32 grp = task / splits;
    const u32 sp = task - grp * splits;
    const u32 t_per = (ctx_len + splits - 1) / splits;
    const u32 t0 = sp * t_per;
    const u32 t1 = min(ctx_len, t0 + t_per);

    const bool is_k = (lane < 16);
    const u32 d0 = (lane & 15) * 8; // 8 BF16 dims per lane

    // Load Q[grp, 0..G-1, d0..d0+7] into registers (lanes 0..15 only; lanes 16..31 hold O accumulators!)
    float qreg[G][8];
    float oreg[G][8];
    float m_val[G], l_val[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_val[g] = -1e30f;
        l_val[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) oreg[g][i] = 0.0f;
        if (is_k) {
            const __nv_bfloat16* qp = Q + ((u64)grp * G + g) * 128 + d0;
#pragma unroll
            for (int i = 0; i < 8; ++i) qreg[g][i] = __bfloat162float(qp[i]);
        }
    }

    const u64* kv_base = KV + ((u64)grp * ctx_len) * 64 + lane * 2;
    for (u32 t = t0; t < t1; ++t) {
        u64 w0, w1;
        asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];"
                     : "=l"(w0), "=l"(w1) : "l"(kv_base + (u64)t * 64));
        if (ENC_MODE == 2) {
            u32 x0 = (u32)w0, x1 = (u32)(w0 >> 32), x2 = (u32)w1, x3 = (u32)(w1 >> 32);
            d_w512_inv_warp(x0, x1, x2, x3, lane);
            w0 = ((u64)x1 << 32) | x0;
            w1 = ((u64)x3 << 32) | x2;
        }
        if (ENC_MODE != 0) {
            // Per-token-and-slot key (includes grp and token slot t, matching KV2_BRIEF requirement!)
            u64 slot_id = (u64)grp * ctx_len + t;
            u64 base = base0 ^ (slot_id * ROWC);
            u64 S = splitmix64(base) | 1ull;
            u64 T = splitmix64(base ^ TSALT);
            u64 K_cur = T + S * (u64)(lane * 2 + 1);
            w0 = s2_32_dec_word(w0, K_cur, c, p);
            w1 = s2_32_dec_word(w1, K_cur + S, c, p);
        }

        // Unpack 8 BF16 elements (K for lanes 0..15, V for lanes 16..31)
        float kvf[8];
        __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&w0);
        __nv_bfloat162 h1 = *(reinterpret_cast<const __nv_bfloat162*>(&w0) + 1);
        __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(&w1);
        __nv_bfloat162 h3 = *(reinterpret_cast<const __nv_bfloat162*>(&w1) + 1);
        float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
        float2 f2 = __bfloat1622float2(h2), f3 = __bfloat1622float2(h3);
        kvf[0] = f0.x; kvf[1] = f0.y; kvf[2] = f1.x; kvf[3] = f1.y;
        kvf[4] = f2.x; kvf[5] = f2.y; kvf[6] = f3.x; kvf[7] = f3.y;

#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
            if (is_k) {
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qreg[g][i], kvf[i], dot);
            }
            // Reduce dot across lanes 0..15, then broadcast lane l -> lane l+16 via mask 16
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            float score = __shfl_xor_sync(0xFFFFFFFFu, dot, 16) * scale; // lanes 16..31 receive dot from 0..15!
            if (!is_k) {
                float m_new = fmaxf(m_val[g], score);
                float alpha = __expf(m_val[g] - m_new);
                float prob = __expf(score - m_new);
                l_val[g] = l_val[g] * alpha + prob;
                m_val[g] = m_new;
#pragma unroll
                for (int i = 0; i < 8; ++i) oreg[g][i] = fmaf(oreg[g][i], alpha, prob * kvf[i]);
            }
        }
    }

    if (!is_k) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float* op = Out_O + ((u64)task * G + g) * 128 + d0;
#pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = oreg[g][i];
            if (lane == 16) {
                Out_ml[((u64)task * G + g) * 2 + 0] = m_val[g];
                Out_ml[((u64)task * G + g) * 2 + 1] = l_val[g];
            }
        }
    }
}

#define DEF_KV(name, ENC_MODE, G) \
    extern "C" __global__ void __launch_bounds__(256) name(const u64* __restrict__ KV, const __nv_bfloat16* __restrict__ Q, \
        float* __restrict__ Out_O, float* __restrict__ Out_ml, u64 base0, u32 n_groups, u32 ctx_len, u32 splits, \
        u32 c, u32 p, float scale) { \
        kv_attn_body<ENC_MODE, G>(KV, Q, Out_O, Out_ml, base0, n_groups, ctx_len, splits, c, p, scale); }

DEF_KV(kv_attn_g1_plain, 0, 1)
DEF_KV(kv_attn_g1_s2,    1, 1)
DEF_KV(kv_attn_g1_w512,  2, 1)
DEF_KV(kv_attn_g5_plain, 0, 5)
DEF_KV(kv_attn_g5_s2,    1, 5)
DEF_KV(kv_attn_g5_w512,  2, 5)

// KV write-encode kernel: encodes n_blocks of 512 B (1 token = 64 layers * 8 KV heads = 512 blocks = 256 KiB) in place.
// 1 warp per 512-B block (8 warps/block -> 64 CTAs per token = saturates half of 132 SMs even for B=1 token!).
// Note: for B=1 token (512 blocks), 4 warps/block = 128 CTAs fills nearly all 132 SMs! Let's use 128 threads = 4 warps!
template <int MODE>
__device__ __forceinline__ void kv_enc_body(u64* data, u64 base0, u64 slot0, u32 n_blocks, u32 c, u32 p) {
    const u32 lane = threadIdx.x & 31;
    const u32 warp = threadIdx.x >> 5;
    const u32 blk = blockIdx.x * 4 + warp;
    if (blk >= n_blocks) return;

    u64* ptr = data + (u64)blk * 64 + lane * 2;
    u64 w0 = ptr[0], w1 = ptr[1];
    u64 slot_id = slot0 + blk;
    u64 base = base0 ^ (slot_id * ROWC);
    u64 S = splitmix64(base) | 1ull;
    u64 T = splitmix64(base ^ TSALT);
    u64 K_cur = T + S * (u64)(lane * 2 + 1);
    u32 pinv = mont_pinv(c);

    u64 y0 = s2_32_enc_word(w0, K_cur, c, p, pinv);
    u64 y1 = s2_32_enc_word(w1, K_cur + S, c, p, pinv);
    if (MODE == 1) {
        u32 x0 = (u32)y0, x1 = (u32)(y0 >> 32), x2 = (u32)y1, x3 = (u32)(y1 >> 32);
        d_w512_fwd_warp(x0, x1, x2, x3, lane);
        y0 = ((u64)x1 << 32) | x0;
        y1 = ((u64)x3 << 32) | x2;
    }
    *reinterpret_cast<ulonglong2*>(ptr) = make_ulonglong2(y0, y1);
}

extern "C" __global__ void __launch_bounds__(128) kv_enc_s2(u64* data, u64 base0, u64 slot0, u32 n_blocks, u32 c, u32 p) {
    kv_enc_body<0>(data, base0, slot0, n_blocks, c, p);
}
extern "C" __global__ void __launch_bounds__(128) kv_enc_w512(u64* data, u64 base0, u64 slot0, u32 n_blocks, u32 c, u32 p) {
    kv_enc_body<1>(data, base0, slot0, n_blocks, c, p);
}

// ------------------------------------------------------------------ Unit-test kernels
extern "C" __global__ void s2mp_test_words(const u64* in, const u64* key, u64* out, u64 n, u32 c, u32 p, int mode) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 pinv = mont_pinv(c);
    if (mode == 0) out[i] = s2_32_dec_word(in[i], key[i], c, p);
    else           out[i] = s2_32_enc_word(in[i], key[i], c, p, pinv);
}

extern "C" __global__ void s2mp_test_w512(const u64* in, const u64* key, u64* out, u32 n_blocks, u32 c, u32 p, int mode) {
    u32 lane = threadIdx.x & 31;
    u32 blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= n_blocks) return;
    u64 off = (u64)blk * 64 + lane * 2;
    u64 a = in[off], b = in[off + 1];
    u64 k0 = key[off], k1 = key[off + 1];
    u32 pinv = mont_pinv(c);
    if (mode == 1) {
        u64 y0 = s2_32_enc_word(a, k0, c, p, pinv);
        u64 y1 = s2_32_enc_word(b, k1, c, p, pinv);
        u32 x0 = (u32)y0, x1 = (u32)(y0 >> 32), x2 = (u32)y1, x3 = (u32)(y1 >> 32);
        d_w512_fwd_warp(x0, x1, x2, x3, lane);
        out[off] = ((u64)x1 << 32) | x0;
        out[off + 1] = ((u64)x3 << 32) | x2;
    } else {
        u32 x0 = (u32)a, x1 = (u32)(a >> 32), x2 = (u32)b, x3 = (u32)(b >> 32);
        d_w512_inv_warp(x0, x1, x2, x3, lane);
        u64 y0 = ((u64)x1 << 32) | x0;
        u64 y1 = ((u64)x3 << 32) | x2;
        out[off] = s2_32_dec_word(y0, k0, c, p);
        out[off + 1] = s2_32_dec_word(y1, k1, c, p);
    }
}
