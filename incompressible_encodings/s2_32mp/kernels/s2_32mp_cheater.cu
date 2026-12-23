// S2-32-MP & S2-32-MP-W512 Cheater CUDA Kernels for sm_90a (H100 NVL).
//
// Implements the strongest possible bit-exact 32-bit root-finding rebuild cheaters across ALL GPU pipes:
//   1. Bulk rebuild (rebuilding S2-32-MP [4 roots / 8 B] and S2-32-MP-W512 [4 roots / 8 B + D]):
//      (a) INT32 Montgomery (6 SASS instrs/modmul, general for any prime) — c=5 (35-mul chain) & c=6993 (37-mul chain)
//      (b) INT32 Specialized shift-add Crandall for c=5 (1 IMAD.WIDE/modmul!) — quantifies tiny-c specialization risk!
//      (c) FP64 DFMA exact centered-residue modmul (6 FP64 instrs/modmul) — c=5 (35-mul) & c=6993 (37-mul)
//      (d) Hybrid INT32 + FP64 co-issue: BOTH intra-thread interleaved AND warp-split!
//   2. Sparse 128-B probe throughput (probes/s) on S2-32-MP (64 roots/probe) & S2-32-MP-W512 (256 roots/probe + D).
//   3. Sparse 128-B probe dependent latency (us/probe) over a 600-round hash-dependent chain:
//      - S2-32-MP: 1 warp (32 lanes) = 1 inner root + 1 outer root per lane!
//      - S2-32-MP-W512: 1 warp (ILP=4) AND 4-warp CTA (128 threads = 1 root/thread + SMEM D)!

#include <stdint.h>

typedef unsigned long long u64;
typedef unsigned int u32;

#define PHI   0x9E3779B97F4A7C15ull
#define ROWC  0xD1B54A32D192ED03ull
#define TSALT 0x5DEECE66Dull
#define PI_C0 0x9E3779B9u
#define PI_C1 0x7F4A7C15u

// Primes:
//   c = 5    -> p = 4294967291 = 0xFFFFFFFBu, e = 2^30 - 1 (shortest chain: 35 modmuls = 29s + 6m)
//   c = 6993 -> p = 4294960303 = 0xFFFFE4AFu, e = 1073740076 (median chain: 37 modmuls = 29s + 8m)
constexpr u32 C_MIN = 5u;
constexpr u32 P_MIN = 0xFFFFFFFBu;
constexpr u32 PINV_MIN = 0xCCCCCCCDu; // 5^{-1} mod 2^32 (5 * 0xCCCCCCCD = 0x400000001 == 1 mod 2^32)

constexpr u32 C_MED = 6993u;
constexpr u32 P_MED = 0xFFFFE4AFu;
constexpr u32 PINV_MED = 0xFF6A0DB1u; // 6993^{-1} mod 2^32 (exact)

__device__ __forceinline__ u64 splitmix64(u64 z) {
    z += PHI;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ void pi_fwd_32(u32& a, u32& b) {
    a = (__funnelshift_r(a, a, 8) + b) ^ PI_C0;
    b = __funnelshift_l(b, b, 3) ^ a;
    a = (__funnelshift_r(a, a, 8) + b) ^ PI_C1;
    b = __funnelshift_l(b, b, 3) ^ a;
}

// W512 forward butterfly (identical to honest encoder!)
__device__ __forceinline__ void intra_fwd_4(u32& x0, u32& x1, u32& x2, u32& x3) {
    x1 ^= __funnelshift_l(x0, x0, 7);
    x2 += __funnelshift_l(x1, x1, 11);
    x3 ^= __funnelshift_l(x2, x2, 13);
    x0 += __funnelshift_l(x3, x3, 17);
}
__device__ __forceinline__ u32 bfly_fwd_1(u32 x, u32 mask, u32 r, u32 hi) {
    u32 p = __shfl_xor_sync(0xFFFFFFFFu, x, mask);
    u32 a = hi ? p : x;
    u32 b = hi ? x : p;
    u32 ap = a + __funnelshift_l(b, b, r);
    return hi ? (b ^ ap) : ap;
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

// ================================================================== (a) INT32 Montgomery (6 SASS instrs/modmul)
__device__ __forceinline__ u32 mont_mul(u32 a, u32 b, u32 p, u32 pinv, u32 c) {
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

// ILP=N helpers for INT32 Montgomery
template <int N>
__device__ __forceinline__ void mont_mul_v(u32 (&o)[N], const u32 (&a)[N], const u32 (&b)[N], u32 p, u32 pinv, u32 c) {
#pragma unroll
    for (int i = 0; i < N; ++i) o[i] = mont_mul(a[i], b[i], p, pinv, c);
}
template <int N>
__device__ __forceinline__ void mont_sqn_v(u32 (&a)[N], int k, u32 p, u32 pinv, u32 c) {
#pragma unroll
    for (int s = 0; s < k; ++s) {
#pragma unroll
        for (int i = 0; i < N; ++i) a[i] = mont_mul(a[i], a[i], p, pinv, c);
    }
}

// Optimal 35-modmul chain for c=5 (e = 2^30 - 1: 1,2,3,6,12,15,30)
template <int N>
__device__ __forceinline__ void sigma_inv_mont_c5(u32 (&x)[N]) {
    constexpr u32 c = C_MIN, p = P_MIN, pinv = PINV_MIN, r2 = c * c;
    u32 xm[N], a2[N], a3[N], t[N];
#pragma unroll
    for (int i = 0; i < N; ++i) xm[i] = mont_mul(x[i], r2, p, pinv, c);
    mont_mul_v(t, xm, xm, p, pinv, c);          // x^2 (1)
    mont_mul_v(a2, t, xm, p, pinv, c);          // x^3 = 2^2-1 (2)
    mont_mul_v(t, a2, a2, p, pinv, c);          // 6 (3)
    mont_mul_v(a3, t, xm, p, pinv, c);          // 7 = 2^3-1 (4)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a3[i];
    mont_sqn_v(t, 3, p, pinv, c);               // 56 (7)
    u32 a6[N];
    mont_mul_v(a6, t, a3, p, pinv, c);          // 2^6-1 (8)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a6[i];
    mont_sqn_v(t, 6, p, pinv, c);               // (14)
    mont_mul_v(t, t, a6, p, pinv, c);           // 2^12-1 (15)
    mont_sqn_v(t, 3, p, pinv, c);               // (18)
    u32 a15[N];
    mont_mul_v(a15, t, a3, p, pinv, c);         // 2^15-1 (19)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a15[i];
    mont_sqn_v(t, 15, p, pinv, c);              // (34)
    mont_mul_v(t, t, a15, p, pinv, c);          // 2^30-1 (35)

    // Exit & parity check
    u32 r[N], r2m[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        r[i] = mont_mul(t[i], 1u, p, pinv, c);
        r2m[i] = mont_mul(t[i], t[i], p, pinv, c);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (x[i] < p) {
            u32 rv = r[i] >= p ? r[i] - p : r[i];
            u32 s = r2m[i] >= p ? r2m[i] - p : r2m[i];
            u32 xm_c = xm[i] >= p ? xm[i] - p : xm[i];
            bool qr = (s == xm_c);
            bool odd = (rv & 1u) != 0u;
            x[i] = (qr ^ odd) ? rv : (p - rv);
        }
    }
}

// Exact optimal 37-modmul chain for median prime c=6993 (p=4294960303, e=1073740076 = 0x3FFFF92C)
// Reuses 15 and 60 -> 75 = 15 + 60! Total = 29 squarings + 8 multiplies = 37 modmuls!
template <int N>
__device__ __forceinline__ void sigma_inv_mont_c6993(u32 (&x)[N]) {
    constexpr u32 c = C_MED, p = P_MED, pinv = PINV_MED, r2 = c * c;
    u32 xm[N], a2[N], a4[N], a8[N], x75[N], t[N];
#pragma unroll
    for (int i = 0; i < N; ++i) xm[i] = mont_mul(x[i], r2, p, pinv, c);
    mont_mul_v(t, xm, xm, p, pinv, c);         // 2 (1)
    mont_mul_v(a2, t, xm, p, pinv, c);         // 3 (2)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a2[i];
    mont_sqn_v(t, 2, p, pinv, c);              // 12 (4)
    mont_mul_v(a4, t, a2, p, pinv, c);         // 15 (5)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a4[i];
    mont_sqn_v(t, 2, p, pinv, c);              // 60 (7)
    mont_mul_v(x75, t, a4, p, pinv, c);        // 75 (8)
    mont_sqn_v(t, 2, p, pinv, c);              // 240 (10)
    mont_mul_v(a8, t, a4, p, pinv, c);         // 255 (11)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a8[i];
    mont_sqn_v(t, 2, p, pinv, c);              // 1020 (13)
    mont_mul_v(t, t, a2, p, pinv, c);          // 1023 (14)
    mont_sqn_v(t, 1, p, pinv, c);              // 2046 (15)
    mont_mul_v(t, t, xm, p, pinv, c);          // 2047 (16)
    mont_sqn_v(t, 8, p, pinv, c);              // 524032 (24)
    mont_mul_v(t, t, a8, p, pinv, c);          // 524287 (25)
    mont_sqn_v(t, 9, p, pinv, c);              // 268434944 (34)
    mont_mul_v(t, t, x75, p, pinv, c);         // 268435019 (35)
    mont_sqn_v(t, 2, p, pinv, c);              // 1073740076 (37!)

    u32 r[N], r2m[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        r[i] = mont_mul(t[i], 1u, p, pinv, c);
        r2m[i] = mont_mul(t[i], t[i], p, pinv, c);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (x[i] < p) {
            u32 rv = r[i] >= p ? r[i] - p : r[i];
            u32 s = r2m[i] >= p ? r2m[i] - p : r2m[i];
            u32 xm_c = xm[i] >= p ? xm[i] - p : xm[i];
            bool qr = (s == xm_c);
            bool odd = (rv & 1u) != 0u;
            x[i] = (qr ^ odd) ? rv : (p - rv);
        }
    }
}

// ================================================================== (b) INT32 Specialized shift-add Crandall for c=5
// ONLY 1 IMAD.WIDE per modmul!! (H * 5 = (H << 2) + H, NO second IMAD.WIDE, NO Mont enter/exit!)
__device__ __forceinline__ u32 crandall_c5_mul(u32 a, u32 b) {
    u32 res;
    asm("{\n\t"
        ".reg .u64 P;\n\t"
        ".reg .u32 lo, hi, h4, c1, q1, t0, s0, cy;\n\t"
        ".reg .pred p_cy;\n\t"
        "mul.wide.u32 P, %1, %2;\n\t"
        "mov.b64 {lo, hi}, P;\n\t"
        // hi * 5 = (hi << 2) + hi, carry into top bits q1 in [0..4]
        "shl.b32 h4, hi, 2;\n\t"
        "shr.b32 q1, hi, 30;\n\t"
        "add.cc.u32 s0, h4, hi;\n\t"
        "addc.u32 q1, q1, 0;\n\t"        // hi*5 = q1 * 2^32 + s0, q1 <= 4
        "add.cc.u32 t0, lo, s0;\n\t"
        "addc.u32 q1, q1, 0;\n\t"        // lo + hi*5 = q1 * 2^32 + t0, q1 <= 5
        "mul.lo.u32 c1, q1, 5;\n\t"      // c1 <= 25
        "add.cc.u32 %0, t0, c1;\n\t"
        "addc.u32 cy, 0, 0;\n\t"
        "setp.ne.u32 p_cy, cy, 0;\n\t"
        "@p_cy add.u32 %0, %0, 5;\n\t"   // if wrapped, t0+c1 < 25, +5 < 30 < p
        "}" : "=r"(res) : "r"(a), "r"(b));
    return res;
}

template <int N>
__device__ __forceinline__ void cr5_mul_v(u32 (&o)[N], const u32 (&a)[N], const u32 (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) o[i] = crandall_c5_mul(a[i], b[i]);
}
template <int N>
__device__ __forceinline__ void cr5_sqn_v(u32 (&a)[N], int k) {
#pragma unroll
    for (int s = 0; s < k; ++s) {
#pragma unroll
        for (int i = 0; i < N; ++i) a[i] = crandall_c5_mul(a[i], a[i]);
    }
}

template <int N>
__device__ __forceinline__ void sigma_inv_cr5(u32 (&x)[N]) {
    constexpr u32 p = P_MIN;
    u32 a2[N], a3[N], a6[N], a15[N], t[N];
    cr5_mul_v(t, x, x);
    cr5_mul_v(a2, t, x);
    cr5_mul_v(t, a2, a2);
    cr5_mul_v(a3, t, x);
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a3[i];
    cr5_sqn_v(t, 3);
    cr5_mul_v(a6, t, a3);
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a6[i];
    cr5_sqn_v(t, 6);
    cr5_mul_v(t, t, a6);
    cr5_sqn_v(t, 3);
    cr5_mul_v(a15, t, a3);
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a15[i];
    cr5_sqn_v(t, 15);
    cr5_mul_v(t, t, a15);

    u32 r2[N];
    cr5_mul_v(r2, t, t);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (x[i] < p) {
            u32 rv = t[i] >= p ? t[i] - p : t[i];
            u32 s = r2[i] >= p ? r2[i] - p : r2[i];
            bool qr = (s == x[i]);
            bool odd = (rv & 1u) != 0u;
            x[i] = (qr ^ odd) ? rv : (p - rv);
        }
    }
}

// ================================================================== (c) FP64 DFMA exact 32-bit modmul (6 FP64 instrs!)
__device__ __forceinline__ double fp64_mulmod(double a, double b, double dp, double inv_p) {
    constexpr double MAGIC = 6755399441055744.0; // 3 * 2^51
    double hi = __dmul_rn(a, b);
    double lo = __fma_rn(a, b, -hi);
    double q = __fma_rn(hi, inv_p, MAGIC) - MAGIC;
    return __fma_rn(-q, dp, hi) + lo;
}

template <int N>
__device__ __forceinline__ void fp64_mul_v(double (&o)[N], const double (&a)[N], const double (&b)[N], double dp, double inv_p) {
#pragma unroll
    for (int i = 0; i < N; ++i) o[i] = fp64_mulmod(a[i], b[i], dp, inv_p);
}
template <int N>
__device__ __forceinline__ void fp64_sqn_v(double (&a)[N], int k, double dp, double inv_p) {
#pragma unroll
    for (int s = 0; s < k; ++s) {
#pragma unroll
        for (int i = 0; i < N; ++i) a[i] = fp64_mulmod(a[i], a[i], dp, inv_p);
    }
}

// FP64 35-modmul root for c=5 (p=4294967291)
template <int N>
__device__ __forceinline__ void sigma_inv_fp64_c5(u32 (&x)[N]) {
    constexpr u32 p = P_MIN;
    constexpr double dp = 4294967291.0;
    constexpr double inv_p = 1.0 / 4294967291.0;
    double dx[N], a2[N], a3[N], a6[N], a15[N], t[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        double v = (double)x[i];
        dx[i] = (x[i] >= (p >> 1)) ? (v - dp) : v; // centered in [-p/2, p/2]
    }
    fp64_mul_v(t, dx, dx, dp, inv_p);
    fp64_mul_v(a2, t, dx, dp, inv_p);
    fp64_mul_v(t, a2, a2, dp, inv_p);
    fp64_mul_v(a3, t, dx, dp, inv_p);
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a3[i];
    fp64_sqn_v(t, 3, dp, inv_p);
    fp64_mul_v(a6, t, a3, dp, inv_p);
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a6[i];
    fp64_sqn_v(t, 6, dp, inv_p);
    fp64_mul_v(t, t, a6, dp, inv_p);
    fp64_sqn_v(t, 3, dp, inv_p);
    fp64_mul_v(a15, t, a3, dp, inv_p);
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a15[i];
    fp64_sqn_v(t, 15, dp, inv_p);
    fp64_mul_v(t, t, a15, dp, inv_p);

    double r2[N];
    fp64_mul_v(r2, t, t, dp, inv_p);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (x[i] < p) {
            double rv_d = t[i] < 0.0 ? t[i] + dp : t[i];
            double s_d = r2[i] < 0.0 ? r2[i] + dp : r2[i];
            u32 rv = (u32)rv_d;
            u32 s = (u32)s_d;
            bool qr = (s == x[i]);
            bool odd = (rv & 1u) != 0u;
            x[i] = (qr ^ odd) ? rv : (p - rv);
        }
    }
}

// FP64 exact 37-modmul root for median prime c=6993 (p=4294960303)
template <int N>
__device__ __forceinline__ void sigma_inv_fp64_c6993(u32 (&x)[N]) {
    constexpr u32 p = P_MED;
    constexpr double dp = 4294960303.0;
    constexpr double inv_p = 1.0 / 4294960303.0;
    double dx[N], a2[N], a4[N], a8[N], x75[N], t[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        double v = (double)x[i];
        dx[i] = (x[i] >= (p >> 1)) ? (v - dp) : v;
    }
    fp64_mul_v(t, dx, dx, dp, inv_p);          // 2 (1)
    fp64_mul_v(a2, t, dx, dp, inv_p);          // 3 (2)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a2[i];
    fp64_sqn_v(t, 2, dp, inv_p);               // 12 (4)
    fp64_mul_v(a4, t, a2, dp, inv_p);          // 15 (5)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a4[i];
    fp64_sqn_v(t, 2, dp, inv_p);               // 60 (7)
    fp64_mul_v(x75, t, a4, dp, inv_p);         // 75 (8)
    fp64_sqn_v(t, 2, dp, inv_p);               // 240 (10)
    fp64_mul_v(a8, t, a4, dp, inv_p);          // 255 (11)
#pragma unroll
    for (int i = 0; i < N; ++i) t[i] = a8[i];
    fp64_sqn_v(t, 2, dp, inv_p);               // 1020 (13)
    fp64_mul_v(t, t, a2, dp, inv_p);           // 1023 (14)
    fp64_sqn_v(t, 1, dp, inv_p);               // 2046 (15)
    fp64_mul_v(t, t, dx, dp, inv_p);           // 2047 (16)
    fp64_sqn_v(t, 8, dp, inv_p);               // 524032 (24)
    fp64_mul_v(t, t, a8, dp, inv_p);           // 524287 (25)
    fp64_sqn_v(t, 9, dp, inv_p);               // 268434944 (34)
    fp64_mul_v(t, t, x75, dp, inv_p);          // 268435019 (35)
    fp64_sqn_v(t, 2, dp, inv_p);               // 1073740076 (37!)

    double r2[N];
    fp64_mul_v(r2, t, t, dp, inv_p);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (x[i] < p) {
            double rv_d = t[i] < 0.0 ? t[i] + dp : t[i];
            double s_d = r2[i] < 0.0 ? r2[i] + dp : r2[i];
            u32 rv = (u32)rv_d;
            u32 s = (u32)s_d;
            bool qr = (s == x[i]);
            bool odd = (rv & 1u) != 0u;
            x[i] = (qr ^ odd) ? rv : (p - rv);
        }
    }
}

// ================================================================== (d) Hybrid INT32 + FP64 Intra-Thread Co-Issue!
// Simultaneously computes 2 roots via INT32 (Mont or Cr5) AND 2 roots via FP64 DFMA inside ONE thread!
template <bool USE_CR5>
__device__ __forceinline__ void sigma_inv_hybrid_c5(u32 (&x)[4]) {
    constexpr u32 c = C_MIN, p = P_MIN, pinv = PINV_MIN, r2 = c * c;
    constexpr double dp = 4294967291.0, inv_p = 1.0 / 4294967291.0;

    // Lanes 0,1 on INT32; Lanes 2,3 on FP64!
    u32 ix[2], ia2[2], ia3[2], ia6[2], ia15[2], it[2];
    double dx[2], da2[2], da3[2], da6[2], da15[2], dt[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        ix[i] = USE_CR5 ? x[i] : mont_mul(x[i], r2, p, pinv, c);
        double v = (double)x[i + 2];
        dx[i] = (x[i + 2] >= (p >> 1)) ? (v - dp) : v;
    }

    auto step_mul = [&](u32 (&io)[2], const u32 (&ia)[2], const u32 (&ib)[2],
                        double (&do_)[2], const double (&da)[2], const double (&db)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            io[i] = USE_CR5 ? crandall_c5_mul(ia[i], ib[i]) : mont_mul(ia[i], ib[i], p, pinv, c);
            do_[i] = fp64_mulmod(da[i], db[i], dp, inv_p);
        }
    };
    auto step_sqn = [&](u32 (&ia)[2], double (&da)[2], int k) {
#pragma unroll
        for (int s = 0; s < k; ++s) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                ia[i] = USE_CR5 ? crandall_c5_mul(ia[i], ia[i]) : mont_mul(ia[i], ia[i], p, pinv, c);
                da[i] = fp64_mulmod(da[i], da[i], dp, inv_p);
            }
        }
    };

    step_mul(it, ix, ix, dt, dx, dx);
    step_mul(ia2, it, ix, da2, dt, dx);
    step_mul(it, ia2, ia2, dt, da2, da2);
    step_mul(ia3, it, ix, da3, dt, dx);
#pragma unroll
    for (int i = 0; i < 2; ++i) { it[i] = ia3[i]; dt[i] = da3[i]; }
    step_sqn(it, dt, 3);
    step_mul(ia6, it, ia3, da6, dt, da3);
#pragma unroll
    for (int i = 0; i < 2; ++i) { it[i] = ia6[i]; dt[i] = da6[i]; }
    step_sqn(it, dt, 6);
    step_mul(it, it, ia6, dt, dt, da6);
    step_sqn(it, dt, 3);
    step_mul(ia15, it, ia3, da15, dt, da3);
#pragma unroll
    for (int i = 0; i < 2; ++i) { it[i] = ia15[i]; dt[i] = da15[i]; }
    step_sqn(it, dt, 15);
    step_mul(it, it, ia15, dt, dt, da15);

    u32 ir2[2];
    double dr2[2];
    step_mul(ir2, it, it, dr2, dt, dt);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (x[i] < p) {
            u32 rv = USE_CR5 ? it[i] : mont_mul(it[i], 1u, p, pinv, c);
            if (rv >= p) rv -= p;
            u32 s = ir2[i] >= p ? ir2[i] - p : ir2[i];
            u32 ref = USE_CR5 ? x[i] : (ix[i] >= p ? ix[i] - p : ix[i]);
            bool qr = (s == ref);
            bool odd = (rv & 1u) != 0u;
            x[i] = (qr ^ odd) ? rv : (p - rv);
        }
        if (x[i + 2] < p) {
            u32 rv = (u32)(dt[i] < 0.0 ? dt[i] + dp : dt[i]);
            u32 s = (u32)(dr2[i] < 0.0 ? dr2[i] + dp : dr2[i]);
            bool qr = (s == x[i + 2]);
            bool odd = (rv & 1u) != 0u;
            x[i + 2] = (qr ^ odd) ? rv : (p - rv);
        }
    }
}

// ================================================================== Bulk Rebuild Kernels
// Rebuilds [n_blocks x 512 B] = [n_blocks x 64 u64]: each warp processes 1 block (32 lanes x 16 B = 2 u64/lane = 4 u32/lane).
// Modes:
//   0: INT32 Mont c=5 (35 muls)
//   1: INT32 Crandall shift-add c=5 (35 muls, 1 IMAD.WIDE/mul!)
//   2: FP64 DFMA c=5 (35 muls)
//   3: Hybrid intra-thread (INT32 Mont + FP64) c=5
//   4: Hybrid intra-thread (INT32 Cr5 + FP64) c=5
//   5: Hybrid warp-split (even warps INT32 Mont, odd warps FP64) c=5
//   6: Hybrid warp-split (even warps INT32 Cr5, odd warps FP64) c=5
//   7: INT32 Mont c=6993 (median prime)
//   8: FP64 DFMA c=6993 (median prime)
//   9: Hybrid warp-split (INT32 Mont + FP64) c=6993
template <int PIPE, bool W512>
__device__ __forceinline__ void bulk_rebuild_body(const u64* __restrict__ src, u64* __restrict__ dst,
                                                  u64 base0, u32 n_blocks) {
    const u32 lane = threadIdx.x & 31;
    const u32 warp = threadIdx.x >> 5;
    const u32 blk = blockIdx.x * 8 + warp;
    if (blk >= n_blocks) return;

    const u64 off = (u64)blk * 64 + lane * 2;
    u64 w0, w1;
    asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w0), "=l"(w1) : "l"(src + off));

    // Per-block key (matching row/token key structure)
    u64 base = base0 ^ ((u64)blk * ROWC);
    u64 S = splitmix64(base) | 1ull;
    u64 T = splitmix64(base ^ TSALT);
    u64 k0 = T + S * (u64)(lane * 2 + 1);
    u64 k1 = k0 + S;

    u64 u0 = w0 ^ k0, u1 = w1 ^ k1;
    u32 h[4] = {(u32)(u0 >> 32), (u32)u0, (u32)(u1 >> 32), (u32)u1};

    auto do_4roots = [&](u32 (&v)[4]) {
        if (PIPE == 0)      sigma_inv_mont_c5<4>(v);
        else if (PIPE == 1) sigma_inv_cr5<4>(v);
        else if (PIPE == 2) sigma_inv_fp64_c5<4>(v);
        else if (PIPE == 3) sigma_inv_hybrid_c5<false>(v);
        else if (PIPE == 4) sigma_inv_hybrid_c5<true>(v);
        else if (PIPE == 5) { if (warp & 1) sigma_inv_fp64_c5<4>(v); else sigma_inv_mont_c5<4>(v); }
        else if (PIPE == 6) { if (warp & 1) sigma_inv_fp64_c5<4>(v); else sigma_inv_cr5<4>(v); }
        else if (PIPE == 7) sigma_inv_mont_c6993<4>(v);
        else if (PIPE == 8) sigma_inv_fp64_c6993<4>(v);
        else if (PIPE == 9) { if (warp & 1) sigma_inv_fp64_c6993<4>(v); else sigma_inv_mont_c6993<4>(v); }
    };

    do_4roots(h);
    pi_fwd_32(h[0], h[1]);
    pi_fwd_32(h[2], h[3]);
    do_4roots(h);

    // Pack back into (lo32, hi32) layout of (y0, y1)
    u32 x0 = h[1], x1 = h[0], x2 = h[3], x3 = h[2];
    if (W512) {
        d_w512_fwd_warp(x0, x1, x2, x3, lane);
    }
    u64 y0 = ((u64)x1 << 32) | x0;
    u64 y1 = ((u64)x3 << 32) | x2;
    *reinterpret_cast<ulonglong2*>(dst + off) = make_ulonglong2(y0, y1);
}

#define DEF_BULK(name, PIPE, W512) \
    extern "C" __global__ void __launch_bounds__(256) name(const u64* __restrict__ src, u64* __restrict__ dst, \
        u64 base0, u32 n_blocks) { bulk_rebuild_body<PIPE, W512>(src, dst, base0, n_blocks); }

DEF_BULK(cheat_bulk_mont_c5,       0, false)
DEF_BULK(cheat_bulk_cr5_c5,        1, false)
DEF_BULK(cheat_bulk_fp64_c5,       2, false)
DEF_BULK(cheat_bulk_hyb_int_m_c5,  3, false)
DEF_BULK(cheat_bulk_hyb_int_cr_c5, 4, false)
DEF_BULK(cheat_bulk_hyb_ws_m_c5,   5, false)
DEF_BULK(cheat_bulk_hyb_ws_cr_c5,  6, false)
DEF_BULK(cheat_bulk_mont_c6993,    7, false)
DEF_BULK(cheat_bulk_fp64_c6993,    8, false)
DEF_BULK(cheat_bulk_hyb_ws_c6993,  9, false)
DEF_BULK(cheat_bulk_w512_hyb_c5,   6, true)
DEF_BULK(cheat_bulk_w512_hyb_c6993,9, true)

// ================================================================== Sparse 128-B Probe Throughput Kernels
// Given n_probes random probe indices `probe_idx` (each indexing a 128-B line inside a plaintext buffer of `n_lines`),
// rebuilds each probed 128-B line (S2-32-MP: 16 u64 = 64 roots; W512: full 512-B block = 256 roots + D, taking the
// probed 128-B quarter!) and XOR-reduces into out_digest[probe_i] (64-bit).
// S2-32-MP sparse throughput: each thread handles 16 B = 2 u64 (8 threads per 128-B probe = 4 probes per warp!).
template <int PIPE>
__device__ __forceinline__ void sparse_s2_tp_body(const u64* __restrict__ plain, const u32* __restrict__ probe_idx,
                                                  u64* __restrict__ out_digest, u64 base0, u32 n_probes) {
    const u32 gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 warp = threadIdx.x >> 5;
    const u32 probe_i = gtid >> 3;     // 8 threads per 128-B probe (8 x 16 B = 128 B)
    const u32 sub = gtid & 7;          // 0..7
    if (probe_i >= n_probes) return;

    const u32 line = probe_idx[probe_i];
    const u32 blk = line >> 2;
    const u32 qtr = line & 3;
    const u32 lane_eq = qtr * 8 + sub; // 0..31 within the 512-B block

    const u64 off = (u64)line * 16 + sub * 2;
    u64 w0, w1;
    asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w0), "=l"(w1) : "l"(plain + off));

    u64 base = base0 ^ ((u64)blk * ROWC);
    u64 S = splitmix64(base) | 1ull;
    u64 T = splitmix64(base ^ TSALT);
    u64 k0 = T + S * (u64)(lane_eq * 2 + 1);
    u64 k1 = k0 + S;
    u64 u0 = w0 ^ k0, u1 = w1 ^ k1;
    u32 h[4] = {(u32)(u0 >> 32), (u32)u0, (u32)(u1 >> 32), (u32)u1};

    auto do_4 = [&](u32 (&v)[4]) {
        if (PIPE == 3)      sigma_inv_hybrid_c5<false>(v);
        else if (PIPE == 6) { if (warp & 1) sigma_inv_fp64_c5<4>(v); else sigma_inv_cr5<4>(v); }
        else if (PIPE == 9) { if (warp & 1) sigma_inv_fp64_c6993<4>(v); else sigma_inv_mont_c6993<4>(v); }
        else if (PIPE == 2) sigma_inv_fp64_c5<4>(v);
        else sigma_inv_mont_c6993<4>(v);
    };
    do_4(h);
    pi_fwd_32(h[0], h[1]);
    pi_fwd_32(h[2], h[3]);
    do_4(h);

    u64 fold = (((u64)h[0] << 32) | h[1]) ^ (((u64)h[2] << 32) | h[3]);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 1);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 2);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 4);
    if (sub == 0) out_digest[probe_i] = fold;
}

// W512 sparse throughput: 1 warp per 128-B probe (must rebuild all 32 lanes = 512 B = 256 roots + D!)
template <int PIPE>
__device__ __forceinline__ void sparse_w512_tp_body(const u64* __restrict__ plain, const u32* __restrict__ probe_idx,
                                                    u64* __restrict__ out_digest, u64 base0, u32 n_probes) {
    const u32 lane = threadIdx.x & 31;
    const u32 warp = threadIdx.x >> 5;
    const u32 probe_i = blockIdx.x * 8 + warp;
    if (probe_i >= n_probes) return;

    const u32 line = probe_idx[probe_i];
    const u32 blk = line >> 2;
    const u32 qtr = line & 3;
    const u64 off = (u64)blk * 64 + lane * 2;
    u64 w0, w1;
    asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w0), "=l"(w1) : "l"(plain + off));

    u64 base = base0 ^ ((u64)blk * ROWC);
    u64 S = splitmix64(base) | 1ull;
    u64 T = splitmix64(base ^ TSALT);
    u64 k0 = T + S * (u64)(lane * 2 + 1);
    u64 k1 = k0 + S;
    u64 u0 = w0 ^ k0, u1 = w1 ^ k1;
    u32 h[4] = {(u32)(u0 >> 32), (u32)u0, (u32)(u1 >> 32), (u32)u1};

    auto do_4 = [&](u32 (&v)[4]) {
        if (PIPE == 3)      sigma_inv_hybrid_c5<false>(v);
        else if (PIPE == 6) { if (warp & 1) sigma_inv_fp64_c5<4>(v); else sigma_inv_cr5<4>(v); }
        else if (PIPE == 9) { if (warp & 1) sigma_inv_fp64_c6993<4>(v); else sigma_inv_mont_c6993<4>(v); }
        else if (PIPE == 2) sigma_inv_fp64_c5<4>(v);
        else sigma_inv_mont_c6993<4>(v);
    };
    do_4(h);
    pi_fwd_32(h[0], h[1]);
    pi_fwd_32(h[2], h[3]);
    do_4(h);

    u32 x0 = h[1], x1 = h[0], x2 = h[3], x3 = h[2];
    d_w512_fwd_warp(x0, x1, x2, x3, lane);
    u64 fold = ((lane >> 3) == qtr) ? ((((u64)x1 << 32) | x0) ^ (((u64)x3 << 32) | x2)) : 0ull;
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 1);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 2);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 4);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 8);
    fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 16);
    if (lane == 0) out_digest[probe_i] = fold;
}

extern "C" __global__ void __launch_bounds__(256) cheat_sparse_s2_c5(const u64* __restrict__ p, const u32* __restrict__ idx, u64* __restrict__ out, u64 b0, u32 n) { sparse_s2_tp_body<6>(p, idx, out, b0, n); }
extern "C" __global__ void __launch_bounds__(256) cheat_sparse_s2_hyb_c5(const u64* __restrict__ p, const u32* __restrict__ idx, u64* __restrict__ out, u64 b0, u32 n) { sparse_s2_tp_body<3>(p, idx, out, b0, n); }
extern "C" __global__ void __launch_bounds__(256) cheat_sparse_s2_c6993(const u64* __restrict__ p, const u32* __restrict__ idx, u64* __restrict__ out, u64 b0, u32 n) { sparse_s2_tp_body<9>(p, idx, out, b0, n); }
extern "C" __global__ void __launch_bounds__(256) cheat_sparse_w512_c5(const u64* __restrict__ p, const u32* __restrict__ idx, u64* __restrict__ out, u64 b0, u32 n) { sparse_w512_tp_body<6>(p, idx, out, b0, n); }
extern "C" __global__ void __launch_bounds__(256) cheat_sparse_w512_hyb_c5(const u64* __restrict__ p, const u32* __restrict__ idx, u64* __restrict__ out, u64 b0, u32 n) { sparse_w512_tp_body<3>(p, idx, out, b0, n); }
extern "C" __global__ void __launch_bounds__(256) cheat_sparse_w512_c6993(const u64* __restrict__ p, const u32* __restrict__ idx, u64* __restrict__ out, u64 b0, u32 n) { sparse_w512_tp_body<9>(p, idx, out, b0, n); }

// ================================================================== Dependent Probe Latency Kernels (600-round chain!)
// Measures exact serial critical-path latency (us/probe) using %globaltimer over `rounds` dependent probes!
// (1) S2-32-MP minimum-latency: 1 warp (32 lanes) = 1 inner root + 1 outer root per lane (128 B = 32 halves!).
template <int PIPE>
__device__ __forceinline__ void lat_s2_warp_body(const u64* __restrict__ plain, u32 n_lines_mask,
                                                 u64 base0, u32 rounds, u64* __restrict__ out_rec) {
    const u32 lane = threadIdx.x & 31;
    u64 state = 0x123456789ABCDEF0ull;
    u64 t0 = 0, c0 = 0;
    __syncwarp();
    if (lane == 0) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); c0 = clock64(); }
    __syncwarp();

    for (u32 r = 0; r < rounds; ++r) {
        u32 line = (u32)(state & n_lines_mask);
        u32 blk = line >> 2;
        u32 qtr = line & 3;
        u32 wd_in_line = lane >> 1;      // 0..15 (16 u64 words per 128-B line)
        u32 is_lo = lane & 1;            // 0 = hi32, 1 = lo32
        u64 w = plain[(u64)line * 16 + wd_in_line];
        u64 base = base0 ^ ((u64)blk * ROWC);
        u64 S = splitmix64(base) | 1ull;
        u64 T = splitmix64(base ^ TSALT);
        u64 k = T + S * (u64)(qtr * 16 + wd_in_line + 1);
        u64 u = w ^ k;
        u32 v[1] = {is_lo ? (u32)u : (u32)(u >> 32)};

        if (PIPE == 0)      sigma_inv_mont_c5<1>(v);
        else if (PIPE == 1) sigma_inv_cr5<1>(v);
        else if (PIPE == 2) sigma_inv_fp64_c5<1>(v);
        else if (PIPE == 7) sigma_inv_mont_c6993<1>(v);
        else                sigma_inv_fp64_c6993<1>(v);

        // Exchange (hi32, lo32) between adjacent lanes (lane ^ 1) for pi_fwd!
        u32 peer = __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
        u32 a = is_lo ? peer : v[0];
        u32 b = is_lo ? v[0] : peer;
        pi_fwd_32(a, b);
        v[0] = is_lo ? b : a;

        if (PIPE == 0)      sigma_inv_mont_c5<1>(v);
        else if (PIPE == 1) sigma_inv_cr5<1>(v);
        else if (PIPE == 2) sigma_inv_fp64_c5<1>(v);
        else if (PIPE == 7) sigma_inv_mont_c6993<1>(v);
        else                sigma_inv_fp64_c6993<1>(v);

        // Hash-chain fold across warp -> next probe index!
        u32 fold = v[0];
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 1);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 2);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 4);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 8);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 16);
        state = splitmix64(state ^ (u64)fold);
    }

    __syncwarp();
    if (lane == 0) {
        u64 t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        u64 c1 = clock64();
        out_rec[0] = t1 - t0;
        out_rec[1] = c1 - c0;
        out_rec[2] = state;
    }
}

// (2) S2-32-MP-W512 minimum-latency:
//     (2a) 1 warp (32 lanes, ILP=4: 4 inner + 4 outer roots/lane + register D)
//     (2b) 4 warps (128 threads: 1 inner + 1 outer root/thread + 1 __syncthreads() SMEM handoff to warp 0 for D!)
template <int PIPE>
__device__ __forceinline__ void lat_w512_1warp_body(const u64* __restrict__ plain, u32 n_lines_mask,
                                                    u64 base0, u32 rounds, u64* __restrict__ out_rec) {
    const u32 lane = threadIdx.x & 31;
    u64 state = 0x123456789ABCDEF0ull;
    u64 t0 = 0, c0 = 0;
    __syncwarp();
    if (lane == 0) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); c0 = clock64(); }
    __syncwarp();

    for (u32 r = 0; r < rounds; ++r) {
        u32 line = (u32)(state & n_lines_mask);
        u32 blk = line >> 2;
        u32 qtr = line & 3;
        u64 off = (u64)blk * 64 + lane * 2;
        u64 w0 = plain[off], w1 = plain[off + 1];
        u64 base = base0 ^ ((u64)blk * ROWC);
        u64 S = splitmix64(base) | 1ull;
        u64 T = splitmix64(base ^ TSALT);
        u64 k0 = T + S * (u64)(lane * 2 + 1);
        u64 k1 = k0 + S;
        u64 u0 = w0 ^ k0, u1 = w1 ^ k1;
        u32 h[4] = {(u32)(u0 >> 32), (u32)u0, (u32)(u1 >> 32), (u32)u1};

        if (PIPE == 1)      sigma_inv_cr5<4>(h);
        else if (PIPE == 2) sigma_inv_fp64_c5<4>(h);
        else if (PIPE == 4) sigma_inv_hybrid_c5<true>(h);
        else if (PIPE == 7) sigma_inv_mont_c6993<4>(h);
        else                sigma_inv_fp64_c6993<4>(h);
        pi_fwd_32(h[0], h[1]);
        pi_fwd_32(h[2], h[3]);
        if (PIPE == 1)      sigma_inv_cr5<4>(h);
        else if (PIPE == 2) sigma_inv_fp64_c5<4>(h);
        else if (PIPE == 4) sigma_inv_hybrid_c5<true>(h);
        else if (PIPE == 7) sigma_inv_mont_c6993<4>(h);
        else                sigma_inv_fp64_c6993<4>(h);

        u32 x0 = h[1], x1 = h[0], x2 = h[3], x3 = h[2];
        d_w512_fwd_warp(x0, x1, x2, x3, lane);
        u32 fold = ((lane >> 3) == qtr) ? (x0 ^ x1 ^ x2 ^ x3) : 0u;
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 1);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 2);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 4);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 8);
        fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 16);
        state = splitmix64(state ^ (u64)fold);
    }

    __syncwarp();
    if (lane == 0) {
        u64 t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        u64 c1 = clock64();
        out_rec[0] = t1 - t0;
        out_rec[1] = c1 - c0;
        out_rec[2] = state;
    }
}

template <int PIPE>
__device__ __forceinline__ void lat_w512_4warp_body(const u64* __restrict__ plain, u32 n_lines_mask,
                                                    u64 base0, u32 rounds, u64* __restrict__ out_rec) {
    __shared__ u32 sblk[128];
    __shared__ u64 s_state;
    const u32 tid = threadIdx.x;   // 0..127: 1 32-bit half per thread!
    const u32 lane = tid & 31;
    if (tid == 0) s_state = 0x123456789ABCDEF0ull;
    __syncthreads();
    u64 t0 = 0, c0 = 0;
    if (tid == 0) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); c0 = clock64(); }
    __syncthreads();

    for (u32 r = 0; r < rounds; ++r) {
        u64 state = s_state;
        u32 line = (u32)(state & n_lines_mask);
        u32 blk = line >> 2;
        u32 qtr = line & 3;
        u32 wd = tid >> 1;   // 0..63
        u32 is_lo = tid & 1;
        u64 w = plain[(u64)blk * 64 + wd];
        u64 base = base0 ^ ((u64)blk * ROWC);
        u64 S = splitmix64(base) | 1ull;
        u64 T = splitmix64(base ^ TSALT);
        u64 k = T + S * (u64)(wd + 1);
        u64 u = w ^ k;
        u32 v[1] = {is_lo ? (u32)u : (u32)(u >> 32)};

        if (PIPE == 1)      sigma_inv_cr5<1>(v);
        else if (PIPE == 2) sigma_inv_fp64_c5<1>(v);
        else if (PIPE == 7) sigma_inv_mont_c6993<1>(v);
        else                sigma_inv_fp64_c6993<1>(v);

        u32 peer = __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
        u32 a = is_lo ? peer : v[0];
        u32 b = is_lo ? v[0] : peer;
        pi_fwd_32(a, b);
        v[0] = is_lo ? b : a;

        if (PIPE == 1)      sigma_inv_cr5<1>(v);
        else if (PIPE == 2) sigma_inv_fp64_c5<1>(v);
        else if (PIPE == 7) sigma_inv_mont_c6993<1>(v);
        else                sigma_inv_fp64_c6993<1>(v);

        // Store into sblk in (lo32, hi32) order for each u64 word: tid even is hi32 -> slot wd*2+1; tid odd is lo32 -> wd*2
        sblk[wd * 2 + (1u - is_lo)] = v[0];
        __syncthreads();
        if (tid < 32) {
            u32 x0 = sblk[lane * 4 + 0], x1 = sblk[lane * 4 + 1], x2 = sblk[lane * 4 + 2], x3 = sblk[lane * 4 + 3];
            d_w512_fwd_warp(x0, x1, x2, x3, lane);
            u32 fold = ((lane >> 3) == qtr) ? (x0 ^ x1 ^ x2 ^ x3) : 0u;
            fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 1);
            fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 2);
            fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 4);
            fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 8);
            fold ^= __shfl_xor_sync(0xFFFFFFFFu, fold, 16);
            if (lane == 0) s_state = splitmix64(state ^ (u64)fold);
        }
        __syncthreads();
    }

    if (tid == 0) {
        u64 t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        u64 c1 = clock64();
        out_rec[0] = t1 - t0;
        out_rec[1] = c1 - c0;
        out_rec[2] = s_state;
    }
}

extern "C" __global__ void __launch_bounds__(32)  lat_s2_cr5_c5(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_s2_warp_body<1>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(32)  lat_s2_fp64_c5(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_s2_warp_body<2>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(32)  lat_s2_mont_c6993(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_s2_warp_body<7>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(32)  lat_s2_fp64_c6993(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_s2_warp_body<8>(p, m, b0, r, rec); }

extern "C" __global__ void __launch_bounds__(32)  lat_w512_1w_hyb_c5(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_1warp_body<4>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(32)  lat_w512_1w_fp64_c5(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_1warp_body<2>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(32)  lat_w512_1w_mont_c6993(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_1warp_body<7>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(32)  lat_w512_1w_fp64_c6993(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_1warp_body<8>(p, m, b0, r, rec); }

extern "C" __global__ void __launch_bounds__(128) lat_w512_4w_cr5_c5(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_4warp_body<1>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(128) lat_w512_4w_fp64_c5(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_4warp_body<2>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(128) lat_w512_4w_mont_c6993(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_4warp_body<7>(p, m, b0, r, rec); }
extern "C" __global__ void __launch_bounds__(128) lat_w512_4w_fp64_c6993(const u64* p, u32 m, u64 b0, u32 r, u64* rec) { lat_w512_4warp_body<8>(p, m, b0, r, rec); }
