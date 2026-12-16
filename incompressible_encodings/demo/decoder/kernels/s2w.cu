// S2-64 weight encoding: encode / decode / copy (null decoder) / read-only kernels for sm_90a (H100).
// Encoding (README.md): p = 2^64 - 189; word j of row r = 8 bytes (4 BF16), little-endian;
//   K_j = T + S (j + 1), (S, T) = splitmix64 of a per-row base;  y = sigma_inv(pi(sigma_inv(x ^ K_j)));
//   x = sigma(pi_inv(sigma(y))) ^ K_j.
// Launch geometry (all modes identical): 256-thread blocks of 8 warps; one warp per task = (row, segment of the row);
// a task is nsteps steps; a step is U = 2 coalesced warp loads of 32 lanes x VEC words (VEC = 2: 16 B per lane).
// The next step's loads are issued before the current step is processed (one step of prefetch).
// Per-row keys: lanes 0..7 of warp 0 compute (S, T) of the block's (at most 8) rows into shared memory.
// Decode fast path: canonical results unless a rare event (input >= 2^64 - 2^32, pi_inv output >= 2^64 - 2^32, or a
// squaring's middle limb >= 2^32 - 2^11: probability ~1e-6 per word); then the whole step is recomputed exactly.
#include <stdint.h>

typedef unsigned long long u64;
typedef unsigned int u32;

#define P64 0xFFFFFFFFFFFFFF43ull
#define PHI 0x9E3779B97F4A7C15ull
#define ROWC 0xD1B54A32D192ED03ull
#define TSALT 0x5DEECE66Dull
#define PI_C0 0x9E3779B9u
#define PI_C1 0x7F4A7C15u

enum { M_COPY = 0, M_DECODE = 1, M_ENCODE = 2, M_READ = 3 };
constexpr int U = 2;            // warp loads per step
constexpr int WARPS = 8;        // warps per block = tasks per block

// ------------------------------------------------------------------ exact arithmetic (encode, slow path)
__device__ __forceinline__ u64 mulmod(u64 a, u64 b) {
    u64 lo = a * b, hi = __umul64hi(a, b);
    u64 tl = hi * 189ull, th = __umul64hi(hi, 189ull);   // 189 hi = th 2^64 + tl, th < 189
    u64 s = lo + tl;
    u64 u = th + (s < lo ? 1ull : 0ull);                  // value = s + u 2^64, u <= 189
    u64 s2 = s + u * 189ull;
    if (s2 < s) s2 += 189ull;                             // wrapped: + 2^64 = + 189 (mod p); s2 small, no 2nd wrap
    if (s2 >= P64) s2 -= P64;
    return s2;
}

__device__ __forceinline__ u64 sigma_exact(u64 r) {
    if (r >= P64) return r;
    u64 s = mulmod(r, r);
    return (r & 1ull) ? (s ? P64 - s : 0ull) : s;
}

__device__ __forceinline__ u64 sqn(u64 a, int n) {
    for (int i = 0; i < n; ++i) a = mulmod(a, a);
    return a;
}

// x^((p+1)/4), the 70-product chain of sloth_checks.root_chain
__device__ __forceinline__ u64 pow_e(u64 x) {
    u64 x2 = mulmod(x, x);
    u64 a2 = mulmod(x2, x);
    u64 a4 = mulmod(sqn(a2, 2), a2);
    u64 a8 = mulmod(sqn(a4, 4), a4);
    u64 a16 = mulmod(sqn(a8, 8), a8);
    u64 a32 = mulmod(sqn(a16, 16), a16);
    u64 a48 = mulmod(sqn(a32, 16), a16);
    u64 a56 = mulmod(sqn(a48, 8), a8);
    u64 x17 = mulmod(a4, x2);
    return mulmod(sqn(a56, 6), x17);
}

__device__ __forceinline__ u64 sigma_inv_exact(u64 x) {
    if (x >= P64) return x;
    u64 r = pow_e(x);
    if (mulmod(r, r) == x) return (r & 1ull) ? P64 - r : r;      // x a square: the even root
    return (r & 1ull) ? r : P64 - r;                              // -x a square, its root is p - r: the odd one
}

__device__ __forceinline__ u64 pi_fwd(u64 w) {
    u32 x = (u32)(w >> 32), y = (u32)w;
    x = (__funnelshift_r(x, x, 8) + y) ^ PI_C0;
    y = __funnelshift_l(y, y, 3) ^ x;
    x = (__funnelshift_r(x, x, 8) + y) ^ PI_C1;
    y = __funnelshift_l(y, y, 3) ^ x;
    return ((u64)x << 32) | y;
}

__device__ __forceinline__ u64 pi_inv(u64 v) {
    u32 x = (u32)(v >> 32), y = (u32)v;
    y ^= x; y = __funnelshift_r(y, y, 3);
    x = (x ^ PI_C1) - y; x = __funnelshift_l(x, x, 8);
    y ^= x; y = __funnelshift_r(y, y, 3);
    x = (x ^ PI_C0) - y; x = __funnelshift_l(x, x, 8);
    return ((u64)x << 32) | y;
}

__device__ __forceinline__ u64 dec_exact(u64 y, u64 k) { return sigma_exact(pi_inv(sigma_exact(y))) ^ k; }
__device__ __forceinline__ u64 enc_exact(u64 x, u64 k) { return sigma_inv_exact(pi_fwd(sigma_inv_exact(x ^ k))); }

// ------------------------------------------------------------------ decode fast path
// sigma on 32-bit halves r = (r1, r0), r < p assumed (r >= 2^64 - 2^32 is flagged by the caller).
// r^2 = A + 2B 2^32 + C 2^64 (A = r0^2, B = r0 r1, C = r1^2); 2^64 = 189 (mod p):
//   r^2 = (A0 + 189 C0 + 378 B1) + (A1 + 2 B0 + 189 C1) 2^32 = M + A0 + H 2^32 = M + A0 + 189 H1 + H0 2^32 (mod p)
//   if H0 < 2^32 - 2^11 this sum is < 2^64 - 2^32 < p: canonical, no carry. Otherwise `rare` is set.
// Then sigma = Z (r even) or p - Z (r odd; Z != 0 there).
__device__ __forceinline__ void sigma_fast(u32 r0, u32 r1, u32& o0, u32& o1, bool& rare) {
    // Z = M + A0 + 189 H1 + H0 2^32 with M = 189 C0 + 378 B1 (< 2^41.2), H = A1 + 2 B0 + 189 C1 (< 2^41):
    // M + A0 + 189 H1 < 2^41.3, so the high limb before adding H0 is < 2^9.3; H0 < 2^32 - 2^11 means no carry and
    // Z < 2^64 - 2^32 < p (canonical). (Chosen among 6 PTX/C variants by the SASS count, see README.md.)
    u32 h0;
    asm("{\n\t"
        ".reg .u64 Aw, Bw, Cw, Mw, Xw, Zw, Nw;\n\t"
        ".reg .u32 A0, A1, B0, B1, C0, C1, M0, M1, X0, X1, H1, T, Z0, Z1, N0, N1, t;\n\t"
        ".reg .pred odd;\n\t"
        "mul.wide.u32 Aw, %3, %3;\n\t"
        "mul.wide.u32 Bw, %3, %4;\n\t"
        "mul.wide.u32 Cw, %4, %4;\n\t"
        "mov.b64 {A0, A1}, Aw;\n\t"
        "mov.b64 {B0, B1}, Bw;\n\t"
        "mov.b64 {C0, C1}, Cw;\n\t"
        "mul.wide.u32 Mw, C0, 189;\n\t"
        "mad.wide.u32 Mw, B1, 378, Mw;\n\t"
        "mul.wide.u32 Xw, C1, 189;\n\t"
        "mov.b64 {X0, X1}, Xw;\n\t"
        "mov.b64 {M0, M1}, Mw;\n\t"
        "add.cc.u32 %2, A1, B0;\n\t"
        "addc.u32 H1, X1, 0;\n\t"
        "add.cc.u32 %2, %2, B0;\n\t"
        "addc.u32 H1, H1, 0;\n\t"
        "add.cc.u32 %2, %2, X0;\n\t"
        "addc.u32 H1, H1, 0;\n\t"
        "mul.lo.u32 T, H1, 189;\n\t"
        "add.cc.u32 Z0, M0, A0;\n\t"
        "addc.u32 Z1, M1, %2;\n\t"
        "add.cc.u32 Z0, Z0, T;\n\t"
        "addc.u32 Z1, Z1, 0;\n\t"
        "mov.b64 Zw, {Z0, Z1};\n\t"                 // N = p - Z
        "sub.u64 Nw, 0xFFFFFFFFFFFFFF43, Zw;\n\t"
        "mov.b64 {N0, N1}, Nw;\n\t"
        "and.b32 t, %3, 1;\n\t"
        "setp.ne.u32 odd, t, 0;\n\t"
        "selp.u32 %0, N0, Z0, odd;\n\t"
        "selp.u32 %1, N1, Z1, odd;\n\t"
        "}" : "=r"(o0), "=r"(o1), "=r"(h0) : "r"(r0), "r"(r1));
    rare |= (h0 >= 0xFFFFF800u);
}
__device__ __forceinline__ u64 dec_fast(u64 y, u64 k, bool& rare) {
    const u32 y0 = (u32)y, y1 = (u32)(y >> 32);
    rare |= (y1 == 0xFFFFFFFFu);                  // y >= 2^64 - 2^32 (covers y >= p)
    u32 w, x;
    sigma_fast(y0, y1, w, x, rare);
    w ^= x; w = __funnelshift_r(w, w, 3);         // pi_inv on (x = high, w = low)
    x = (x ^ PI_C1) - w; x = __funnelshift_l(x, x, 8);
    w ^= x; w = __funnelshift_r(w, w, 3);
    x = (x ^ PI_C0) - w; x = __funnelshift_l(x, x, 8);
    rare |= (x == 0xFFFFFFFFu);                   // pi_inv output >= 2^64 - 2^32 (covers >= p)
    u32 o0, o1;
    sigma_fast(w, x, o0, o1, rare);
    return (((u64)o1 << 32) | o0) ^ k;
}

// ------------------------------------------------------------------ keys
__device__ __forceinline__ u64 splitmix64(u64 z) {
    z += PHI;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// ------------------------------------------------------------------ the row kernel
// Loads are volatile asm (ld.global.cs, streaming: evict-first) so that the compiler keeps the prefetch of the next
// step ahead of the current step's work; stores are plain (write-back, the decoded panel is meant to stay in L2).
template <int VEC> struct V;
template <> struct V<1> {
    u64 w[1];
    __device__ __forceinline__ void ld(const u64* p) { asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(w[0]) : "l"(p)); }
    __device__ __forceinline__ void st(u64* p) const { *p = w[0]; }
    __device__ __forceinline__ void zero() { w[0] = 0; }
};
template <> struct V<2> {
    u64 w[2];
    __device__ __forceinline__ void ld(const u64* p) {
        asm volatile("ld.global.cs.v2.u64 {%0, %1}, [%2];" : "=l"(w[0]), "=l"(w[1]) : "l"(p));
    }
    __device__ __forceinline__ void st(u64* p) const { *reinterpret_cast<ulonglong2*>(p) = make_ulonglong2(w[0], w[1]); }
    __device__ __forceinline__ void zero() { w[0] = 0; w[1] = 0; }
};

// One step: U chunks of VEC words per lane at word offsets u * CW; keys K + S (u CW + v).
template <int MODE, int VEC>
__device__ __forceinline__ void step(const V<VEC> (&in)[U], V<VEC> (&out)[U], u64 K, u64 S, u64 Sc, u64& fold) {
    constexpr u32 CW = 32 * VEC;
    if (MODE == M_DECODE) {
        bool rare = false;
        u64 ku = K;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            u64 kv = ku;
#pragma unroll
            for (int v = 0; v < VEC; ++v) { out[u].w[v] = dec_fast(in[u].w[v], kv, rare); kv += S; }
            ku += Sc;
        }
        if (rare) {                                   // probability ~1e-6 per word: recompute the step exactly
            ku = K;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                u64 kv = ku;
#pragma unroll
                for (int v = 0; v < VEC; ++v) { out[u].w[v] = dec_exact(in[u].w[v], kv); kv += S; }
                ku += Sc;
            }
        }
    } else if (MODE == M_ENCODE) {
        u64 ku = K;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            u64 kv = ku;
#pragma unroll
            for (int v = 0; v < VEC; ++v) { out[u].w[v] = enc_exact(in[u].w[v], kv); kv += S; }
            ku += Sc;
        }
    } else if (MODE == M_COPY) {
#pragma unroll
        for (int u = 0; u < U; ++u) out[u] = in[u];
    } else {
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int v = 0; v < VEC; ++v) fold ^= in[u].w[v];
    }
    (void)CW;
}

// src, dst: first word of row `row0` (the kernel's row 0). W: words per row. Rows [0, nrows) of the launch; the
// key uses the absolute row row0 + r. Task t = (r = t / nseg, segment t % nseg); a segment is seg_steps steps of
// SW = U * 32 * VEC words (the row's last segment may be shorter; a partial last step is masked per chunk).
// rec (CLK only): [min start ns, max end ns, sum of block cycles, sum of block ns] over blocks (globaltimer, clock64).
template <int MODE, int VEC, bool CLK>
__device__ __forceinline__ void rows_body(const u64* src, u64* dst, u64 base0, u64 row0, u32 nrows, u32 W,
                                          u32 seg_steps, u32 nseg, u64* rec) {
    u64 t0 = 0, c0 = 0;
    if (CLK && threadIdx.x == 0) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        c0 = clock64();
    }
    constexpr u32 CW = 32 * VEC;        // words per warp load
    constexpr u32 SW = U * CW;          // words per step
    const u32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const u64 ntasks = (u64)nrows * nseg;
    const u64 tfirst = (u64)blockIdx.x * WARPS;
    const u64 t = tfirst + warp;
    const bool active = t < ntasks;
    u32 rl = 0, seg = 0;
    if (active) { rl = (u32)(t / nseg); seg = (u32)(t - (u64)rl * nseg); }
    const u32 jt0 = seg * seg_steps * SW;                                   // task's words [jt0, jt1) of the row
    const u32 jt1 = active ? min(W, jt0 + seg_steps * SW) : jt0;
    const u32 nfull = (jt1 - jt0) / SW;                                     // full steps (warp-uniform)
    const u32 jl = jt0 + lane * VEC;                                        // lane's first word
    const u64 off = (u64)rl * W + jl;
    const u64* s = src + off;                                               // advanced per step
    u64* d = dst + off;

    V<VEC> cur[U], nxt[U], o[U];
    if (nfull > 0) {
#pragma unroll
        for (int u = 0; u < U; ++u) cur[u].ld(s + u * CW);
    }

    u64 K = 0, S = 0;
    if (MODE == M_DECODE || MODE == M_ENCODE) {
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
        K = sT[i] + S * (u64)(jl + 1);                                      // key of word jl
    }
    const u64 Sc = S * CW, Ss = S * SW;
    u64 fold = 0;

    // full steps, two per trip (ping-pong buffers cur / nxt, each prefetched one step ahead)
    u32 i = 0;
    for (; i + 2 <= nfull; i += 2) {
#pragma unroll
        for (int u = 0; u < U; ++u) nxt[u].ld(s + SW + u * CW);
        step<MODE, VEC>(cur, o, K, S, Sc, fold);
        if (MODE != M_READ) {
#pragma unroll
            for (int u = 0; u < U; ++u) o[u].st(d + u * CW);
        }
        K += Ss;
        if (i + 2 < nfull) {
#pragma unroll
            for (int u = 0; u < U; ++u) cur[u].ld(s + 2 * SW + u * CW);
        }
        step<MODE, VEC>(nxt, o, K, S, Sc, fold);
        if (MODE != M_READ) {
#pragma unroll
            for (int u = 0; u < U; ++u) o[u].st(d + SW + u * CW);
        }
        K += Ss;
        s += 2 * SW;
        d += 2 * SW;
    }
    if (i < nfull) {                                                        // odd number of full steps
        step<MODE, VEC>(cur, o, K, S, Sc, fold);
        if (MODE != M_READ) {
#pragma unroll
            for (int u = 0; u < U; ++u) o[u].st(d + u * CW);
        }
        K += Ss;
        s += SW;
        d += SW;
    }
    if (jt0 + nfull * SW < jt1) {                                           // partial last step (warp-uniform)
        const u32 jb = jl + nfull * SW;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (jb + u * CW < jt1) cur[u].ld(s + u * CW); else cur[u].zero();
        }
        step<MODE, VEC>(cur, o, K, S, Sc, fold);
        if (MODE != M_READ) {
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (jb + u * CW < jt1) o[u].st(d + u * CW);
        }
    }
    if (MODE == M_READ && fold == 0x5332574549474854ull && active) dst[0] = fold;  // keeps the loads; never true
                                                                                     // for the benchmark data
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

#define ARGS const u64* src, u64* dst, u64 base0, u64 row0, u32 nrows, u32 W, u32 seg_steps, u32 nseg, u64* rec
#define PASS src, dst, base0, row0, nrows, W, seg_steps, nseg, rec
#define DEF(name, MODE, VEC, CLK) \
    extern "C" __global__ void __launch_bounds__(256) name(ARGS) { rows_body<MODE, VEC, CLK>(PASS); }
#define DEF_R(name, MODE, VEC, CLK) \
    extern "C" __global__ void __launch_bounds__(256) name(const u64* __restrict__ src, u64* __restrict__ dst, \
        u64 base0, u64 row0, u32 nrows, u32 W, u32 seg_steps, u32 nseg, u64* rec) { rows_body<MODE, VEC, CLK>(PASS); }

DEF_R(s2w_decode_v2, M_DECODE, 2, false)
DEF_R(s2w_decode_v1, M_DECODE, 1, false)
DEF_R(s2w_copy_v2, M_COPY, 2, false)
DEF_R(s2w_copy_v1, M_COPY, 1, false)
DEF(s2w_encode_v2, M_ENCODE, 2, false)
DEF(s2w_encode_v1, M_ENCODE, 1, false)
DEF_R(s2w_read_v2, M_READ, 2, false)
DEF_R(s2w_read_v1, M_READ, 1, false)
// instrumented (benchmarks only: kernel span and SM clock)
DEF_R(s2w_decode_v2_clk, M_DECODE, 2, true)
DEF_R(s2w_copy_v2_clk, M_COPY, 2, true)
DEF(s2w_encode_v2_clk, M_ENCODE, 2, true)
DEF_R(s2w_read_v2_clk, M_READ, 2, true)

// ------------------------------------------------------------------ unit-test kernels (single words, no layout)
// mode 0: dec_fast with rare fallback (the production path), 1: dec_exact, 2: enc_exact; out[i] = f(in[i], key[i])
extern "C" __global__ void s2w_words(const u64* in, const u64* key, u64* out, u64 n, int mode, u32* rare_count) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 y = in[i], k = key[i];
    if (mode == 0) {
        bool rare = false;
        u64 x = dec_fast(y, k, rare);
        if (rare) { x = dec_exact(y, k); atomicAdd(rare_count, 1u); }
        out[i] = x;
    } else if (mode == 1) {
        out[i] = dec_exact(y, k);
    } else {
        out[i] = enc_exact(y, k);
    }
}
