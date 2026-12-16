// Custom kernels of the H100 NVL constants study (nvl_constants/). Built by nvc.py with load_inline (sm_90).
//
// - k_tput<OP>: integer throughput. Every thread runs CH independent chains; a chain holds two states (S, T) and one
//   step updates S from (S, T) and then T from (T, new S), so each step is OPS dependent operations. 8 invariant
//   operands U[] (runtime values) feed the third input. All one-instruction ops are PTX inline asm, so NVVM cannot
//   fold them (checked in SASS by sass.py).
// - k_lat<OP>: the same step in one chain on one thread: dependent-chain latency (clock64).
// - k_rand<U, OPK>: independent random reads of U-byte units (U = 128 or 1024) from a region of nunits units, plus M
//   integer operations of kind OPK per 64 bytes read per thread (item 5). Next iteration's loads are issued before the
//   current iteration's work (register double buffer). Unit index = umulhi(fmix32(counter ^ seed), nunits).
// - k_bulk: every 16-byte word of a range read once (grid-stride, 8 loads in flight per thread).
// - k_chase: one thread follows a pointer chain (latency per dependent load), device or mapped host memory.
// - k_fill: region[i] = mix64(seed + i) (u64 words).
// Every timed kernel records, per block (thread 0), clock64 and %globaltimer at its start and end: the SM clock during
// the launch is (c1 - c0) / (t1 - t0).
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <chrono>
#include <vector>

typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ u64 gtimer() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u64 mix64(u64 x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
__device__ __forceinline__ u32 fmix32(u32 h) {
  h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; return h ^ (h >> 16);
}

#define CLK_START u64 _c0 = 0, _t0 = 0; if (threadIdx.x == 0) { _t0 = gtimer(); _c0 = clock64(); }
#define CLK_END __syncthreads(); if (threadIdx.x == 0 && clk != nullptr) { u64 _c1 = clock64(); u64 _t1 = gtimer(); \
    u64* _q = clk + 4 * (u64)blockIdx.x; _q[0] = _c0; _q[1] = _c1; _q[2] = _t0; _q[3] = _t1; }

// ------------------------------------------------------------------ one-instruction ops (PTX)
__device__ __forceinline__ u32 p_mad(u32 a, u32 b, u32 c) {
  u32 d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
// a * b + c (64-bit c) as mad.lo.cc.u32 + madc.hi.u32: ptxas emits one IMAD.WIDE.U32 with the addend fused (written as
// mad.wide.u32 it emitted IMAD.WIDE.U32 ... RZ plus a separate 64-bit add, 3 instructions)
__device__ __forceinline__ u64 p_madw(u32 a, u32 b, u64 c) {
  u32 lo, hi;
  asm("mad.lo.cc.u32 %0, %2, %3, %4;\n\tmadc.hi.u32 %1, %2, %3, %5;" : "=r"(lo), "=r"(hi)
      : "r"(a), "r"(b), "r"((u32)c), "r"((u32)(c >> 32)));
  return ((u64)hi << 32) | lo; }
__device__ __forceinline__ u64 p_madlo64(u64 a, u64 b, u64 c) {
  u64 d; asm("mad.lo.u64 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c)); return d; }
__device__ __forceinline__ u64 p_madhi64(u64 a, u64 b, u64 c) {
  u64 d; asm("mad.hi.u64 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c)); return d; }
__device__ __forceinline__ u32 p_lop3(u32 a, u32 b, u32 c) {     // LUT 0xE8 = majority(a, b, c)
  u32 d; asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ u32 p_add3(u32 a, u32 b, u32 c) {
  u32 d; asm("{ .reg .u32 t; add.u32 t, %1, %2; add.u32 %0, t, %3; }" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ u32 p_shf(u32 a, u32 b, u32 c) {     // upper word of ({b, a} << (c & 31))
  u32 d; asm("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ u32 p_prmt(u32 a, u32 b, u32 c) {    // byte permute of {b, a}, selector c[15:0]
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }

// ------------------------------------------------------------------ 64-bit modular multiplications
// Montgomery, generic odd p > 2^63 (runtime), pinv = -p^-1 mod 2^64. Requires a < p (b any 64-bit); returns
// a * b * 2^-64 mod p, fully reduced (< p).
__device__ __forceinline__ u64 mont_mul(u64 a, u64 b, u64 p, u64 pinv) {
  const u64 tlo = a * b, thi = __umul64hi(a, b);
  const u64 m = tlo * pinv;
  const u64 mhi = __umul64hi(m, p);           // tlo + lo(m p) = 0 mod 2^64: carry out of the low word = (tlo != 0)
  const u64 u = thi + mhi;
  bool ov = u < thi;
  const u64 u2 = u + (tlo != 0 ? 1ULL : 0ULL);
  ov |= u2 < u;
  return (ov || u2 >= p) ? u2 - p : u2;
}
// Goldilocks p = 2^64 - 2^32 + 1 (special form): a, b any 64-bit; result congruent mod p, in [0, 2^64) (not canonical)
__device__ __forceinline__ u64 gold_mul(u64 a, u64 b) {
  const u64 E = 0xffffffffULL;
  const u64 lo = a * b, hi = __umul64hi(a, b);
  const u64 hh = hi >> 32, hl = hi & E;
  u64 t0 = lo - hh;
  if (lo < hh) t0 -= E;
  const u64 t1 = hl * E;
  u64 t2 = t0 + t1;
  if (t2 < t1) t2 += E;
  return t2;
}
// Mersenne p = 2^61 - 1: a, b < 2^62; result congruent mod p, < 2^62
__device__ __forceinline__ u64 m61_mul(u64 a, u64 b) {
  const u64 M = (1ULL << 61) - 1;
  const u64 lo = a * b, hi = __umul64hi(a, b);
  u64 r = (lo & M) + ((lo >> 61) | (hi << 3));
  return (r & M) + (r >> 61);
}

// ------------------------------------------------------------------ op structs: one step = OPS dependent ops
struct OpIMAD { typedef u32 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return (T)x; } __device__ static T inv(u64 x) { return (T)x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_mad(s, t, u0); t = p_mad(t, s, u1); } };
struct OpIMADW { typedef u64 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return x; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) {
    s = p_madw((u32)s, (u32)(t >> 32), u0); t = p_madw((u32)t, (u32)(s >> 32), u1); } };   // both halves of every result are used
struct OpMUL64LO { typedef u64 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return x; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_madlo64(s, t, u0); t = p_madlo64(t, s, u1); } };
struct OpMUL64HI { typedef u64 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return x; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_madhi64(s, t, u0); t = p_madhi64(t, s, u1); } };
struct OpMUL64FULL { typedef u64 T; static constexpr int OPS = 2, UNR = 4;   // one op = both halves of one 64x64 product
  __device__ static T init(u64 x) { return x; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) {
    u64 l = p_madlo64(s, t, u0), h = p_madhi64(s, t, u1); s = l; t = h;
    l = p_madlo64(s, t, u1); h = p_madhi64(s, t, u0); s = l; t = h; } };
struct OpLOP3 { typedef u32 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return (T)x; } __device__ static T inv(u64 x) { return (T)x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_lop3(s, t, u0); t = p_lop3(t, s, u1); } };
struct OpIADD3 { typedef u32 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return (T)x; } __device__ static T inv(u64 x) { return (T)x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_add3(s, t, u0); t = p_add3(t, s, u1); } };
struct OpSHF { typedef u32 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return (T)x; } __device__ static T inv(u64 x) { return (T)x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_shf(s, t, u0); t = p_shf(t, s, u1); } };
struct OpPRMT { typedef u32 T; static constexpr int OPS = 2, UNR = 8;
  __device__ static T init(u64 x) { return (T)x; } __device__ static T inv(u64 x) { return (T)x & 0x7777u; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_prmt(s, t, u0); t = p_prmt(t, s, u1); } };
struct OpMIX { typedef u32 T; static constexpr int OPS = 2, UNR = 8;     // one IMAD and one LOP3 per step
  __device__ static T init(u64 x) { return (T)x; } __device__ static T inv(u64 x) { return (T)x; }
  __device__ static void step(T& s, T& t, T u0, T u1, u64, u64) { s = p_mad(s, t, u0); t = p_lop3(t, s, u1); } };
struct OpMONT { typedef u64 T; static constexpr int OPS = 2, UNR = 2;
  __device__ static T init(u64 x) { return x >> 1; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T, T, u64 p, u64 pinv) { s = mont_mul(s, t, p, pinv); t = mont_mul(t, s, p, pinv); } };
struct OpGOLD { typedef u64 T; static constexpr int OPS = 2, UNR = 2;
  __device__ static T init(u64 x) { return x; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T, T, u64, u64) { s = gold_mul(s, t); t = gold_mul(t, s); } };
struct OpM61 { typedef u64 T; static constexpr int OPS = 2, UNR = 2;
  __device__ static T init(u64 x) { return x >> 2; } __device__ static T inv(u64 x) { return x; }
  __device__ static void step(T& s, T& t, T, T, u64, u64) { s = m61_mul(s, t); t = m61_mul(t, s); } };

// ------------------------------------------------------------------ item 1: throughput and latency
template <class OP, int CH, int UNR>
__global__ void __launch_bounds__(256, 4) k_tput(u64 iters, u64 seed, u64 p, u64 pinv, u64* out, u64* clk) {
  CLK_START
  typedef typename OP::T T;
  const u64 gid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  T s[CH], t[CH], u[8];
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    s[c] = OP::init(mix64(seed ^ (gid * 64 + 2 * c + 1)));
    t[c] = OP::init(mix64(seed ^ (gid * 64 + 2 * c + 2)));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) u[j] = OP::inv(mix64(seed + 0x1000 + j + gid * 16));   // per-thread: vector registers
#pragma unroll 1
  for (u64 it = 0; it < iters; ++it) {
#pragma unroll
    for (int r = 0; r < UNR; ++r) {
#pragma unroll
      for (int c = 0; c < CH; ++c) OP::step(s[c], t[c], u[(r + c) & 7], u[(r + c + 3) & 7], p, pinv);
    }
  }
  u64 acc = 0;
#pragma unroll
  for (int c = 0; c < CH; ++c) acc ^= ((u64)s[c] << 1) ^ (u64)t[c];
  out[gid] = acc;
  CLK_END
}

template <class OP, int UNR>
__global__ void k_lat(u64 iters, u64 seed, u64 p, u64 pinv, u64* out, u64* cyc) {
  typedef typename OP::T T;
  T s = OP::init(mix64(seed ^ 1)), t = OP::init(mix64(seed ^ 2)), u[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) u[j] = OP::inv(mix64(seed + 0x1000 + j + threadIdx.x * 16));
  const u64 t0 = gtimer();
  const u64 c0 = clock64();
#pragma unroll 1
  for (u64 it = 0; it < iters; ++it) {
#pragma unroll
    for (int r = 0; r < UNR; ++r) OP::step(s, t, u[r & 7], u[(r + 3) & 7], p, pinv);
  }
  out[0] = ((u64)s << 1) ^ (u64)t;
  const u64 c1 = clock64();
  const u64 t1 = gtimer();
  cyc[0] = c1 - c0; cyc[1] = t1 - t0;
}

// ------------------------------------------------------------------ items 4-7: random reads (+ integer work)
// address of thread t's 16 bytes of load k in iteration it of warp wid (unit j of the warp's iteration)
template <int U, u32 UPW>
__device__ __forceinline__ const uint4* raddr(const unsigned char* base, u32 t, u32 wid, u32 iters, u32 it, int k, u32 seed,
                                              u32 nunits) {
  const u32 b = (u32)k * 512u + t * 16u, j = b / U, o = b % U;
  const u32 g = (wid * iters + it) * UPW + j;
  const u32 unit = __umulhi(fmix32(g ^ seed), nunits);
  return reinterpret_cast<const uint4*>(base + (u64)unit * U + o);
}

// OPK: 0 none (XOR fold only), 1 IMAD (mad.lo.u32), 2 Montgomery 64-bit modmul, 3 Goldilocks modmul,
// 4 mixed (IMAD, LOP3, funnel shift, XOR in turn, as a butterfly keystream decoder would).
// SEQ: streaming instead of random: load k of iteration it reads the 16 B at index ((it * L + k) * nth + gid) from
// base (fully coalesced; the whole grid reads one contiguous range of nth * iters * 64 bytes).
template <int U, int OPK, bool SEQ>
__global__ void __launch_bounds__(256, 4) k_rand(const unsigned char* __restrict__ base, u32 nunits, u32 iters, u32 M,
                                                 u32 seed, u64 p, u64 pinv, u64* out, u64* clk) {
  CLK_START
  constexpr int L = 4;                       // 4 x 16 B per thread per iteration (2 KiB per warp)
  constexpr u32 UPW = (L * 512) / U;         // units per warp per iteration
  const u32 t = threadIdx.x & 31u;
  const u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const u64 gid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  const u64 nth = gridDim.x * (u64)blockDim.x;
  uint4 cur[L], nxt[L];
#pragma unroll
  for (int k = 0; k < L; ++k) cur[k] = SEQ ? __ldcs(reinterpret_cast<const uint4*>(base) + ((u64)k * nth + gid))
                                         : __ldcg(raddr<U, UPW>(base, t, wid, iters, 0u, k, seed, nunits));
  u32 a0 = (u32)gid, a1 = (u32)gid * 3u + 1u, a2 = (u32)gid * 5u + 2u, a3 = (u32)gid * 7u + 3u;
  u64 b0 = mix64(gid + 11) >> 1, b1 = mix64(gid + 12) >> 1, b2 = mix64(gid + 13) >> 1, b3 = mix64(gid + 14) >> 1;
  const u32 q = M >> 2, rem = M & 3u;
  u32 f = 0;
#pragma unroll 1
  for (u32 it = 0; it < iters; ++it) {
    if (it + 1 < iters) {
#pragma unroll
      for (int k = 0; k < L; ++k)
        nxt[k] = SEQ ? __ldcs(reinterpret_cast<const uint4*>(base) + (((u64)(it + 1) * L + k) * nth + gid))
                     : __ldcg(raddr<U, UPW>(base, t, wid, iters, it + 1, k, seed, nunits));
    }
    const u32 x0 = cur[0].x ^ cur[1].x ^ cur[2].x ^ cur[3].x, x1 = cur[0].y ^ cur[1].y ^ cur[2].y ^ cur[3].y;
    const u32 x2 = cur[0].z ^ cur[1].z ^ cur[2].z ^ cur[3].z, x3 = cur[0].w ^ cur[1].w ^ cur[2].w ^ cur[3].w;
    if (OPK == 0 || OPK == 1 || OPK == 4) {
      a0 ^= x0; a1 ^= x1; a2 ^= x2; a3 ^= x3;
    }
    if (OPK == 4) {                          // groups of 4: IMAD, LOP3, funnel shift, XOR (each feeds the next)
#pragma unroll 4
      for (u32 i = 0; i < q; ++i) {
        a0 = p_mad(a0, a3, x0); a1 = p_lop3(a1, a0, x1); a2 = p_shf(a2, a1, x2); a3 = a3 ^ a2;
      }
      if (rem > 0) a0 = p_mad(a0, a3, x0);
      if (rem > 1) a1 = p_lop3(a1, a0, x1);
      if (rem > 2) a2 = p_shf(a2, a1, x2);
    }
    if (OPK == 1) {
#pragma unroll 4
      for (u32 i = 0; i < q; ++i) {
        a0 = p_mad(a0, a1, x0); a1 = p_mad(a1, a2, x1); a2 = p_mad(a2, a3, x2); a3 = p_mad(a3, a0, x3);
      }
      if (rem > 0) a0 = p_mad(a0, a1, x0);
      if (rem > 1) a1 = p_mad(a1, a2, x1);
      if (rem > 2) a2 = p_mad(a2, a3, x2);
    }
    if (OPK == 2 || OPK == 3) {
      const u64 X0 = ((u64)x1 << 32) | x0, X1 = ((u64)x3 << 32) | x2;
      const u64 X2 = ((u64)x3 << 32) | x0, X3 = ((u64)x1 << 32) | x2;
      if (M == 0) { b0 ^= X0 >> 1; b1 ^= X1 >> 1; b2 ^= X2 >> 1; b3 ^= X3 >> 1; }   // fold only (k = 0)
      f ^= x0 ^ x1 ^ x2 ^ x3;                    // every word stays live whatever M is
#pragma unroll 2
      for (u32 i = 0; i < q; ++i) {
        if (OPK == 2) { b0 = mont_mul(b0, X0, p, pinv); b1 = mont_mul(b1, X1, p, pinv);
                        b2 = mont_mul(b2, X2, p, pinv); b3 = mont_mul(b3, X3, p, pinv); }
        else          { b0 = gold_mul(b0, X0); b1 = gold_mul(b1, X1); b2 = gold_mul(b2, X2); b3 = gold_mul(b3, X3); }
      }
      if (OPK == 2) {
        if (rem > 0) b0 = mont_mul(b0, X0, p, pinv);
        if (rem > 1) b1 = mont_mul(b1, X1, p, pinv);
        if (rem > 2) b2 = mont_mul(b2, X2, p, pinv);
      } else {
        if (rem > 0) b0 = gold_mul(b0, X0);
        if (rem > 1) b1 = gold_mul(b1, X1);
        if (rem > 2) b2 = gold_mul(b2, X2);
      }
    }
#pragma unroll
    for (int k = 0; k < L; ++k) cur[k] = nxt[k];
  }
  u64 r;
  if (OPK == 0 || OPK == 1 || OPK == 4) r = ((u64)(a0 ^ a2) << 32 | (u64)(a1 ^ a3)) ^ ((u64)a0 * 0x9e3779b97f4a7c15ULL);
  else r = b0 ^ (b1 << 1) ^ (b2 << 2) ^ (b3 << 3) ^ ((u64)f << 17);
  out[gid] = r;
  CLK_END
}

__global__ void __launch_bounds__(256, 4) k_bulk(const uint4* __restrict__ base, u64 n16, u64* out, u64* clk) {
  CLK_START
  const u64 nth = gridDim.x * (u64)blockDim.x, gid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
  constexpr int UN = 8;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  u64 i = gid;
  for (; i + (UN - 1) * nth < n16; i += UN * nth) {
    uint4 v[UN];
#pragma unroll
    for (int k = 0; k < UN; ++k) v[k] = __ldcs(base + i + k * nth);
#pragma unroll
    for (int k = 0; k < UN; ++k) { acc.x ^= v[k].x; acc.y ^= v[k].y; acc.z ^= v[k].z; acc.w ^= v[k].w; }
  }
  for (; i < n16; i += nth) { const uint4 v = __ldcs(base + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w; }
  out[2 * gid] = ((u64)acc.y << 32) | acc.x;
  out[2 * gid + 1] = ((u64)acc.w << 32) | acc.z;
  CLK_END
}

template <bool HOST>
__global__ void k_chase(const u64* __restrict__ nodes, u64 start, u32 steps, u64* out) {
  u64 x = start;
  const u64 t0 = gtimer();
  const u64 c0 = clock64();
  for (u32 i = 0; i < steps; ++i) x = HOST ? __ldcv(nodes + x) : __ldcg(nodes + x);
  out[0] = x;
  const u64 c1 = clock64();
  const u64 t1 = gtimer();
  out[1] = c1 - c0; out[2] = t1 - t0;
}

__global__ void k_fill(u64* p, u64 n, u64 seed) {
  const u64 nth = gridDim.x * (u64)blockDim.x;
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += nth) p[i] = mix64(seed + i);
}

// ------------------------------------------------------------------ host side
static int sm_count() { int d, n; C10_CUDA_CHECK(cudaGetDevice(&d)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d)); return n; }
template <class K> static int occ(K kern) {
  int b = 0; C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 256, 0)); return b; }

template <class OP> static int64_t tput_t(int64_t iters, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t clk, int64_t blocks, bool query) {
  constexpr int CH = 4, UNR = OP::UNR;
  auto kern = k_tput<OP, CH, UNR>;
  const int64_t g = blocks > 0 ? blocks : (int64_t)occ(kern) * sm_count();
  if (query) return g * 256 * CH * UNR * OP::OPS;          // ops per unit of iters (whole grid)
  kern<<<(unsigned)g, 256, 0, at::cuda::getCurrentCUDAStream()>>>((u64)iters, (u64)seed, (u64)p, (u64)pinv, (u64*)out, (u64*)clk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return g;
}
#define OPSWITCH(F, ...) switch (op) { \
  case 0: return F<OpIMAD>(__VA_ARGS__); case 1: return F<OpIMADW>(__VA_ARGS__); case 2: return F<OpMUL64LO>(__VA_ARGS__); \
  case 3: return F<OpMUL64HI>(__VA_ARGS__); case 4: return F<OpMUL64FULL>(__VA_ARGS__); case 5: return F<OpLOP3>(__VA_ARGS__); \
  case 6: return F<OpIADD3>(__VA_ARGS__); case 7: return F<OpSHF>(__VA_ARGS__); case 8: return F<OpPRMT>(__VA_ARGS__); \
  case 9: return F<OpMONT>(__VA_ARGS__); case 10: return F<OpGOLD>(__VA_ARGS__); case 11: return F<OpM61>(__VA_ARGS__); \
  case 12: return F<OpMIX>(__VA_ARGS__); \
  default: TORCH_CHECK(false, "op"); }

// launch: returns the grid size; query=1: returns ops per iteration of the whole grid (no launch)
int64_t tput(int64_t op, int64_t iters, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t clk, int64_t blocks, int64_t query) {
  OPSWITCH(tput_t, iters, seed, p, pinv, out, clk, blocks, query != 0)
  return 0;
}
template <class OP> static int64_t lat_t(int64_t iters, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t cyc, bool query) {
  constexpr int UNR = 32;
  if (query) return UNR * OP::OPS;
  k_lat<OP, UNR><<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((u64)iters, (u64)seed, (u64)p, (u64)pinv, (u64*)out, (u64*)cyc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return 1;
}
int64_t lat(int64_t op, int64_t iters, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t cyc, int64_t query) {
  OPSWITCH(lat_t, iters, seed, p, pinv, out, cyc, query != 0)
  return 0;
}

template <int U, int OPK, bool SEQ = false> static int64_t rand_t(int64_t base, int64_t nunits, int64_t iters, int64_t M, int64_t seed, int64_t p,
                                                int64_t pinv, int64_t out, int64_t clk, int64_t blocks) {
  auto kern = k_rand<U, OPK, SEQ>;
  const int64_t g = blocks > 0 ? blocks : (int64_t)occ(kern) * sm_count();
  kern<<<(unsigned)g, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)base, (u32)nunits, (u32)iters, (u32)M,
                                                                 (u32)seed, (u64)p, (u64)pinv, (u64*)out, (u64*)clk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return g;
}
int64_t rand_read(int64_t U, int64_t opk, int64_t base, int64_t nunits, int64_t iters, int64_t M, int64_t seed, int64_t p,
                  int64_t pinv, int64_t out, int64_t clk, int64_t blocks) {
  TORCH_CHECK(nunits >= 1 && nunits < (1LL << 32) && iters >= 1 && iters < (1LL << 31) && M >= 0 && M < (1LL << 24), "sizes");
  TORCH_CHECK(base % 16 == 0 && out % 8 == 0, "alignment");
  TORCH_CHECK((opk == 0 && M == 0) || (opk >= 1 && opk <= 3), "opk / M");
  if (U == 128) {
    switch (opk) { case 0: return rand_t<128, 0, false>(base, nunits, iters, M, seed, p, pinv, out, clk, blocks);
      case 1: return rand_t<128, 1, false>(base, nunits, iters, M, seed, p, pinv, out, clk, blocks);
      case 2: return rand_t<128, 2, false>(base, nunits, iters, M, seed, p, pinv, out, clk, blocks);
      case 3: return rand_t<128, 3, false>(base, nunits, iters, M, seed, p, pinv, out, clk, blocks); }
  } else if (U == 1024) {
    TORCH_CHECK(opk == 0, "1 KiB units: read only");
    return rand_t<1024, 0, false>(base, nunits, iters, M, seed, p, pinv, out, clk, blocks);
  }
  TORCH_CHECK(false, "unit size / opk");
  return 0;
}
// threads of the grid that rand_read / bulk would use (blocks = 0)
int64_t grid_threads(int64_t kind, int64_t U, int64_t opk) {
  int b = 0;
  if (kind == 0) {
    if (U == 128) { if (opk == 0) b = occ(k_rand<128, 0, false>); else if (opk == 1) b = occ(k_rand<128, 1, false>);
                    else if (opk == 2) b = occ(k_rand<128, 2, false>); else b = occ(k_rand<128, 3, false>); }
    else b = occ(k_rand<1024, 0, false>);
  } else if (kind == 2) {
    b = opk == 4 ? occ(k_rand<128, 4, true>) : occ(k_rand<128, 0, true>);
  } else b = occ(k_bulk);
  return (int64_t)b * sm_count() * 256;
}
// streaming reads (+ OPK 0 or 4 work): the grid reads nth * iters * 64 contiguous bytes from base (<= avail_bytes)
int64_t stream_read(int64_t opk, int64_t base, int64_t avail_bytes, int64_t iters, int64_t M, int64_t out, int64_t clk,
                    int64_t blocks) {
  TORCH_CHECK(iters >= 1 && iters < (1LL << 31) && M >= 0 && M < (1LL << 24) && base % 16 == 0 && out % 8 == 0, "args");
  TORCH_CHECK((opk == 0 && M == 0) || opk == 4, "opk / M");
  const int64_t g = blocks > 0 ? blocks : grid_threads(2, 128, opk) / 256;
  TORCH_CHECK(g * 256 * iters * 64 <= avail_bytes, "stream range exceeds the region");
  if (opk == 4) return rand_t<128, 4, true>(base, 1, iters, M, 0, 0, 0, out, clk, g);
  return rand_t<128, 0, true>(base, 1, iters, M, 0, 0, 0, out, clk, g);
}
int64_t bulk(int64_t base, int64_t n16, int64_t out, int64_t clk, int64_t blocks) {
  TORCH_CHECK(base % 16 == 0 && n16 >= 1, "bulk args");
  const int64_t g = blocks > 0 ? blocks : (int64_t)occ(k_bulk) * sm_count();
  k_bulk<<<(unsigned)g, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)base, (u64)n16, (u64*)out, (u64*)clk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return g;
}
void chase(int64_t host, int64_t nodes, int64_t start, int64_t steps, int64_t out) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (host) k_chase<true><<<1, 1, 0, st>>>((const u64*)nodes, (u64)start, (u32)steps, (u64*)out);
  else k_chase<false><<<1, 1, 0, st>>>((const u64*)nodes, (u64)start, (u32)steps, (u64*)out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fill(int64_t ptr, int64_t n64, int64_t seed) {
  k_fill<<<4096, 256, 0, at::cuda::getCurrentCUDAStream()>>>((u64*)ptr, (u64)n64, (u64)seed);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// mapped, pinned host memory (cudaHostAllocMapped | Portable); returns [host pointer, device pointer]
std::vector<int64_t> host_alloc(int64_t bytes) {
  void* h = nullptr; void* d = nullptr;
  C10_CUDA_CHECK(cudaHostAlloc(&h, (size_t)bytes, cudaHostAllocMapped | cudaHostAllocPortable));
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&d, h, 0));
  return {(int64_t)h, (int64_t)d};
}
void host_free(int64_t h) { C10_CUDA_CHECK(cudaFreeHost((void*)h)); }

// copies on the current stream. sync_each=1: wall time (ns) of each cudaMemcpyAsync + cudaStreamSynchronize;
// sync_each=0: back-to-back copies, CUDA-event time of each (ns)
std::vector<double> copy_times(int64_t dst, int64_t src, int64_t bytes, int64_t reps, int64_t sync_each) {
  auto st = at::cuda::getCurrentCUDAStream().stream();
  std::vector<double> r;
  if (sync_each) {
    for (int64_t i = 0; i < reps; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      C10_CUDA_CHECK(cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)bytes, cudaMemcpyDefault, st));
      C10_CUDA_CHECK(cudaStreamSynchronize(st));
      auto t1 = std::chrono::steady_clock::now();
      r.push_back((double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }
    return r;
  }
  std::vector<cudaEvent_t> ev(reps + 1);
  for (auto& e : ev) C10_CUDA_CHECK(cudaEventCreate(&e));
  C10_CUDA_CHECK(cudaEventRecord(ev[0], st));
  for (int64_t i = 0; i < reps; ++i) {
    C10_CUDA_CHECK(cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)bytes, cudaMemcpyDefault, st));
    C10_CUDA_CHECK(cudaEventRecord(ev[i + 1], st));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  for (int64_t i = 0; i < reps; ++i) { float ms; C10_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); r.push_back(ms * 1e6); }
  for (auto& e : ev) C10_CUDA_CHECK(cudaEventDestroy(e));
  return r;
}
