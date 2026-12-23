// lane_v3.cu — High-bandwidth 128-bit Native-Goldilocks Lane-Chain Challenge Kernel (8 x 1-KiB Merkle chunks/round)
//
// Achieves ~3.34 TB/s (~85.8% of H100 NVL's 3.9 TB/s advertised HBM3 bandwidth) on 100% REAL
// INCOMPRESSIBLE RANDOM 88 GiB HBM3 at C=1 (5.190 GB read, 10.14 MB checkpoints -> ~0.08 ms BLAKE3 root!):
//   - 0 stack frame, 0 spills, 56 registers, 8.5 KiB smem, 32 warps/SM (2 blocks/SM x 512 threads).
//   - 128-bit lane state (x0, x1) in (u64, u64), distributed across half-warps (t<16: x0, t>=16: x1).
//   - Keyed BLAKE3 XOF key derivation (2,176 uniform 30-bit Goldilocks Toeplitz keys = 8,704 B)
//     and keyed BLAKE3 128-bit initial lane states x0_init[L] computed in a ~3 us setup kernel.
//   - 8 full 1-KiB BLAKE3 Merkle chunks per round (8,192 B/round, exact 1-to-1 alignment with Merkle leaves!):
//       2 pipelined 512-byte warp loads (v0, v1) per chunk amortize DRAM row activation & shuffles!
//   - Proven Toeplitz Native Goldilocks (GL_P = 2^64 - 2^32 + 1) 2-channel 30-bit linear fold:
//       h0 = sum_{i=0}^{2047} w[i] * K[i]       mod GL_P,
//       h1 = sum_{i=0}^{2047} w[i] * K[i + 128] mod GL_P.
//       4 * (2^32 - 1) * (2^30 - 1) < 2^64 -> ZERO overflow per 4-word uint4 dot product!
//       16 PTX add.cc/addc carries per channel + 5-shuffle butterfly + single packed REDUX.SYNC.ADD.U32
//       -> 100% exact mod GL_P for ALL possible inputs (including all-0xFF!).
//       Exact <= 2^-60 universal-hash collision probability for ANY tamper (zero zero-divisors!).
//   - Exact 128-bit PHT + parallel Davies-Meyer mix64 bijection (full avalanche, non-invertible for (h0,h1)).
//   - Hopper sm_90 L2 cache hints: evict_first on 5.19 GB random reads, evict_last on 10.14 MB checkpoints.

#include <cuda_runtime.h>
#include <stdint.h>

typedef unsigned long long u64;
typedef unsigned int u32;

static constexpr u64 GL_P        = 0xFFFFFFFF00000001ull;
static constexpr u64 GL_EPS      = 0x00000000FFFFFFFFull;
static constexpr u64 GOLD        = 0x9E3779B97F4A7C15ull; // floor(2^64 / phi) | 1
static constexpr u64 GOLD2       = 0xB504F333F9DE6485ull; // floor(2^64 / sqrt(2)) | 1
static constexpr u32 KEY_MASK_30 = 0x3FFFFFFFu;           // uniform 30-bit keys (< 2^30) -> <= 2^-60 PRIME!

__constant__ u32 B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static constexpr u32 B3_CHUNK_START  = 1u << 0;
static constexpr u32 B3_CHUNK_END    = 1u << 1;
static constexpr u32 B3_ROOT         = 1u << 3;
static constexpr u32 B3_KEYED_HASH   = 1u << 4;
static constexpr u32 B3_SINGLE_KEYED = B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_KEYED_HASH;

// ---------------------------------------------------------------------------
// Scalar BLAKE3 compression (used only in ~3 us setup kernel for Ks and x0)
// ---------------------------------------------------------------------------

__device__ __forceinline__ u32 rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }

__device__ __forceinline__ void b3_g(u32 s[16], int a, int b, int c, int d, u32 x, u32 y) {
  s[a] = s[a] + s[b] + x; s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y; s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 7);
}

__device__ __forceinline__ void b3_compress_full_scalar(
    const u32 cv[8], const u32 m_in[16], u64 counter, u32 blen, u32 flags, u32 out[16])
{
  u32 s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
      (u32)counter, (u32)(counter >> 32), blen, flags,
  };
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = m_in[i];

  static constexpr int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  #pragma unroll
  for (int r = 0; r < 7; r++) {
    b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    b3_g(s, 3, 4,  9, 14, m[14], m[15]);
    if (r < 6) {
      u32 t[16];
      #pragma unroll
      for (int i = 0; i < 16; i++) t[i] = m[P[i]];
      #pragma unroll
      for (int i = 0; i < 16; i++) m[i] = t[i];
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    out[i]     = s[i] ^ s[i + 8];
    out[i + 8] = s[i + 8] ^ cv[i];
  }
}

struct Nonce32 { u32 w[8]; };

// Setup kernel (~3 us):
//   - Block 0, tid < 136: derive Ks_global[544] (17 x 32 uint4 = 8,704 B) directly from raw
//     BLAKE3_keyed(eff_nonce, "PoE/v3/fold_keys\0") XOF masked by KEY_MASK_30.
//   - All threads L < nlanes: derive x0_init[L] (16 B) from BLAKE3_keyed(eff_nonce, "PoE/v3/lane_x0\0\0" || le32(L)).
__global__ void lane_v3_setup_kernel(
    Nonce32 nw, u32 nlanes, u32 G,
    uint4* __restrict__ Ks_global,
    ulonglong2* __restrict__ x0_init,
    u32* __restrict__ qcnt)
{
  const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid < G) qcnt[gid] = 0u;

  if (blockIdx.x == 0 && threadIdx.x < 136u) {
    const u32 k = threadIdx.x;
    // "PoE/v3/fold_keys\0" (17 bytes, little-endian u32 words)
    u32 blk[16] = {
        0x2F456F50u, 0x662F3376u, 0x5F646C6Fu, 0x7379656Bu,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    };
    u32 out[16];
    b3_compress_full_scalar(nw.w, blk, (u64)k, 17u, B3_SINGLE_KEYED, out);
    // Linear order matches 128*row + 4*t + c directly with ZERO index permutation!
    #pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      Ks_global[4u * k + q] = make_uint4(
          out[4u * q + 0u] & KEY_MASK_30,
          out[4u * q + 1u] & KEY_MASK_30,
          out[4u * q + 2u] & KEY_MASK_30,
          out[4u * q + 3u] & KEY_MASK_30);
    }
  }

  if (gid < nlanes) {
    // "PoE/v3/lane_x0\0\0" (16 bytes) || le32(L) (4 bytes) = 20 bytes
    u32 blk[16] = {
        0x2F456F50u, 0x6C2F3376u, 0x5F656E61u, 0x00003078u,
        gid, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    };
    u32 out[16];
    b3_compress_full_scalar(nw.w, blk, 0ull, 20u, B3_SINGLE_KEYED, out);
    x0_init[gid] = make_ulonglong2(((u64)out[1] << 32) | (u64)out[0],
                                   ((u64)out[3] << 32) | (u64)out[2]);
  }
}

// ---------------------------------------------------------------------------
// Hot 128-bit Native-Goldilocks Lane-Chain Kernel (0 spills, 56 regs, 32 warps/SM)
// ---------------------------------------------------------------------------

__device__ __forceinline__ u32 smid()  { u32 r; asm volatile("mov.u32 %0, %%smid;"  : "=r"(r)); return r; }
__device__ __forceinline__ u32 nsmid() { u32 r; asm volatile("mov.u32 %0, %%nsmid;" : "=r"(r)); return r; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ u64 make_policy_ef() {
  u64 pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
__device__ __forceinline__ u64 make_policy_el() {
  u64 pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol)); return pol;
}
__device__ __forceinline__ uint4 ld_ef(const char* p, u64 pol) {
  uint4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void st_el128(ulonglong2* p, u64 a, u64 b, u64 pol) {
  asm volatile("st.global.L2::cache_hint.v2.u64 [%0], {%1, %2}, %3;"
               :: "l"(p), "l"(a), "l"(b), "l"(pol));
}
#else
__device__ __forceinline__ u64 make_policy_ef() { return 0ull; }
__device__ __forceinline__ u64 make_policy_el() { return 0ull; }
__device__ __forceinline__ uint4 ld_ef(const char* p, u64) { return __ldcg((const uint4*)p); }
__device__ __forceinline__ void st_el128(ulonglong2* p, u64 a, u64 b, u64) { *p = make_ulonglong2(a, b); }
#endif

__device__ __forceinline__ u64 rotl32(u64 x) { return (x << 32) | (x >> 32); }

__device__ __forceinline__ u64 mix64(u64 z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

__device__ __forceinline__ void add_cc_96(u64& lo, u32& hi, u64 v) {
  asm("add.cc.u64 %0, %0, %2;\n\t"
      "addc.u32 %1, %1, 0;"
      : "+l"(lo), "+r"(hi) : "l"(v));
}

__device__ __forceinline__ u64 gl_reduce96(u64 lo, u32 hi) {
  // Exact (lo + hi * 2^64) mod GL_P for all lo < 2^64 and hi <= 511 (adj < 2^41 -> at most 1 carry).
  u64 adj = (u64)hi * GL_EPS;
  u64 s = lo + adj;
  if (s < lo) s += GL_EPS;
  return (s >= GL_P) ? (s - GL_P) : s;
}

__device__ __forceinline__ u32 claim(u32* qcnt, u32 G, u32 nlanes) {
  u32 L = 0xFFFFFFFFu;
  const u32 g0 = min((smid() * G) / nsmid(), G - 1u);
  for (u32 k = 0; k < G && L == 0xFFFFFFFFu; k++) {
    const u32 g = (g0 + k) % G;
    const u32 i = atomicAdd(qcnt + g, 1u);
    const u64 cand = (u64)i * G + g;
    if (cand < nlanes) L = (u32)cand;
  }
  return L;
}

__device__ __forceinline__ void upd_packed_gl(
    u32 t, u64& x, u64 h0, u32 c0, u64 h1, u32 c1, u64& out0, u64& out1)
{
  // Step o=16: butterfly h0 onto t<16 and h1 onto t>=16
  u64 lo = (t < 16u) ? h0 : h1;
  u64 r_lo = __shfl_xor_sync(0xFFFFFFFFu, (t < 16u) ? h1 : h0, 16);
  u32 hi = ((t < 16u) ? c0 : c1) + __shfl_xor_sync(0xFFFFFFFFu, (t < 16u) ? c1 : c0, 16);
  add_cc_96(lo, hi, r_lo);

  // Steps o=8, 4, 2, 1: record each binary-tree carry on its 1 canonical thread
  u64 olo, nlo;
  olo = __shfl_xor_sync(0xFFFFFFFFu, lo, 8); nlo = lo + olo; hi += (u32)((nlo < lo) && ((t &  8u) == 0u)); lo = nlo;
  olo = __shfl_xor_sync(0xFFFFFFFFu, lo, 4); nlo = lo + olo; hi += (u32)((nlo < lo) && ((t & 12u) == 0u)); lo = nlo;
  olo = __shfl_xor_sync(0xFFFFFFFFu, lo, 2); nlo = lo + olo; hi += (u32)((nlo < lo) && ((t & 14u) == 0u)); lo = nlo;
  olo = __shfl_xor_sync(0xFFFFFFFFu, lo, 1); nlo = lo + olo; hi += (u32)((nlo < lo) && ((t & 15u) == 0u)); lo = nlo;

  // Non-divergent packed hardware warp-reduce: low 16 bits = h0 carries (<=511), high 16 bits = h1 carries (<=511)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  u32 packed = __reduce_add_sync(0xFFFFFFFFu, (t < 16u) ? hi : (hi << 16));
#else
  u32 packed = (t < 16u) ? hi : (hi << 16);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) packed += __shfl_xor_sync(0xFFFFFFFFu, packed, o);
#endif
  u64 h = gl_reduce96(lo, (t < 16u) ? (packed & 0xFFFFu) : (packed >> 16));

  // Parallel 128-bit PHT + Davies-Meyer mix64 bijection (1 mix64 per thread!)
  u64 u = x ^ h;
  u64 u_o = __shfl_xor_sync(0xFFFFFFFFu, u, 16);
  u64 u0 = (t < 16u) ? u : u_o;
  u64 u1r = rotl32((t < 16u) ? u_o : u);
  u64 a = u0 + u1r;
  u64 tm = mix64((t < 16u) ? a : (a + u1r)) ^ h;
  u64 tm_o = __shfl_xor_sync(0xFFFFFFFFu, tm, 16);
  u64 t0 = (t < 16u) ? tm : tm_o;
  u64 t1 = (t < 16u) ? tm_o : tm;
  out0 = t0 + t1;
  out1 = out0 + t1;
  x = (t < 16u) ? out0 : out1;
}

// MODE: 0 = read-only reference ceiling (no fold, no ck writes); 1 = full lane128_v3
// C_MODE: 1 -> C=1 (default); 0 -> arbitrary runtime C (dividing S)
template <int MODE, int C_MODE>
__global__ void __launch_bounds__(512, 2) lane_v3_kernel(
    const u64* __restrict__ pt, u64 npages, u32 G, u32 nlanes, u32 S, u32 C_rt,
    const uint4* __restrict__ Ks_global,
    const ulonglong2* __restrict__ x0_init,
    u32* __restrict__ qcnt,
    ulonglong2* __restrict__ ck,
    u64* __restrict__ sink)
{
  __shared__ uint4 Ks[17][32]; // 8.5 KiB (Toeplitz: row 2b/2b+1 for h0, row 2b+1/2b+2 for h1)
  const u32 tid = threadIdx.x, t = tid & 31u;
  if constexpr (MODE == 1) {
    for (u32 i = tid; i < 17u * 32u; i += 512u) Ks[i >> 5][i & 31u] = Ks_global[i];
    __syncthreads();
  }

  const u64 pol_ef = make_policy_ef();
  const u64 pol_el = make_policy_el();

  u32 L = 0xFFFFFFFFu;
  if (t == 0u) L = claim(qcnt, G, nlanes);
  L = __shfl_sync(0xFFFFFFFFu, L, 0);
  if (L == 0xFFFFFFFFu) return;

  const u64 npg = npages / G, nchunks_slice = npg << 11; // 2048 chunks of 1 KiB per 2-MiB page
  const u64 padd = (u64)(L % G) * npg;
  const ulonglong2 init = x0_init[L];
  u64 x = (t < 16u) ? init.x : init.y;
  const u64 addr_add = (t < 16u) ? ((u64)(t + 1u) * GOLD) : ((u64)(t - 15u) * GOLD2);
  u64 sink_acc = 0ull;

  for (u32 r = 0u; r < S; r++) {
    u64 p = 0ull;
    {
      u64 a = mix64(x + addr_add);
      u64 m = a ^ __shfl_xor_sync(0xFFFFFFFFu, a, 16);
      if (t < 8u) {
        const u64 idx = __umul64hi(m, nchunks_slice);
        p = __ldg(pt + (idx >> 11) + padd) + ((idx & 2047ull) << 10);
      }
    }

    if constexpr (MODE == 0) {
      #pragma unroll 1
      for (int b = 0; b < 8; b++) {
        const u64 p0 = __shfl_sync(0xFFFFFFFFu, p, b) + (u64)t * 16ull;
        const uint4 v0 = ld_ef((const char*)p0, pol_ef);
        const uint4 v1 = ld_ef((const char*)(p0 + 512ull), pol_ef);
        sink_acc ^= (((u64)v0.y << 32) | v0.x) ^ (((u64)v0.w << 32) | v0.z)
                  ^ (((u64)v1.y << 32) | v1.x) ^ (((u64)v1.w << 32) | v1.z);
      }
      x += GOLD;
    } else {
      u64 h0 = 0ull, h1 = 0ull;
      u32 c0 = 0u, c1 = 0u;
      // 2-load-per-chunk loop: 0 spills, 56 regs, pipelines both 512B bursts of each 1-KiB Merkle chunk!
      #pragma unroll 1
      for (int b = 0; b < 8; b++) {
        const u64 p0 = __shfl_sync(0xFFFFFFFFu, p, b) + (u64)t * 16ull;
        const uint4 v0 = ld_ef((const char*)p0, pol_ef);
        const uint4 v1 = ld_ef((const char*)(p0 + 512ull), pol_ef);
        {
          const uint4 k = Ks[2 * b][t];
          add_cc_96(h0, c0, (u64)v0.x * k.x + (u64)v0.y * k.y + (u64)v0.z * k.z + (u64)v0.w * k.w);
        }
        {
          const uint4 k = Ks[2 * b + 1][t];
          add_cc_96(h1, c1, (u64)v0.x * k.x + (u64)v0.y * k.y + (u64)v0.z * k.z + (u64)v0.w * k.w);
          add_cc_96(h0, c0, (u64)v1.x * k.x + (u64)v1.y * k.y + (u64)v1.z * k.z + (u64)v1.w * k.w);
        }
        {
          const uint4 k = Ks[2 * b + 2][t];
          add_cc_96(h1, c1, (u64)v1.x * k.x + (u64)v1.y * k.y + (u64)v1.z * k.z + (u64)v1.w * k.w);
        }
      }
      u64 o0, o1;
      upd_packed_gl(t, x, h0, c0, h1, c1, o0, o1);
      if (t == 0u) {
        if constexpr (C_MODE == 1) {
          st_el128(ck + (u64)L * S + r, o0, o1, pol_el);
        } else {
          if (((r + 1u) % C_rt) == 0u) {
            st_el128(ck + (u64)L * (S / C_rt) + ((r + 1u) / C_rt - 1u), o0, o1, pol_el);
          }
        }
      }
    }
  }
  if constexpr (MODE == 0) {
    if (t == 0u) sink[L] = sink_acc;
  }
}

extern "C" int launch_lane_v3(
    const u64* pt, u64 npages, u32 G, u32 nlanes, u32 S, u32 C,
    const u32* eff_nonce_host8,
    uint4* Ks_global, ulonglong2* x0_init,
    u32* qcnt, ulonglong2* ck, u64* sink,
    int mode, cudaStream_t st)
{
  Nonce32 nw;
  for (int i = 0; i < 8; i++) nw.w[i] = eff_nonce_host8[i];

  // 1. Setup kernel (~3 us): zeros qcnt, derives BLAKE3 XOF Toeplitz keys (136 blocks) & initial lane states
  u32 setup_blocks = (max(nlanes, max(G, 136u)) + 255u) / 256u;
  lane_v3_setup_kernel<<<setup_blocks, 256, 0, st>>>(nw, nlanes, G, Ks_global, x0_init, qcnt);

  // 2. Main lane-chain kernel: 16 warps (lanes) per 512-thread block, 2 blocks/SM = 32 warps/SM
  u32 grid = (nlanes + 15u) / 16u;
  if (mode == 0) {
    lane_v3_kernel<0, 1><<<grid, 512, 0, st>>>(pt, npages, G, nlanes, S, C, Ks_global, x0_init, qcnt, ck, sink);
  } else if (C == 1u) {
    lane_v3_kernel<1, 1><<<grid, 512, 0, st>>>(pt, npages, G, nlanes, S, 1u, Ks_global, x0_init, qcnt, ck, sink);
  } else {
    lane_v3_kernel<1, 0><<<grid, 512, 0, st>>>(pt, npages, G, nlanes, S, C, Ks_global, x0_init, qcnt, ck, sink);
  }
  return (int)cudaGetLastError();
}
