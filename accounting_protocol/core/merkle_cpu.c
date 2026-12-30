// Fast CPU K5 unkeyed-parent odd-carry BLAKE3 Merkle root, M_t batch hashers,
// prefix chains, import_prod_refs, 104-B outer KV record hasher, and persistent
// L3-resident incremental CPU Merkle ledger.
// Uses SSE4.1/AVX512VL 4-lane single-block BLAKE3 + AVX-512 16-way multi-message
// BLAKE3 + stack buffers (n <= 256) with automatic portable scalar fallback.
// Bit-identical to accounting_protocol.core.crypto_v3.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE4_1__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

typedef uint32_t u32;
typedef uint64_t u64;

static const u32 IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

// Precomputed BLAKE3 7-round message schedule indices
static const uint8_t MSG_SCHED[7][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    { 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8},
    { 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1},
    {10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6},
    {12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4},
    { 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7},
    {11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13},
};

static const char DOM_ROW[16]     = {'P','o','E','/','v','3','/','s','t','e','p','_','r','o','w','\0'};
static const char DOM_IMP[16]     = {'P','o','E','/','v','3','/','s','t','e','p','_','i','m','p','\0'};
static const char DOM_OUT[16]     = {'P','o','E','/','v','3','/','s','t','e','p','_','o','u','t','\0'};
static const char DOM_HDR[16]     = {'P','o','E','/','v','3','/','s','t','e','p','_','h','d','r','\0'};
static const char DOM_META[17]    = {'P','o','E','/','v','3','/','s','t','e','p','_','m','e','t','a','\0'};
static const char DOM_PEXT[18]    = {'P','o','E','/','v','3','/','p','r','e','f','i','x','_','e','x','t','\0'};
static const char DOM_IMP_REF[14] = {'P','o','E','/','v','3','/','i','m','p','o','r','t','\0'};
static const char DOM_ANN[16]     = {'P','o','E','/','v','3','/','a','n','n','o','u','n','c','e','\0'};

static inline u32 rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }

#ifdef __SSE4_1__
static inline __m128i ror128_16(__m128i x) {
#ifdef __AVX512VL__
  return _mm_ror_epi32(x, 16);
#else
  return _mm_shuffle_epi8(x, _mm_setr_epi8(2,3,0,1, 6,7,4,5, 10,11,8,9, 14,15,12,13));
#endif
}
static inline __m128i ror128_12(__m128i x) {
#ifdef __AVX512VL__
  return _mm_ror_epi32(x, 12);
#else
  return _mm_or_si128(_mm_srli_epi32(x, 12), _mm_slli_epi32(x, 20));
#endif
}
static inline __m128i ror128_8(__m128i x) {
#ifdef __AVX512VL__
  return _mm_ror_epi32(x, 8);
#else
  return _mm_shuffle_epi8(x, _mm_setr_epi8(1,2,3,0, 5,6,7,4, 9,10,11,8, 13,14,15,12));
#endif
}
static inline __m128i ror128_7(__m128i x) {
#ifdef __AVX512VL__
  return _mm_ror_epi32(x, 7);
#else
  return _mm_or_si128(_mm_srli_epi32(x, 7), _mm_slli_epi32(x, 25));
#endif
}

static inline void b3_compress_block(u32 cv[8], const u32 m[16], u32 blen, u32 flags) {
  __m128i r0 = _mm_loadu_si128((const __m128i*)cv);
  __m128i r1 = _mm_loadu_si128((const __m128i*)(cv + 4));
  __m128i r2 = _mm_loadu_si128((const __m128i*)IV);
  __m128i r3 = _mm_setr_epi32(0, 0, (int)blen, (int)flags);

  for (int r = 0; r < 7; r++) {
    const uint8_t* p = MSG_SCHED[r];
    __m128i mx = _mm_setr_epi32((int)m[p[0]], (int)m[p[2]], (int)m[p[4]], (int)m[p[6]]);
    __m128i my = _mm_setr_epi32((int)m[p[1]], (int)m[p[3]], (int)m[p[5]], (int)m[p[7]]);
    r0 = _mm_add_epi32(_mm_add_epi32(r0, r1), mx);
    r3 = ror128_16(_mm_xor_si128(r3, r0));
    r2 = _mm_add_epi32(r2, r3);
    r1 = ror128_12(_mm_xor_si128(r1, r2));
    r0 = _mm_add_epi32(_mm_add_epi32(r0, r1), my);
    r3 = ror128_8(_mm_xor_si128(r3, r0));
    r2 = _mm_add_epi32(r2, r3);
    r1 = ror128_7(_mm_xor_si128(r1, r2));

    // Diagonalize
    r1 = _mm_shuffle_epi32(r1, _MM_SHUFFLE(0, 3, 2, 1));
    r2 = _mm_shuffle_epi32(r2, _MM_SHUFFLE(1, 0, 3, 2));
    r3 = _mm_shuffle_epi32(r3, _MM_SHUFFLE(2, 1, 0, 3));

    mx = _mm_setr_epi32((int)m[p[8]],  (int)m[p[10]], (int)m[p[12]], (int)m[p[14]]);
    my = _mm_setr_epi32((int)m[p[9]],  (int)m[p[11]], (int)m[p[13]], (int)m[p[15]]);
    r0 = _mm_add_epi32(_mm_add_epi32(r0, r1), mx);
    r3 = ror128_16(_mm_xor_si128(r3, r0));
    r2 = _mm_add_epi32(r2, r3);
    r1 = ror128_12(_mm_xor_si128(r1, r2));
    r0 = _mm_add_epi32(_mm_add_epi32(r0, r1), my);
    r3 = ror128_8(_mm_xor_si128(r3, r0));
    r2 = _mm_add_epi32(r2, r3);
    r1 = ror128_7(_mm_xor_si128(r1, r2));

    // Un-diagonalize
    r1 = _mm_shuffle_epi32(r1, _MM_SHUFFLE(2, 1, 0, 3));
    r2 = _mm_shuffle_epi32(r2, _MM_SHUFFLE(1, 0, 3, 2));
    r3 = _mm_shuffle_epi32(r3, _MM_SHUFFLE(0, 3, 2, 1));
  }
  _mm_storeu_si128((__m128i*)cv,       _mm_xor_si128(r0, r2));
  _mm_storeu_si128((__m128i*)(cv + 4), _mm_xor_si128(r1, r3));
}
#else
static inline void g_fn(u32 s[16], int a, int b, int c, int d, u32 x, u32 y) {
  s[a] = s[a] + s[b] + x; s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y; s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 7);
}

static inline void b3_compress_block(u32 cv[8], const u32 m[16], u32 blen, u32 flags) {
  u32 s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      IV[0], IV[1], IV[2], IV[3], 0u, 0u, blen, flags,
  };
  for (int r = 0; r < 7; r++) {
    const uint8_t* p = MSG_SCHED[r];
    g_fn(s, 0, 4,  8, 12, m[p[0]],  m[p[1]]);
    g_fn(s, 1, 5,  9, 13, m[p[2]],  m[p[3]]);
    g_fn(s, 2, 6, 10, 14, m[p[4]],  m[p[5]]);
    g_fn(s, 3, 7, 11, 15, m[p[6]],  m[p[7]]);
    g_fn(s, 0, 5, 10, 15, m[p[8]],  m[p[9]]);
    g_fn(s, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    g_fn(s, 2, 7,  8, 13, m[p[12]], m[p[13]]);
    g_fn(s, 3, 4,  9, 14, m[p[14]], m[p[15]]);
  }
  for (int i = 0; i < 8; i++) cv[i] = s[i] ^ s[i + 8];
}
#endif

static inline void b3_hash_short(const uint8_t* msg, size_t len, uint8_t out[32]) {
  // Single-chunk unkeyed BLAKE3 (len <= 1024)
  u32 cv[8];
  memcpy(cv, IV, 32);
  size_t off = 0;
  size_t nblk = (len == 0) ? 1 : ((len + 63) / 64);
  for (size_t j = 0; j < nblk; j++) {
    u32 m[16] = {0};
    size_t avail = (off < len) ? ((len - off < 64) ? (len - off) : 64) : 0;
    if (avail) memcpy(m, msg + off, avail);
    u32 fl = 0;
    if (j == 0) fl |= 1u;
    if (j == nblk - 1) fl |= 2u | 8u;
    b3_compress_block(cv, m, (u32)avail, fl);
    off += 64;
  }
  memcpy(out, cv, 32);
}

static inline void parent_unkeyed(const u32 left[8], const u32 right[8], u32 flags, u32 out[8]) {
  u32 cv[8];
  memcpy(cv, IV, 32);
  u32 m[16];
  memcpy(m, left, 32);
  memcpy(m + 8, right, 32);
  b3_compress_block(cv, m, 64u, flags);
  memcpy(out, cv, 32);
}

#ifdef __AVX512F__
static inline void g_x16(__m512i s[16], int a, int b, int c, int d, __m512i x, __m512i y) {
  s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), x);
  s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 16);
  s[c] = _mm512_add_epi32(s[c], s[d]);
  s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 12);
  s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), y);
  s[d] = _mm512_ror_epi32(_mm512_xor_si512(s[d], s[a]), 8);
  s[c] = _mm512_add_epi32(s[c], s[d]);
  s[b] = _mm512_ror_epi32(_mm512_xor_si512(s[b], s[c]), 7);
}

static inline void b3_compress_x16(__m512i cv[8], const __m512i m[16], u32 blen, u32 flags) {
  __m512i s[16];
  for (int i = 0; i < 8; i++) s[i] = cv[i];
  s[8]  = _mm512_set1_epi32((int)IV[0]);
  s[9]  = _mm512_set1_epi32((int)IV[1]);
  s[10] = _mm512_set1_epi32((int)IV[2]);
  s[11] = _mm512_set1_epi32((int)IV[3]);
  s[12] = _mm512_setzero_si512();
  s[13] = _mm512_setzero_si512();
  s[14] = _mm512_set1_epi32((int)blen);
  s[15] = _mm512_set1_epi32((int)flags);

  for (int r = 0; r < 7; r++) {
    const uint8_t* p = MSG_SCHED[r];
    g_x16(s, 0, 4,  8, 12, m[p[0]],  m[p[1]]);
    g_x16(s, 1, 5,  9, 13, m[p[2]],  m[p[3]]);
    g_x16(s, 2, 6, 10, 14, m[p[4]],  m[p[5]]);
    g_x16(s, 3, 7, 11, 15, m[p[6]],  m[p[7]]);
    g_x16(s, 0, 5, 10, 15, m[p[8]],  m[p[9]]);
    g_x16(s, 1, 6, 11, 12, m[p[10]], m[p[11]]);
    g_x16(s, 2, 7,  8, 13, m[p[12]], m[p[13]]);
    g_x16(s, 3, 4,  9, 14, m[p[14]], m[p[15]]);
  }
  for (int i = 0; i < 8; i++) cv[i] = _mm512_xor_si512(s[i], s[i + 8]);
}

static inline void transpose_16x16_u32(__m512i r[16]) {
  __m512i t[16];
  for (int i = 0; i < 16; i += 2) {
    t[i]     = _mm512_unpacklo_epi32(r[i], r[i + 1]);
    t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
  }
  for (int i = 0; i < 16; i += 4) {
    r[i]     = _mm512_unpacklo_epi64(t[i], t[i + 2]);
    r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
    r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
    r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
  }
  for (int k = 0; k < 4; k++) {
    __m512i a0 = _mm512_shuffle_i32x4(r[0 + k], r[4 + k], 0x44);
    __m512i a1 = _mm512_shuffle_i32x4(r[0 + k], r[4 + k], 0xEE);
    __m512i b0 = _mm512_shuffle_i32x4(r[8 + k], r[12 + k], 0x44);
    __m512i b1 = _mm512_shuffle_i32x4(r[8 + k], r[12 + k], 0xEE);
    r[0 + k]  = _mm512_shuffle_i32x4(a0, b0, 0x88);
    r[4 + k]  = _mm512_shuffle_i32x4(a0, b0, 0xDD);
    r[8 + k]  = _mm512_shuffle_i32x4(a1, b1, 0x88);
    r[12 + k] = _mm512_shuffle_i32x4(a1, b1, 0xDD);
  }
}

static inline void store_cv16_contig(const __m512i cv[8], u32* out) {
  __m512i t0 = _mm512_unpacklo_epi32(cv[0], cv[1]);
  __m512i t1 = _mm512_unpackhi_epi32(cv[0], cv[1]);
  __m512i t2 = _mm512_unpacklo_epi32(cv[2], cv[3]);
  __m512i t3 = _mm512_unpackhi_epi32(cv[2], cv[3]);
  __m512i t4 = _mm512_unpacklo_epi32(cv[4], cv[5]);
  __m512i t5 = _mm512_unpackhi_epi32(cv[4], cv[5]);
  __m512i t6 = _mm512_unpacklo_epi32(cv[6], cv[7]);
  __m512i t7 = _mm512_unpackhi_epi32(cv[6], cv[7]);
  const __m512i lo[4] = {
      _mm512_unpacklo_epi64(t0, t2), _mm512_unpackhi_epi64(t0, t2),
      _mm512_unpacklo_epi64(t1, t3), _mm512_unpackhi_epi64(t1, t3),
  };
  const __m512i hi[4] = {
      _mm512_unpacklo_epi64(t4, t6), _mm512_unpackhi_epi64(t4, t6),
      _mm512_unpacklo_epi64(t5, t7), _mm512_unpackhi_epi64(t5, t7),
  };
  for (int k = 0; k < 4; k++) {
    __m512i p01 = _mm512_shuffle_i32x4(lo[k], hi[k], 0x44);
    __m512i p23 = _mm512_shuffle_i32x4(lo[k], hi[k], 0xEE);
    __m512i i01 = _mm512_shuffle_i32x4(p01, p01, 0xD8);
    __m512i i23 = _mm512_shuffle_i32x4(p23, p23, 0xD8);
    _mm256_storeu_si256((__m256i*)(out + (k + 0) * 8), _mm512_castsi512_si256(i01));
    _mm256_storeu_si256((__m256i*)(out + (k + 4) * 8), _mm512_extracti64x4_epi64(i01, 1));
    _mm256_storeu_si256((__m256i*)(out + (k + 8) * 8), _mm512_castsi512_si256(i23));
    _mm256_storeu_si256((__m256i*)(out + (k + 12) * 8), _mm512_extracti64x4_epi64(i23, 1));
  }
}

static inline void parent_x16_scatter(const u32* src_pairs[16], u32* dst_ptrs[16], u32 flags) {
  __m512i m[16];
  for (int j = 0; j < 16; j++) m[j] = _mm512_loadu_si512(src_pairs[j]);
  transpose_16x16_u32(m);
  __m512i cv[8];
  for (int i = 0; i < 8; i++) cv[i] = _mm512_set1_epi32((int)IV[i]);
  b3_compress_x16(cv, m, 64u, flags);
  __m512i t0 = _mm512_unpacklo_epi32(cv[0], cv[1]);
  __m512i t1 = _mm512_unpackhi_epi32(cv[0], cv[1]);
  __m512i t2 = _mm512_unpacklo_epi32(cv[2], cv[3]);
  __m512i t3 = _mm512_unpackhi_epi32(cv[2], cv[3]);
  __m512i t4 = _mm512_unpacklo_epi32(cv[4], cv[5]);
  __m512i t5 = _mm512_unpackhi_epi32(cv[4], cv[5]);
  __m512i t6 = _mm512_unpacklo_epi32(cv[6], cv[7]);
  __m512i t7 = _mm512_unpackhi_epi32(cv[6], cv[7]);
  const __m512i lo[4] = {
      _mm512_unpacklo_epi64(t0, t2), _mm512_unpackhi_epi64(t0, t2),
      _mm512_unpacklo_epi64(t1, t3), _mm512_unpackhi_epi64(t1, t3),
  };
  const __m512i hi[4] = {
      _mm512_unpacklo_epi64(t4, t6), _mm512_unpackhi_epi64(t4, t6),
      _mm512_unpacklo_epi64(t5, t7), _mm512_unpackhi_epi64(t5, t7),
  };
  for (int k = 0; k < 4; k++) {
    __m512i p01 = _mm512_shuffle_i32x4(lo[k], hi[k], 0x44);
    __m512i p23 = _mm512_shuffle_i32x4(lo[k], hi[k], 0xEE);
    __m512i i01 = _mm512_shuffle_i32x4(p01, p01, 0xD8);
    __m512i i23 = _mm512_shuffle_i32x4(p23, p23, 0xD8);
    _mm256_storeu_si256((__m256i*)dst_ptrs[k + 0], _mm512_castsi512_si256(i01));
    _mm256_storeu_si256((__m256i*)dst_ptrs[k + 4], _mm512_extracti64x4_epi64(i01, 1));
    _mm256_storeu_si256((__m256i*)dst_ptrs[k + 8], _mm512_castsi512_si256(i23));
    _mm256_storeu_si256((__m256i*)dst_ptrs[k + 12], _mm512_extracti64x4_epi64(i23, 1));
  }
}

static inline void b3_hash_fixed_x16(
    const uint8_t* msgs, size_t stride, size_t count, size_t len, uint8_t* outs)
{
  __m512i cv[8];
  for (int i = 0; i < 8; i++) cv[i] = _mm512_set1_epi32((int)IV[i]);
  size_t nblk = (len + 63) / 64;
  for (size_t j = 0; j < nblk; j++) {
    size_t off = j * 64;
    size_t avail = (len - off < 64) ? (len - off) : 64;
    u32 tmp[16][16];
    memset(tmp, 0, sizeof(tmp));
    for (size_t lane = 0; lane < count; lane++) {
      u32 words[16] = {0};
      memcpy(words, msgs + lane * stride + off, avail);
      for (int w = 0; w < 16; w++) tmp[w][lane] = words[w];
    }
    __m512i m[16];
    for (int w = 0; w < 16; w++) m[w] = _mm512_loadu_si512((const void*)tmp[w]);
    u32 fl = 0;
    if (j == 0) fl |= 1u;
    if (j == nblk - 1) fl |= 2u | 8u;
    b3_compress_x16(cv, m, (u32)avail, fl);
  }
  u32 out_t[8][16];
  for (int i = 0; i < 8; i++) _mm512_storeu_si512((void*)out_t[i], cv[i]);
  for (size_t lane = 0; lane < count; lane++) {
    u32* d = (u32*)(outs + lane * 32);
    for (int i = 0; i < 8; i++) d[i] = out_t[i][lane];
  }
}

static inline void parent_x16(const u32* src, size_t pairs, u32 flags, u32* dst) {
  u32 tmp[16][16];
  for (size_t lane = 0; lane < pairs; lane++) {
    const u32* a = src + (lane * 2) * 8;
    const u32* b = src + (lane * 2 + 1) * 8;
    for (int i = 0; i < 8; i++) {
      tmp[i][lane] = a[i];
      tmp[8 + i][lane] = b[i];
    }
  }
  __m512i cv[8], m[16];
  for (int i = 0; i < 8; i++) cv[i] = _mm512_set1_epi32((int)IV[i]);
  for (int w = 0; w < 16; w++) m[w] = _mm512_loadu_si512((const void*)tmp[w]);
  b3_compress_x16(cv, m, 64u, flags);
  u32 out_t[8][16];
  for (int i = 0; i < 8; i++) _mm512_storeu_si512((void*)out_t[i], cv[i]);
  for (size_t lane = 0; lane < pairs; lane++) {
    u32* d = dst + lane * 8;
    for (int i = 0; i < 8; i++) d[i] = out_t[i][lane];
  }
}
#endif

int merkle_root_leaves_cpu(const uint8_t* leaves, size_t n, uint8_t out[32]) {
  if (n == 0) {
    memset(out, 0, 32);
    return 0;
  }
  if (n == 1) {
    memcpy(out, leaves, 32);
    return 0;
  }
  u32 stack_a[128 * 8];
  u32 stack_b[64 * 8];
  u32* buf_a = stack_a;
  u32* buf_b = stack_b;
  int heap = 0;
  if (n > 256) {
    size_t half = (n + 1) / 2;
    buf_a = (u32*)malloc(half * 32);
    buf_b = (u32*)malloc(((half + 1) / 2) * 32);
    if (!buf_a || !buf_b) {
      free(buf_a);
      free(buf_b);
      return -1;
    }
    heap = 1;
  }
  const u32* src = (const u32*)leaves;
  u32* dst = buf_a;
  size_t cur_n = n;
  while (cur_n > 1) {
    const u32 fl = (cur_n == 2) ? (4u | 8u) : 4u;
    const size_t full_pairs = cur_n / 2;
    const size_t out_n = (cur_n + 1) / 2;
    size_t i = 0;
#ifdef __AVX512F__
    if (full_pairs >= 4) {
      for (; i + 16 <= full_pairs; i += 16) {
        parent_x16(src + i * 16, 16, fl, dst + i * 8);
      }
      if (full_pairs - i >= 4) {
        parent_x16(src + i * 16, full_pairs - i, fl, dst + i * 8);
        i = full_pairs;
      }
    }
#endif
    for (; i < full_pairs; i++) {
      parent_unkeyed(src + (i * 2) * 8, src + (i * 2 + 1) * 8, fl, dst + i * 8);
    }
    if (cur_n & 1) {
      memcpy(dst + full_pairs * 8, src + (cur_n - 1) * 8, 32);
    }
    if (out_n == 1) {
      memcpy(out, dst, 32);
      break;
    }
    src = dst;
    dst = (dst == buf_a) ? buf_b : buf_a;
    cur_n = out_n;
  }
  if (heap) {
    free(buf_a);
    free(buf_b);
  }
  return 0;
}

static inline void fill_imp_msg(
    uint8_t msg[96], size_t j,
    const int32_t* rows_i, const uint64_t* req_ids_i,
    const uint8_t* prod_refs, const uint8_t* recs)
{
  memcpy(msg, DOM_IMP, 16);
  u32 ord = (u32)j;
  u32 slot = (u32)rows_i[j * 4 + 3];
  u64 req_id = req_ids_i[j];
  memcpy(msg + 16, &ord, 4);
  memcpy(msg + 20, &slot, 4);
  memcpy(msg + 24, &req_id, 8);
  memcpy(msg + 32, prod_refs + j * 32, 32);
  memcpy(msg + 64, recs + j * 32, 32);
}

int step_imps_root_cpu(
    const int32_t* rows_i, const uint64_t* req_ids_i,
    const uint8_t* prod_refs, const uint8_t* recs,
    size_t ni, uint8_t out[32])
{
  if (ni == 0) {
    memset(out, 0, 32);
    return 0;
  }
  uint8_t stack_leaves[256 * 32];
  uint8_t* leaves = (ni <= 256) ? stack_leaves : (uint8_t*)malloc(ni * 32);
  if (!leaves) return -1;

#ifdef __AVX512F__
  #pragma omp parallel for num_threads(4) schedule(static) if(ni >= 1024)
  for (size_t base = 0; base < ni; base += 16) {
    size_t cnt = (ni - base < 16) ? (ni - base) : 16;
    if (cnt >= 4) {
      uint8_t msgs[16][96];
      for (size_t k = 0; k < cnt; k++) {
        fill_imp_msg(msgs[k], base + k, rows_i, req_ids_i, prod_refs, recs);
      }
      b3_hash_fixed_x16(&msgs[0][0], 96, cnt, 96, leaves + base * 32);
    } else {
      for (size_t k = 0; k < cnt; k++) {
        uint8_t msg[96];
        fill_imp_msg(msg, base + k, rows_i, req_ids_i, prod_refs, recs);
        b3_hash_short(msg, 96, leaves + (base + k) * 32);
      }
    }
  }
#else
  #pragma omp parallel for num_threads(4) schedule(static) if(ni >= 256)
  for (size_t j = 0; j < ni; j++) {
    uint8_t msg[96];
    fill_imp_msg(msg, j, rows_i, req_ids_i, prod_refs, recs);
    b3_hash_short(msg, 96, leaves + j * 32);
  }
#endif
  int rc = merkle_root_leaves_cpu(leaves, ni, out);
  if (ni > 256) free(leaves);
  return rc;
}

static inline void fill_row_msg(
    uint8_t msg[148], size_t j,
    const int32_t* rows_w, const uint64_t* req_ids_w,
    const uint8_t* prefix_refs, const u32* prefix_lens,
    const uint8_t* prev_gen_sids, const u32* prev_gen_steps, const u32* prev_gen_ords,
    const uint8_t* recs)
{
  memcpy(msg, DOM_ROW, 16);
  u32 ord = (u32)j;
  u64 req_id = req_ids_w[j];
  u32 pos = (u32)rows_w[j * 4 + 1];
  u32 tok = (u32)rows_w[j * 4 + 2];
  u32 slot = (u32)rows_w[j * 4 + 3];
  u32 plen = prefix_lens[j];
  u32 pstep = prev_gen_steps[j];
  u32 pord = prev_gen_ords[j];
  memcpy(msg + 16, &ord, 4);
  memcpy(msg + 20, &req_id, 8);
  memcpy(msg + 28, &pos, 4);
  memcpy(msg + 32, &tok, 4);
  memcpy(msg + 36, prefix_refs + j * 32, 32);
  memcpy(msg + 68, &plen, 4);
  memcpy(msg + 72, &slot, 4);
  memcpy(msg + 76, prev_gen_sids + j * 32, 32);
  memcpy(msg + 108, &pstep, 4);
  memcpy(msg + 112, &pord, 4);
  memcpy(msg + 116, recs + j * 32, 32);
}

int step_rows_root_cpu(
    const int32_t* rows_w, const uint64_t* req_ids_w,
    const uint8_t* prefix_refs, const u32* prefix_lens,
    const uint8_t* prev_gen_sids, const u32* prev_gen_steps, const u32* prev_gen_ords,
    const uint8_t* recs, size_t nw, uint8_t out[32])
{
  if (nw == 0) {
    memset(out, 0, 32);
    return 0;
  }
  uint8_t stack_leaves[256 * 32];
  uint8_t* leaves = (nw <= 256) ? stack_leaves : (uint8_t*)malloc(nw * 32);
  if (!leaves) return -1;

#ifdef __AVX512F__
  #pragma omp parallel for num_threads(4) schedule(static) if(nw >= 1024)
  for (size_t base = 0; base < nw; base += 16) {
    size_t cnt = (nw - base < 16) ? (nw - base) : 16;
    if (cnt >= 4) {
      uint8_t msgs[16][160];
      for (size_t k = 0; k < cnt; k++) {
        fill_row_msg(msgs[k], base + k, rows_w, req_ids_w, prefix_refs, prefix_lens,
                     prev_gen_sids, prev_gen_steps, prev_gen_ords, recs);
      }
      b3_hash_fixed_x16(&msgs[0][0], 160, cnt, 148, leaves + base * 32);
    } else {
      for (size_t k = 0; k < cnt; k++) {
        uint8_t msg[148];
        fill_row_msg(msg, base + k, rows_w, req_ids_w, prefix_refs, prefix_lens,
                     prev_gen_sids, prev_gen_steps, prev_gen_ords, recs);
        b3_hash_short(msg, 148, leaves + (base + k) * 32);
      }
    }
  }
#else
  #pragma omp parallel for num_threads(4) schedule(static) if(nw >= 256)
  for (size_t j = 0; j < nw; j++) {
    uint8_t msg[148];
    fill_row_msg(msg, j, rows_w, req_ids_w, prefix_refs, prefix_lens,
                 prev_gen_sids, prev_gen_steps, prev_gen_ords, recs);
    b3_hash_short(msg, 148, leaves + j * 32);
  }
#endif
  int rc = merkle_root_leaves_cpu(leaves, nw, out);
  if (nw > 256) free(leaves);
  return rc;
}

static inline void fill_out_msg(
    uint8_t msg[84], size_t j,
    const u32* prod_ords, const u64* req_ids, const u32* pred_pos,
    const u32* emitted_tok, u64 gen_tag, const u32* is_final,
    const uint8_t* hid_digs)
{
  memcpy(msg, DOM_OUT, 16);
  u32 out_ord = (u32)j;
  u32 pord = prod_ords[j];
  u64 rid = req_ids[j];
  u32 ppos = pred_pos[j];
  u32 etok = emitted_tok[j];
  u32 ifin = is_final[j];
  memcpy(msg + 16, &out_ord, 4);
  memcpy(msg + 20, &pord, 4);
  memcpy(msg + 24, &rid, 8);
  memcpy(msg + 32, &ppos, 4);
  memcpy(msg + 36, &etok, 4);
  memcpy(msg + 40, &gen_tag, 8);
  memcpy(msg + 48, &ifin, 4);
  memcpy(msg + 52, hid_digs + (size_t)pord * 32, 32);
}

int step_outs_root_cpu(
    const u32* prod_ords, const u64* req_ids, const u32* pred_pos,
    const u32* emitted_tok, u64 gen_tag, const u32* is_final,
    const uint8_t* hid_digs, size_t no, uint8_t out[32])
{
  if (no == 0) {
    memset(out, 0, 32);
    return 0;
  }
  uint8_t stack_leaves[256 * 32];
  uint8_t* leaves = (no <= 256) ? stack_leaves : (uint8_t*)malloc(no * 32);
  if (!leaves) return -1;

  size_t j = 0;
#ifdef __AVX512F__
  if (no >= 4) {
    uint8_t msgs[16][96];
    for (; j < no; j += 16) {
      size_t cnt = (no - j < 16) ? (no - j) : 16;
      if (cnt < 4) break;
      for (size_t k = 0; k < cnt; k++) {
        fill_out_msg(msgs[k], j + k, prod_ords, req_ids, pred_pos, emitted_tok, gen_tag, is_final, hid_digs);
      }
      b3_hash_fixed_x16(&msgs[0][0], 96, cnt, 84, leaves + j * 32);
    }
  }
#endif
  for (; j < no; j++) {
    uint8_t msg[84];
    fill_out_msg(msg, j, prod_ords, req_ids, pred_pos, emitted_tok, gen_tag, is_final, hid_digs);
    b3_hash_short(msg, 84, leaves + j * 32);
  }
  int rc = merkle_root_leaves_cpu(leaves, no, out);
  if (no > 256) free(leaves);
  return rc;
}

// Single-call M_t builder: rows_root + imps_root + outs_root + hdr_dig -> m_t
int step_commit_all_cpu(
    const uint8_t session_id[32], u32 step_t, const uint8_t profile_hash[32],
    const uint8_t s_t[32], u64 batch_tag, u32 n_reset,
    const int32_t* rows_i, const uint64_t* req_ids_i, const uint8_t* prod_refs, const uint8_t* recs_i, size_t ni,
    const int32_t* rows_w, const uint64_t* req_ids_w, const uint8_t* prefix_refs, const u32* prefix_lens,
    const uint8_t* prev_gen_sids, const u32* prev_gen_steps, const u32* prev_gen_ords, const uint8_t* recs_w, size_t nw,
    const u32* prod_ords, const u64* out_req_ids, const u32* pred_pos, const u32* emitted_tok,
    u64 gen_tag, const u32* is_final, const uint8_t* hid_digs, size_t no,
    uint8_t out_m_t[32])
{
  uint8_t rows_root[32], imps_root[32], outs_root[32], hdr_dig[32];
  int rc = step_rows_root_cpu(rows_w, req_ids_w, prefix_refs, prefix_lens,
                              prev_gen_sids, prev_gen_steps, prev_gen_ords, recs_w, nw, rows_root);
  if (rc) return rc;
  rc = step_imps_root_cpu(rows_i, req_ids_i, prod_refs, recs_i, ni, imps_root);
  if (rc) return rc;
  rc = step_outs_root_cpu(prod_ords, out_req_ids, pred_pos, emitted_tok, gen_tag, is_final, hid_digs, no, outs_root);
  if (rc) return rc;

  uint8_t hdr[140];
  u32 u_ni = (u32)ni, u_nw = (u32)nw, u_no = (u32)no;
  memcpy(hdr, DOM_HDR, 16);
  memcpy(hdr + 16, session_id, 32);
  memcpy(hdr + 48, &step_t, 4);
  memcpy(hdr + 52, profile_hash, 32);
  memcpy(hdr + 84, s_t, 32);
  memcpy(hdr + 116, &batch_tag, 8);
  memcpy(hdr + 124, &n_reset, 4);
  memcpy(hdr + 128, &u_ni, 4);
  memcpy(hdr + 132, &u_nw, 4);
  memcpy(hdr + 136, &u_no, 4);
  b3_hash_short(hdr, 140, hdr_dig);

  uint8_t meta[145];
  memcpy(meta, DOM_META, 17);
  memcpy(meta + 17, hdr_dig, 32);
  memcpy(meta + 49, rows_root, 32);
  memcpy(meta + 81, imps_root, 32);
  memcpy(meta + 113, outs_root, 32);
  b3_hash_short(meta, 145, out_m_t);
  return 0;
}

// Compute sequential incremental prefix_ref chain for `n` tokens starting from `init_pref[32]`:
//   DOM_PREFIX_EXT = "PoE/v3/prefix_ext\0" (18 B) || prev_ref(32 B) || le32(tok) = 54 B (1 block).
int prefix_chain_cpu(
    const uint8_t init_pref[32], const int32_t* tokens, size_t n,
    uint8_t* out_prefs, uint8_t out_final[32])
{
  uint8_t cur[32];
  memcpy(cur, init_pref, 32);
  uint8_t msg[64] = {0};
  memcpy(msg, DOM_PEXT, 18);
  for (size_t k = 0; k < n; k++) {
    u32 tok = (u32)tokens[k];
    memcpy(msg + 18, cur, 32);
    memcpy(msg + 50, &tok, 4);
    u32 cv[8];
    memcpy(cv, IV, 32);
    u32 m[16];
    memcpy(m, msg, 64);
    b3_compress_block(cv, m, 54u, 1u | 2u | 8u);
    memcpy(cur, cv, 32);
    if (out_prefs) memcpy(out_prefs + k * 32, cur, 32);
  }
  memcpy(out_final, cur, 32);
  return 0;
}

// Batch independent single-token prefix_extend for `nw` decode requests in parallel:
//   cur_prefs[nw * 32] + tokens[nw] -> new_prefs[nw * 32]
int prefix_extend_batch_cpu(
    const uint8_t* cur_prefs, const int32_t* tokens, size_t nw,
    uint8_t* new_prefs)
{
  size_t j = 0;
#ifdef __AVX512F__
  if (nw >= 4) {
    uint8_t msgs[16][64];
    for (; j < nw; j += 16) {
      size_t cnt = (nw - j < 16) ? (nw - j) : 16;
      if (cnt < 4) break;
      for (size_t k = 0; k < cnt; k++) {
        u32 tok = (u32)tokens[j + k];
        memcpy(msgs[k], DOM_PEXT, 18);
        memcpy(msgs[k] + 18, cur_prefs + (j + k) * 32, 32);
        memcpy(msgs[k] + 50, &tok, 4);
      }
      b3_hash_fixed_x16(&msgs[0][0], 64, cnt, 54, new_prefs + j * 32);
    }
  }
#endif
  for (; j < nw; j++) {
    uint8_t msg[64] = {0};
    u32 tok = (u32)tokens[j];
    memcpy(msg, DOM_PEXT, 18);
    memcpy(msg + 18, cur_prefs + j * 32, 32);
    memcpy(msg + 50, &tok, 4);
    u32 cv[8];
    memcpy(cv, IV, 32);
    u32 m[16];
    memcpy(m, msg, 64);
    b3_compress_block(cv, m, 54u, 1u | 2u | 8u);
    memcpy(new_prefs + j * 32, cv, 32);
  }
  return 0;
}

// Fast single-chunk announce_commitment S_t for total message <= 1024 B
// (covers all regular steps with nr + ni + nw <= 249). Returns 1 if > 1024 B (caller uses blake3).
int announce_commitment_short_cpu(
    const int32_t* rs, size_t nr,
    const int32_t* imp, size_t ni,
    const int32_t* w, size_t nw,
    uint8_t out[32])
{
  size_t total = 16 + 4 + nr * 4 + 4 + ni * 4 + 4 + nw * 4;
  if (total > 1024) return 1;
  uint8_t msg[1024];
  size_t off = 0;
  memcpy(msg + off, DOM_ANN, 16); off += 16;
  u32 u_nr = (u32)nr, u_ni = (u32)ni, u_nw = (u32)nw;
  memcpy(msg + off, &u_nr, 4); off += 4;
  if (nr) { memcpy(msg + off, rs, nr * 4); off += nr * 4; }
  memcpy(msg + off, &u_ni, 4); off += 4;
  if (ni) { memcpy(msg + off, imp, ni * 4); off += ni * 4; }
  memcpy(msg + off, &u_nw, 4); off += 4;
  if (nw) { memcpy(msg + off, w, nw * 4); off += nw * 4; }
  b3_hash_short(msg, off, out);
  return 0;
}

// Compute all `n` producer record references for an imported prompt prefix in C + AVX-512 + OpenMP:
//   1. Sequential prefix_ref[k] from prefix_root_empty() (SSE4.1/AVX512VL 4-lane single-block).
//   2. Parallel 16-way AVX-512 prod_rec_ref(prod_sid, prod_steps[k], prod_slots[k], w_root, prefix_ref[k], k, enc_tag).
int import_prod_refs_cpu(
    const uint8_t init_pref[32], const int32_t* tokens, size_t n,
    const uint8_t prod_sid[32], const u32* prod_steps, const u32* prod_slots,
    const uint8_t w_root[32], u32 kv_encoding_tag,
    uint8_t* out_refs, uint8_t out_final_pref[32])
{
  if (n == 0) {
    memcpy(out_final_pref, init_pref, 32);
    return 0;
  }
  uint8_t* prefs = (uint8_t*)malloc(n * 32);
  if (!prefs) return -1;
  prefix_chain_cpu(init_pref, tokens, n, prefs, out_final_pref);

#ifdef __AVX512F__
  #pragma omp parallel for num_threads(4) schedule(static) if(n >= 512)
  for (size_t base = 0; base < n; base += 16) {
    size_t cnt = (n - base < 16) ? (n - base) : 16;
    if (cnt >= 4) {
      uint8_t msgs[16][128];
      for (size_t lane = 0; lane < cnt; lane++) {
        size_t k = base + lane;
        u32 pstep = prod_steps[k];
        u32 slot = prod_slots[k];
        u32 pos = (u32)k;
        uint8_t* m = msgs[lane];
        memcpy(m, DOM_IMP_REF, 14);
        memcpy(m + 14, prod_sid, 32);
        memcpy(m + 46, &pstep, 4);
        memcpy(m + 50, &slot, 4);
        memcpy(m + 54, w_root, 32);
        memcpy(m + 86, prefs + k * 32, 32);
        memcpy(m + 118, &pos, 4);
        memcpy(m + 122, &kv_encoding_tag, 4);
      }
      b3_hash_fixed_x16(&msgs[0][0], 128, cnt, 126, out_refs + base * 32);
    } else {
      for (size_t lane = 0; lane < cnt; lane++) {
        size_t k = base + lane;
        uint8_t m[126];
        u32 pstep = prod_steps[k];
        u32 slot = prod_slots[k];
        u32 pos = (u32)k;
        memcpy(m, DOM_IMP_REF, 14);
        memcpy(m + 14, prod_sid, 32);
        memcpy(m + 46, &pstep, 4);
        memcpy(m + 50, &slot, 4);
        memcpy(m + 54, w_root, 32);
        memcpy(m + 86, prefs + k * 32, 32);
        memcpy(m + 118, &pos, 4);
        memcpy(m + 122, &kv_encoding_tag, 4);
        b3_hash_short(m, 126, out_refs + k * 32);
      }
    }
  }
#else
  #pragma omp parallel for num_threads(4) schedule(static) if(n >= 256)
  for (size_t k = 0; k < n; k++) {
    uint8_t msg[126];
    u32 pstep = prod_steps[k];
    u32 slot = prod_slots[k];
    u32 pos = (u32)k;
    memcpy(msg, DOM_IMP_REF, 14);
    memcpy(msg + 14, prod_sid, 32);
    memcpy(msg + 46, &pstep, 4);
    memcpy(msg + 50, &slot, 4);
    memcpy(msg + 54, w_root, 32);
    memcpy(msg + 86, prefs + k * 32, 32);
    memcpy(msg + 118, &pos, 4);
    memcpy(msg + 122, &kv_encoding_tag, 4);
    b3_hash_short(msg, 126, out_refs + k * 32);
  }
#endif
  free(prefs);
  return 0;
}

// ---------------------------------------------------------------------------
// Data-plane split CPU path: AVX-512 104-B outer KV record hasher + persistent
// L3-resident incremental CPU Merkle ledger (portable scalar fallback).
// ---------------------------------------------------------------------------
typedef struct {
  size_t n_slots;
  int depth;
  size_t level_sizes[32];
  size_t level_offsets[32];
  size_t total_nodes;
  u32* nodes;
  u32* dirty_a;
  u32* dirty_b;
  u32* stamp;
  u32 cur_stamp;
} IncMerkleCPU;

void* inc_merkle_create_cpu(size_t n_slots) {
  if (n_slots == 0) return NULL;
  IncMerkleCPU* t = (IncMerkleCPU*)calloc(1, sizeof(IncMerkleCPU));
  if (!t) return NULL;
  t->n_slots = n_slots;
  size_t cur = n_slots, off = 0;
  int d = 0;
  while (1) {
    t->level_sizes[d] = cur;
    t->level_offsets[d] = off;
    off += cur;
    d++;
    if (cur == 1) break;
    cur = (cur + 1) / 2;
  }
  t->depth = d;
  t->total_nodes = off;
  t->nodes = (u32*)aligned_alloc(64, ((off * 32 + 63) / 64) * 64);
  t->dirty_a = (u32*)malloc(n_slots * sizeof(u32));
  t->dirty_b = (u32*)malloc(n_slots * sizeof(u32));
  t->stamp = (u32*)calloc(n_slots, sizeof(u32));
  t->cur_stamp = 1u;
  if (!t->nodes || !t->dirty_a || !t->dirty_b || !t->stamp) {
    free(t->nodes); free(t->dirty_a); free(t->dirty_b); free(t->stamp); free(t);
    return NULL;
  }
  memset(t->nodes, 0, off * 32);
  for (int lv = 0; lv < d - 1; lv++) {
    size_t sz = t->level_sizes[lv];
    size_t nsz = t->level_sizes[lv + 1];
    u32 fl = (sz == 2) ? (4u | 8u) : 4u;
    u32* src = t->nodes + t->level_offsets[lv] * 8;
    u32* dst = t->nodes + t->level_offsets[lv + 1] * 8;
    for (size_t i = 0; i < nsz; i++) {
      if (2 * i + 1 < sz) {
        if (i > 0 && memcmp(src + 2 * i * 8, src, 64) == 0) {
          memcpy(dst + i * 8, dst, 32);
        } else {
          parent_unkeyed(src + 2 * i * 8, src + (2 * i + 1) * 8, fl, dst + i * 8);
        }
      } else {
        memcpy(dst + i * 8, src + 2 * i * 8, 32);
      }
    }
  }
  return t;
}

void inc_merkle_destroy_cpu(void* handle) {
  if (!handle) return;
  IncMerkleCPU* t = (IncMerkleCPU*)handle;
  free(t->nodes); free(t->dirty_a); free(t->dirty_b); free(t->stamp); free(t);
}

void inc_merkle_get_root_cpu(void* handle, uint8_t out[32]) {
  IncMerkleCPU* t = (IncMerkleCPU*)handle;
  memcpy(out, t->nodes + t->level_offsets[t->depth - 1] * 8, 32);
}

static inline int inc_merkle_update_impl(
    IncMerkleCPU* t,
    const u32* reset_slots, size_t n_reset,
    const u32* write_slots, const uint8_t* write_recs, size_t n_write,
    int nthreads, uint8_t out_root[32])
{
  u32* leaves = t->nodes;
  u32* cur_list = t->dirty_a;
  u32* nxt_list = t->dirty_b;
  u32* st = t->stamp;

  u32 tag = ++t->cur_stamp;
  if (tag == 0u) { memset(st, 0, t->n_slots * sizeof(u32)); tag = ++t->cur_stamp; }

  size_t m = 0;
  for (size_t i = 0; i < n_reset; i++) {
    u32 s = reset_slots[i];
    if (s >= t->n_slots) return -1;
    memset(leaves + (size_t)s * 8, 0, 32);
    u32 p = s >> 1;
    if (st[p] != tag) { st[p] = tag; cur_list[m++] = p; }
  }
  for (size_t i = 0; i < n_write; i++) {
    u32 s = write_slots[i];
    if (s >= t->n_slots) return -2;
    memcpy(leaves + (size_t)s * 8, write_recs + i * 32, 32);
    u32 p = s >> 1;
    if (st[p] != tag) { st[p] = tag; cur_list[m++] = p; }
  }

  for (int lv = 0; lv < t->depth - 1 && m > 0; lv++) {
    const size_t sz = t->level_sizes[lv];
    const u32 fl = (sz == 2) ? (4u | 8u) : 4u;
    const u32* src = t->nodes + t->level_offsets[lv] * 8;
    u32* dst = t->nodes + t->level_offsets[lv + 1] * 8;

#ifdef __AVX512F__
    if (m >= 16) {
      const size_t n_vec = m & ~(size_t)15;
      const size_t pair_limit = sz >> 1;
      #pragma omp parallel for num_threads(nthreads) schedule(static) if(nthreads > 1 && m >= 256)
      for (size_t bi = 0; bi < n_vec; bi += 16) {
        const u32* sp[16];
        u32* dp[16];
        int has_odd = 0;
        for (int j = 0; j < 16; j++) {
          u32 p = cur_list[bi + j];
          if ((size_t)p >= pair_limit) { has_odd = 1; break; }
          sp[j] = src + (size_t)(2u * p) * 8;
          dp[j] = dst + (size_t)p * 8;
        }
        if (!has_odd) {
          parent_x16_scatter(sp, dp, fl);
        } else {
          for (int j = 0; j < 16; j++) {
            u32 p = cur_list[bi + j];
            if ((size_t)(2u * p + 1u) < sz) {
              parent_unkeyed(src + (size_t)(2u * p) * 8, src + (size_t)(2u * p + 1u) * 8, fl, dst + (size_t)p * 8);
            } else {
              memcpy(dst + (size_t)p * 8, src + (size_t)(2u * p) * 8, 32);
            }
          }
        }
      }
      for (size_t i = n_vec; i < m; i++) {
        u32 p = cur_list[i];
        if ((size_t)(2u * p + 1u) < sz) {
          parent_unkeyed(src + (size_t)(2u * p) * 8, src + (size_t)(2u * p + 1u) * 8, fl, dst + (size_t)p * 8);
        } else {
          memcpy(dst + (size_t)p * 8, src + (size_t)(2u * p) * 8, 32);
        }
      }
    } else
#endif
    {
      #pragma omp parallel for num_threads(nthreads) schedule(static) if(nthreads > 1 && m >= 128)
      for (size_t i = 0; i < m; i++) {
        u32 p = cur_list[i];
        if ((size_t)(2u * p + 1u) < sz) {
          parent_unkeyed(src + (size_t)(2u * p) * 8, src + (size_t)(2u * p + 1u) * 8, fl, dst + (size_t)p * 8);
        } else {
          memcpy(dst + (size_t)p * 8, src + (size_t)(2u * p) * 8, 32);
        }
      }
    }

    if (lv + 1 >= t->depth - 1) break;
    tag = ++t->cur_stamp;
    if (tag == 0u) { memset(st, 0, t->n_slots * sizeof(u32)); tag = ++t->cur_stamp; }
    size_t nm = 0;
    for (size_t i = 0; i < m; i++) {
      u32 np = cur_list[i] >> 1;
      if (st[np] != tag) { st[np] = tag; nxt_list[nm++] = np; }
    }
    u32* tmp = cur_list; cur_list = nxt_list; nxt_list = tmp;
    m = nm;
  }

  memcpy(out_root, t->nodes + t->level_offsets[t->depth - 1] * 8, 32);
  return 0;
}

int step_rec_and_ledger_cpu(
    void* tree_handle,
    const int32_t* rows_i32,
    const uint64_t* req_ids_u64,
    const uint8_t* kv_digs,
    const uint8_t* imp_prod_refs,
    const uint8_t* hid_digs,
    size_t ni, size_t nw,
    u32 write_step, u64 batch_tag,
    const u32 k_rec[8],
    const int32_t* reset_slots_i32, size_t n_reset,
    uint8_t* out_recs, u32* slot_scratch, uint8_t out_lam[32],
    int nthreads)
{
  const size_t n = ni + nw;
  for (size_t i = 0; i < n; i++) slot_scratch[i] = (u32)rows_i32[i * 4 + 3];

#ifdef __AVX512F__
  const size_t n_vec = n & ~(size_t)15;
  #pragma omp parallel for num_threads(nthreads) schedule(static) if(nthreads > 1 && n_vec >= 256)
  for (size_t base = 0; base < n_vec; base += 16) {
    u32 b0[16][16] __attribute__((aligned(64)));
    u32 b1[16][16] __attribute__((aligned(64)));
    for (int j = 0; j < 16; j++) {
      const size_t idx = base + j;
      const int is_imp = (idx < ni);
      const uint8_t* aux = is_imp ? (imp_prod_refs + idx * 32) : (hid_digs + (idx - ni) * 32);
      memcpy(b0[j], kv_digs + idx * 32, 32);
      memcpy(b0[j] + 8, aux, 32);
      const u64 req = req_ids_u64[idx];
      b1[j][0] = is_imp ? 1u : 0u;
      b1[j][1] = write_step;
      b1[j][2] = (u32)rows_i32[idx * 4 + 3];
      b1[j][3] = (u32)(is_imp ? idx : (idx - ni));
      b1[j][4] = (u32)req;
      b1[j][5] = (u32)(req >> 32);
      b1[j][6] = (u32)rows_i32[idx * 4 + 1];
      b1[j][7] = (u32)rows_i32[idx * 4 + 2];
      b1[j][8] = (u32)batch_tag;
      b1[j][9] = (u32)(batch_tag >> 32);
      b1[j][10] = 0u; b1[j][11] = 0u; b1[j][12] = 0u; b1[j][13] = 0u; b1[j][14] = 0u; b1[j][15] = 0u;
    }
    __m512i m0[16], m1[16];
    for (int j = 0; j < 16; j++) {
      m0[j] = _mm512_load_si512(b0[j]);
      m1[j] = _mm512_load_si512(b1[j]);
    }
    transpose_16x16_u32(m0);
    transpose_16x16_u32(m1);
    __m512i cv[8];
    for (int k = 0; k < 8; k++) cv[k] = _mm512_set1_epi32((int)k_rec[k]);
    b3_compress_x16(cv, m0, 64u, 16u | 1u);
    b3_compress_x16(cv, m1, 40u, 16u | 2u | 8u);
    store_cv16_contig(cv, (u32*)(out_recs + base * 32));
  }
  const size_t tail_start = n_vec;
#else
  const size_t tail_start = 0;
#endif
  for (size_t idx = tail_start; idx < n; idx++) {
    const int is_imp = (idx < ni);
    const uint8_t* aux = is_imp ? (imp_prod_refs + idx * 32) : (hid_digs + (idx - ni) * 32);
    u32 cv[8];
    memcpy(cv, k_rec, 32);
    u32 m0[16], m1[16];
    memcpy(m0, kv_digs + idx * 32, 32);
    memcpy(m0 + 8, aux, 32);
    b3_compress_block(cv, m0, 64u, 16u | 1u);
    const u64 req = req_ids_u64[idx];
    m1[0] = is_imp ? 1u : 0u;
    m1[1] = write_step;
    m1[2] = (u32)rows_i32[idx * 4 + 3];
    m1[3] = (u32)(is_imp ? idx : (idx - ni));
    m1[4] = (u32)req;
    m1[5] = (u32)(req >> 32);
    m1[6] = (u32)rows_i32[idx * 4 + 1];
    m1[7] = (u32)rows_i32[idx * 4 + 2];
    m1[8] = (u32)batch_tag;
    m1[9] = (u32)(batch_tag >> 32);
    memset(m1 + 10, 0, 24);
    b3_compress_block(cv, m1, 40u, 16u | 2u | 8u);
    memcpy(out_recs + idx * 32, cv, 32);
  }

  return inc_merkle_update_impl(
      (IncMerkleCPU*)tree_handle,
      (const u32*)reset_slots_i32, n_reset,
      slot_scratch, out_recs, n,
      nthreads, out_lam);
}
