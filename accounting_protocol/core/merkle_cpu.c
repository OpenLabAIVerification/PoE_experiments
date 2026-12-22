// Fast CPU K5 unkeyed-parent odd-carry BLAKE3 Merkle root & M_t leaf batch hashers.
// Bit-identical to accounting_protocol.core.crypto_v3.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;

static const u32 IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static const int PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

static inline u32 rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }

static inline void g_fn(u32 s[16], int a, int b, int c, int d, u32 x, u32 y) {
  s[a] = s[a] + s[b] + x; s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y; s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 7);
}

static inline void b3_compress_block(u32 cv[8], const u32 m_in[16], u32 blen, u32 flags) {
  u32 s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      IV[0], IV[1], IV[2], IV[3], 0u, 0u, blen, flags,
  };
  u32 m[16];
  memcpy(m, m_in, 64);
  for (int r = 0; r < 7; r++) {
    g_fn(s, 0, 4,  8, 12, m[0],  m[1]);
    g_fn(s, 1, 5,  9, 13, m[2],  m[3]);
    g_fn(s, 2, 6, 10, 14, m[4],  m[5]);
    g_fn(s, 3, 7, 11, 15, m[6],  m[7]);
    g_fn(s, 0, 5, 10, 15, m[8],  m[9]);
    g_fn(s, 1, 6, 11, 12, m[10], m[11]);
    g_fn(s, 2, 7,  8, 13, m[12], m[13]);
    g_fn(s, 3, 4,  9, 14, m[14], m[15]);
    if (r < 6) {
      u32 t[16];
      for (int i = 0; i < 16; i++) t[i] = m[PERM[i]];
      memcpy(m, t, 64);
    }
  }
  for (int i = 0; i < 8; i++) cv[i] = s[i] ^ s[i + 8];
}

static inline void b3_hash_short(const uint8_t* msg, size_t len, uint8_t out[32]) {
  // Single-chunk unkeyed BLAKE3 (len <= 1024)
  u32 cv[8];
  memcpy(cv, IV, 32);
  size_t off = 0;
  size_t nblk = (len == 0) ? 1 : ((len + 63) / 64);
  for (size_t j = 0; j < nblk; j++) {
    uint8_t blk[64];
    size_t avail = (off < len) ? ((len - off < 64) ? (len - off) : 64) : 0;
    memset(blk, 0, 64);
    if (avail) memcpy(blk, msg + off, avail);
    u32 m[16];
    memcpy(m, blk, 64);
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

int merkle_root_leaves_cpu(const uint8_t* leaves, size_t n, uint8_t out[32]) {
  if (n == 0) {
    memset(out, 0, 32);
    return 0;
  }
  if (n == 1) {
    memcpy(out, leaves, 32);
    return 0;
  }
  size_t half = (n + 1) / 2;
  u32* buf_a = (u32*)malloc(half * 32);
  u32* buf_b = (u32*)malloc(((half + 1) / 2) * 32);
  if (!buf_a || !buf_b) {
    free(buf_a);
    free(buf_b);
    return -1;
  }
  const u32* src = (const u32*)leaves;
  u32* dst = buf_a;
  size_t cur_n = n;
  while (cur_n > 1) {
    const u32 fl = (cur_n == 2) ? (4u | 8u) : 4u;
    const size_t out_n = (cur_n + 1) / 2;
    for (size_t i = 0; i < out_n; i++) {
      const size_t li = i * 2;
      if (li + 1 < cur_n) {
        parent_unkeyed(src + li * 8, src + (li + 1) * 8, fl, dst + i * 8);
      } else {
        memcpy(dst + i * 8, src + li * 8, 32);
      }
    }
    if (out_n == 1) {
      memcpy(out, dst, 32);
      break;
    }
    src = dst;
    dst = (dst == buf_a) ? buf_b : buf_a;
    cur_n = out_n;
  }
  free(buf_a);
  free(buf_b);
  return 0;
}

// Batch compute M_t.imps_root directly from row arrays:
//   rows_i: int32 [ni, 4] (local_q, pos, tok, slot)
//   req_ids_i: uint64 [ni] (full 64-bit private request identity)
//   prod_refs: uint8 [ni, 32]
//   recs: uint8 [ni, 32]
int step_imps_root_cpu(
    const int32_t* rows_i, const uint64_t* req_ids_i,
    const uint8_t* prod_refs, const uint8_t* recs,
    size_t ni, uint8_t out[32])
{
  if (ni == 0) {
    memset(out, 0, 32);
    return 0;
  }
  uint8_t* leaves = (uint8_t*)malloc(ni * 32);
  if (!leaves) return -1;
  static const char DOM_IMP[16] = {'P','o','E','/','v','3','/','s','t','e','p','_','i','m','p','\0'};
  #pragma omp parallel for num_threads(4) schedule(static) if(ni >= 256)
  for (size_t j = 0; j < ni; j++) {
    uint8_t msg[96];
    memcpy(msg, DOM_IMP, 16);
    u32 ord = (u32)j;
    u32 slot = (u32)rows_i[j * 4 + 3];
    u64 req_id = req_ids_i[j];
    memcpy(msg + 16, &ord, 4);
    memcpy(msg + 20, &slot, 4);
    memcpy(msg + 24, &req_id, 8);
    memcpy(msg + 32, prod_refs + j * 32, 32);
    memcpy(msg + 64, recs + j * 32, 32);
    b3_hash_short(msg, 96, leaves + j * 32);
  }
  int rc = merkle_root_leaves_cpu(leaves, ni, out);
  free(leaves);
  return rc;
}

// Batch compute M_t.rows_root directly from row arrays:
//   rows_w: int32 [nw, 4] (local_q, pos, tok, slot)
//   req_ids_w: uint64 [nw] (full 64-bit private request identity)
//   prefix_refs: uint8 [nw, 32]
//   prefix_lens: uint32 [nw]
//   prev_gen_sids: uint8 [nw, 32]
//   prev_gen_steps: uint32 [nw]
//   prev_gen_ords: uint32 [nw]
//   recs: uint8 [nw, 32]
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
  uint8_t* leaves = (uint8_t*)malloc(nw * 32);
  if (!leaves) return -1;
  static const char DOM_ROW[16] = {'P','o','E','/','v','3','/','s','t','e','p','_','r','o','w','\0'};
  #pragma omp parallel for num_threads(4) schedule(static) if(nw >= 256)
  for (size_t j = 0; j < nw; j++) {
    uint8_t msg[148];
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
    b3_hash_short(msg, 148, leaves + j * 32);
  }
  int rc = merkle_root_leaves_cpu(leaves, nw, out);
  free(leaves);
  return rc;
}

// Compute sequential incremental prefix_ref chain for `n` tokens starting from `init_pref[32]`:
//   DOM_PREFIX_EXT = "PoE/v3/prefix_ext\0" (18 B) || prev_ref(32 B) || le32(tok) = 54 B (1 block).
int prefix_chain_cpu(
    const uint8_t init_pref[32], const int32_t* tokens, size_t n,
    uint8_t* out_prefs, uint8_t out_final[32])
{
  static const char DOM_PEXT[18] = {
      'P','o','E','/','v','3','/','p','r','e','f','i','x','_','e','x','t','\0'
  };
  uint8_t cur[32];
  memcpy(cur, init_pref, 32);
  uint8_t msg[54];
  memcpy(msg, DOM_PEXT, 18);
  for (size_t k = 0; k < n; k++) {
    u32 tok = (u32)tokens[k];
    memcpy(msg + 18, cur, 32);
    memcpy(msg + 50, &tok, 4);
    b3_hash_short(msg, 54, cur);
    if (out_prefs) memcpy(out_prefs + k * 32, cur, 32);
  }
  memcpy(out_final, cur, 32);
  return 0;
}

// Compute all `n` producer record references for an imported prompt prefix in C + OpenMP:
//   1. Sequential prefix_ref[k] from prefix_root_empty() (inclusive of token k).
//   2. Parallel prod_rec_ref(prod_sid, prod_steps[k], prod_slots[k], w_root, prefix_ref[k], k, enc_tag).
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

  static const char DOM_IMP_REF[14] = {'P','o','E','/','v','3','/','i','m','p','o','r','t','\0'};
  // Message layout: DOM_IMPORT(14) || prod_sid(32) || prod_step(4) || slot(4) || w_root(32) || pref(32) || pos(4) || enc(4) = 126 B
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
  free(prefs);
  return 0;
}
