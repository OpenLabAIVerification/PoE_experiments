// merkle_v3.cu — Single-hash BLAKE3 GPU kernels for Accounting Protocol v3 (SPEC.md §3).
//
//   - Level-by-level odd-carry Merkle tree over 1-KiB chunks (optional leaf key, ALWAYS unkeyed internal parents).
//   - Canonical unkeyed KV slot Merkle root `kv_dig` (matching identically across compatible prefill/decode workers
//     without sharing K_rec!) + keyed 104-byte (2-compression) typed KV record BLAKE3_K_rec(kv_dig || aux_dig || hdr[40 B]).
//   - On-the-fly pre-lm_head hidden-row Merkle digest kernel `hid_digests_v3_kernel` (unkeyed; no challenged hid buffer).
#include <cuda_runtime.h>
#include <stdint.h>

typedef unsigned long long u64;
typedef unsigned int u32;

__constant__ u32 B3_IV[8] = {
  0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
  0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static constexpr u32 F_CHUNK_START = 1u << 0;
static constexpr u32 F_CHUNK_END   = 1u << 1;
static constexpr u32 F_PARENT      = 1u << 2;
static constexpr u32 F_ROOT        = 1u << 3;
static constexpr u32 F_KEYED_HASH  = 1u << 4;

__device__ __forceinline__ u32 rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }

__device__ __forceinline__ void g_fn(u32* s, int a, int b, int c, int d, u32 x, u32 y) {
  s[a] = s[a] + s[b] + x; s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y; s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];     s[b] = rotr32(s[b] ^ s[c], 7);
}

__device__ __forceinline__ void b3_round(u32* s, const u32* m) {
  g_fn(s, 0, 4,  8, 12, m[0],  m[1]);  g_fn(s, 1, 5,  9, 13, m[2],  m[3]);
  g_fn(s, 2, 6, 10, 14, m[4],  m[5]);  g_fn(s, 3, 7, 11, 15, m[6],  m[7]);
  g_fn(s, 0, 5, 10, 15, m[8],  m[9]);  g_fn(s, 1, 6, 11, 12, m[10], m[11]);
  g_fn(s, 2, 7,  8, 13, m[12], m[13]); g_fn(s, 3, 4,  9, 14, m[14], m[15]);
}

__device__ __forceinline__ void b3_permute(u32* m) {
  u32 t[16];
  t[0]=m[2];  t[1]=m[6];  t[2]=m[3];   t[3]=m[10];
  t[4]=m[7];  t[5]=m[0];  t[6]=m[4];   t[7]=m[13];
  t[8]=m[1];  t[9]=m[11]; t[10]=m[12]; t[11]=m[5];
  t[12]=m[9]; t[13]=m[14];t[14]=m[15]; t[15]=m[8];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = t[i];
}

__device__ __forceinline__ void b3_compress(u32 cv[8], const u32 block[16], u64 counter, u32 block_len, u32 flags) {
  u32 s[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) s[i] = cv[i];
  s[8]  = B3_IV[0]; s[9]  = B3_IV[1]; s[10] = B3_IV[2]; s[11] = B3_IV[3];
  s[12] = (u32)counter; s[13] = (u32)(counter >> 32); s[14] = block_len; s[15] = flags;
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = block[i];
  b3_round(s, m);
  #pragma unroll
  for (int r = 1; r < 7; r++) { b3_permute(m); b3_round(s, m); }
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = s[i] ^ s[i + 8];
}

__device__ __forceinline__ void load_block_padded(const uint8_t* ptr, u64 avail, u32 out[16]) {
  if (avail >= 64) {
    if ((((uintptr_t)ptr) & 3u) == 0u) {
      const u32* w = (const u32*)ptr;
      #pragma unroll
      for (int i = 0; i < 16; i++) out[i] = w[i];
    } else {
      #pragma unroll
      for (int i = 0; i < 16; i++) {
        out[i] = (u32)ptr[4*i] | ((u32)ptr[4*i+1]<<8) | ((u32)ptr[4*i+2]<<16) | ((u32)ptr[4*i+3]<<24);
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 16; i++) out[i] = 0;
    for (u64 i = 0; i < avail; i++) out[i >> 2] |= ((u32)ptr[i]) << ((i & 3u) * 8u);
  }
}

__global__ void chunks_v3_kernel(const uint8_t* __restrict__ data, u64 nbytes, u64 nchunks,
                                 u64 chunk_offset, int is_single_chunk_tree,
                                 const u32* __restrict__ key_words, u32* __restrict__ out_cvs) {
  const u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nchunks) return;
  u32 cv[8];
  u32 base_fl = 0;
  if (key_words != nullptr) {
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = key_words[i];
    base_fl = F_KEYED_HASH;
  } else {
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
  }
  const u64 off = c * 1024ull;
  const u64 rem = (off < nbytes) ? ((nbytes - off < 1024ull) ? (nbytes - off) : 1024ull) : 0ull;
  const u32 nblk = (rem == 0) ? 1u : (u32)((rem + 63ull) >> 6);
  const bool is_root = (is_single_chunk_tree != 0);
  const u64 counter = chunk_offset + c;
  for (u32 j = 0; j < nblk; j++) {
    const u64 boff = (u64)j * 64ull;
    const u64 avail = (boff < rem) ? ((rem - boff < 64ull) ? (rem - boff) : 64ull) : 0ull;
    u32 blk[16];
    load_block_padded(data + off + boff, avail, blk);
    u32 fl = base_fl;
    if (j == 0) fl |= F_CHUNK_START;
    if (j == nblk - 1) fl |= F_CHUNK_END | (is_root ? F_ROOT : 0u);
    b3_compress(cv, blk, counter, (u32)avail, fl);
  }
  u32* dst = out_cvs + c * 8ull;
  #pragma unroll
  for (int i = 0; i < 8; i++) dst[i] = cv[i];
}

__global__ void reduce_level_unkeyed_kernel(const u32* __restrict__ src, u64 n, int allow_root, u32* __restrict__ dst) {
  const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  const u64 out_n = (n + 1ull) >> 1;
  if (i >= out_n) return;
  const u64 left_idx = i * 2ull;
  if (left_idx + 1ull >= n) {
    const u32* a = src + left_idx * 8ull;
    u32* d = dst + i * 8ull;
    #pragma unroll
    for (int k = 0; k < 8; k++) d[k] = a[k];
    return;
  }
  u32 blk[16];
  const u32* a = src + left_idx * 8ull;
  const u32* b = src + (left_idx + 1ull) * 8ull;
  #pragma unroll
  for (int k = 0; k < 8; k++) { blk[k] = a[k]; blk[8 + k] = b[k]; }
  u32 cv[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = B3_IV[k];
  const u32 fl = F_PARENT | ((allow_root && n == 2ull) ? F_ROOT : 0u);
  b3_compress(cv, blk, 0ull, 64u, fl);
  u32* d = dst + i * 8ull;
  #pragma unroll
  for (int k = 0; k < 8; k++) d[k] = cv[k];
}

// Compute canonical unkeyed BLAKE3 Merkle digest for each row of [n_rows, row_bytes] (e.g. pre-lm_head hidden rows).
// Requires nchunks = (row_bytes + 1023) / 1024 <= 64.
__global__ void hid_digests_v3_kernel(
    const uint8_t* __restrict__ rows_base,
    u64 row_stride_bytes,
    u32 row_bytes,
    u32 n_rows,
    u32* __restrict__ out_digs)
{
  __shared__ u32 sh[64][8];
  const u32 row = blockIdx.x;
  if (row >= n_rows) return;
  const u32 nchunks = (row_bytes == 0u) ? 1u : ((row_bytes + 1023u) >> 10);
  const u32 tid = threadIdx.x;

  if (tid < nchunks) {
    const uint8_t* base = rows_base + (u64)row * row_stride_bytes;
    const u32 off = tid * 1024u;
    const u32 rem = (off < row_bytes) ? ((row_bytes - off < 1024u) ? (row_bytes - off) : 1024u) : 0u;
    const u32 nblk = (rem == 0u) ? 1u : ((rem + 63u) >> 6);
    const bool is_root = (nchunks == 1u);
    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    for (u32 j = 0; j < nblk; j++) {
      const u32 boff = j * 64u;
      const u32 avail = (boff < rem) ? ((rem - boff < 64u) ? (rem - boff) : 64u) : 0u;
      u32 blk[16];
      load_block_padded(base + off + boff, avail, blk);
      u32 fl = 0u;
      if (j == 0u) fl |= F_CHUNK_START;
      if (j == nblk - 1u) fl |= F_CHUNK_END | (is_root ? F_ROOT : 0u);
      b3_compress(cv, blk, (u64)tid, avail, fl);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) sh[tid][i] = cv[i];
  }
  __syncthreads();

  u32 cur_n = nchunks;
  while (cur_n > 1u) {
    const u32 nxt_n = (cur_n + 1u) >> 1;
    u32 tmp[8];
    if (tid < nxt_n) {
      const u32 left = tid * 2u;
      if (left + 1u < cur_n) {
        u32 blk[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = sh[left][i]; blk[8 + i] = sh[left + 1u][i]; }
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = B3_IV[i];
        b3_compress(tmp, blk, 0ull, 64u, F_PARENT | ((cur_n == 2u) ? F_ROOT : 0u));
      } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = sh[left][i];
      }
    }
    __syncthreads();
    if (tid < nxt_n) {
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[tid][i] = tmp[i];
    }
    __syncthreads();
    cur_n = nxt_n;
  }

  if (tid == 0u) {
    u32* dst = out_digs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = sh[0][i];
  }
}

// v3 typed KV record kernel: one block per written/imported row.
// Computes CANONICAL UNKEYED per-slot KV Merkle root `kv_dig` (1-KiB chunks across L layers,
// unkeyed internal parents), then KEYED 2-compression record BLAKE3_K_rec(kv_dig[32 B] || aux_dig[32 B] || hdr[40 B]).
__global__ void kv_records_v3_kernel(
    const uint8_t* __restrict__ kv_base,
    u64 layer_bytes, u32 L, u32 slot_bytes,
    const u32* __restrict__ origin_kinds,
    u32 write_step,
    const u32* __restrict__ slots,
    const u32* __restrict__ batch_row_ords,
    const u64* __restrict__ req_ids,
    const u32* __restrict__ pos_arr,
    const u32* __restrict__ tok_arr,
    const u64* __restrict__ batch_tags,
    const u32* __restrict__ aux_digs,
    u32 n_rows,
    const u32* __restrict__ k_rec,
    u32* __restrict__ out_recs,
    u32* __restrict__ out_kv_digs_or_null,
    u32* __restrict__ ledger_or_null)
{
  __shared__ u32 sh[512][8];
  const u32 row = blockIdx.x;
  if (row >= n_rows) return;
  const u32 s = slots[row];
  const u32 cpl = slot_bytes >> 10;
  const u32 nchunks = L * cpl;
  const u32 tid = threadIdx.x;

  // Canonical UNKEYED 1-KiB chunk leaves for kv_dig (cross-unit interoperable!)
  if (tid < nchunks) {
    const u32 layer = tid / cpl;
    const u32 sub   = tid - layer * cpl;
    const uint8_t* ptr = kv_base + (u64)layer * layer_bytes + (u64)s * slot_bytes + (u64)sub * 1024ull;
    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    const bool is_root = (nchunks == 1u);
    #pragma unroll
    for (u32 j = 0; j < 16; j++) {
      u32 blk[16];
      load_block_padded(ptr + j * 64u, 64u, blk);
      u32 fl = 0u;
      if (j == 0) fl |= F_CHUNK_START;
      if (j == 15) fl |= F_CHUNK_END | (is_root ? F_ROOT : 0u);
      b3_compress(cv, blk, (u64)tid, 64u, fl);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) sh[tid][i] = cv[i];
  }
  __syncthreads();

  u32 cur_n = nchunks;
  while (cur_n > 1u) {
    const u32 nxt_n = (cur_n + 1u) >> 1;
    u32 tmp[8];
    if (tid < nxt_n) {
      const u32 left = tid * 2u;
      if (left + 1u < cur_n) {
        u32 blk[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = sh[left][i]; blk[8 + i] = sh[left + 1u][i]; }
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = B3_IV[i];
        b3_compress(tmp, blk, 0ull, 64u, F_PARENT | ((cur_n == 2u) ? F_ROOT : 0u));
      } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = sh[left][i];
      }
    }
    __syncthreads();
    if (tid < nxt_n) {
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[tid][i] = tmp[i];
    }
    __syncthreads();
    cur_n = nxt_n;
  }

  // Keyed 2-compression 104-byte outer record: BLAKE3_K_rec(kv_dig[32 B] || aux_dig[32 B] || hdr[40 B])
  if (tid == 0) {
    if (out_kv_digs_or_null != nullptr) {
      u32* kdst = out_kv_digs_or_null + (u64)row * 8ull;
      #pragma unroll
      for (int i = 0; i < 8; i++) kdst[i] = sh[0][i];
    }
    u32 blk0[16];
    const u32* aux = aux_digs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) { blk0[i] = sh[0][i]; blk0[8 + i] = aux[i]; }

    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = k_rec[i];
    b3_compress(cv, blk0, 0ull, 64u, F_KEYED_HASH | F_CHUNK_START);

    u32 blk1[16];
    const u64 req = req_ids[row];
    const u64 btag = batch_tags[row];
    blk1[0]  = origin_kinds[row];
    blk1[1]  = write_step;
    blk1[2]  = s;
    blk1[3]  = batch_row_ords[row];
    blk1[4]  = (u32)req;
    blk1[5]  = (u32)(req >> 32);
    blk1[6]  = pos_arr[row];
    blk1[7]  = tok_arr[row];
    blk1[8]  = (u32)btag;
    blk1[9]  = (u32)(btag >> 32);
    blk1[10] = 0u; blk1[11] = 0u; blk1[12] = 0u; blk1[13] = 0u; blk1[14] = 0u; blk1[15] = 0u;

    b3_compress(cv, blk1, 0ull, 40u, F_KEYED_HASH | F_CHUNK_END | F_ROOT);

    u32* dst = out_recs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = cv[i];
    if (ledger_or_null != nullptr) {
      u32* ldst = ledger_or_null + (u64)s * 8ull;
      #pragma unroll
      for (int i = 0; i < 8; i++) ldst[i] = cv[i];
    }
  }
}

// Fast coalesced 1-warp-per-slot KV record kernel (nchunks <= 256, 16-byte aligned KV rows).
// Loads each 1-KiB chunk via 2 fully coalesced 512-byte uint4 warp bursts into bank-conflict-free
// shared memory (stage[32][257]), then hashes all 32 chunks concurrently across all 32 warp lanes.
__global__ void __launch_bounds__(32) kv_records_v3_coalesced_kernel(
    const uint8_t* __restrict__ kv_base,
    u64 layer_bytes, u32 L, u32 slot_bytes,
    const u32* __restrict__ origin_kinds,
    u32 write_step,
    const u32* __restrict__ slots,
    const u32* __restrict__ batch_row_ords,
    const u64* __restrict__ req_ids,
    const u32* __restrict__ pos_arr,
    const u32* __restrict__ tok_arr,
    const u64* __restrict__ batch_tags,
    const u32* __restrict__ aux_digs,
    u32 n_rows,
    const u32* __restrict__ k_rec,
    u32* __restrict__ out_recs,
    u32* __restrict__ out_kv_digs_or_null,
    u32* __restrict__ ledger_or_null)
{
  __shared__ u32 stage[32][257]; // 32,896 B, odd stride 257 => zero bank conflicts across 32 lanes
  __shared__ u32 sh[256][8];     //  8,192 B (total 41,088 B <= 48 KiB static smem)
  const u32 row = blockIdx.x;
  if (row >= n_rows) return;
  const u32 s = slots[row];
  const u32 cpl = slot_bytes >> 10;
  const u32 nchunks = L * cpl;
  const u32 t = threadIdx.x; // 0..31
  const bool is_single = (nchunks == 1u);

  for (u32 base = 0u; base < nchunks; base += 32u) {
    const u32 batch = (nchunks - base < 32u) ? (nchunks - base) : 32u;
    // Step 1: 32 lanes cooperatively load each 1-KiB chunk with 2 coalesced 512-byte uint4 bursts!
    for (u32 k = 0u; k < batch; k++) {
      const u32 c = base + k;
      const u32 layer = c / cpl;
      const u32 sub = c - layer * cpl;
      const uint4* gptr = (const uint4*)(kv_base + (u64)layer * layer_bytes + (u64)s * slot_bytes + (u64)sub * 1024ull);
      const uint4 v0 = gptr[t];
      const uint4 v1 = gptr[32u + t];
      u32* dst = stage[k];
      dst[4u * t + 0u] = v0.x; dst[4u * t + 1u] = v0.y; dst[4u * t + 2u] = v0.z; dst[4u * t + 3u] = v0.w;
      dst[128u + 4u * t + 0u] = v1.x; dst[128u + 4u * t + 1u] = v1.y;
      dst[128u + 4u * t + 2u] = v1.z; dst[128u + 4u * t + 3u] = v1.w;
    }
    __syncwarp();
    // Step 2: Each lane hashes its own chunk `base + t` from bank-conflict-free shared memory!
    if (t < batch) {
      const u32 c = base + t;
      const u32* src = stage[t];
      u32 cv[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
      for (u32 j = 0u; j < 16u; j++) {
        u32 blk[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) blk[i] = src[j * 16u + i];
        u32 fl = 0u;
        if (j == 0u) fl |= F_CHUNK_START;
        if (j == 15u) fl |= F_CHUNK_END | (is_single ? F_ROOT : 0u);
        b3_compress(cv, blk, (u64)c, 64u, fl);
      }
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[c][i] = cv[i];
    }
    __syncwarp();
  }

  // Step 3: Unkeyed odd-carry tree reduction inside the warp
  u32 cur_n = nchunks;
  while (cur_n > 1u) {
    const u32 nxt_n = (cur_n + 1u) >> 1;
    const u32 fl_root = (cur_n == 2u) ? (F_PARENT | F_ROOT) : F_PARENT;
    for (u32 idx = t; idx < nxt_n; idx += 32u) {
      const u32 left = idx * 2u;
      u32 tmp[8];
      if (left + 1u < cur_n) {
        u32 blk[16];
        #pragma unroll
        for (int i = 0; i < 8; i++) { blk[i] = sh[left][i]; blk[8 + i] = sh[left + 1u][i]; }
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = B3_IV[i];
        b3_compress(tmp, blk, 0ull, 64u, fl_root);
      } else {
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = sh[left][i];
      }
      // Safe overwrite when processing rounds sequentially? Wait: idx < left for idx > 0!
      // For multi-iteration (nxt_n > 32), write to stage[0][...] or syncwarp per 32?
      // Since left = 2*idx >= idx+1 for all idx>=1, stage[idx >> 3] buffers safely across iterations!
      u32* buf = stage[0] + idx * 8u;
      #pragma unroll
      for (int i = 0; i < 8; i++) buf[i] = tmp[i];
    }
    __syncwarp();
    for (u32 idx = t; idx < nxt_n; idx += 32u) {
      const u32* buf = stage[0] + idx * 8u;
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[idx][i] = buf[i];
    }
    __syncwarp();
    cur_n = nxt_n;
  }

  // Step 4: Keyed 2-compression 104-byte outer record
  if (t == 0u) {
    if (out_kv_digs_or_null != nullptr) {
      u32* kdst = out_kv_digs_or_null + (u64)row * 8ull;
      #pragma unroll
      for (int i = 0; i < 8; i++) kdst[i] = sh[0][i];
    }
    u32 blk0[16];
    const u32* aux = aux_digs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) { blk0[i] = sh[0][i]; blk0[8 + i] = aux[i]; }

    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = k_rec[i];
    b3_compress(cv, blk0, 0ull, 64u, F_KEYED_HASH | F_CHUNK_START);

    u32 blk1[16];
    const u64 req = req_ids[row];
    const u64 btag = batch_tags[row];
    blk1[0]  = origin_kinds[row];
    blk1[1]  = write_step;
    blk1[2]  = s;
    blk1[3]  = batch_row_ords[row];
    blk1[4]  = (u32)req;
    blk1[5]  = (u32)(req >> 32);
    blk1[6]  = pos_arr[row];
    blk1[7]  = tok_arr[row];
    blk1[8]  = (u32)btag;
    blk1[9]  = (u32)(btag >> 32);
    blk1[10] = 0u; blk1[11] = 0u; blk1[12] = 0u; blk1[13] = 0u; blk1[14] = 0u; blk1[15] = 0u;

    b3_compress(cv, blk1, 0ull, 40u, F_KEYED_HASH | F_CHUNK_END | F_ROOT);

    u32* dst = out_recs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = cv[i];
    if (ledger_or_null != nullptr) {
      u32* ldst = ledger_or_null + (u64)s * 8ull;
      #pragma unroll
      for (int i = 0; i < 8; i++) ldst[i] = cv[i];
    }
  }
}

extern "C" {

int launch_merkle_root_v3(
    const uint8_t* data, u64 nbytes,
    const u32* key_words_or_null,
    u32* buf_a, u32* buf_b,
    u32* out_root,
    cudaStream_t stream)
{
  const u64 nchunks = (nbytes == 0ull) ? 1ull : ((nbytes + 1023ull) >> 10);
  const u32 tpb = 256u;
  chunks_v3_kernel<<<(unsigned)((nchunks + tpb - 1ull) / tpb), tpb, 0, stream>>>(
      data, nbytes, nchunks, 0ull, (nchunks == 1ull) ? 1 : 0, key_words_or_null, buf_a);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  u32* src = buf_a;
  u32* dst = buf_b;
  u64 cur = nchunks;
  while (cur > 1ull) {
    const u64 nxt = (cur + 1ull) >> 1;
    reduce_level_unkeyed_kernel<<<(unsigned)((nxt + tpb - 1ull) / tpb), tpb, 0, stream>>>(src, cur, 1, dst);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    u32* tmp = src; src = dst; dst = tmp;
    cur = nxt;
  }
  return (int)cudaMemcpyAsync(out_root, src, 32, cudaMemcpyDeviceToDevice, stream);
}

int launch_subtree_cv_v3(
    const uint8_t* data, u64 nbytes, u64 chunk_offset,
    const u32* key_words_or_null,
    u32* buf_a, u32* buf_b,
    u32* out_cv,
    cudaStream_t stream)
{
  const u64 nchunks = (nbytes == 0ull) ? 1ull : ((nbytes + 1023ull) >> 10);
  const u32 tpb = 256u;
  chunks_v3_kernel<<<(unsigned)((nchunks + tpb - 1ull) / tpb), tpb, 0, stream>>>(
      data, nbytes, nchunks, chunk_offset, 0, key_words_or_null, buf_a);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  u32* src = buf_a;
  u32* dst = buf_b;
  u64 cur = nchunks;
  while (cur > 1ull) {
    const u64 nxt = (cur + 1ull) >> 1;
    reduce_level_unkeyed_kernel<<<(unsigned)((nxt + tpb - 1ull) / tpb), tpb, 0, stream>>>(src, cur, 0, dst);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    u32* tmp = src; src = dst; dst = tmp;
    cur = nxt;
  }
  return (int)cudaMemcpyAsync(out_cv, src, 32, cudaMemcpyDeviceToDevice, stream);
}

int launch_subtree_levels_v3(
    const uint8_t* data, u64 nbytes, u64 chunk_offset,
    const u32* key_words_or_null,
    u32* level_bufs_flat,
    cudaStream_t stream)
{
  const u64 nchunks = (nbytes == 0ull) ? 1ull : ((nbytes + 1023ull) >> 10);
  const u32 tpb = 256u;
  chunks_v3_kernel<<<(unsigned)((nchunks + tpb - 1ull) / tpb), tpb, 0, stream>>>(
      data, nbytes, nchunks, chunk_offset, 0, key_words_or_null, level_bufs_flat);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  u32* src = level_bufs_flat;
  u64 cur = nchunks;
  while (cur > 1ull) {
    const u64 nxt = (cur + 1ull) >> 1;
    u32* dst = src + cur * 8ull;
    reduce_level_unkeyed_kernel<<<(unsigned)((nxt + tpb - 1ull) / tpb), tpb, 0, stream>>>(src, cur, 0, dst);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    src = dst;
    cur = nxt;
  }
  return 0;
}

int launch_merkle_levels_v3(
    const uint8_t* data, u64 nbytes,
    const u32* key_words_or_null,
    u32* level_bufs_flat,
    cudaStream_t stream)
{
  const u64 nchunks = (nbytes == 0ull) ? 1ull : ((nbytes + 1023ull) >> 10);
  const u32 tpb = 256u;
  chunks_v3_kernel<<<(unsigned)((nchunks + tpb - 1ull) / tpb), tpb, 0, stream>>>(
      data, nbytes, nchunks, 0ull, (nchunks == 1ull) ? 1 : 0, key_words_or_null, level_bufs_flat);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  u32* src = level_bufs_flat;
  u64 cur = nchunks;
  while (cur > 1ull) {
    const u64 nxt = (cur + 1ull) >> 1;
    u32* dst = src + cur * 8ull;
    reduce_level_unkeyed_kernel<<<(unsigned)((nxt + tpb - 1ull) / tpb), tpb, 0, stream>>>(src, cur, 1, dst);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    src = dst;
    cur = nxt;
  }
  return 0;
}

__global__ void hid_digests_coalesced_v3_kernel(
    const uint8_t* __restrict__ rows_base,
    u64 row_stride_bytes, u32 row_bytes, u32 n_rows, u32* __restrict__ out_digs);

int launch_hid_digests_v3(
    const uint8_t* rows_base, u64 row_stride_bytes, u32 row_bytes, u32 n_rows,
    u32* out_digs, cudaStream_t stream)
{
  if (n_rows == 0u) return 0;
  if (row_bytes > 0u && (row_bytes & 1023u) == 0u && row_bytes <= 32768u &&
      (((uintptr_t)rows_base) & 15u) == 0u && (row_stride_bytes & 15u) == 0u) {
    hid_digests_coalesced_v3_kernel<<<n_rows, 32, 0, stream>>>(
        rows_base, row_stride_bytes, row_bytes, n_rows, out_digs);
    return (int)cudaGetLastError();
  }
  const u32 nchunks = (row_bytes == 0u) ? 1u : ((row_bytes + 1023u) >> 10);
  if (nchunks > 64u) return -1;
  u32 tpb = 32u;
  while (tpb < nchunks) tpb <<= 1;
  hid_digests_v3_kernel<<<n_rows, tpb, 0, stream>>>(rows_base, row_stride_bytes, row_bytes, n_rows, out_digs);
  return (int)cudaGetLastError();
}

int launch_kv_records_v3(
    const uint8_t* kv_base, u64 layer_bytes, u32 L, u32 slot_bytes,
    const u32* origin_kinds, u32 write_step, const u32* slots, const u32* batch_row_ords,
    const u64* req_ids, const u32* pos_arr, const u32* tok_arr, const u64* batch_tags,
    const u32* aux_digs, u32 n_rows, const u32* k_rec,
    u32* out_recs, u32* out_kv_digs_or_null, u32* ledger_or_null, cudaStream_t stream)
{
  if (n_rows == 0) return 0;
  const u32 nchunks = L * (slot_bytes >> 10);
  if (nchunks == 0 || nchunks > 512) return -1;
  if (nchunks <= 256u && ((uintptr_t)kv_base & 15u) == 0u && (layer_bytes & 15u) == 0u && (slot_bytes & 1023u) == 0u) {
    kv_records_v3_coalesced_kernel<<<n_rows, 32, 0, stream>>>(
        kv_base, layer_bytes, L, slot_bytes,
        origin_kinds, write_step, slots, batch_row_ords,
        req_ids, pos_arr, tok_arr, batch_tags, aux_digs, n_rows,
        k_rec, out_recs, out_kv_digs_or_null, ledger_or_null);
    return (int)cudaGetLastError();
  }
  u32 tpb = 32;
  while (tpb < nchunks) tpb <<= 1;
  kv_records_v3_kernel<<<n_rows, tpb, 0, stream>>>(
      kv_base, layer_bytes, L, slot_bytes,
      origin_kinds, write_step, slots, batch_row_ords,
      req_ids, pos_arr, tok_arr, batch_tags, aux_digs, n_rows,
      k_rec, out_recs, out_kv_digs_or_null, ledger_or_null);
  return (int)cudaGetLastError();
}

int launch_zero_ledger_slots_v3(
    u32* ledger, const u32* reset_slots, u32 n_reset, cudaStream_t stream);

__global__ void zero_ledger_slots_v3_kernel(u32* __restrict__ ledger, const u32* __restrict__ reset_slots, u32 n_reset) {
  const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_reset) return;
  const u32 s = reset_slots[i];
  u32* dst = ledger + (u64)s * 8ull;
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = 0u;
}

int launch_zero_ledger_slots_v3(
    u32* ledger, const u32* reset_slots, u32 n_reset, cudaStream_t stream)
{
  if (n_reset == 0u) return 0;
  const u32 tpb = 256u;
  zero_ledger_slots_v3_kernel<<<(n_reset + tpb - 1u) / tpb, tpb, 0, stream>>>(ledger, reset_slots, n_reset);
  return (int)cudaGetLastError();
}

// Unkeyed odd-carry Merkle root directly over `n_leaves` 32-byte leaves (e.g. Λ_t over led[0..N_slots-1]).
int launch_merkle_leaves_root_v3(
    const u32* leaves, u64 n_leaves, u32* scratch_a, u32* scratch_b, u32* out_root, cudaStream_t stream)
{
  if (n_leaves == 0ull) return -1;
  if (n_leaves == 1ull) {
    cudaError_t err = cudaMemcpyAsync(out_root, leaves, 32, cudaMemcpyDeviceToDevice, stream);
    return (int)err;
  }
  const u32 tpb = 256u;
  const u32* src = leaves;
  u32* dst = scratch_a;
  u64 cur = n_leaves;
  while (cur > 1ull) {
    const u64 out_n = (cur + 1ull) >> 1;
    u32* target = (out_n == 1ull) ? out_root : dst;
    reduce_level_unkeyed_kernel<<<(unsigned)((out_n + tpb - 1ull) / tpb), tpb, 0, stream>>>(src, cur, 1, target);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (out_n == 1ull) break;
    src = target;
    dst = (target == scratch_a) ? scratch_b : scratch_a;
    cur = out_n;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Data-plane split kernels: coalesced hid_dig (1 warp/row) and adaptive kv_dig
// (4-warp/slot dynamic smem for n <= 64; 1-warp/slot for n > 64). Zero K_rec on GPU.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void m2_parent_node(const u32* a, const u32* b, u32 fl, u32* dst) {
  u32 blk[16];
  #pragma unroll
  for (int k = 0; k < 8; k++) { blk[k] = a[k]; blk[8 + k] = b[k]; }
  u32 cv[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = B3_IV[k];
  b3_compress(cv, blk, 0ull, 64u, fl);
  #pragma unroll
  for (int k = 0; k < 8; k++) dst[k] = cv[k];
}

__global__ void __launch_bounds__(32) hid_digests_coalesced_v3_kernel(
    const uint8_t* __restrict__ rows_base,
    u64 row_stride_bytes, u32 row_bytes, u32 n_rows, u32* __restrict__ out_digs)
{
  __shared__ u32 stage[16][257];
  __shared__ u32 sh[32][8];
  const u32 row = blockIdx.x;
  if (row >= n_rows) return;
  const u32 nchunks = row_bytes >> 10;
  const u32 t = threadIdx.x;
  const uint8_t* base = rows_base + (u64)row * row_stride_bytes;

  for (u32 c0 = 0u; c0 < nchunks; c0 += 16u) {
    const u32 batch = (nchunks - c0 < 16u) ? (nchunks - c0) : 16u;
    for (u32 k = 0u; k < batch; k++) {
      const uint4* gptr = (const uint4*)(base + (u64)(c0 + k) * 1024ull);
      const uint4 v0 = gptr[t];
      const uint4 v1 = gptr[32u + t];
      u32* dst = stage[k];
      dst[4u * t + 0u] = v0.x; dst[4u * t + 1u] = v0.y; dst[4u * t + 2u] = v0.z; dst[4u * t + 3u] = v0.w;
      dst[128u + 4u * t + 0u] = v1.x; dst[128u + 4u * t + 1u] = v1.y;
      dst[128u + 4u * t + 2u] = v1.z; dst[128u + 4u * t + 3u] = v1.w;
    }
    __syncwarp();
    if (t < batch) {
      const u32 c = c0 + t;
      const u32* src = stage[t];
      u32 cv[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
      for (u32 j = 0u; j < 16u; j++) {
        u32 blk[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) blk[i] = src[j * 16u + i];
        u32 fl = (j == 0u ? F_CHUNK_START : 0u) | (j == 15u ? (F_CHUNK_END | (nchunks == 1u ? F_ROOT : 0u)) : 0u);
        b3_compress(cv, blk, (u64)c, 64u, fl);
      }
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[c][i] = cv[i];
    }
    __syncwarp();
  }

  u32 cur = nchunks;
  while (cur > 1u) {
    const u32 nxt = (cur + 1u) >> 1;
    const u32 fl = F_PARENT | ((cur == 2u) ? F_ROOT : 0u);
    u32 tmp[8];
    if (t < nxt) {
      const u32 li = t * 2u;
      if (li + 1u < cur) m2_parent_node(sh[li], sh[li + 1u], fl, tmp);
      else {
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = sh[li][i];
      }
    }
    __syncwarp();
    if (t < nxt) {
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[t][i] = tmp[i];
    }
    __syncwarp();
    cur = nxt;
  }
  if (t == 0u) {
    u32* dst = out_digs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = sh[0][i];
  }
}

__global__ void __launch_bounds__(128) kv_dig_4warp_coalesced_v3_kernel(
    const uint8_t* __restrict__ kv_base,
    u64 layer_bytes, u32 L, u32 slot_bytes,
    const u32* __restrict__ slots, u32 n_rows, u32* __restrict__ out_kv_digs)
{
  extern __shared__ u32 dyn_smem[]; // [128][257] = 131,584 B
  __shared__ u32 sh[128][8];
  const u32 row = blockIdx.x;
  if (row >= n_rows) return;
  const u32 s = slots[row];
  const u32 cpl = slot_bytes >> 10;
  const u32 nchunks = L * cpl;
  const u32 tid = threadIdx.x;
  const u32 wid = tid >> 5;
  const u32 lane = tid & 31u;

  const u32 c_base = wid * 32u;
  if (c_base < nchunks) {
    const u32 batch = (nchunks - c_base < 32u) ? (nchunks - c_base) : 32u;
    for (u32 k = 0u; k < batch; k++) {
      const u32 c = c_base + k;
      const u32 layer = c / cpl;
      const u32 sub = c - layer * cpl;
      const uint4* gptr = (const uint4*)(kv_base + (u64)layer * layer_bytes + (u64)s * slot_bytes + (u64)sub * 1024ull);
      const uint4 v0 = gptr[lane];
      const uint4 v1 = gptr[32u + lane];
      u32* dst = dyn_smem + (u64)c * 257ull;
      dst[4u * lane + 0u] = v0.x; dst[4u * lane + 1u] = v0.y; dst[4u * lane + 2u] = v0.z; dst[4u * lane + 3u] = v0.w;
      dst[128u + 4u * lane + 0u] = v1.x; dst[128u + 4u * lane + 1u] = v1.y;
      dst[128u + 4u * lane + 2u] = v1.z; dst[128u + 4u * lane + 3u] = v1.w;
    }
  }
  __syncwarp();

  if (tid < nchunks) {
    const u32* src = dyn_smem + (u64)tid * 257ull;
    u32 cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    const bool is_single = (nchunks == 1u);
    for (u32 j = 0u; j < 16u; j++) {
      u32 blk[16];
      #pragma unroll
      for (int i = 0; i < 16; i++) blk[i] = src[j * 16u + i];
      u32 fl = (j == 0u ? F_CHUNK_START : 0u) | (j == 15u ? (F_CHUNK_END | (is_single ? F_ROOT : 0u)) : 0u);
      b3_compress(cv, blk, (u64)tid, 64u, fl);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) sh[tid][i] = cv[i];
  }
  __syncthreads();

  u32 cur = nchunks;
  while (cur > 1u) {
    const u32 nxt = (cur + 1u) >> 1;
    const u32 fl = F_PARENT | ((cur == 2u) ? F_ROOT : 0u);
    u32 tmp[8];
    if (tid < nxt) {
      const u32 li = tid * 2u;
      if (li + 1u < cur) m2_parent_node(sh[li], sh[li + 1u], fl, tmp);
      else {
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = sh[li][i];
      }
    }
    __syncthreads();
    if (tid < nxt) {
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[tid][i] = tmp[i];
    }
    __syncthreads();
    cur = nxt;
  }
  if (tid == 0u) {
    u32* kdst = out_kv_digs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) kdst[i] = sh[0][i];
  }
}

__global__ void __launch_bounds__(32) kv_dig_1warp_coalesced_v3_kernel(
    const uint8_t* __restrict__ kv_base,
    u64 layer_bytes, u32 L, u32 slot_bytes,
    const u32* __restrict__ slots, u32 n_rows, u32* __restrict__ out_kv_digs)
{
  __shared__ u32 stage[32][257];
  __shared__ u32 sh[256][8];
  const u32 row = blockIdx.x;
  if (row >= n_rows) return;
  const u32 s = slots[row];
  const u32 cpl = slot_bytes >> 10;
  const u32 nchunks = L * cpl;
  const u32 t = threadIdx.x;
  const bool is_single = (nchunks == 1u);

  for (u32 base = 0u; base < nchunks; base += 32u) {
    const u32 batch = (nchunks - base < 32u) ? (nchunks - base) : 32u;
    for (u32 k = 0u; k < batch; k++) {
      const u32 c = base + k;
      const u32 layer = c / cpl;
      const u32 sub = c - layer * cpl;
      const uint4* gptr = (const uint4*)(kv_base + (u64)layer * layer_bytes + (u64)s * slot_bytes + (u64)sub * 1024ull);
      const uint4 v0 = gptr[t];
      const uint4 v1 = gptr[32u + t];
      u32* dst = stage[k];
      dst[4u * t + 0u] = v0.x; dst[4u * t + 1u] = v0.y; dst[4u * t + 2u] = v0.z; dst[4u * t + 3u] = v0.w;
      dst[128u + 4u * t + 0u] = v1.x; dst[128u + 4u * t + 1u] = v1.y;
      dst[128u + 4u * t + 2u] = v1.z; dst[128u + 4u * t + 3u] = v1.w;
    }
    __syncwarp();
    if (t < batch) {
      const u32 c = base + t;
      const u32* src = stage[t];
      u32 cv[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
      for (u32 j = 0u; j < 16u; j++) {
        u32 blk[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) blk[i] = src[j * 16u + i];
        u32 fl = (j == 0u ? F_CHUNK_START : 0u) | (j == 15u ? (F_CHUNK_END | (is_single ? F_ROOT : 0u)) : 0u);
        b3_compress(cv, blk, (u64)c, 64u, fl);
      }
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[c][i] = cv[i];
    }
    __syncwarp();
  }

  u32 cur_n = nchunks;
  while (cur_n > 1u) {
    const u32 nxt_n = (cur_n + 1u) >> 1;
    const u32 fl_root = (cur_n == 2u) ? (F_PARENT | F_ROOT) : F_PARENT;
    for (u32 idx = t; idx < nxt_n; idx += 32u) {
      const u32 left = idx * 2u;
      u32 tmp[8];
      if (left + 1u < cur_n) m2_parent_node(sh[left], sh[left + 1u], fl_root, tmp);
      else {
        #pragma unroll
        for (int i = 0; i < 8; i++) tmp[i] = sh[left][i];
      }
      u32* buf = stage[0] + idx * 8u;
      #pragma unroll
      for (int i = 0; i < 8; i++) buf[i] = tmp[i];
    }
    __syncwarp();
    for (u32 idx = t; idx < nxt_n; idx += 32u) {
      const u32* buf = stage[0] + idx * 8u;
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[idx][i] = buf[i];
    }
    __syncwarp();
    cur_n = nxt_n;
  }
  if (t == 0u) {
    u32* kdst = out_kv_digs + (u64)row * 8ull;
    #pragma unroll
    for (int i = 0; i < 8; i++) kdst[i] = sh[0][i];
  }
}

int launch_kv_dig_adaptive_v3(
    const uint8_t* kv_base, u64 layer_bytes, u32 L, u32 slot_bytes,
    const u32* slots, u32 n_rows, u32* out_kv_digs, cudaStream_t stream)
{
  if (n_rows == 0u) return 0;
  if ((slot_bytes & 1023u) != 0u || slot_bytes == 0u || (((uintptr_t)kv_base) & 15u) != 0u || (layer_bytes & 15u) != 0u) {
    return -1;
  }
  const u32 nchunks = L * (slot_bytes >> 10);
  if (nchunks == 0u || nchunks > 256u) return -2;
  if (n_rows <= 64u && nchunks <= 128u) {
    static bool configured = false;
    const size_t smem_bytes = 128ull * 257ull * 4ull;
    if (!configured) {
      cudaError_t e = cudaFuncSetAttribute(
          kv_dig_4warp_coalesced_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
      if (e != cudaSuccess) return (int)e;
      configured = true;
    }
    kv_dig_4warp_coalesced_v3_kernel<<<n_rows, 128, smem_bytes, stream>>>(
        kv_base, layer_bytes, L, slot_bytes, slots, n_rows, out_kv_digs);
  } else {
    kv_dig_1warp_coalesced_v3_kernel<<<n_rows, 32, 0, stream>>>(
        kv_base, layer_bytes, L, slot_bytes, slots, n_rows, out_kv_digs);
  }
  return (int)cudaGetLastError();
}

} // extern "C"
