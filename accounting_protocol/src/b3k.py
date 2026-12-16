"""GPU kernels for the online commitments: per-token records, the slot ledger, PRF filler (keyed BLAKE3 throughout).

Record of a token (one keyed BLAKE3 message, key K_rec):
    KV[layer 0][slot] ‖ … ‖ KV[layer L-1][slot]   (L × slot_bytes, read in place from vLLM's KV storage)
    ‖ hidden row (the model's output row for this token, hidden_bytes)  ‖ header (16 B: req, position, token, slot; u32 LE)
Ledger: one 32-byte entry per KV slot (the record digest of the slot's last write; zeros = setup filler);
root = keyed BLAKE3 (key K_led) of the whole array.
Filler: fill(key, tag, offset o) = 64 bytes of BLAKE3_keyed_XOF(key, le32(tag) ‖ le32(0) ‖ le64(o >> 12)) at XOF offset
(o mod 4096): i.e. every 4 KiB page has its own 16-byte message, and its bytes are that message's XOF output.

BLAKE3 rounds and G follow the decode branch's poc/b3gpu.py (which follows Pearl Research Labs' CUDA implementation,
ISC License).
"""
import os
import paths

import torch

PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
GIDX = [(0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15), (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13),
        (3, 4, 9, 14)]
IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]


def _rounds_src():
    s = [list(range(16))]
    for _ in range(6):
        s.append([s[-1][PERM[i]] for i in range(16)])
    return " \\\n  ".join(f"G(s{a}, s{b}, s{c}, s{d}, m[{sg[2 * g]}], m[{sg[2 * g + 1]}]);"
                          for sg in s for g, (a, b, c, d) in enumerate(GIDX))


SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned long long u64; typedef unsigned int u32;
#define F_CHUNK_START 1u
#define F_CHUNK_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u

__device__ __forceinline__ u32 rotr(u32 x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ void gfun(u32& a, u32& b, u32& c, u32& d, u32 x, u32 y) {
  a = a + b + x; d = rotr(d ^ a, 16); c = c + d; b = rotr(b ^ c, 12);
  a = a + b + y; d = rotr(d ^ a, 8);  c = c + d; b = rotr(b ^ c, 7);
}
#define B3_ROUNDS \
  @ROUNDS@

// full compression; returns the 16-word state after the final xors (out[0..7] = CV, out[0..15] = XOF block)
__device__ __forceinline__ void compress16(const u32 (&m)[16], const u32 (&cv)[8], u64 ctr, u32 blen, u32 flags,
                                           u32 (&out)[16]) {
  u32 s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3], s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
  u32 s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
  u32 s12 = (u32)ctr, s13 = (u32)(ctr >> 32), s14 = blen, s15 = flags;
#define G(a, b, c, d, x, y) gfun(a, b, c, d, x, y)
  B3_ROUNDS
#undef G
  out[0] = s0 ^ s8; out[1] = s1 ^ s9; out[2] = s2 ^ s10; out[3] = s3 ^ s11;
  out[4] = s4 ^ s12; out[5] = s5 ^ s13; out[6] = s6 ^ s14; out[7] = s7 ^ s15;
  out[8] = s8 ^ cv[0]; out[9] = s9 ^ cv[1]; out[10] = s10 ^ cv[2]; out[11] = s11 ^ cv[3];
  out[12] = s12 ^ cv[4]; out[13] = s13 ^ cv[5]; out[14] = s14 ^ cv[6]; out[15] = s15 ^ cv[7];
}
__device__ __forceinline__ void compress(const u32 (&m)[16], u32 (&cv)[8], u64 ctr, u32 blen, u32 flags) {
  u32 o[16];
  compress16(m, cv, ctr, blen, flags, o);
  #pragma unroll
  for (int i = 0; i < 8; i++) cv[i] = o[i];
}
__device__ __forceinline__ void ld64(const char* p, u32 (&w)[16]) {
  const uint4* q = (const uint4*)p;
  #pragma unroll
  for (int i = 0; i < 4; i++) { uint4 v = __ldg(q + i); w[4*i] = v.x; w[4*i+1] = v.y; w[4*i+2] = v.z; w[4*i+3] = v.w; }
}
// CV of one full 1-KiB chunk (never the root); B3K_DB: the next 64-byte block is loaded while the current one is
// compressed
#ifndef B3K_DB
__device__ __forceinline__ void chunk_cv(const char* x, u64 ctr, const u32 (&kw)[8], u32 (&cv)[8]) {
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = kw[k];
  u32 m[16];
  #pragma unroll 1
  for (int b = 0; b < 16; b++) {
    ld64(x + 64 * b, m);
    compress(m, cv, ctr, 64u, F_KEYED | (b == 0 ? F_CHUNK_START : 0u) | (b == 15 ? F_CHUNK_END : 0u));
  }
}
#else
__device__ __forceinline__ void chunk_cv(const char* x, u64 ctr, const u32 (&kw)[8], u32 (&cv)[8]) {
  #pragma unroll
  for (int k = 0; k < 8; k++) cv[k] = kw[k];
  u32 A[16], Bm[16];
  ld64(x, A);
  #pragma unroll 1
  for (int b = 0; b < 16; b += 2) {
    ld64(x + 64 * (b + 1), Bm);
    compress(A, cv, ctr, 64u, F_KEYED | (b == 0 ? F_CHUNK_START : 0u));
    if (b + 2 < 16) ld64(x + 64 * (b + 2), A);
    compress(Bm, cv, ctr, 64u, F_KEYED | (b + 1 == 15 ? F_CHUNK_END : 0u));
  }
}
#endif
__device__ __forceinline__ void parent_cv(const u32* l, const u32* r, const u32 (&kw)[8], u32 (&o)[8], bool root) {
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) { m[i] = l[i]; m[8 + i] = r[i]; o[i] = kw[i]; }
  compress(m, o, 0ull, 64u, F_KEYED | F_PARENT | (root ? F_ROOT : 0u));
}
// BLAKE3's left-balanced tree over v CVs in shared memory (pairwise from the left, odd last carried);
// if top, the last parent is the root. Result in tree[0..7]. All threads of the block must call it.
__device__ void tree_reduce(u32* tree, u32 v, const u32 (&kw)[8], bool top) {
  u32 n = v;
  while (n > 1) {
    const u32 half = n >> 1, nn = (n + 1) >> 1;
    u32 o[8];
    const bool act = threadIdx.x < half, carry = (n & 1u) && threadIdx.x == half;
    if (act) parent_cv(tree + (2 * threadIdx.x) * 9, tree + (2 * threadIdx.x + 1) * 9, kw, o, top && nn == 1u);
    if (carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) o[i] = tree[(n - 1) * 9 + i];
    }
    __syncthreads();
    if (act || carry) {
      #pragma unroll
      for (int i = 0; i < 8; i++) tree[threadIdx.x * 9 + i] = o[i];
    }
    __syncthreads();
    n = nn;
  }
}

#define RT 288   // threads per record block (>= chunks per record)
// one block per token: digest of its record; written to rec[j] and, if slot >= 0, ledger[slot]
__global__ void __launch_bounds__(RT) record_kernel(const char* __restrict__ kv, u64 layer_bytes, int nlayers,
    int slot_bytes, const char* __restrict__ hid, u64 hid_stride, int hid_bytes, const int* __restrict__ ids,
    const long long* __restrict__ pos, const long long* __restrict__ slots, const int* __restrict__ req,
    const u32* __restrict__ kwp, u32* __restrict__ rec, u32* __restrict__ ledger, u32* __restrict__ restcv, u64 nslots,
    u32* __restrict__ kvd) {
  __shared__ u32 tree[RT * 9];
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  const int j = blockIdx.x;
  const long long slot = slots[j];
  // record = BLAKE3_K(kvdig ‖ hiddig ‖ header) with kvdig = BLAKE3_K(the slot's KV rows, layer order),
  // hiddig = BLAKE3_K(the token's output row), header = (req, pos, token, slot) u32 LE. hiddig is kept per slot
  // (the output row is gone after the step); kvdig is recomputable from memory as long as the slot holds the record.
  const int cps = slot_bytes >> 10, nkv = nlayers * cps, nh = hid_bytes >> 10;
  const int t = threadIdx.x;
  u32 cv[8];
  if (t < nkv && slot >= 0) {
    const int l = t / cps, c = t % cps;
    chunk_cv(kv + (u64)l * layer_bytes + (u64)slot * slot_bytes + (u64)c * 1024, (u64)t, kw, cv);
  } else if (t < nkv) {
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = 0u;     // padding token: digest unused
  } else if (t < nkv + nh) {
    chunk_cv(hid + (u64)j * hid_stride + (u64)(t - nkv) * 1024, (u64)(t - nkv), kw, cv);
  }
  if (t < nkv + nh) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[t * 9 + i] = cv[i];
  }
  __syncthreads();
  tree_reduce(tree, (u32)nkv, kw, true);
  tree_reduce(tree + nkv * 9, (u32)nh, kw, true);
  if (t < 8) kvd[(u64)j * 8 + t] = tree[t];      // the KV digest, before tree[0..7] becomes the record
  __syncthreads();
  if (t == 0) {
    u32 m[16], o[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { m[i] = tree[i]; m[8 + i] = tree[nkv * 9 + i]; o[i] = kw[i]; }
    compress(m, o, 0ull, 64u, F_KEYED | F_CHUNK_START);
    #pragma unroll
    for (int i = 0; i < 16; i++) m[i] = 0u;
    m[0] = (u32)req[j]; m[1] = (u32)pos[j]; m[2] = (u32)ids[j]; m[3] = (u32)slot;
    compress(m, o, 0ull, 16u, F_KEYED | F_CHUNK_END | F_ROOT);
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[i] = o[i];
  }
  __syncthreads();
  if (t < 8) {
    rec[(u64)j * 8 + t] = tree[t];
    if (slot >= 0 && (u64)slot < nslots) {
      ledger[(u64)slot * 8 + t] = tree[t];
      restcv[(u64)slot * 8 + t] = tree[nkv * 9 + t];      // hiddig
    }
  }
}

// chunk CVs of a contiguous message (nchunks full chunks of 1 KiB): one thread per chunk
__global__ void __launch_bounds__(128) chunks_kernel(const char* __restrict__ msg, u64 nchunks,
    const u32* __restrict__ kwp, u32* __restrict__ out) {
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  const u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nchunks) return;
  u32 cv[8];
  chunk_cv(msg + c * 1024, c, kw, cv);
  #pragma unroll
  for (int i = 0; i < 8; i++) out[c * 8 + i] = cv[i];
}
// one block of 1024 per aligned group of 1024 CVs: the group's subtree CV (root if it is the only group)
__global__ void __launch_bounds__(1024) reduce_kernel(const u32* __restrict__ in, u64 n, const u32* __restrict__ kwp,
                                                      u32* __restrict__ out, int top) {
  __shared__ u32 tree[1024 * 9];
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  const u64 g0 = (u64)blockIdx.x * 1024;
  const u32 v = (u32)min((u64)1024, n - g0);
  if (threadIdx.x < v) {
    #pragma unroll
    for (int i = 0; i < 8; i++) tree[threadIdx.x * 9 + i] = in[(g0 + threadIdx.x) * 8 + i];
  }
  __syncthreads();
  tree_reduce(tree, v, kw, top && gridDim.x == 1);
  if (threadIdx.x < 8) out[(u64)blockIdx.x * 8 + threadIdx.x] = tree[threadIdx.x];
}
// PRF filler: dst[0, nbytes) = fill(key, tag, base + offset); one thread per 64-byte block
__global__ void __launch_bounds__(256) fill_kernel(char* __restrict__ dst, u64 nblocks, u64 base,
    const u32* __restrict__ kwp, u32 tag) {
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  for (u64 b = (u64)blockIdx.x * blockDim.x + threadIdx.x; b < nblocks; b += (u64)gridDim.x * blockDim.x) {
    const u64 o = base + b * 64;
    u32 m[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) m[i] = 0u;
    m[0] = tag; m[2] = (u32)(o >> 12); m[3] = (u32)(o >> 44);
    u32 out[16];
    compress16(m, kw, (o >> 6) & 63ull, 16u, F_KEYED | F_CHUNK_START | F_CHUNK_END | F_ROOT, out);
    uint4* q = (uint4*)(dst + b * 64);
    #pragma unroll
    for (int i = 0; i < 4; i++) q[i] = make_uint4(out[4*i], out[4*i+1], out[4*i+2], out[4*i+3]);
  }
}
// one tree level: out[i] = parent(in[2i], in[2i+1]); an odd last node is carried
__global__ void __launch_bounds__(256) level_kernel(const u32* __restrict__ in, u64 n, const u32* __restrict__ kwp,
                                                    u32* __restrict__ out) {
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (n + 1) / 2) return;
  u32 o[8];
  if (2 * i + 1 < n) parent_cv(in + 2 * i * 8, in + (2 * i + 1) * 8, kw, o, false);
  else {
    #pragma unroll
    for (int k = 0; k < 8; k++) o[k] = in[2 * i * 8 + k];
  }
  #pragma unroll
  for (int k = 0; k < 8; k++) out[i * 8 + k] = o[k];
}
// the KV chunks' CVs of the records in the given slots: out[j][c], c = layer * cps + sub (chunk counter c)
__global__ void __launch_bounds__(256) slot_chunks_kernel(const char* __restrict__ kv, u64 layer_bytes, int nlayers,
    int slot_bytes, const long long* __restrict__ slots, int n, const u32* __restrict__ kwp, u32* __restrict__ out) {
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  const int cps = slot_bytes >> 10, nkv = nlayers * cps;
  const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (u64)n * nkv) return;
  const int j = (int)(i / nkv), c = (int)(i % nkv);
  u32 cv[8];
  chunk_cv(kv + (u64)(c / cps) * layer_bytes + (u64)slots[j] * slot_bytes + (u64)(c % cps) * 1024, (u64)c, kw, cv);
  #pragma unroll
  for (int k = 0; k < 8; k++) out[i * 8 + k] = cv[k];
}
// stand-in for the forward's KV writes: every layer's row of each given slot gets PRF bytes (key, step tag)
__global__ void __launch_bounds__(256) fill_rows_kernel(char* __restrict__ kv, u64 layer_bytes, int l0, int nlayers,
    int slot_bytes, const long long* __restrict__ slots, int n, const u32* __restrict__ kwp, u32 tag) {
  u32 kw[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) kw[i] = __ldg(kwp + i);
  const u64 per = (u64)nlayers * (slot_bytes / 64);
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (u64)n * per; i += (u64)gridDim.x * blockDim.x) {
    const u64 j = i / per, r = i % per, l = (u64)l0 + r / (slot_bytes / 64), b = r % (slot_bytes / 64);
    const long long s = slots[j];
    if (s < 0) continue;
    u32 m[16];
    #pragma unroll
    for (int k = 0; k < 16; k++) m[k] = 0u;
    m[0] = tag; m[1] = (u32)l; m[2] = (u32)s; m[3] = (u32)(b >> 6);
    u32 o[16];
    compress16(m, kw, b & 63ull, 16u, F_KEYED | F_CHUNK_START | F_CHUNK_END | F_ROOT, o);
    uint4* q = (uint4*)(kv + l * layer_bytes + (u64)s * slot_bytes + b * 64);
    #pragma unroll
    for (int k = 0; k < 4; k++) q[k] = make_uint4(o[4*k], o[4*k+1], o[4*k+2], o[4*k+3]);
  }
}

void chunk_cvs(int64_t msg, int64_t nbytes, torch::Tensor key, torch::Tensor out) {
  TORCH_CHECK(nbytes % 1024 == 0 && out.numel() * 4 >= nbytes / 1024 * 32, "chunk_cvs");
  const u64 n = (u64)nbytes / 1024;
  chunks_kernel<<<(unsigned)((n + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)msg, n,
      (const u32*)key.data_ptr(), (u32*)out.data_ptr());
}
void level(torch::Tensor in, int64_t n, torch::Tensor key, torch::Tensor out) {
  const u64 m = ((u64)n + 1) / 2;
  level_kernel<<<(unsigned)((m + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const u32*)in.data_ptr(), (u64)n,
      (const u32*)key.data_ptr(), (u32*)out.data_ptr());
}
void slot_chunks(int64_t kv, int64_t layer_bytes, int64_t nlayers, int64_t slot_bytes, torch::Tensor slots,
                 torch::Tensor key, torch::Tensor out) {
  const int n = (int)slots.size(0);
  const u64 tot = (u64)n * nlayers * (slot_bytes / 1024);
  if (tot == 0) return;
  TORCH_CHECK(out.numel() * 4 >= (int64_t)tot * 32, "slot_chunks out");
  slot_chunks_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)kv,
      (u64)layer_bytes, (int)nlayers, (int)slot_bytes, (const long long*)slots.data_ptr<int64_t>(), n,
      (const u32*)key.data_ptr(), (u32*)out.data_ptr());
}
void fill_rows(int64_t kv, int64_t layer_bytes, int64_t nlayers, int64_t slot_bytes, torch::Tensor slots,
               torch::Tensor key, int64_t tag, int64_t l0) {
  // layers [l0, l0 + nlayers) of each slot's row
  const int n = (int)slots.size(0);
  if (n == 0) return;
  fill_rows_kernel<<<132 * 16, 256, 0, at::cuda::getCurrentCUDAStream()>>>((char*)kv, (u64)layer_bytes, (int)l0, (int)nlayers,
      (int)slot_bytes, (const long long*)slots.data_ptr<int64_t>(), n, (const u32*)key.data_ptr(), (u32)tag);
}

void records(int64_t kv, int64_t layer_bytes, int64_t nlayers, int64_t slot_bytes, torch::Tensor hid,
             torch::Tensor ids, torch::Tensor pos, torch::Tensor slots, torch::Tensor req, torch::Tensor key,
             torch::Tensor rec, torch::Tensor ledger, torch::Tensor restcv, torch::Tensor kvd) {
  const int n = (int)slots.size(0);
  if (n == 0) return;
  const int hid_bytes = (int)(hid.size(1) * hid.element_size());
  TORCH_CHECK(nlayers * (slot_bytes / 1024) + hid_bytes / 1024 <= 288, "record too long for one block");
  TORCH_CHECK(hid_bytes >= 2048, "output row must be >= 2 chunks");
  TORCH_CHECK(slot_bytes % 1024 == 0 && hid_bytes % 1024 == 0, "slot and hidden rows must be whole chunks");
  const int64_t nkv = nlayers * (slot_bytes / 1024);
  TORCH_CHECK((nkv & (nkv - 1)) == 0 && nkv >= 2, "KV chunks per record must be a power of two");
  TORCH_CHECK(ids.dtype() == torch::kInt32 && req.dtype() == torch::kInt32 && pos.dtype() == torch::kInt64 &&
              slots.dtype() == torch::kInt64, "dtypes");
  record_kernel<<<n, 288, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)kv, (u64)layer_bytes, (int)nlayers,
      (int)slot_bytes, (const char*)hid.data_ptr(), (u64)(hid.stride(0) * hid.element_size()), hid_bytes,
      ids.data_ptr<int>(), (const long long*)pos.data_ptr<int64_t>(), (const long long*)slots.data_ptr<int64_t>(), req.data_ptr<int>(),
      (const u32*)key.data_ptr(), (u32*)rec.data_ptr(), (u32*)ledger.data_ptr(), (u32*)restcv.data_ptr(),
      (u64)(ledger.numel() * ledger.element_size() / 32), (u32*)kvd.data_ptr());
}
// keyed BLAKE3 root of a contiguous message of whole chunks (>= 2 chunks); scratch: >= nchunks*8 + ... u32
void root(int64_t msg, int64_t nbytes, torch::Tensor key, torch::Tensor scratch, torch::Tensor out) {
  TORCH_CHECK(nbytes % 1024 == 0 && nbytes >= 2048, "message must be >= 2 whole chunks");
  auto st = at::cuda::getCurrentCUDAStream();
  u64 n = (u64)nbytes / 1024;
  u32* a = (u32*)scratch.data_ptr();
  u32* b = a + n * 8;
  chunks_kernel<<<(unsigned)((n + 127) / 128), 128, 0, st>>>((const char*)msg, n, (const u32*)key.data_ptr(), a);
  while (true) {
    const u64 g = (n + 1023) / 1024;
    reduce_kernel<<<(unsigned)g, 1024, 0, st>>>(a, n, (const u32*)key.data_ptr(), g == 1 ? (u32*)out.data_ptr() : b, 1);
    if (g == 1) break;
    n = g; u32* t = a; a = b; b = t;
  }
}
// Pause gate between the forward's kernels. ctl (host-mapped): [0] pause requested, [1] where the stream is parked
// (gate id + 1, 0 = not parked). The decision is made once, inside this kernel, so "parked" is never ambiguous: every
// kernel before the gate has finished, none after it has started.
__global__ void gate_kernel(volatile u32* ctl, u32 id) {
  if (threadIdx.x == 0 && ctl[0]) {
    ctl[1] = id + 1;
    __threadfence_system();
    while (ctl[0]) __nanosleep(2000);
    ctl[1] = 0;
    __threadfence_system();
  }
}

void gate(int64_t ctl, int64_t id) {
  gate_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>((volatile u32*)ctl, (u32)id);
}

void fill(int64_t dst, int64_t nbytes, int64_t base, torch::Tensor key, int64_t tag) {
  TORCH_CHECK(nbytes % 64 == 0 && base % 64 == 0, "64-byte granularity");
  const u64 nb = (u64)nbytes / 64;
  if (nb == 0) return;
  const unsigned grid = (unsigned)std::min<u64>((nb + 255) / 256, 132ull * 16);
  fill_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>((char*)dst, nb, (u64)base, (const u32*)key.data_ptr(), (u32)tag);
}
"""

CPP = """
void records(int64_t kv, int64_t layer_bytes, int64_t nlayers, int64_t slot_bytes, torch::Tensor hid,
             torch::Tensor ids, torch::Tensor pos, torch::Tensor slots, torch::Tensor req, torch::Tensor key,
             torch::Tensor rec, torch::Tensor ledger, torch::Tensor restcv, torch::Tensor kvd);
void root(int64_t msg, int64_t nbytes, torch::Tensor key, torch::Tensor scratch, torch::Tensor out);
void fill(int64_t dst, int64_t nbytes, int64_t base, torch::Tensor key, int64_t tag);
void gate(int64_t ctl, int64_t id);
void chunk_cvs(int64_t msg, int64_t nbytes, torch::Tensor key, torch::Tensor out);
void level(torch::Tensor in, int64_t n, torch::Tensor key, torch::Tensor out);
void slot_chunks(int64_t kv, int64_t layer_bytes, int64_t nlayers, int64_t slot_bytes, torch::Tensor slots,
                 torch::Tensor key, torch::Tensor out);
void fill_rows(int64_t kv, int64_t layer_bytes, int64_t nlayers, int64_t slot_bytes, torch::Tensor slots,
               torch::Tensor key, int64_t tag, int64_t l0);
"""

_ext = None


def ext():
    global _ext
    if _ext is None:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        src = SRC.replace("@ROUNDS@", _rounds_src())
        if os.environ.get("B3K_DB") == "1":
            src = "#define B3K_DB 1\n" + src
        tag = hashlib.sha256(src.encode()).hexdigest()[:10]
        bdir = paths.build_dir(f"b3k_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"b3k_{tag}", cpp_sources=CPP, cuda_sources=src, functions=["records", "root", "fill", "chunk_cvs", "level", "slot_chunks", "fill_rows", "gate"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90", "-lineinfo"], build_directory=bdir, verbose=False)
    return _ext


def key_tensor(key: bytes, device="cuda"):
    import numpy as np
    return torch.from_numpy(np.frombuffer(key, dtype="<u4").copy().view("int32")).to(device)


def root_scratch(nbytes, device="cuda"):
    n = nbytes // 1024
    return torch.empty(n * 8 + ((n + 1023) // 1024) * 8 + 64, dtype=torch.int32, device=device)


TAG_KV, TAG_BUF, TAG_WS = 0x4B56464C, 0x4255464C, 0x5753464C   # filler tags: KV pool, filler buffer, workspace
TAG_ACT = 0x41435431          # setup filler of the activation workspace (verifier's pad key)
# setup filler (verifier's pad key) of the prover's own buffers in the challenge (option meta_chain): the ledger's page
# tail, the output-digest array (entries of slots without a record, and the page tail), the checkpoint buffers
TAG_LED, TAG_HID, TAG_CKP = 0x4C454447, 0x48494447, 0x434B5054


def fill_ref(key: bytes, tag: int, offset: int, n: int) -> bytes:
    """CPU reference of the filler bytes [offset, offset+n) (offset, n multiples of 64)."""
    import blake3
    import struct
    out = bytearray()
    o = offset
    while o < offset + n:
        page, within = o >> 12, o & 4095
        take = min(4096 - within, offset + n - o)
        msg = struct.pack("<IIQ", tag, 0, page)
        out += blake3.blake3(msg, key=key).digest(length=take, seek=within)
        o += take
    return bytes(out)


def row_ref(key: bytes, tag: int, layer: int, slot: int, slot_bytes=4096) -> bytes:
    """fill_rows' bytes for one (layer, slot) row: BLAKE3_keyed_XOF(le32 tag ‖ le32 layer ‖ le32 slot ‖ le32 0)."""
    import blake3
    import struct
    return blake3.blake3(struct.pack("<IIII", tag & 0xffffffff, layer, slot, 0), key=key).digest(length=slot_bytes)


def header(req: int, pos: int, tok: int, slot: int) -> bytes:
    import struct
    return struct.pack("<IIII", req & 0xffffffff, pos & 0xffffffff, tok & 0xffffffff, slot & 0xffffffff)


def record_from_digests(key: bytes, kvdig: bytes, hiddig: bytes, hdr: bytes) -> bytes:
    import blake3
    return blake3.blake3(kvdig + hiddig + hdr, key=key).digest()


def record_ref(key: bytes, kv_rows: bytes, hidden: bytes, req: int, pos: int, tok: int, slot: int) -> bytes:
    import blake3
    return record_from_digests(key, blake3.blake3(kv_rows, key=key).digest(), blake3.blake3(hidden, key=key).digest(),
                               header(req, pos, tok, slot))


def _compress_py(cv, block, ctr, blen, flags):
    """BLAKE3 compression in Python (16 output words)."""
    M = 0xffffffff
    m = list(__import__("struct").unpack("<16I", block.ljust(64, b"\0")))
    v = list(cv) + IV[:4] + [ctr & M, (ctr >> 32) & M, blen, flags]

    def g(a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & M; v[d] = ((v[d] ^ v[a]) >> 16 | (v[d] ^ v[a]) << 16) & M
        v[c] = (v[c] + v[d]) & M; v[b] = ((v[b] ^ v[c]) >> 12 | (v[b] ^ v[c]) << 20) & M
        v[a] = (v[a] + v[b] + y) & M; v[d] = ((v[d] ^ v[a]) >> 8 | (v[d] ^ v[a]) << 24) & M
        v[c] = (v[c] + v[d]) & M; v[b] = ((v[b] ^ v[c]) >> 7 | (v[b] ^ v[c]) << 25) & M
    for r in range(7):
        for gi, (a, b, c, d) in enumerate(GIDX):
            g(a, b, c, d, m[2 * gi], m[2 * gi + 1])
        m = [m[PERM[i]] for i in range(16)]
    return [v[i] ^ v[i + 8] for i in range(8)] + [v[i + 8] ^ cv[i] for i in range(8)]


def _kw(key):
    return list(__import__("struct").unpack("<8I", key))


def chunk_cv_ref(key: bytes, chunk: bytes, ctr: int) -> bytes:
    """CV of one full 1-KiB chunk at chunk counter ctr (non-root)."""
    import struct
    cv = _kw(key)
    for b in range(16):
        cv = _compress_py(cv, chunk[64 * b:64 * b + 64], ctr, 64, 16 | (1 if b == 0 else 0) | (2 if b == 15 else 0))[:8]
    return struct.pack("<8I", *cv)


def parent_ref(key: bytes, l: bytes, r: bytes, root=False) -> bytes:
    import struct
    return struct.pack("<8I", *_compress_py(_kw(key), l + r, 0, 64, 16 | 4 | (8 if root else 0))[:8])


def subtree_cv(key: bytes, data: bytes, first_chunk: int) -> bytes:
    """CV of a complete subtree of whole chunks starting at chunk counter first_chunk (power-of-two count)."""
    import blake3
    n = len(data) // 1024
    assert n >= 1 and n & (n - 1) == 0 and len(data) == n * 1024
    if n == 1:
        return chunk_cv_ref(key, data, first_chunk)
    # blake3's Python package hashes whole messages only; build the subtree from chunk CVs
    level = [chunk_cv_ref(key, data[1024 * i:1024 * i + 1024], first_chunk + i) for i in range(n)]
    while len(level) > 1:
        level = [parent_ref(key, level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def gpu_levels(cvs: torch.Tensor, key_t: torch.Tensor, buf: torch.Tensor = None):
    """All levels of BLAKE3's tree above chunk CVs [n, 8] (pairwise from the left, odd last carried); list of
    tensors, level 0 = cvs, last = [1, 8] (the top node computed WITHOUT the ROOT flag: never used as a sibling).
    buf: optional [>= n, 8] int32 scratch for the levels above (no allocation)."""
    out = [cvs]
    off = 0
    while out[-1].shape[0] > 1:
        n = out[-1].shape[0]
        m = (n + 1) // 2
        if buf is not None:
            nxt = buf[off:off + m]
            off += m
        else:
            nxt = torch.empty(m, 8, dtype=torch.int32, device=cvs.device)
        ext().level(out[-1], n, key_t, nxt)
        out.append(nxt)
    return out


def path_from_levels(levels, c):
    """Sibling CVs (bytes, or None where the node is carried) from chunk c up to the root's children."""
    sib = []
    for lv in levels[:-1]:
        n = lv.shape[0]
        s = c ^ 1
        sib.append(lv[s].cpu().numpy().tobytes() if s < n else None)
        c >>= 1
    return sib


def root_from_path(key: bytes, leaf_cv: bytes, c: int, sib, root=True):
    """Recompute the root (ROOT flag on the top parent unless root=False: a subtree) from a chunk's CV, its index
    and its path."""
    v = leaf_cv
    real = [i for i, x in enumerate(sib) if x is not None]
    top = real[-1] if (real and root) else -1
    for i, s in enumerate(sib):
        if s is not None:
            v = parent_ref(key, s, v, root=(i == top)) if c & 1 else parent_ref(key, v, s, root=(i == top))
        c >>= 1
    return v


def selftest(seed=1):
    """Kernels against the blake3 package on random data shaped like Qwen3-32B in vLLM (small pool)."""
    import blake3
    import numpy as np
    e = ext()
    g = torch.Generator(device="cuda").manual_seed(seed)
    L, nslots, sb, hb = 64, 160, 4096, 5120 * 2
    kv = torch.randint(0, 256, (L, nslots, sb), dtype=torch.uint8, device="cuda", generator=g)
    n = 37
    hid = torch.randn(n, 5120, device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 150000, (n,), dtype=torch.int32, device="cuda", generator=g)
    pos = torch.randint(0, 30000, (n,), dtype=torch.int64, device="cuda", generator=g)
    slots = torch.randperm(nslots, device="cuda", generator=g)[:n].to(torch.int64)
    slots[5] = -1                                           # a padding token
    req = torch.randint(0, 1 << 30, (n,), dtype=torch.int32, device="cuda", generator=g)
    krec, kled, kfill = (bytes(range(i, i + 32)) for i in (0, 32, 64))
    rec = torch.zeros(n, 8, dtype=torch.int32, device="cuda")
    ledger = torch.zeros(nslots, 8, dtype=torch.int32, device="cuda")
    restcv = torch.zeros(nslots, 8, dtype=torch.int32, device="cuda")
    kvd = torch.zeros(n, 8, dtype=torch.int32, device="cuda")
    e.records(kv.data_ptr(), nslots * sb, L, sb, hid, ids, pos, slots, req, key_tensor(krec), rec, ledger, restcv, kvd)
    torch.cuda.synchronize()
    kvh, hh = kv.cpu().numpy(), hid.view(torch.uint8).cpu().numpy()
    ok = 0
    led_ref = np.zeros((nslots, 32), dtype=np.uint8)
    for j in range(n):
        s = int(slots[j])
        if s < 0:
            continue
        rows = b"".join(kvh[l, s].tobytes() for l in range(L))
        d = record_ref(krec, rows, hh[j].tobytes(), int(req[j]), int(pos[j]), int(ids[j]), s)
        assert d == rec[j].cpu().numpy().view(np.uint8).tobytes(), f"record {j}"
        assert restcv[s].cpu().numpy().view(np.uint8).tobytes() == blake3.blake3(hh[j].tobytes(), key=krec).digest(), f"hiddig {j}"
        assert kvd[j].cpu().numpy().view(np.uint8).tobytes() == blake3.blake3(rows, key=krec).digest(), f"kvdig {j}"
        led_ref[s] = np.frombuffer(d, dtype=np.uint8)
        ok += 1
    assert (ledger.cpu().numpy().view(np.uint8).reshape(nslots, 32) == led_ref).all(), "ledger scatter"
    # one output row for every record (a stride-0 view: prover's injected prompt KV, whose output row is a zero row)
    z = torch.zeros(1, 5120, dtype=torch.bfloat16, device="cuda").expand(n, 5120)
    rec2 = torch.zeros(n, 8, dtype=torch.int32, device="cuda")
    e.records(kv.data_ptr(), nslots * sb, L, sb, z, ids, pos, slots, req, key_tensor(krec), rec2, ledger, restcv, kvd)
    torch.cuda.synchronize()
    for j in (0, 1, n - 1):
        s = int(slots[j])
        rows = b"".join(kvh[l, s].tobytes() for l in range(L))
        d = record_ref(krec, rows, bytes(hb), int(req[j]), int(pos[j]), int(ids[j]), s)
        assert d == rec2[j].cpu().numpy().view(np.uint8).tobytes(), f"record with a stride-0 output row {j}"
    # roots of messages of several sizes (crossing 1024-chunk groups)
    for nchunks in (2, 3, 7, 1024, 1025, 2566, 3 * 1024 + 5):
        m = torch.randint(0, 256, (nchunks * 1024,), dtype=torch.uint8, device="cuda", generator=g)
        out = torch.zeros(8, dtype=torch.int32, device="cuda")
        e.root(m.data_ptr(), m.numel(), key_tensor(kled), root_scratch(m.numel()), out)
        torch.cuda.synchronize()
        assert out.cpu().numpy().view(np.uint8).tobytes() == blake3.blake3(m.cpu().numpy().tobytes(), key=kled).digest(), nchunks
    # paths: chunk CVs + levels on the GPU, roots recomputed from paths on the CPU
    for nchunks in (2, 3, 13, 1025):
        m = torch.randint(0, 256, (nchunks * 1024,), dtype=torch.uint8, device="cuda", generator=g)
        cv = torch.empty(nchunks, 8, dtype=torch.int32, device="cuda")
        e.chunk_cvs(m.data_ptr(), m.numel(), key_tensor(kled), cv)
        lv = gpu_levels(cv, key_tensor(kled))
        want = blake3.blake3(m.cpu().numpy().tobytes(), key=kled).digest()
        mh = m.cpu().numpy().tobytes()
        for c in sorted({0, 1, nchunks // 2, nchunks - 1}):
            assert chunk_cv_ref(kled, mh[1024 * c:1024 * c + 1024], c) == cv[c].cpu().numpy().tobytes()
            assert root_from_path(kled, cv[c].cpu().numpy().tobytes(), c, path_from_levels(lv, c)) == want, (nchunks, c)
    sl = slots[slots >= 0][:3].contiguous()
    sc = torch.empty(sl.numel(), L * sb // 1024, 8, dtype=torch.int32, device="cuda")
    e.slot_chunks(kv.data_ptr(), nslots * sb, L, sb, sl, key_tensor(krec), sc)
    for j in range(sl.numel()):
        rows = b"".join(kvh[l, int(sl[j])].tobytes() for l in range(L))
        for c in (0, 5, 255):
            assert sc[j, c].cpu().numpy().tobytes() == chunk_cv_ref(krec, rows[1024 * c:1024 * c + 1024], c)
    e.fill_rows(kv.data_ptr(), nslots * sb, L, sb, sl, key_tensor(kfill), 77, 0)
    e.fill_rows(kv.data_ptr(), nslots * sb, 3, sb, sl, key_tensor(kfill), 78, 5)
    torch.cuda.synchronize()
    kv2 = kv.cpu().numpy()
    for j in range(sl.numel()):
        for l in (0, 4, 5, 7, 8, 63):
            want = row_ref(kfill, 78 if 5 <= l < 8 else 77, l, int(sl[j]))
            assert kv2[l, int(sl[j])].tobytes() == want, ("fill_rows", j, l)
    # filler at an odd base offset
    buf = torch.zeros(3 * 4096 + 640, dtype=torch.uint8, device="cuda")
    base = 7 * 4096 + 1920
    e.fill(buf.data_ptr(), buf.numel(), base, key_tensor(kfill), TAG_KV)
    torch.cuda.synchronize()
    assert buf.cpu().numpy().tobytes() == fill_ref(kfill, TAG_KV, base, buf.numel()), "fill"
    print(f"b3k selftest: {ok} records, ledger, 7 roots, paths, slot chunks, fill: all match the blake3 package")


if __name__ == "__main__":
    selftest()
