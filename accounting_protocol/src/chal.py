"""Memory challenge over the whole account: lane-chained random 128-byte reads through a page table.

Logical address space: npages pages of 2 MiB (PAGE_BLOCKS = 16,384 blocks of 128 B); pt[p] = device address of page p.
Lane L (one warp), slice g = L mod G, reads only pages p ≡ g (mod G) (npg = pages in the slice).
  x0       = mix(n0 ^ mix(L + 1))
  round r  : for b < 16: m_b = mix(x + (b+1)·GOLD); idx_b = umulhi(m_b, npg·PAGE_BLOCKS);
             page = (idx_b >> 14)·G + g; block address = pt[page] + (idx_b & 16383)·128
             h = Σ_{thread t, load j, word w} word · K[t][j·2+w]  (mod 2^64; the 16 blocks' 256 words, each with its key)
             x = mix(x ^ h)
  after every C rounds: checkpoint ck[L][r/C] = x
Thread t reads 16 bytes: for load j < 4, block 4j + t/8, bytes 16·(t mod 8) … +16.
K[t][k] = mix(n1 + (8t + k + 1)·GOLD) | 1. Response = keyed BLAKE3 of ck (lane-major, u64 LE).
Placement: a warp on SM group g (smid·G / nsm) claims the next lane of slice g from a counter (then other slices if
its slice is exhausted); the reply does not depend on placement.
Mode 0 (read-only reference): the same reads, addresses from a counter instead of the fold (no dependency), XOR of
the words written at the end.
"""
import hashlib
import paths
import os

import numpy as np
import torch

GOLD = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1
PAGE = 2 << 20
PAGE_BLOCKS = PAGE // 128
B = 16

SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned long long u64; typedef unsigned int u32;
#define GOLD 0x9E3779B97F4A7C15ull
__device__ __forceinline__ u64 mix(u64 z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
__device__ __forceinline__ u32 smid() { u32 r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ u32 nsmid() { u32 r; asm volatile("mov.u32 %0, %%nsmid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint4 ldcg(const char* p) { return __ldcg((const uint4*)p); }

@B3@
int64_t enable_peer(int64_t peer) {      // let kernels on the current device read the peer's memory directly
  cudaError_t e = cudaDeviceEnablePeerAccess((int)peer, 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return 0; }
  return (int64_t)e;
}
template <int MODE>
__global__ void __launch_bounds__(512, 2) chain_kernel(const u64* __restrict__ pt, u64 npages, u32 G, u32 nlanes,
    u32 S, u32 C, u64 n0, u64 n1, u32* __restrict__ qcnt, u32 contig, u64* __restrict__ ck, u64* __restrict__ sink) {
  const u32 t = threadIdx.x & 31;
  // claim a lane: own SM group's slice first
  u32 L = 0xffffffffu;
  if (t == 0) {
    const u32 g0 = min((smid() * G) / nsmid(), G - 1);
    for (u32 k = 0; k < G && L == 0xffffffffu; k++) {
      const u32 g = (g0 + k) % G;
      const u32 i = atomicAdd(qcnt + g, 1u);
      const u64 cand = (u64)i * G + g;
      if (cand < nlanes) L = (u32)cand;
    }
  }
  L = __shfl_sync(0xffffffffu, L, 0);
  if (L == 0xffffffffu) return;
  const u32 g = L % G;
  // slice g: pages g, g+G, … (contig = 0) or the g-th of G equal ranges (contig = 1; npages % G == 0)
  const u64 npg = contig ? npages / G : (npages - g + G - 1) / G;
  const u64 pmul = contig ? 1ull : (u64)G, padd = contig ? (u64)g * npg : (u64)g;
  const u64 nblk = npg * 16384ull;
  u64 K[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) K[k] = mix(n1 + (u64)(8 * t + k + 1) * GOLD) | 1ull;
  u64 x = mix(n0 ^ mix((u64)L + 1)), acc = 0;
  const u32 NCK = S / C;
  for (u32 r = 0; r < S; r++) {
    u64 p = 0;
    if (t < 16) {
      const u64 m = MODE != 0 ? mix(x + (u64)(t + 1) * GOLD) : mix(x + ((u64)r * 16 + t + 1) * GOLD);
      const u64 idx = __umul64hi(m, nblk);
      const u64 page = (idx >> 14) * pmul + padd;
      p = __ldg(pt + page) + (idx & 16383ull) * 128ull;
    }
    u64 h = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      const u64 pb = __shfl_sync(0xffffffffu, p, 4 * j + (t >> 3)) + (u64)(t & 7) * 16;
      const uint4 v = ldcg((const char*)pb);
      const u64 w0 = ((u64)v.y << 32) | v.x, w1 = ((u64)v.w << 32) | v.z;
      if (MODE != 0) h += w0 * K[2 * j] + w1 * K[2 * j + 1];
      else h ^= w0 ^ w1;
    }
    if (MODE != 0) {
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
      x = mix(x ^ h);
      if ((r + 1) % C == 0 && t == 0) ck[(u64)L * NCK + (r + 1) / C - 1] = x;
    } else {
      acc ^= h;
    }
  }
  if (MODE == 0) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if (t == 0) sink[L] = acc;
  }
}

void chain(torch::Tensor pt, int64_t G, int64_t nlanes, int64_t S, int64_t C, int64_t n0, int64_t n1,
           torch::Tensor qcnt, torch::Tensor ck, torch::Tensor sink, int64_t mode, int64_t contig) {
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(qcnt.numel() >= G && ck.numel() >= nlanes * (S / C) && sink.numel() >= nlanes, "buffers");
  TORCH_CHECK(nlanes % 16 == 0, "lanes: whole blocks of 16 warps");
  cudaMemsetAsync(qcnt.data_ptr(), 0, G * 4, st);
  TORCH_CHECK(!contig || pt.numel() % G == 0, "contiguous slices need npages % G == 0");
  const unsigned grid = (unsigned)(nlanes / 16);
  if (mode == 1)
    chain_kernel<1><<<grid, 512, 0, st>>>((const u64*)pt.data_ptr(), (u64)pt.numel(), (u32)G, (u32)nlanes, (u32)S, (u32)C,
        (u64)n0, (u64)n1, (u32*)qcnt.data_ptr(), (u32)contig, (u64*)ck.data_ptr(), (u64*)sink.data_ptr());
  else
    chain_kernel<0><<<grid, 512, 0, st>>>((const u64*)pt.data_ptr(), (u64)pt.numel(), (u32)G, (u32)nlanes, (u32)S, (u32)C,
        (u64)n0, (u64)n1, (u32*)qcnt.data_ptr(), (u32)contig, (u64*)ck.data_ptr(), (u64*)sink.data_ptr());
}
"""
CPP = """void chain(torch::Tensor pt, int64_t G, int64_t nlanes, int64_t S, int64_t C, int64_t n0, int64_t n1,
           torch::Tensor qcnt, torch::Tensor ck, torch::Tensor sink, int64_t mode, int64_t contig);
int64_t enable_peer(int64_t peer);"""

_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        import b3k
        b3 = b3k.SRC.replace("@ROUNDS@", b3k._rounds_src())
        b3 = b3[b3.index("#define F_CHUNK_START"):b3.index("// CV of one full 1-KiB chunk")]
        src = SRC.replace("@B3@", b3)
        tag = hashlib.sha256(src.encode()).hexdigest()[:10]
        bdir = paths.build_dir(f"chal_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"chal_{tag}", cpp_sources=CPP, cuda_sources=src, functions=["chain", "enable_peer"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90", "-lineinfo", "-Xptxas=-v"], build_directory=bdir,
                           verbose=False)
    return _ext


def mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def s64(v):
    """u64 → the int64 the extension takes."""
    return v - (1 << 64) if v >= 1 << 63 else v


def nonce_words(nonce: bytes):
    import struct
    d = hashlib.blake2b(nonce, digest_size=16, person=b"lane-chain").digest()
    return struct.unpack("<QQ", d)


def fold_keys(n1):
    return [[mix((n1 + (8 * t + k + 1) * GOLD) & M64) | 1 for k in range(8)] for t in range(32)]


def lane_x0(n0, L):
    return mix(n0 ^ mix(L + 1))


def round_addrs(x, g, G, npages, contig=0):
    """Logical 128-B block indices (page, block in page) of one round for a lane in slice g."""
    npg = npages // G if contig else (npages - g + G - 1) // G
    out = []
    for b in range(B):
        m = mix((x + (b + 1) * GOLD) & M64)
        idx = (m * (npg * PAGE_BLOCKS)) >> 64
        out.append(((idx >> 14) + g * npg if contig else (idx >> 14) * G + g, idx & 16383))
    return out


def round_fold(x, blocks, K):
    """blocks: the 16 blocks (128 bytes each) in order. Returns the next state."""
    h = 0
    for t in range(32):
        for j in range(4):
            blk = blocks[4 * j + (t >> 3)]
            o = 16 * (t & 7)
            w0 = int.from_bytes(blk[o:o + 8], "little")
            w1 = int.from_bytes(blk[o + 8:o + 16], "little")
            h = (h + w0 * K[t][2 * j] + w1 * K[t][2 * j + 1]) & M64
    return mix(x ^ h)


class Challenge:
    def __init__(self, pt: torch.Tensor, G=8, nlanes=4224, S=600, C=10, contig=0):
        self.pt, self.G, self.nlanes, self.S, self.C, self.contig = pt, G, nlanes, S, C, contig
        dev = pt.device
        self.qcnt = torch.zeros(64, dtype=torch.int32, device=dev)
        self.ck = torch.zeros(nlanes * (S // C), dtype=torch.int64, device=dev)
        self.sink = torch.zeros(nlanes, dtype=torch.int64, device=dev)
        ext()

    def run(self, nonce: bytes, mode=1):
        n0, n1 = nonce_words(nonce)
        ext().chain(self.pt, self.G, self.nlanes, self.S, self.C, s64(n0), s64(n1), self.qcnt, self.ck, self.sink, mode,
                    self.contig)
        return n0, n1

    def bytes_read(self):
        return self.nlanes * self.S * B * 128


def replay_lane(read_block, pt_npages, G, L, n0, n1, S, C, rounds=None, contig=0):
    """Host replay of lane L; read_block(page, blk) -> 128 bytes. Returns the checkpoints."""
    K = fold_keys(n1)
    x = lane_x0(n0, L)
    g = L % G
    cks = []
    for r in range(S if rounds is None else rounds):
        blocks = [read_block(p, b) for p, b in round_addrs(x, g, G, pt_npages, contig)]
        x = round_fold(x, blocks, K)
        if (r + 1) % C == 0:
            cks.append(x)
    return cks
