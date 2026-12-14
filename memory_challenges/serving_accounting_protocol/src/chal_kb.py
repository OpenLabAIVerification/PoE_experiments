"""Memory challenge with 1 KiB reads (an addition next to chal.py's 128-byte lane chain, which stays as it is).

Why: right after large forward steps the GPU sits at its power cap with the SM clock near 1 GHz, and random 128-byte
reads slow down with it (the request rate of L2 and the crossbar follows that clock). Reads of 1 KiB and more are
limited by HBM itself and barely change (runs/readsize). A 1 KiB read is also exactly one BLAKE3 chunk, so each read
is opened as one whole chunk.

Same structure as chal.py: lanes (one warp each) claimed per SM group, 16 contiguous slices, page table of 2 MiB pages,
a checkpoint after every C rounds, response = keyed BLAKE3 of the checkpoints. Per round NB reads of 1 KiB
(NB = 2: 2 KiB per lane per round, as in chal.py):
  x0       = mix(n0 ^ mix(L + 1))
  round r  : for b < NB: m_b = mix(x + (b+1)·GOLD); idx_b = umulhi(m_b, npg·2048);
             page = (idx_b >> 11) + g·npg; read address = pt[page] + (idx_b & 2047)·1024
             thread t loads 16 bytes at 512·q + 16·t of read b (q < 2: two coalesced 512-byte rows)
             h = Σ_{t, b, q} w0·K[t][4b+2q] + w1·K[t][4b+2q+1]  (mod 2^64; w0, w1 the two 64-bit words)
             x = mix(x ^ h)
  K[t][k] = mix(n1 + (4·NB·t + k + 1)·GOLD) | 1
Mode 0 (read-only reference): the same reads, addresses from a counter, XOR of the words at the end.
"""
import hashlib
import paths
import os

import torch

import chal
from chal import GOLD, M64, PAGE, mix, s64, nonce_words, lane_x0

RB = 1024                       # bytes per read
UNITS = PAGE // RB              # reads per page (2,048)
NB = 2                          # reads per round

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

template <int MODE, int NBR>
__global__ void __launch_bounds__(512, 2) chain_kb_kernel(const u64* __restrict__ pt, u64 npages, u32 G, u32 nlanes,
    u32 S, u32 C, u64 n0, u64 n1, u32* __restrict__ qcnt, u32 contig, u64* __restrict__ ck, u64* __restrict__ sink) {
  constexpr int NK = 4 * NBR;
  const u32 t = threadIdx.x & 31;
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
  const u64 npg = contig ? npages / G : (npages - g + G - 1) / G;
  const u64 pmul = contig ? 1ull : (u64)G, padd = contig ? (u64)g * npg : (u64)g;
  const u64 nunits = npg * 2048ull;
  u64 K[NK];
  #pragma unroll
  for (int k = 0; k < NK; k++) K[k] = mix(n1 + (u64)(NK * t + k + 1) * GOLD) | 1ull;
  u64 x = mix(n0 ^ mix((u64)L + 1)), acc = 0;
  const u32 NCK = S / C;
  for (u32 r = 0; r < S; r++) {
    u64 p = 0;
    if (t < NBR) {
      const u64 m = MODE != 0 ? mix(x + (u64)(t + 1) * GOLD) : mix(x + ((u64)r * NBR + t + 1) * GOLD);
      const u64 idx = __umul64hi(m, nunits);
      const u64 page = (idx >> 11) * pmul + padd;
      p = __ldg(pt + page) + (idx & 2047ull) * 1024ull;
    }
    uint4 v[NBR][2];
    #pragma unroll
    for (int b = 0; b < NBR; b++) {
      const u64 pb = __shfl_sync(0xffffffffu, p, b) + (u64)t * 16;
      #pragma unroll
      for (int q = 0; q < 2; q++) v[b][q] = __ldcg((const uint4*)(pb + 512 * q));
    }
    u64 h = 0;
    #pragma unroll
    for (int b = 0; b < NBR; b++)
      #pragma unroll
      for (int q = 0; q < 2; q++) {
        const u64 w0 = ((u64)v[b][q].y << 32) | v[b][q].x, w1 = ((u64)v[b][q].w << 32) | v[b][q].z;
        if (MODE != 0) h += w0 * K[4 * b + 2 * q] + w1 * K[4 * b + 2 * q + 1];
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

void chain_kb(torch::Tensor pt, int64_t G, int64_t nlanes, int64_t S, int64_t C, int64_t n0, int64_t n1,
              torch::Tensor qcnt, torch::Tensor ck, torch::Tensor sink, int64_t mode, int64_t contig) {
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(qcnt.numel() >= G && ck.numel() >= nlanes * (S / C) && sink.numel() >= nlanes, "buffers");
  TORCH_CHECK(nlanes % 16 == 0, "lanes: whole blocks of 16 warps");
  TORCH_CHECK(!contig || pt.numel() % G == 0, "contiguous slices need npages % G == 0");
  cudaMemsetAsync(qcnt.data_ptr(), 0, G * 4, st);
  const unsigned grid = (unsigned)(nlanes / 16);
  const u64* ptp = (const u64*)pt.data_ptr();
  if (mode == 1)
    chain_kb_kernel<1, 2><<<grid, 512, 0, st>>>(ptp, (u64)pt.numel(), (u32)G, (u32)nlanes, (u32)S, (u32)C, (u64)n0,
        (u64)n1, (u32*)qcnt.data_ptr(), (u32)contig, (u64*)ck.data_ptr(), (u64*)sink.data_ptr());
  else
    chain_kb_kernel<0, 2><<<grid, 512, 0, st>>>(ptp, (u64)pt.numel(), (u32)G, (u32)nlanes, (u32)S, (u32)C, (u64)n0,
        (u64)n1, (u32*)qcnt.data_ptr(), (u32)contig, (u64*)ck.data_ptr(), (u64*)sink.data_ptr());
}
"""
CPP = """void chain_kb(torch::Tensor pt, int64_t G, int64_t nlanes, int64_t S, int64_t C, int64_t n0, int64_t n1,
              torch::Tensor qcnt, torch::Tensor ck, torch::Tensor sink, int64_t mode, int64_t contig);"""

_ext = None


def ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.sha256(SRC.encode()).hexdigest()[:10]
        bdir = paths.build_dir(f"chal_kb_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"chal_kb_{tag}", cpp_sources=CPP, cuda_sources=SRC, functions=["chain_kb"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90", "-lineinfo", "-Xptxas=-v"], build_directory=bdir,
                           verbose=False)
    return _ext


def fold_keys(n1):
    nk = 4 * NB
    return [[mix((n1 + (nk * t + k + 1) * GOLD) & M64) | 1 for k in range(nk)] for t in range(32)]


def round_addrs(x, g, G, npages, contig=1):
    """(page, 1-KiB unit in page) of the NB reads of one round for a lane in slice g."""
    npg = npages // G if contig else (npages - g + G - 1) // G
    out = []
    for b in range(NB):
        m = mix((x + (b + 1) * GOLD) & M64)
        idx = (m * (npg * UNITS)) >> 64
        out.append(((idx >> 11) + g * npg if contig else (idx >> 11) * G + g, idx & 2047))
    return out


def round_fold(x, blocks, K):
    """blocks: the NB reads (1,024 bytes each) in order. Returns the next state."""
    h = 0
    for t in range(32):
        for b in range(NB):
            for q in range(2):
                o = 512 * q + 16 * t
                w0 = int.from_bytes(blocks[b][o:o + 8], "little")
                w1 = int.from_bytes(blocks[b][o + 8:o + 16], "little")
                h = (h + w0 * K[t][4 * b + 2 * q] + w1 * K[t][4 * b + 2 * q + 1]) & M64
    return mix(x ^ h)


def replay_lane(read_unit, pt_npages, G, L, n0, n1, S, C, rounds=None, contig=1):
    """Host replay of lane L; read_unit(page, unit) -> 1,024 bytes. Returns the checkpoints."""
    K = fold_keys(n1)
    x = lane_x0(n0, L)
    g = L % G
    cks = []
    for r in range(S if rounds is None else rounds):
        x = round_fold(x, [read_unit(p, u) for p, u in round_addrs(x, g, G, pt_npages, contig)], K)
        if (r + 1) % C == 0:
            cks.append(x)
    return cks


class ChallengeKB:
    """share: an existing chal.Challenge whose counters and checkpoint buffer are reused (no extra GPU memory)."""

    def __init__(self, pt: torch.Tensor, G=16, nlanes=4224, S=600, C=1, contig=1, share=None):
        self.pt, self.G, self.nlanes, self.S, self.C, self.contig = pt, G, nlanes, S, C, contig
        if share is not None:
            assert share.nlanes == nlanes and share.S // share.C == S // C
            self.qcnt, self.ck, self.sink = share.qcnt, share.ck, share.sink
        else:
            self.qcnt = torch.zeros(64, dtype=torch.int32, device=pt.device)
            self.ck = torch.zeros(nlanes * (S // C), dtype=torch.int64, device=pt.device)
            self.sink = torch.zeros(nlanes, dtype=torch.int64, device=pt.device)
        ext()

    def run(self, nonce: bytes, mode=1):
        n0, n1 = nonce_words(nonce)
        ext().chain_kb(self.pt, self.G, self.nlanes, self.S, self.C, s64(n0), s64(n1), self.qcnt, self.ck, self.sink,
                       mode, self.contig)
        return n0, n1

    def bytes_read(self):
        return self.nlanes * self.S * NB * RB


class Kind:
    """What evidence and verification need to know about a challenge kind."""

    def __init__(self, name, round_addrs, round_fold, fold_keys, rb, nb):
        self.name, self.round_addrs, self.round_fold, self.fold_keys, self.RB, self.NB = \
            name, round_addrs, round_fold, fold_keys, rb, nb


LANE128 = Kind("lane128", chal.round_addrs, chal.round_fold, chal.fold_keys, 128, chal.B)
KB = Kind("kb", round_addrs, round_fold, fold_keys, RB, NB)


def kind(name):
    return KB if name == "kb" else LANE128


def gate_nonce(nonce: bytes, gate: int) -> bytes:
    """The challenge's effective nonce: the witness's nonce and the gate the forward parked at (-1: no step running).
    Every address and fold key depends on it, so the parked position is fixed before the challenge reads anything."""
    import struct
    return nonce + b"|parked-at-gate|" + struct.pack("<q", gate)


def layers_of_gate(gate: int, nlayers=64) -> int:
    """KV layers the parked step had written: gate id = layer * 1000 + position in the layer."""
    return gate // 1000 if gate >= 0 else nlayers
