"""Accounting Protocol v3 — Native C++ CUDA-graph responder (aligned lane128_v3 + BLAKE3).

Preserves V2's entire interruptibility & deadlock-freedom architecture (high-priority nonblocking
CUDA graph pre-launched before arming pause gates, bounded rsp_wait watchdog, zero CUDA API calls
between park and release, commit-gate park, decode-entry handling, strict mutex wire ordering)
while swapping ONLY the protocol payload to V3:
  - Host BLAKE3 effective_nonce (single hash, fixed aligned tag 0, zero BLAKE2b).
  - Local gate ID -> V3 protocol progress (l, r_done, i_done) collapse (idle sentinel l = -1).
  - Pre-launched CUDA graph running lane_v3.cu (aligned lane128_v3, 3.22 TB/s) + merkle_v3.cu
    (K_resp-leaf-keyed, unkeyed-parent BLAKE3 response_root over 10.14 MB ck).
  - V3 binary wire protocol (37 B 'S', 105 B 'C', 37 B 'N', 57 B 'R', no 'variant', no 'D').
"""
from __future__ import annotations

import hashlib
import secrets
from functools import cache
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.core import lane_v3 as l3
from accounting_protocol.core import paths as p3
from accounting_protocol.kernels import schedule_v3 as s3

WAIT_MS = 50
STAGE_COLUMNS = 15  # cid, pending, gate(-2:idle), l, r_done, i_done, t0..t5(ns), gpu_ns, start_ns, park_ns

CORE_DIR = Path(__file__).resolve().parent.parent / "core"

RESPONDER_BODY = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <time.h>
#include <sys/socket.h>
#include <poll.h>
#include <immintrin.h>

#define RSP_V3_COMMIT_PARK 0x80000000u
static const long long RSP_V3_IDLE_GATE = (long long)(1ULL << 63);
static const long long RSP_V3_RESET_BASE = 65536LL;
static const int RSP_V3_RESET_CHUNK = 64;
static const long long RSP_V3_INGRESS_GATES = 803LL;
static const long long RSP_V3_PULL_BASE = 131072LL;
static const int RSP_V3_PULL_ROWS = 32;
static const int RSP_V3_BS = 16;

// ------------------------------------------------------------------------- Host-only BLAKE3 (eff_nonce)
static const u32 H_B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static inline u32 h_rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }
static inline void h_b3_g(u32 s[16], int a, int b, int c, int d, u32 x, u32 y) {
  s[a] = s[a] + s[b] + x; s[d] = h_rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];     s[b] = h_rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + y; s[d] = h_rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];     s[b] = h_rotr32(s[b] ^ s[c], 7);
}
static void h_b3_compress(u32 cv[8], const u32 m_in[16], u64 counter, u32 blen, u32 flags) {
  u32 s[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      H_B3_IV[0], H_B3_IV[1], H_B3_IV[2], H_B3_IV[3],
      (u32)counter, (u32)(counter >> 32), blen, flags,
  };
  u32 m[16];
  memcpy(m, m_in, 64);
  static const int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  for (int r = 0; r < 7; r++) {
    h_b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    h_b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    h_b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    h_b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    h_b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    h_b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    h_b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    h_b3_g(s, 3, 4,  9, 14, m[14], m[15]);
    if (r < 6) {
      u32 t[16];
      for (int i = 0; i < 16; i++) t[i] = m[P[i]];
      memcpy(m, t, 64);
    }
  }
  for (int i = 0; i < 8; i++) cv[i] = s[i] ^ s[i + 8];
}

// SPEC §5.2: BLAKE3("PoE/v3/eff_nonce\0" || nonce(32B) || le32(0) || le64(T) || le32(l) || le32(r_done) || le32(i_done))
static void rsp_v3_eff_nonce(const unsigned char* nonce32, u64 T, int32_t l, int32_t r_done, int32_t i_done, u32 out[8]) {
  unsigned char msg[128];
  memset(msg, 0, sizeof(msg));
  static const char dom[17] = {'P','o','E','/','v','3','/','e','f','f','_','n','o','n','c','e','\0'};
  memcpy(msg, dom, 17);
  memcpy(msg + 17, nonce32, 32);
  u32 vtag = 0u;
  memcpy(msg + 49, &vtag, 4);
  memcpy(msg + 53, &T, 8);
  memcpy(msg + 61, &l, 4);
  memcpy(msg + 65, &r_done, 4);
  memcpy(msg + 69, &i_done, 4);
  // Total length = 73 bytes = 64 B (CHUNK_START) + 9 B (CHUNK_END | ROOT)
  u32 cv[8];
  memcpy(cv, H_B3_IV, 32);
  u32 blk0[16], blk1[16];
  memcpy(blk0, msg, 64);
  memcpy(blk1, msg + 64, 64);
  h_b3_compress(cv, blk0, 0ull, 64u, 1u);
  h_b3_compress(cv, blk1, 0ull, 9u, 2u | 8u);
  memcpy(out, cv, 32);
}

static inline int32_t rsp_v3_ingress_width(int32_t n_import, int32_t chunk) {
  if (chunk == RSP_V3_PULL_ROWS || n_import <= 0) return chunk;
  const int64_t denom = RSP_V3_INGRESS_GATES * RSP_V3_BS;
  const int64_t w = ((int64_t)n_import + denom - 1) / denom * RSP_V3_BS;
  return (int32_t)(w > chunk ? w : chunk);
}

// Collapse private GPU gate ID -> V3 protocol progress (l, r_done, i_done) matching schedule_v3.gate_to_progress
static void rsp_v3_gate_to_progress(
    long long gate, int32_t n_reset, int32_t n_import, int32_t ingress_chunk, int32_t L,
    int32_t* out_l, int32_t* out_r, int32_t* out_i)
{
  if (gate == RSP_V3_IDLE_GATE) {
    *out_l = -1; *out_r = 0; *out_i = 0;
    return;
  }
  const long long vocab_gate = (long long)L * 1000LL + 805LL;
  if (gate == -1LL || gate == vocab_gate) {
    *out_l = L; *out_r = n_reset; *out_i = n_import;
    return;
  }
  if (gate > RSP_V3_RESET_BASE && gate < RSP_V3_PULL_BASE) {
    const int64_t done = (gate - RSP_V3_RESET_BASE) * (int64_t)RSP_V3_RESET_CHUNK;
    *out_l = 0;
    *out_r = (int32_t)(done < n_reset ? done : n_reset);
    *out_i = 0;
    return;
  }
  if (gate > RSP_V3_PULL_BASE) {
    const int64_t w = rsp_v3_ingress_width(n_import, ingress_chunk);
    const int64_t done = (gate - RSP_V3_PULL_BASE) * w;
    *out_l = 0;
    *out_r = n_reset;
    *out_i = (int32_t)(done < n_import ? done : n_import);
    return;
  }
  if (gate >= 1LL && gate <= RSP_V3_INGRESS_GATES) {
    const int64_t w = rsp_v3_ingress_width(n_import, ingress_chunk);
    const int64_t done = gate * w;
    *out_l = 0;
    *out_r = n_reset;
    *out_i = (int32_t)(done < n_import ? done : n_import);
    return;
  }
  int32_t l = (int32_t)(gate / 1000LL);
  if (l < 0) l = 0;
  if (l > L) l = L;
  *out_l = l;
  *out_r = n_reset;
  *out_i = n_import;
}

// ------------------------------------------------------------------------- Device-side graph wrappers
__device__ __forceinline__ u64 rsp3_gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u64 rsp3_ld_acq64(const u64* p) {
  u64 v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u32 rsp3_ld_acq32(const u32* p) {
  u32 v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void rsp3_st_rel32(u32* p, u32 v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

struct RspCtlV3 {
  u32 eff[8];
  u64 skip;
  u32 want, go, pad0[4];
  u32 done, expired, resp[8], pad1[6];
  u64 t_begin, t_end, pad2[6];
  u32 started, seen, pad3[14];
};

// dbuf layout (128 bytes device memory):
//   dbuf_u32[0..7]  = eff_nonce[0..7]
//   dbuf_u64[4]     = skip (0=run, 1=cancelled, 2=expired)
//   dbuf_u64[5]     = want
//   dbuf_u64[6]     = t_begin
__global__ void __launch_bounds__(32) rsp3_wait(
    RspCtlV3* ctl, u64* dbuf, u32* qcnt, u32 G, u64 timeout_ns, u32* armed) {
  if (threadIdx.x == 0) {
    const u32 want = rsp3_ld_acq32(&ctl->want);
    // Only this graph writes the decode hint. Arm before publishing started.
    // Once go arrives the image is stable or the host holds an acknowledged park.
    if (armed) atomicExch(armed, 1u);
    rsp3_st_rel32(&ctl->started, want);
    const u64 t0 = rsp3_gt();
    u64 skip = 0ull;
    while (rsp3_ld_acq32(&ctl->go) < want) {
      if (rsp3_gt() - t0 > timeout_ns) { skip = 2ull; break; }
      __nanosleep(256);
    }
    if (armed) atomicExch(armed, 0u);  // Also disarm on expiry, before the next launch.
    dbuf[6] = rsp3_gt();
    u32* deff = (u32*)dbuf;
    if (!skip) {
      for (int i = 0; i < 8; i++) deff[i] = rsp3_ld_acq32(&ctl->eff[i]);
      skip = rsp3_ld_acq64(&ctl->skip);
    }
    dbuf[4] = skip;
    dbuf[5] = (u64)want;
    for (u32 g = 0; g < G; g++) qcnt[g] = 0u;
    if (skip == 2ull) { __threadfence_system(); rsp3_st_rel32(&ctl->expired, want); }
    rsp3_st_rel32(&ctl->seen, want);
  }
}

__global__ void rsp3_setup_kernel(
    const u64* __restrict__ dbuf, u32 nlanes, u32 G,
    uint4* __restrict__ Ks_global, ulonglong2* __restrict__ x0_init, u32* __restrict__ qcnt)
{
  if (dbuf[4] != 0ull) return;
  Nonce32 nw;
  const u32* deff = (const u32*)dbuf;
  #pragma unroll
  for (int i = 0; i < 8; i++) nw.w[i] = deff[i];
  lane_v3_setup_kernel_dev(nw, nlanes, G, Ks_global, x0_init, qcnt);
}

template <int C_MODE>
__global__ void __launch_bounds__(512, 2) rsp3_lane_kernel(
    const u64* __restrict__ pt, u64 npages, u32 G, u32 nlanes, u32 S, u32 C_rt,
    const u64* __restrict__ dbuf,
    const uint4* __restrict__ Ks_global, const ulonglong2* __restrict__ x0_init,
    u32* __restrict__ qcnt, ulonglong2* __restrict__ ck, u64* __restrict__ sink)
{
  if (dbuf[4] != 0ull) return;
  lane_v3_kernel_dev<1, C_MODE>(pt, npages, G, nlanes, S, C_rt, Ks_global, x0_init, qcnt, ck, sink);
}

__global__ void rsp3_leaf_chunks(
    const u64* __restrict__ dbuf, const uint8_t* __restrict__ data, u64 nbytes, u64 nchunks,
    const u32* __restrict__ key_words, int is_single, u32* __restrict__ out_cvs)
{
  if (dbuf[4] != 0ull) return;
  chunks_v3_kernel_dev(data, nbytes, nchunks, 0ull, is_single, key_words, out_cvs);
}

__global__ void rsp3_reduce_level(
    const u64* __restrict__ dbuf, const u32* __restrict__ src, u64 n, u32* __restrict__ dst)
{
  if (dbuf[4] != 0ull) return;
  reduce_level_unkeyed_kernel_dev(src, n, 1, dst);
}

__global__ void __launch_bounds__(32) rsp3_end(RspCtlV3* ctl, const u32* resp, const u64* dbuf) {
  if (threadIdx.x == 0) {
    volatile RspCtlV3* c = ctl;
    for (int i = 0; i < 8; i++) c->resp[i] = resp[i];
    c->t_begin = dbuf[6];
    c->t_end = rsp3_gt();
    __threadfence_system();
    rsp3_st_rel32(&ctl->done, (u32)dbuf[5]);
  }
}

__global__ void __launch_bounds__(32) rsp3_commit_gate(volatile u32* g, u32 step) {
  if (threadIdx.x == 0) {
    if (g[0]) {
      g[1] = RSP_V3_COMMIT_PARK;
      __threadfence_system();
      while (g[0]) __nanosleep(2000);
      g[1] = 0u;
      __threadfence_system();
    }
    g[2] = step;
    __threadfence_system();
  }
}

// ------------------------------------------------------------------------- Host state machine
static inline u64 rsp3_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u64)t.tv_sec * 1000000000ULL + (u64)t.tv_nsec; }

struct RspStateV3 {
  int dev = 0;
  int32_t L = 64;
  cudaStream_t st = nullptr;
  cudaGraphExec_t gx = nullptr;
  RspCtlV3* ctl = nullptr;
  u64* dbuf = nullptr;
  u32 seq = 0;
  volatile u32* g = nullptr;
  std::mutex mu;
  u64 t = 0, step = 0;
  int32_t step_n_reset = 0, step_n_import = 0, step_ingress_chunk = RSP_V3_PULL_ROWS;
  bool announced = false, entry_open = false, parked = false;
  std::atomic<bool> stable_busy{false}, unresolved{false};
  int fd = -1;
  std::thread th;
  std::atomic<bool> stop{false}, failed{false}, abort_{false}, running{false};
  std::mutex err_mu; std::string err;
  std::mutex log_mu; std::vector<long long> stages;
  u64 park_timeout_ns = 120000000000ULL, done_timeout_ns = 10000000000ULL;
  u64 start_ns = 2000000;
  std::atomic<u64> replies{0}, retries{0}, announce_waits{0}, announce_wait_ns{0}, announce_wait_max{0}, commit_waits{0};
  std::atomic<u64> parked_unstarted{0}, park_start_max{0}, released_unstarted{0};
  u64 launch_ns = 0, start_seen_ns = 0;
};
static RspStateV3* rsp3_s = nullptr;

static RspStateV3& rsp3_state() { TORCH_CHECK(rsp3_s != nullptr, "responder_v3: not set up"); return *rsp3_s; }
static std::string rsp3_error(RspStateV3& s) { std::lock_guard<std::mutex> lk(s.err_mu); return s.err; }
static void rsp3_fail(RspStateV3& s, const std::string& why) {
  { std::lock_guard<std::mutex> lk(s.err_mu); if (s.err.empty()) s.err = why; }
  s.failed.store(true);
  if (s.g) s.g[0] = 0;
  s.stable_busy.store(false); s.unresolved.store(false);
}
static std::string rsp3_where(RspStateV3& s, const char* what) {
  volatile RspCtlV3* c = s.ctl;
  return std::string(what) + " (seq " + std::to_string(s.seq) + ", want " + std::to_string(c->want)
         + ", go " + std::to_string(c->go) + ", done " + std::to_string(c->done)
         + ", expired " + std::to_string(c->expired) + ", gate " + std::to_string(s.g[0])
         + " " + std::to_string(s.g[1]) + " " + std::to_string(s.g[2]) + ")";
}
static bool rsp3_bad(RspStateV3& s) { return s.failed.load() || s.abort_.load() || s.stop.load(); }
static bool rsp3_send(RspStateV3& s, const unsigned char* p, size_t n) {
  while (n) {
    const ssize_t k = send(s.fd, p, n, MSG_NOSIGNAL);
    if (k < 0) { if (errno == EINTR || errno == EAGAIN) continue; return false; }
    p += k; n -= (size_t)k;
  }
  return true;
}

// SPEC §4.3 V3 wire frames:
//   'S' (37 B): 'S' || le32(t) || s_t(32B)
//   'C' (105 B): 'C' || le32(t) || lam_t(32B) || le32(n_t) || m_t(32B) || r_t(32B)
//   'R' (57 B): 'R' || le32(cid) || le64(T) || le32(l) || le32(r_done) || le32(i_done) || resp(32B)
static bool rsp3_frame_s(RspStateV3& s, u32 t, const std::string& S) {
  unsigned char f[37];
  f[0] = 'S'; memcpy(f + 1, &t, 4); memcpy(f + 5, S.data(), 32);
  return rsp3_send(s, f, sizeof(f));
}
static bool rsp3_frame_c(RspStateV3& s, u32 t, const std::string& lam, u32 n_t, const std::string& m, const std::string& r) {
  unsigned char f[105];
  f[0] = 'C';
  memcpy(f + 1, &t, 4);
  memcpy(f + 5, lam.data(), 32);
  memcpy(f + 37, &n_t, 4);
  memcpy(f + 41, m.data(), 32);
  memcpy(f + 73, r.data(), 32);
  return rsp3_send(s, f, sizeof(f));
}
static bool rsp3_frame_r(RspStateV3& s, u32 cid, u64 T, int32_t l, int32_t r_done, int32_t i_done, const u32* resp) {
  unsigned char f[57];
  f[0] = 'R';
  memcpy(f + 1, &cid, 4);
  memcpy(f + 5, &T, 8);
  memcpy(f + 13, &l, 4);
  memcpy(f + 17, &r_done, 4);
  memcpy(f + 21, &i_done, 4);
  memcpy(f + 25, resp, 32);
  return rsp3_send(s, f, sizeof(f));
}

static bool rsp3_launch(RspStateV3& s) {
  const u32 k = s.seq + 1u;
  __atomic_store_n(&s.ctl->want, k, __ATOMIC_SEQ_CST);
  const cudaError_t e = cudaGraphLaunch(s.gx, s.st);
  if (e != cudaSuccess) { rsp3_fail(s, std::string("graph launch: ") + cudaGetErrorString(e)); return false; }
  s.seq = k;
  s.launch_ns = rsp3_now(); s.start_seen_ns = 0;
  return true;
}
static void rsp3_go(RspStateV3& s, const u32 eff[8], u64 skip) {
  volatile RspCtlV3* c = s.ctl;
  for (int i = 0; i < 8; i++) c->eff[i] = eff[i];
  c->skip = skip;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  __atomic_store_n(&s.ctl->go, s.seq, __ATOMIC_SEQ_CST);
}
static bool rsp3_launch_started(RspStateV3& s, const u32 eff[8]) {
  volatile RspCtlV3* c = s.ctl;
  for (int i = 0; i < 8; i++) c->eff[i] = eff[i];
  c->skip = 0ull;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  __atomic_store_n(&s.ctl->go, s.seq + 1u, __ATOMIC_SEQ_CST);
  return rsp3_launch(s);
}
static bool rsp3_started(RspStateV3& s) { return __atomic_load_n(&s.ctl->started, __ATOMIC_ACQUIRE) == s.seq; }
static inline void rsp3_note(RspStateV3& s) { if (!s.start_seen_ns && rsp3_started(s)) s.start_seen_ns = rsp3_now(); }
static bool rsp3_wait_done(RspStateV3& s) {
  const u64 t0 = rsp3_now();
  while (__atomic_load_n(&s.ctl->done, __ATOMIC_ACQUIRE) < s.seq) {
    if (rsp3_now() - t0 > s.done_timeout_ns) return false;
    rsp3_note(s);
    _mm_pause();
  }
  rsp3_note(s);
  return true;
}
static bool rsp3_expired(RspStateV3& s) { return __atomic_load_n(&s.ctl->expired, __ATOMIC_ACQUIRE) == s.seq; }
static bool rsp3_release(RspStateV3& s) {
  s.g[0] = 0u;
  const u64 w0 = rsp3_now();
  while (s.g[1]) {
    if (rsp3_now() - w0 > 5000000000ULL) { rsp3_fail(s, "GPU did not release gate"); return false; }
    _mm_pause();
  }
  return true;
}
static u32 rsp3_passed(RspStateV3& s) { return s.g[2]; }
static void rsp3_max(std::atomic<u64>& m, u64 v) { u64 x = m.load(); while (v > x && !m.compare_exchange_weak(x, v)) {} }

static void rsp3_nonce(RspStateV3& s, u32 cid, const unsigned char* nonce32) {
  const u64 t0 = rsp3_now();
  bool pending = false, stable = false, launched = false, have = false;
  long long gate = RSP_V3_IDLE_GATE;
  u64 T = 0, commit_wait = 0, t3 = 0, t4 = 0, park_seen = 0;
  int32_t out_l = -1, out_r = 0, out_i = 0;
  u32 eff[8] = {0};
  const u32 zero_eff[8] = {0};

  std::unique_lock<std::mutex> lk(s.mu);
  const u64 t1 = rsp3_now();
  for (;;) {
    gate = RSP_V3_IDLE_GATE;
    if (have && rsp3_expired(s)) { have = false; s.retries.fetch_add(1); }
    if (!s.announced || s.entry_open) {
      if (s.entry_open) { pending = true; gate = 804LL; out_l = 0; out_r = 0; out_i = 0; }
      else { pending = false; gate = RSP_V3_IDLE_GATE; out_l = -1; out_r = 0; out_i = 0; }
      s.stable_busy.store(true); T = s.t; stable = true;
      break;
    }
    pending = true;
    const u64 step = s.step;
    const u64 cur_T = s.t;
    const int32_t nr = s.step_n_reset, ni = s.step_n_import, ic = s.step_ingress_chunk;
    if (rsp3_passed(s) >= (u32)step) {
      // Forward + lm_head + chunked GPU kv_records are complete; remaining sampling/M_t/led
      // never mutate [w | kv | pad]. Answer immediately at l=L on the stable pending image
      // while holding rsp3_commit until this reply is serialized (Round 08).
      gate = -1LL;
      out_l = s.L; out_r = nr; out_i = ni;
      s.stable_busy.store(true);
      T = s.t;
      stable = true;
      s.commit_waits.fetch_add(1);
      break;
    }
    if (!have) {
      lk.unlock();
      if (!rsp3_launch(s)) return;
      have = true;
      lk.lock();
      continue;
    }
    s.g[0] = 1u; s.unresolved.store(true);
    lk.unlock();
    u32 w = 0u;
    const u64 w0 = rsp3_now();
    for (;;) {
      w = s.g[1];
      rsp3_note(s);
      if (w || rsp3_passed(s) >= (u32)step || rsp3_expired(s)) break;
      if (rsp3_bad(s) || rsp3_now() - w0 > s.park_timeout_ns) {
        rsp3_fail(s, "forward neither parked nor passed commit gate"); return;
      }
      _mm_pause();
    }
    if (w) {
      const u64 p0 = rsp3_now();
      park_seen = p0;
      rsp3_note(s);
      bool run = rsp3_started(s);
      if (!run) {
        s.parked_unstarted.fetch_add(1);
        while (!(run = rsp3_started(s)) && !rsp3_expired(s) && rsp3_now() - p0 < s.start_ns) _mm_pause();
        rsp3_note(s);
        rsp3_max(s.park_start_max, rsp3_now() - p0);
      }
      if (run && !rsp3_expired(s)) {
        t3 = rsp3_now();
        gate = (w == RSP_V3_COMMIT_PARK) ? -1LL : (long long)w - 1LL;
        rsp_v3_gate_to_progress(gate, nr, ni, ic, s.L, &out_l, &out_r, &out_i);
        rsp_v3_eff_nonce(nonce32, cur_T, out_l, out_r, out_i, eff);
        rsp3_go(s, eff, 0ull);
        have = false;
        if (!rsp3_wait_done(s)) { rsp3_fail(s, rsp3_where(s, "challenge timeout at gate")); return; }
        t4 = rsp3_now();
        if (!rsp3_expired(s)) {
          lk.lock();
          s.unresolved.store(false); s.parked = true; T = s.t; launched = true;
          break;
        }
        s.retries.fetch_add(1);
      } else if (!run) {
        s.released_unstarted.fetch_add(1);
      }
    }
    if (!rsp3_release(s)) return;
    if (w && have && !rsp3_started(s) && !rsp3_expired(s)) {
      const u64 r0 = rsp3_now();
      while (!rsp3_started(s) && !rsp3_expired(s)) {
        if (rsp3_bad(s) || rsp3_now() - r0 > s.park_timeout_ns) { rsp3_fail(s, rsp3_where(s, "challenge did not start")); return; }
        _mm_pause();
      }
      rsp3_note(s);
    }
    lk.lock();
    s.unresolved.store(false);
  }
  lk.unlock();

  const u64 t2 = t1 + commit_wait;
  if (stable) {
    t3 = rsp3_now();
    rsp_v3_eff_nonce(nonce32, T, out_l, out_r, out_i, eff);
    bool ok = false;
    if (have && !rsp3_expired(s)) {
      rsp3_go(s, eff, 0ull);
      if (!rsp3_wait_done(s)) { rsp3_fail(s, rsp3_where(s, "challenge timeout on stable image")); return; }
      ok = !rsp3_expired(s);
    }
    have = false;
    if (!ok) {
      if (!rsp3_launch_started(s, eff)) return;
      if (!rsp3_wait_done(s) || rsp3_expired(s)) { rsp3_fail(s, rsp3_where(s, "challenge timeout on stable image")); return; }
    }
    t4 = rsp3_now();
  }

  u32 resp[8];
  volatile RspCtlV3* c = s.ctl;
  for (int i = 0; i < 8; i++) resp[i] = c->resp[i];
  const long long gpu = (long long)(c->t_end - c->t_begin);

  lk.lock();
  const bool same = s.t == T;
  const bool sent = same && rsp3_frame_r(s, cid, T, out_l, out_r, out_i, resp);
  if (sent && stable) s.stable_busy.store(false);
  lk.unlock();
  const u64 t5 = rsp3_now();
  if (!sent) { rsp3_fail(s, same ? "reply send failed" : "commit sent while answering"); return; }

  if (launched) {
    if (!rsp3_release(s)) return;
    lk.lock(); s.parked = false; lk.unlock();
  }
  {
    const long long started = s.start_seen_ns ? (long long)(s.start_seen_ns - s.launch_ns) : -1LL;
    const long long parked = launched ? (long long)(park_seen - s.launch_ns) : -1LL;
    const long long row[15] = {
        (long long)cid, pending ? 1LL : 0LL, gate == RSP_V3_IDLE_GATE ? -2LL : gate,
        (long long)out_l, (long long)out_r, (long long)out_i,
        (long long)t0, (long long)t1, (long long)t2, (long long)t3, (long long)t4, (long long)t5,
        gpu, started, parked,
    };
    std::lock_guard<std::mutex> lg(s.log_mu);
    s.stages.insert(s.stages.end(), row, row + 15);
  }
  s.replies.fetch_add(1);
}

static void rsp3_loop(RspStateV3* sp) {
  RspStateV3& s = *sp;
  cudaSetDevice(s.dev);
  unsigned char buf[64];
  size_t have = 0, need = 1;
  while (!s.stop.load(std::memory_order_relaxed) && !s.failed.load() && !s.abort_.load()) {
    if (have == 0) {
      // Sleep until socket readable (5 ms timeout bounds stop/abort recheck on idle link).
      pollfd watch{s.fd, POLLIN, 0};
      const int ready = ::poll(&watch, 1, 5);
      if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
      if (ready < 0) {
        rsp3_fail(s, std::string("poll: ") + strerror(errno)); break;
      }
      if (s.stop.load(std::memory_order_relaxed) || s.failed.load() || s.abort_.load()) break;
    }
    const ssize_t k = recv(s.fd, buf + have, need - have, MSG_DONTWAIT);
    if (k < 0) {
      if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        rsp3_fail(s, std::string("recv: ") + strerror(errno)); break;
      }
      _mm_pause();
      continue;
    }
    if (k == 0) { rsp3_fail(s, "witness closed link"); break; }
    have += (size_t)k;
    if (have == 1 && need == 1) {
      // V3 witness -> prover: ONLY 'N' (1 + 4 + 32 = 37 B)
      if (buf[0] != 'N') { rsp3_fail(s, "unknown witness frame"); break; }
      need = 37;
      continue;
    }
    if (have < need) continue;
    u32 cid = 0; memcpy(&cid, buf + 1, 4);
    rsp3_nonce(s, cid, buf + 5);
    have = 0; need = 1;
  }
  if (__atomic_load_n(&s.ctl->done, __ATOMIC_ACQUIRE) < s.seq) {
    const u32 z[8] = {0};
    rsp3_go(s, z, 1ull);
    rsp3_wait_done(s);
  }
  s.running.store(false);
}

// ------------------------------------------------------------------------- Python bindings
void rsp3_reset() {
  if (!rsp3_s) return;
  RspStateV3* s = rsp3_s;
  rsp3_s = nullptr;
  if (s->th.joinable()) { s->stop.store(true); s->th.join(); }
  if (s->gx) cudaGraphExecDestroy(s->gx);
  if (s->st) cudaStreamDestroy(s->st);
  if (s->dbuf) cudaFree(s->dbuf);
  if (s->ctl) cudaFreeHost(s->ctl);
  delete s;
}

void rsp3_setup(
    int64_t gctl, int64_t L, int64_t pt, int64_t npages, int64_t G, int64_t nlanes, int64_t S, int64_t C,
    int64_t ks_buf, int64_t x0_buf, int64_t qcnt, int64_t ck, int64_t ck_bytes, int64_t sink,
    int64_t kresp, int64_t scratch_a, int64_t scratch_b, int64_t resp, int64_t wait_ns, int64_t armed)
{
  if (rsp3_s != nullptr) rsp3_reset();
  TORCH_CHECK(gctl && pt && ks_buf && x0_buf && qcnt && ck && sink && scratch_a && scratch_b && resp, "responder_v3: null ptr");
  TORCH_CHECK(G >= 1 && G <= 64 && nlanes >= 16 && nlanes % 16 == 0 && S >= 1 && C >= 1 && S % C == 0, "responder_v3: geometry");
  TORCH_CHECK(npages % G == 0, "responder_v3: npages % G != 0");
  TORCH_CHECK(ck_bytes == nlanes * (S / C) * 16, "responder_v3: ck_bytes mismatch");
  TORCH_CHECK(wait_ns > 0, "responder_v3: wait_ns");

  RspStateV3* s = new RspStateV3();
  s->L = (int32_t)L;
  TORCH_CHECK(cudaGetDevice(&s->dev) == cudaSuccess, "responder_v3: device");
  int lo = 0, hi = 0;
  TORCH_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess
              && cudaStreamCreateWithPriority(&s->st, cudaStreamNonBlocking, hi) == cudaSuccess, "responder_v3: stream");
  void* p = nullptr;
  TORCH_CHECK(cudaHostAlloc(&p, sizeof(RspCtlV3), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "responder_v3: host alloc");
  memset(p, 0, sizeof(RspCtlV3));
  s->ctl = (RspCtlV3*)p;
  void* dp = nullptr;
  TORCH_CHECK(cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess, "responder_v3: device ptr");
  RspCtlV3* ctl_d = (RspCtlV3*)dp;
  TORCH_CHECK(cudaMalloc(&p, 128) == cudaSuccess && cudaMemset(p, 0, 128) == cudaSuccess, "responder_v3: dbuf");
  s->dbuf = (u64*)p;
  s->g = (volatile u32*)gctl;
  s->g[2] = 0u;

  // Capture high-priority CUDA graph: wait -> setup -> lane128_v3 -> BLAKE3 Merkle response_root -> end
  TORCH_CHECK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "responder_v3: capture begin");
  rsp3_wait<<<1, 32, 0, s->st>>>(ctl_d, s->dbuf, (u32*)qcnt, (u32)G, (u64)wait_ns, (u32*)armed);
  const u32 setup_blocks = (u32)((std::max<int64_t>(nlanes, std::max<int64_t>(G, 136)) + 255) / 256);
  rsp3_setup_kernel<<<setup_blocks, 256, 0, s->st>>>(
      s->dbuf, (u32)nlanes, (u32)G, (uint4*)ks_buf, (ulonglong2*)x0_buf, (u32*)qcnt);
  const u32 grid = (u32)((nlanes + 15) / 16);
  if (C == 1) {
    rsp3_lane_kernel<1><<<grid, 512, 0, s->st>>>(
        (const u64*)pt, (u64)npages, (u32)G, (u32)nlanes, (u32)S, 1u,
        s->dbuf, (const uint4*)ks_buf, (const ulonglong2*)x0_buf, (u32*)qcnt, (ulonglong2*)ck, (u64*)sink);
  } else {
    rsp3_lane_kernel<0><<<grid, 512, 0, s->st>>>(
        (const u64*)pt, (u64)npages, (u32)G, (u32)nlanes, (u32)S, (u32)C,
        s->dbuf, (const uint4*)ks_buf, (const ulonglong2*)x0_buf, (u32*)qcnt, (ulonglong2*)ck, (u64*)sink);
  }
  const u64 nchunks = (ck_bytes == 0) ? 1ull : (((u64)ck_bytes + 1023ull) >> 10);
  const u32* kptr = kresp ? (const u32*)kresp : nullptr;
  u32* cur = (nchunks == 1ull) ? (u32*)resp : (u32*)scratch_a;
  u32* nxt = (u32*)scratch_b;
  rsp3_leaf_chunks<<<(unsigned)((nchunks + 255ull) / 256ull), 256, 0, s->st>>>(
      s->dbuf, (const uint8_t*)ck, (u64)ck_bytes, nchunks, kptr, (nchunks == 1ull) ? 1 : 0, cur);
  u64 n = nchunks;
  while (n > 1ull) {
    const u64 out_n = (n + 1ull) >> 1;
    u32* dst = (out_n == 1ull) ? (u32*)resp : nxt;
    rsp3_reduce_level<<<(unsigned)((out_n + 255ull) / 256ull), 256, 0, s->st>>>(s->dbuf, cur, n, dst);
    if (out_n == 1ull) break;
    std::swap(cur, nxt);
    n = out_n;
  }
  rsp3_end<<<1, 32, 0, s->st>>>(ctl_d, (const u32*)resp, s->dbuf);

  cudaGraph_t graph = nullptr;
  TORCH_CHECK(cudaStreamEndCapture(s->st, &graph) == cudaSuccess && cudaGetLastError() == cudaSuccess, "responder_v3: capture end");
  TORCH_CHECK(cudaGraphInstantiate(&s->gx, graph, 0) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess
              && cudaGraphUpload(s->gx, s->st) == cudaSuccess && cudaStreamSynchronize(s->st) == cudaSuccess, "responder_v3: graph");
  rsp3_s = s;
}

std::tuple<pybind11::bytes, int64_t> rsp3_run(std::string nonce, int64_t T, int64_t l, int64_t r_done, int64_t i_done) {
  RspStateV3& s = rsp3_state();
  TORCH_CHECK(!s.running.load() && !s.failed.load() && nonce.size() == 32, "responder_v3: run");
  u32 resp[8]; long long gpu = 0; bool ok = false;
  {
    pybind11::gil_scoped_release nogil;
    u32 eff[8];
    rsp_v3_eff_nonce((const unsigned char*)nonce.data(), (u64)T, (int32_t)l, (int32_t)r_done, (int32_t)i_done, eff);
    if (rsp3_launch_started(s, eff)) ok = rsp3_wait_done(s) && !rsp3_expired(s);
    if (ok) {
      volatile RspCtlV3* c = s.ctl;
      for (int i = 0; i < 8; i++) resp[i] = c->resp[i];
      gpu = (long long)(c->t_end - c->t_begin);
    }
  }
  TORCH_CHECK(ok, "responder_v3: run failed: ", rsp3_error(s));
  return std::make_tuple(pybind11::bytes((const char*)resp, 32), (int64_t)gpu);
}

void rsp3_start(int64_t fd) {
  RspStateV3& s = rsp3_state();
  TORCH_CHECK(!s.running.load() && !s.failed.load() && fd >= 0, "responder_v3: start");
  s.fd = (int)fd; s.stop.store(false); s.running.store(true);
  s.th = std::thread(rsp3_loop, &s);
}

int64_t rsp3_announce(int64_t t, std::string s_t, int64_t n_reset, int64_t n_import, int64_t ingress_chunk, bool decode_entry) {
  RspStateV3& s = rsp3_state();
  TORCH_CHECK(s_t.size() == 32, "responder_v3: s_t size");
  u64 waited = 0; bool ok = false; std::string why;
  {
    pybind11::gil_scoped_release nogil;
    const u64 t0 = rsp3_now();
    std::unique_lock<std::mutex> lk(s.mu);
    while ((s.stable_busy.load() || s.unresolved.load()) && !s.failed.load()) {
      lk.unlock();
      while ((s.stable_busy.load() || s.unresolved.load()) && !s.failed.load()) _mm_pause();
      lk.lock();
    }
    waited = rsp3_now() - t0;
    if (s.failed.load()) why = "responder_v3 failed";
    else if (s.announced || (u64)t != s.t + 1) why = "announce out of order";
    else if (!rsp3_frame_s(s, (u32)t, s_t)) why = "announce send failed";
    else {
      s.announced = true;
      s.entry_open = decode_entry;
      s.step = (u64)t;
      s.step_n_reset = (int32_t)n_reset;
      s.step_n_import = (int32_t)n_import;
      s.step_ingress_chunk = (int32_t)ingress_chunk;
      ok = true;
    }
  }
  TORCH_CHECK(ok, "responder_v3: ", why, " ", rsp3_error(s));
  if (waited > 20000) {
    s.announce_waits.fetch_add(1); s.announce_wait_ns.fetch_add(waited);
    rsp3_max(s.announce_wait_max, waited);
  }
  return (int64_t)waited;
}

bool rsp3_close_entry(int64_t t) {
  RspStateV3& s = rsp3_state();
  bool ok = false, busy = false;
  {
    pybind11::gil_scoped_release nogil;
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.announced && s.step == (u64)t && s.entry_open) {
      s.entry_open = false;
      busy = s.stable_busy.load();
      lk.unlock();
      if (busy) {
        const u64 start = rsp3_now();
        while (s.stable_busy.load() && !rsp3_bad(s)) {
          if (rsp3_now() - start > s.park_timeout_ns) { rsp3_fail(s, "decode entry timeout"); break; }
          _mm_pause();
        }
      }
      ok = !rsp3_bad(s);
    }
  }
  TORCH_CHECK(ok, "responder_v3: invalid/failed decode entry close ", rsp3_error(s));
  return busy;
}

void rsp3_commit_gate_launch(int64_t stream, int64_t t) {
  RspStateV3& s = rsp3_state();
  cudaError_t e;
  {
    pybind11::gil_scoped_release nogil;
    rsp3_commit_gate<<<1, 32, 0, (cudaStream_t)stream>>>(s.g, (u32)t);
    e = cudaGetLastError();
  }
  TORCH_CHECK(e == cudaSuccess, "responder_v3: commit_gate launch: ", cudaGetErrorString(e));
}

void rsp3_commit(int64_t t, std::string lam_t, int64_t n_t, std::string m_t, std::string r_t) {
  RspStateV3& s = rsp3_state();
  TORCH_CHECK(lam_t.size() == 32 && m_t.size() == 32 && r_t.size() == 32, "responder_v3: commit sizes");
  bool ok = false; std::string why;
  {
    pybind11::gil_scoped_release nogil;
    std::unique_lock<std::mutex> lk(s.mu);
    while ((s.stable_busy.load() || s.unresolved.load() || s.parked) && !rsp3_bad(s)) {
      lk.unlock();
      _mm_pause();
      lk.lock();
    }
    if (rsp3_bad(s)) why = "responder_v3 failed";
    else if (!s.announced || s.step != (u64)t || s.parked || s.entry_open || s.stable_busy.load())
      why = "commit out of order";
    else if (!rsp3_frame_c(s, (u32)t, lam_t, (u32)n_t, m_t, r_t)) why = "commit send failed";
    else {
      s.t = (u64)t; s.announced = false; ok = true;
    }
  }
  TORCH_CHECK(ok, "responder_v3: ", why, " ", rsp3_error(s));
}

// Send ordered end-of-observation marker b'E' under s.mu (serialized with rsp3_frame_r).
void rsp3_finish() {
  RspStateV3& s = rsp3_state();
  bool ok = false; std::string why;
  {
    pybind11::gil_scoped_release nogil;
    std::unique_lock<std::mutex> lk(s.mu);
    while ((s.stable_busy.load() || s.unresolved.load() || s.parked) && !rsp3_bad(s)) {
      lk.unlock();
      _mm_pause();
      lk.lock();
    }
    const unsigned char e = 'E';
    if (rsp3_bad(s)) why = "responder_v3 failed";
    else if (s.announced) why = "cannot finish with uncommitted step";
    else if (!rsp3_send(s, &e, 1)) why = "end marker send failed";
    else ok = true;
  }
  TORCH_CHECK(ok, "responder_v3: ", why, " ", rsp3_error(s));
}

void rsp3_abort() { if (rsp3_s) { rsp3_s->abort_.store(true); if (rsp3_s->g) rsp3_s->g[0] = 0u; } }
void rsp3_stop() {
  if (!rsp3_s) return;
  RspStateV3& s = *rsp3_s;
  pybind11::gil_scoped_release nogil;
  s.stop.store(true);
  if (s.th.joinable()) s.th.join();
}
std::string rsp3_last_error() { return rsp3_s ? rsp3_error(*rsp3_s) : std::string(); }
std::vector<int64_t> rsp3_stages() {
  RspStateV3& s = rsp3_state();
  std::lock_guard<std::mutex> lk(s.log_mu);
  return std::vector<int64_t>(s.stages.begin(), s.stages.end());
}
std::vector<int64_t> rsp3_stats() {
  RspStateV3& s = rsp3_state();
  return {
      (int64_t)s.replies.load(), (int64_t)s.retries.load(),
      (int64_t)s.announce_waits.load(), (int64_t)s.announce_wait_ns.load(),
      (int64_t)s.announce_wait_max.load(), (int64_t)s.commit_waits.load(),
      (int64_t)s.parked_unstarted.load(), (int64_t)s.park_start_max.load(),
      (int64_t)s.released_unstarted.load(),
  };
}
pybind11::bytes rsp3_eff_nonce_py(std::string nonce, int64_t T, int64_t l, int64_t r_done, int64_t i_done) {
  TORCH_CHECK(nonce.size() == 32);
  u32 out[8];
  rsp_v3_eff_nonce((const unsigned char*)nonce.data(), (u64)T, (int32_t)l, (int32_t)r_done, (int32_t)i_done, out);
  return pybind11::bytes((const char*)out, 32);
}
"""

CPP_DECLS = """
void rsp3_reset();
void rsp3_setup(
    int64_t gctl, int64_t L, int64_t pt, int64_t npages, int64_t G, int64_t nlanes, int64_t S, int64_t C,
    int64_t ks_buf, int64_t x0_buf, int64_t qcnt, int64_t ck, int64_t ck_bytes, int64_t sink,
    int64_t kresp, int64_t scratch_a, int64_t scratch_b, int64_t resp, int64_t wait_ns, int64_t armed);
std::tuple<pybind11::bytes, int64_t> rsp3_run(std::string nonce, int64_t T, int64_t l, int64_t r_done, int64_t i_done);
void rsp3_start(int64_t fd);
int64_t rsp3_announce(int64_t t, std::string s_t, int64_t n_reset, int64_t n_import, int64_t ingress_chunk, bool decode_entry);
bool rsp3_close_entry(int64_t t);
void rsp3_commit_gate_launch(int64_t stream, int64_t t);
void rsp3_commit(int64_t t, std::string lam_t, int64_t n_t, std::string m_t, std::string r_t);
void rsp3_finish();
void rsp3_abort();
void rsp3_stop();
std::string rsp3_last_error();
std::vector<int64_t> rsp3_stages();
std::vector<int64_t> rsp3_stats();
pybind11::bytes rsp3_eff_nonce_py(std::string nonce, int64_t T, int64_t l, int64_t r_done, int64_t i_done);
"""

FUNCTIONS = [
    "rsp3_reset", "rsp3_setup", "rsp3_run", "rsp3_start", "rsp3_announce", "rsp3_close_entry",
    "rsp3_commit_gate_launch", "rsp3_commit", "rsp3_finish", "rsp3_abort", "rsp3_stop",
    "rsp3_last_error", "rsp3_stages", "rsp3_stats", "rsp3_eff_nonce_py",
]


def _compose_cuda_source() -> str:
    """Assemble lane_v3.cu + merkle_v3.cu (device-callable) + V3 responder without modifying core .cu files."""
    lane_src = (CORE_DIR / "lane_v3.cu").read_text()
    lane_part = lane_src[:lane_src.index('extern "C" int launch_lane_v3')]
    # Expose device-callable bodies while keeping core/lane_v3.cu 100% untouched on disk
    lane_part = lane_part.replace(
        "__global__ void lane_v3_setup_kernel(",
        "__device__ __forceinline__ void lane_v3_setup_kernel_dev(",
    ).replace(
        "__global__ void __launch_bounds__(512, 2) lane_v3_kernel(",
        "__device__ __forceinline__ void lane_v3_kernel_dev(",
    )

    merkle_src = (CORE_DIR / "merkle_v3.cu").read_text()
    # Extract BLAKE3 helpers + leaf_chunks_kernel + reduce_level_unkeyed_kernel in a clean namespace
    m_start = merkle_src.index("__constant__ u32 B3_IV[8]")
    m_end = merkle_src.index("// Compute canonical unkeyed BLAKE3 Merkle digest")
    merkle_part = merkle_src[m_start:m_end]
    # Rename conflicting symbol names cleanly inside namespace m3_rsp
    merkle_part = (
        "namespace m3_rsp {\n"
        + merkle_part.replace(
            "__global__ void chunks_v3_kernel(",
            "__device__ __forceinline__ void chunks_v3_kernel_dev(",
        ).replace(
            "__global__ void reduce_level_unkeyed_kernel(",
            "__device__ __forceinline__ void reduce_level_unkeyed_kernel_dev(",
        )
        + "\n} // namespace m3_rsp\n"
        + "using m3_rsp::chunks_v3_kernel_dev;\n"
        + "using m3_rsp::reduce_level_unkeyed_kernel_dev;\n"
    )
    return lane_part + "\n" + merkle_part + "\n" + RESPONDER_BODY


@cache
def ext():
    from torch.utils.cpp_extension import load_inline
    src = _compose_cuda_source()
    tag = hashlib.sha256((src + CPP_DECLS).encode()).hexdigest()[:12]
    bdir = p3.build_dir(f"responder_v3_{tag}")
    return load_inline(
        name=f"responder_v3_{tag}",
        cpp_sources=CPP_DECLS,
        cuda_sources=src,
        functions=FUNCTIONS,
        extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "-lineinfo"],
        build_directory=str(bdir),
        verbose=False,
    )


def host_eff_nonce(nonce: bytes, T: int, l: int, r_done: int, i_done: int) -> bytes:
    return ext().rsp3_eff_nonce_py(nonce, int(T), int(l), int(r_done), int(i_done))


class ResponderV3:
    """Native C++ high-priority CUDA-graph responder for Accounting Protocol v3."""

    def __init__(
        self,
        ctl_ptr: int,
        chal: l3.LaneChallengeV3,
        L: int = s3.LAYERS,
        wait_ms: int = WAIT_MS,
        *,
        armed: torch.Tensor | None = None,
    ):
        self.x = ext()
        self.chal = chal
        self.L = int(L)
        if armed is not None and (
            armed.device != chal.pt.device or armed.dtype != torch.int32 or armed.numel() != 1
        ):
            raise ValueError("expected one int32 on the challenge device")
        self._keep = (armed, chal, chal.pt, chal.ks_buf, chal.x0_buf, chal.qcnt, chal.ck, chal.sink,
                      chal._sa, chal._sb, chal._root, chal._k_resp_dev)
        k_ptr = chal._k_resp_dev.data_ptr() if chal._k_resp_dev is not None else 0
        self.x.rsp3_setup(
            int(ctl_ptr), self.L,
            chal.pt.data_ptr(), chal.npages, chal.G, chal.nlanes, chal.S, chal.C,
            chal.ks_buf.data_ptr(), chal.x0_buf.data_ptr(), chal.qcnt.data_ptr(),
            chal.ck.data_ptr(), chal.ck_bytes, chal.sink.data_ptr(),
            k_ptr, chal._sa.data_ptr(), chal._sb.data_ptr(), chal._root.data_ptr(),
            int(wait_ms * 1e6), 0 if armed is None else armed.data_ptr(),
        )

    def self_test(self) -> None:
        """Verify CUDA-graph responder matches LaneChallengeV3.answer() bit-for-bit across idle & mid-step states."""
        for T, l_v, rd, id_ in ((0, -1, 0, 0), (3, 0, 64, 0), (3, 0, 64, 32), (3, 32, 64, 32), (3, self.L, 64, 32)):
            nonce = secrets.token_bytes(32)
            eff = c3.effective_nonce(nonce, T, l_v, rd, id_)
            assert host_eff_nonce(nonce, T, l_v, rd, id_) == eff, "C++ host BLAKE3 eff_nonce mismatch"
            expected = self.chal.answer(eff)
            ck_ref = self.chal.ck.cpu()
            self.chal.ck.fill_(-1)
            self.chal._root.zero_()
            torch.cuda.current_stream().synchronize()
            got, _ = self.run(nonce, T, l_v, rd, id_)
            if got != expected or not torch.equal(self.chal.ck.cpu(), ck_ref):
                raise RuntimeError(f"ResponderV3 self_test mismatch at {(T, l_v, rd, id_)}")

    def run(self, nonce: bytes, T: int, l: int, r_done: int, i_done: int) -> Tuple[bytes, int]:
        return self.x.rsp3_run(nonce, int(T), int(l), int(r_done), int(i_done))

    def start(self, fd: int) -> None:
        self.x.rsp3_start(int(fd))

    def announce(
        self,
        t: int,
        s_t: bytes,
        *,
        n_reset: int = 0,
        n_import: int = 0,
        ingress_chunk: int = s3.PULL_ROWS,
        decode_entry: bool = False,
    ) -> int:
        return self.x.rsp3_announce(int(t), s_t, int(n_reset), int(n_import), int(ingress_chunk), bool(decode_entry))

    def close_entry(self, t: int) -> bool:
        return self.x.rsp3_close_entry(int(t))

    def commit_gate(self, t: int) -> None:
        self.x.rsp3_commit_gate_launch(int(torch.cuda.current_stream().cuda_stream), int(t))

    def commit(self, t: int, lam_t: bytes, n_t: int, m_t: bytes, r_t: bytes) -> None:
        self.x.rsp3_commit(int(t), lam_t, int(n_t), m_t, r_t)

    def finish(self) -> None:
        self.x.rsp3_finish()

    def abort(self) -> None:
        self.x.rsp3_abort()

    def stop(self) -> None:
        self.x.rsp3_stop()

    def reset(self) -> None:
        self.x.rsp3_reset()

    def check(self) -> None:
        err = self.x.rsp3_last_error()
        if err:
            raise RuntimeError(f"ResponderV3 error: {err}")

    def stages(self) -> np.ndarray:
        return np.asarray(self.x.rsp3_stages(), np.int64).reshape(-1, STAGE_COLUMNS)

    def stats(self) -> dict:
        (replies, retries, waits, wait_ns, wait_max, commit_waits, unstarted, start_max, released) = self.x.rsp3_stats()
        return dict(
            replies=replies, retries=retries,
            announce_waits=waits, announce_wait_ms=wait_ns / 1e6, announce_wait_max_ms=wait_max / 1e6,
            replies_after_commit=commit_waits, parked_before_start=unstarted,
            start_after_park_max_ms=start_max / 1e6, released_before_start=released,
        )
