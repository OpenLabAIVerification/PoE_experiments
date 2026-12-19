"""Native responder (SPEC §6.3): a C++ thread inside vLLM's process answers the witness's nonces without Python.

The thread busy-polls the witness link's socket. On a nonce it decides the prover's state under a mutex held for
microseconds. The challenge is one CUDA graph on a high-priority stream: a one-thread kernel that waits for a
host-mapped go word, the lane128 kernel of chal.py, the response root of b3k.py and a kernel that publishes the root
to host-mapped memory. The thread launches that graph *before* it arms the pause gates, so starting it at a park is a
host store: no CUDA call lies between a park and its release (a launch can wait for another thread's cudaFree or
cudaFreeHost, and those wait for a parked forward). It is started only once its first kernel runs. At a park the
forward's earlier kernels have finished, so that takes microseconds, unless the challenge waits behind work submitted
before it: a kernel's first launch, with lazy module loading, orders all later work behind all earlier work, the parked
forward included. Then the gates are released and armed again once the challenge runs.

  - no step announced: launch, start, reply (t, no gate); the next announcement waits until the reply is sent;
  - eligible decode preparation: launch, start, reply (t, 804) on the same bytes visible at the first QKV gate.
    Before dispatching the model the host closes this option and waits for any claimed reply to be sent;
  - a step announced: launch, arm the gates, wait for the park at the next gate (a layer gate, or the commit gate
    after the forward and before the commit kernels: -1, the state before the commit), compute the effective nonce
    and its lane128 words on the host (BLAKE2b, as chal.nonce_words), start, reply (t, gate), release;
  - the step's commit gate already passed: end a launched challenge as a no-op (nothing may wait for go while the
    reply waits for the engine's thread), wait for the commit (its kernels' GPU work and the chain value on the
    host), then answer (t + 1, no gate) before the next announcement.

The engine's thread calls announce (before the step's resets), commit_gate (on the forward's stream after the forward)
and commit (after the chain value). Every prover message goes through the same mutex, so the order on the wire is
the order of the state a reply claims.

The waiting kernel gives up after wait_ms (the challenge then does nothing) and the thread tries again. That bounds
the cycles a challenge waiting for go can be part of: a lazy module load after its launch orders the forward's later
work, gates included, behind it; another thread's cudaFree waits for it. Nothing is queued between nonces.

Kernels: chal.py's chain_kernel and b3k.py's chunks/reduce kernels, compiled from their own source text (the chain
kernel as a device function under a wrapper that reads the nonce words from device memory); new here: rsp_wait,
rsp_chain, rsp_end and rsp_commit_gate. Opt in to two lanes per warp with p2=True. Only the chain implementation
and thread count change. The responder verifies the live checkpoints and root before taking witness requests.
"""
import hashlib
import os
from pathlib import Path
import secrets

import numpy as np
import torch

import b3k
import chal
import paths

WAIT_MS = 50          # a launched challenge waits this long for its start, then ends as a no-op
NO_GATE = -(1 << 63)
STAGE_COLUMNS = 12     # cid, pending, gate (-2: none), t0..t5 (host CLOCK_MONOTONIC ns), challenge GPU ns,
                       # launch -> first kernel running, launch -> park (host-observed ns, -1: none)

SRC = r"""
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
#include <immintrin.h>

#define RSP_COMMIT_PARK 0x80000000u        // parked word of the commit gate (gate -1); layer gates write id + 1
static const long long RSP_NO_GATE = (long long)(1ULL << 63);

// ------------------------------------------------------------------------- BLAKE2b (RFC 7693), host only
static const u64 B2_IV[8] = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                             0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
static const unsigned char B2_SIGMA[12][16] = {
  {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
  {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
  {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
  {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
  {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
  {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};
static inline u64 b2_rotr(u64 x, int n) { return (x >> n) | (x << (64 - n)); }
static inline u64 b2_le(const unsigned char* p) { u64 w = 0; for (int b = 7; b >= 0; b--) w = (w << 8) | p[b]; return w; }
static void b2_compress(u64 h[8], const unsigned char* blk, u64 t, bool last) {
  u64 m[16], v[16];
  for (int i = 0; i < 16; i++) m[i] = b2_le(blk + 8 * i);
  for (int i = 0; i < 8; i++) { v[i] = h[i]; v[i + 8] = B2_IV[i]; }
  v[12] ^= t;
  if (last) v[14] = ~v[14];
#define B2G(a, b, c, d, x, y) do { v[a] = v[a] + v[b] + (x); v[d] = b2_rotr(v[d] ^ v[a], 32); v[c] = v[c] + v[d]; \
    v[b] = b2_rotr(v[b] ^ v[c], 24); v[a] = v[a] + v[b] + (y); v[d] = b2_rotr(v[d] ^ v[a], 16); v[c] = v[c] + v[d]; \
    v[b] = b2_rotr(v[b] ^ v[c], 63); } while (0)
  for (int r = 0; r < 12; r++) {
    const unsigned char* s = B2_SIGMA[r];
    B2G(0, 4, 8, 12, m[s[0]], m[s[1]]); B2G(1, 5, 9, 13, m[s[2]], m[s[3]]);
    B2G(2, 6, 10, 14, m[s[4]], m[s[5]]); B2G(3, 7, 11, 15, m[s[6]], m[s[7]]);
    B2G(0, 5, 10, 15, m[s[8]], m[s[9]]); B2G(1, 6, 11, 12, m[s[10]], m[s[11]]);
    B2G(2, 7, 8, 13, m[s[12]], m[s[13]]); B2G(3, 4, 9, 14, m[s[14]], m[s[15]]);
  }
#undef B2G
  for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}
// chal.nonce_words: BLAKE2b with a 16-byte digest and personalisation "lane-chain"; (n0, n1) = the digest, two u64 LE
static void rsp_nonce_words(const unsigned char* msg, size_t len, u64* n0, u64* n1) {
  u64 h[8];
  for (int i = 0; i < 8; i++) h[i] = B2_IV[i];
  h[0] ^= 0x01010000ULL ^ 16ULL;
  unsigned char p[16] = {0};
  memcpy(p, "lane-chain", 10);
  h[6] ^= b2_le(p); h[7] ^= b2_le(p + 8);
  size_t off = 0;
  while (len - off > 128) { b2_compress(h, msg + off, (u64)(off + 128), false); off += 128; }
  unsigned char blk[128];
  memset(blk, 0, sizeof(blk));
  memcpy(blk, msg + off, len - off);
  b2_compress(h, blk, (u64)len, true);
  *n0 = h[0]; *n1 = h[1];
}
// the effective nonce (SPEC 6.3): the nonce, or nonce | "|parked-at-gate|" | le64(gate)
static void rsp_effective(const unsigned char* nonce, long long gate, u64* n0, u64* n1) {
  unsigned char eff[56];
  size_t len = 32;
  memcpy(eff, nonce, 32);
  if (gate != RSP_NO_GATE) { memcpy(eff + 32, "|parked-at-gate|", 16); memcpy(eff + 48, &gate, 8); len = 56; }
  rsp_nonce_words(eff, len, n0, n1);
}

// ------------------------------------------------------------------------- device side
__device__ __forceinline__ u64 rsp_gt() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u64 rsp_ld_acq64(const u64* p) {
  u64 v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u32 rsp_ld_acq32(const u32* p) {
  u32 v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void rsp_st_rel32(u32* p, u32 v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

struct RspCtl {                       // pinned, host-mapped
  u64 n0, n1, skip, pad0[5];          // host: the challenge's lane128 words (skip = 1: a no-op), before go
  u32 want, go, pad1[14];             // host: the launched challenge's number (before the launch), then go = want
  u32 done, expired, resp[8], pad2[6];// GPU: the last finished number, the last one that gave up waiting, its root
  u64 t_begin, t_end, pad3[6];        // GPU: %globaltimer when go was seen and at the last kernel
  u32 started, seen, pad4[14];        // GPU: the last number whose waiting kernel began, and whose wait ended
};

// first kernel: wait (bounded) for go, then the nonce words to device memory; nw: [n0, n1, skip, want, begin stamp]
__global__ void __launch_bounds__(32) rsp_wait(RspCtl* ctl, u64* nw, u32* qcnt, u32 G, u64 timeout_ns) {
  if (threadIdx.x == 0) {
    const u32 want = rsp_ld_acq32(&ctl->want);
    rsp_st_rel32(&ctl->started, want);
    const u64 t0 = rsp_gt();
    u64 skip = 0;
    while (rsp_ld_acq32(&ctl->go) < want) {
      if (rsp_gt() - t0 > timeout_ns) { skip = 2; break; }
      __nanosleep(256);
    }
    nw[4] = rsp_gt();
    if (!skip) { nw[0] = rsp_ld_acq64(&ctl->n0); nw[1] = rsp_ld_acq64(&ctl->n1); skip = rsp_ld_acq64(&ctl->skip); }
    nw[2] = skip; nw[3] = want;
    for (u32 g = 0; g < G; g++) qcnt[g] = 0u;
    if (skip == 2) { __threadfence_system(); rsp_st_rel32(&ctl->expired, want); }
    rsp_st_rel32(&ctl->seen, want);
  }
}
// chal.py's lane128 kernel (mode 1), its body unchanged, with the nonce words from device memory
template <int MODE>
__global__ void __launch_bounds__(512, 2) rsp_chain(const u64* __restrict__ pt, u64 npages, u32 G, u32 nlanes, u32 S,
    u32 C, const u64* __restrict__ nw, u32* __restrict__ qcnt, u32 contig, u64* __restrict__ ck, u64* __restrict__ sink) {
  if (nw[2] != 0ull) return;
  chain_kernel<MODE>(pt, npages, G, nlanes, S, C, nw[0], nw[1], qcnt, contig, ck, sink);
}
// last kernel: the response root and stamps to host-mapped memory, then the challenge's number (release)
__global__ void __launch_bounds__(32) rsp_end(RspCtl* ctl, const u32* resp, const u64* nw) {
  if (threadIdx.x == 0) {
    volatile RspCtl* c = ctl;
    for (int i = 0; i < 8; i++) c->resp[i] = resp[i];
    c->t_begin = nw[4];
    c->t_end = rsp_gt();
    __threadfence_system();
    rsp_st_rel32(&ctl->done, (u32)nw[3]);
  }
}
// the commit gate (gate -1), on the forward's stream after the forward and before the commit kernels. The pause words
// are the layer gates' (gates.py): [0] pause requested, [1] parked (gate id + 1, here RSP_COMMIT_PARK); [2] = the
// step whose commit gate has passed. Every gate decides once, so "parked" and "passed" are never both pending.
__global__ void __launch_bounds__(32) rsp_commit_gate(volatile u32* g, u32 step) {
  if (threadIdx.x == 0) {
    if (g[0]) {
      g[1] = RSP_COMMIT_PARK;
      __threadfence_system();
      while (g[0]) __nanosleep(2000);
      g[1] = 0;
      __threadfence_system();
    }
    g[2] = step;
    __threadfence_system();
  }
}

// ------------------------------------------------------------------------- host side
static inline u64 rsp_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (u64)t.tv_sec * 1000000000ULL + (u64)t.tv_nsec; }

struct RspState {
  int dev = 0;
  cudaStream_t st = nullptr;
  cudaGraphExec_t gx = nullptr;
  RspCtl* ctl = nullptr;
  u64* dbuf = nullptr;                // device: nw
  u32 seq = 0;                        // the last launched challenge's number
  volatile u32* g = nullptr;          // the pause gates' words (host-mapped)
  // the prover's state as the witness sees it; guarded by mu
  std::mutex mu;
  u64 t = 0, step = 0;
  bool announced = false, entry_open = false, want_idle = false, parked = false;
  // The host can keep the image stable between steps or before model dispatch. Under mu the responder
  // claims it, then the engine can drop mu and wait for the corresponding reply without CUDA calls.
  std::atomic<bool> stable_busy{false}, unresolved{false}, handoff{false};
  int fd = -1;
  std::thread th;
  std::atomic<bool> stop{false}, failed{false}, abort_{false}, running{false};
  std::mutex err_mu; std::string err;
  std::mutex log_mu; std::vector<long long> stages;
  u64 park_timeout_ns = 120000000000ULL, done_timeout_ns = 10000000000ULL;
  u64 start_ns = 2000000;             // at a park, how long a launched challenge may take to start before a release
  std::atomic<u64> replies{0}, retries{0}, announce_waits{0}, announce_wait_ns{0}, announce_wait_max{0}, commit_waits{0};
  // parks before the challenge ran, the longest wait for it after a park, releases because it did not start in time
  std::atomic<u64> parked_unstarted{0}, park_start_max{0}, released_unstarted{0};
  u64 launch_ns = 0, start_seen_ns = 0;   // the last launch returned; its first kernel was first seen running
};
static RspState* rsp_s = nullptr;

static RspState& rsp_state() { TORCH_CHECK(rsp_s != nullptr, "responder: not set up"); return *rsp_s; }
static std::string rsp_error(RspState& s) { std::lock_guard<std::mutex> lk(s.err_mu); return s.err; }
// a failure never leaves the forward parked or the engine waiting; must not be called with mu held
static void rsp_fail(RspState& s, const std::string& why) {
  { std::lock_guard<std::mutex> lk(s.err_mu); if (s.err.empty()) s.err = why; }
  s.failed.store(true);
  if (s.g) s.g[0] = 0;
  s.stable_busy.store(false); s.unresolved.store(false);
}
static std::string rsp_where(RspState& s, const char* what) {
  volatile RspCtl* c = s.ctl;
  return std::string(what) + " (seq " + std::to_string(s.seq) + ", want " + std::to_string(c->want) + ", go " +
         std::to_string(c->go) + ", done " + std::to_string(c->done) + ", expired " + std::to_string(c->expired) +
         ", wait began " + std::to_string(c->started) + ", wait ended " + std::to_string(c->seen) +
         ", gate words " + std::to_string(s.g[0]) + " " + std::to_string(s.g[1]) + " " + std::to_string(s.g[2]) + ")";
}
static bool rsp_bad(RspState& s) { return s.failed.load() || s.abort_.load() || s.stop.load(); }
static bool rsp_send(RspState& s, const unsigned char* p, size_t n) {
  while (n) {
    const ssize_t k = send(s.fd, p, n, MSG_NOSIGNAL);
    if (k < 0) { if (errno == EINTR || errno == EAGAIN) continue; return false; }
    p += k; n -= (size_t)k;
  }
  return true;
}
// prover -> witness frames (witness.FRAMES): announcement, commit, reply
static bool rsp_frame_s(RspState& s, u64 t, const std::string& S) {
  unsigned char f[45]; const u32 j = 0;
  f[0] = 'S'; memcpy(f + 1, &t, 8); memcpy(f + 9, &j, 4); memcpy(f + 13, S.data(), 32);
  return rsp_send(s, f, sizeof(f));
}
static bool rsp_frame_c(RspState& s, u64 t, const std::string& R) {
  unsigned char f[41];
  f[0] = 'C'; memcpy(f + 1, &t, 8); memcpy(f + 9, R.data(), 32);
  return rsp_send(s, f, sizeof(f));
}
static bool rsp_frame_r(RspState& s, u64 cid, u64 t, long long gate, const u32* resp) {
  unsigned char f[73];
  f[0] = 'R'; memcpy(f + 1, &cid, 8); memcpy(f + 9, &t, 8); memcpy(f + 17, &gate, 8);
  memset(f + 25, 0, 16); memcpy(f + 25, "lane128", 7); memcpy(f + 41, resp, 32);
  return rsp_send(s, f, sizeof(f));
}

// launch the next challenge (it waits for go). Only while nothing is parked: a CUDA call can wait for the device.
static bool rsp_launch(RspState& s) {
  const u32 k = s.seq + 1;
  __atomic_store_n(&s.ctl->want, k, __ATOMIC_SEQ_CST);
  const cudaError_t e = cudaGraphLaunch(s.gx, s.st);
  if (e != cudaSuccess) { rsp_fail(s, std::string("graph launch: ") + cudaGetErrorString(e)); return false; }
  s.seq = k;
  s.launch_ns = rsp_now(); s.start_seen_ns = 0;
  return true;
}
// start the launched challenge: host stores only
static void rsp_go(RspState& s, u64 n0, u64 n1, u64 skip) {
  volatile RspCtl* c = s.ctl;
  c->n0 = n0; c->n1 = n1; c->skip = skip;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  __atomic_store_n(&s.ctl->go, s.seq, __ATOMIC_SEQ_CST);
}
// launch a challenge that starts at once (go before the launch): only while nothing is parked
static bool rsp_launch_started(RspState& s, u64 n0, u64 n1) {
  volatile RspCtl* c = s.ctl;
  c->n0 = n0; c->n1 = n1; c->skip = 0;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  __atomic_store_n(&s.ctl->go, s.seq + 1, __ATOMIC_SEQ_CST);
  return rsp_launch(s);
}
static bool rsp_started(RspState& s) { return __atomic_load_n(&s.ctl->started, __ATOMIC_ACQUIRE) == s.seq; }
static inline void rsp_note(RspState& s) { if (!s.start_seen_ns && rsp_started(s)) s.start_seen_ns = rsp_now(); }
static bool rsp_wait_done(RspState& s) {
  const u64 t0 = rsp_now();
  while (__atomic_load_n(&s.ctl->done, __ATOMIC_ACQUIRE) < s.seq) {
    if (rsp_now() - t0 > s.done_timeout_ns) return false;
    rsp_note(s);
    _mm_pause();
  }
  rsp_note(s);
  return true;
}
static bool rsp_expired(RspState& s) { return __atomic_load_n(&s.ctl->expired, __ATOMIC_ACQUIRE) == s.seq; }
// release a park (if any) and wait until the GPU has left it
static bool rsp_release(RspState& s) {
  s.g[0] = 0;
  const u64 w0 = rsp_now();
  while (s.g[1]) {
    if (rsp_now() - w0 > 5000000000ULL) { rsp_fail(s, "the GPU did not release its gate"); return false; }
    _mm_pause();
  }
  return true;
}
static u32 rsp_passed(RspState& s) { return s.g[2]; }
static void rsp_max(std::atomic<u64>& m, u64 v) { u64 x = m.load(); while (v > x && !m.compare_exchange_weak(x, v)) {} }

// One nonce: decide the state; with a step in flight, launch the challenge, arm the gates, and at the park start it
// (host stores), reply and release. The challenge is started at a park only once its first kernel runs: at a park the
// forward's earlier kernels have finished, so it starts within microseconds, unless it waits behind work submitted
// before it (a kernel's first launch, with lazy module loading, orders all later work behind all earlier work, this
// park included). Then the gates are released, and armed again once it runs.
static void rsp_nonce(RspState& s, u64 cid, const unsigned char* nonce, const unsigned char* kind) {
  static const unsigned char want[16] = {'l', 'a', 'n', 'e', '1', '2', '8', 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const u64 t0 = rsp_now();
  if (memcmp(kind, want, 16) != 0) { rsp_fail(s, "unexpected challenge kind"); return; }
  bool pending = false, stable = false, launched = false, have = false;   // have: a launched challenge waits for go
  long long gate = RSP_NO_GATE;
  u64 T = 0, commit_wait = 0, n0 = 0, n1 = 0, t3 = 0, t4 = 0;   // t3: parked and running (or idle); t4: done
  u64 park_seen = 0;
  std::unique_lock<std::mutex> lk(s.mu);
  const u64 t1 = rsp_now();
  for (;;) {                          // mu is held at the top of every round
    gate = RSP_NO_GATE;
    if (have && rsp_expired(s)) { have = false; s.retries.fetch_add(1); }   // its waiting kernel gave up
    if (!s.announced || s.entry_open) {
      if (s.entry_open) { pending = true; gate = 804; }
      s.stable_busy.store(true); T = s.t; stable = true;
      break;
    }
    pending = true;
    const u64 step = s.step;
    if (rsp_passed(s) >= (u32)step) {
      // every gate of the step has passed: its commit comes next; answer for the state right after it
      s.want_idle = true; s.handoff.store(false);
      lk.unlock();
      if (have) {                     // no challenge waits for go while this waits for the engine's thread
        rsp_go(s, 0, 0, 1);
        if (!rsp_wait_done(s)) { rsp_fail(s, rsp_where(s, "no-op challenge timeout")); return; }
        have = false;
      }
      const u64 w0 = rsp_now();
      while (!s.handoff.load(std::memory_order_acquire)) {
        if (rsp_bad(s) || rsp_now() - w0 > s.park_timeout_ns) { rsp_fail(s, "no commit after the commit gate"); return; }
        _mm_pause();
      }
      commit_wait += rsp_now() - w0;
      s.commit_waits.fetch_add(1);
      lk.lock();
      T = s.t; stable = true;         // the commit set stable_busy
      break;
    }
    if (!have) {                      // launch before arming; then look at the state again
      lk.unlock();
      if (!rsp_launch(s)) return;
      have = true;
      lk.lock();
      continue;
    }
    s.g[0] = 1; s.unresolved.store(true);
    lk.unlock();
    u32 w = 0;
    const u64 w0 = rsp_now();
    for (;;) {
      w = s.g[1];
      rsp_note(s);
      if (w || rsp_passed(s) >= (u32)step || rsp_expired(s)) break;
      if (rsp_bad(s) || rsp_now() - w0 > s.park_timeout_ns) { rsp_fail(s, "the forward neither parked nor passed its commit gate"); return; }
      _mm_pause();
    }
    if (w) {
      const u64 p0 = rsp_now();
      park_seen = p0;
      rsp_note(s);
      bool run = rsp_started(s);
      if (!run) {
        s.parked_unstarted.fetch_add(1);
        while (!(run = rsp_started(s)) && !rsp_expired(s) && rsp_now() - p0 < s.start_ns) _mm_pause();
        rsp_note(s);
        rsp_max(s.park_start_max, rsp_now() - p0);
      }
      if (run && !rsp_expired(s)) {
        t3 = rsp_now();
        gate = w == RSP_COMMIT_PARK ? -1LL : (long long)w - 1;
        rsp_effective(nonce, gate, &n0, &n1);
        rsp_go(s, n0, n1, 0);
        have = false;
        if (!rsp_wait_done(s)) { rsp_fail(s, rsp_where(s, "challenge timeout at a gate")); return; }
        t4 = rsp_now();
        if (!rsp_expired(s)) {        // it ran on the parked image
          lk.lock();
          s.unresolved.store(false); s.parked = true; T = s.t; launched = true;
          break;
        }
        s.retries.fetch_add(1);       // it gave up just before go: a no-op
      } else if (!run) {
        s.released_unstarted.fetch_add(1);
      }
    }
    // passed, not started, or the waiting kernel gave up: release; a launched challenge stays for the next round
    if (!rsp_release(s)) return;
    if (w && have && !rsp_started(s) && !rsp_expired(s)) {
      const u64 r0 = rsp_now();       // nothing is parked: the work ahead of it drains
      while (!rsp_started(s) && !rsp_expired(s)) {
        if (rsp_bad(s) || rsp_now() - r0 > s.park_timeout_ns) { rsp_fail(s, rsp_where(s, "the challenge did not start")); return; }
        _mm_pause();
      }
      rsp_note(s);
    }
    lk.lock();
    s.unresolved.store(false);
  }
  lk.unlock();
  const u64 t2 = t1 + commit_wait;
  if (stable) {                       // nothing is parked: the launched challenge, or one started before its launch
    t3 = rsp_now();
    rsp_effective(nonce, gate, &n0, &n1);
    bool ok = false;
    if (have && !rsp_expired(s)) {
      rsp_go(s, n0, n1, 0);
      if (!rsp_wait_done(s)) { rsp_fail(s, rsp_where(s, "challenge timeout on stable image")); return; }
      ok = !rsp_expired(s);
    }
    have = false;
    if (!ok) {
      if (!rsp_launch_started(s, n0, n1)) return;
      if (!rsp_wait_done(s) || rsp_expired(s)) { rsp_fail(s, rsp_where(s, "challenge timeout on stable image")); return; }
    }
    t4 = rsp_now();
  }
  u32 resp[8];
  volatile RspCtl* c = s.ctl;
  for (int i = 0; i < 8; i++) resp[i] = c->resp[i];
  const long long gpu = (long long)(c->t_end - c->t_begin);
  lk.lock();
  const bool same = s.t == T;
  const bool sent = same && rsp_frame_r(s, cid, T, gate, resp);
  if (sent && stable) s.stable_busy.store(false);
  lk.unlock();
  const u64 t5 = rsp_now();
  if (!sent) { rsp_fail(s, same ? "reply send failed" : "commit sent while answering"); return; }
  if (launched) {
    if (!rsp_release(s)) return;
    lk.lock(); s.parked = false; lk.unlock();
  }
  {
    const long long started = s.start_seen_ns ? (long long)(s.start_seen_ns - s.launch_ns) : -1;
    const long long parked = launched ? (long long)(park_seen - s.launch_ns) : -1;
    const long long row[12] = {(long long)cid, pending ? 1 : 0, gate == RSP_NO_GATE ? -2 : gate, (long long)t0,
                               (long long)t1, (long long)t2, (long long)t3, (long long)t4, (long long)t5, gpu,
                               started, parked};
    std::lock_guard<std::mutex> lg(s.log_mu);
    s.stages.insert(s.stages.end(), row, row + 12);
  }
  s.replies.fetch_add(1);
}

static void rsp_loop(RspState* sp) {
  RspState& s = *sp;
  cudaSetDevice(s.dev);
  unsigned char buf[64];
  size_t have = 0, need = 1;
  while (!s.stop.load(std::memory_order_relaxed) && !s.failed.load() && !s.abort_.load()) {
    const ssize_t k = recv(s.fd, buf + have, need - have, MSG_DONTWAIT);
    if (k < 0) {
      if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { rsp_fail(s, std::string("recv: ") + strerror(errno)); break; }
      _mm_pause();
      continue;
    }
    if (k == 0) { rsp_fail(s, "the witness closed the link"); break; }
    have += (size_t)k;
    if (have == 1 && need == 1) {     // witness -> prover: N (challenge id, nonce, kind) or D (draw, earlier rows only)
      need = buf[0] == 'N' ? 57 : buf[0] == 'D' ? 41 : 0;
      if (!need) { rsp_fail(s, "unknown message from the witness"); break; }
      continue;
    }
    if (have < need) continue;
    if (buf[0] == 'N') {
      u64 cid; memcpy(&cid, buf + 1, 8);
      rsp_nonce(s, cid, buf + 9, buf + 41);
    }
    have = 0; need = 1;
  }
  // a challenge left waiting (after a failure) ends as a no-op: nothing may wait for a go that will not come
  if (__atomic_load_n(&s.ctl->done, __ATOMIC_ACQUIRE) < s.seq) { rsp_go(s, 0, 0, 1); rsp_wait_done(s); }
  s.running.store(false);
}

// ------------------------------------------------------------------------- Python bindings
void rsp_setup(int64_t gctl, int64_t pt, int64_t npages, int64_t G, int64_t nlanes, int64_t S, int64_t C,
               int64_t contig, int64_t qcnt, int64_t ck, int64_t ck_bytes, int64_t sink, int64_t kresp,
               int64_t scratch, int64_t resp, int64_t wait_ns) {
  TORCH_CHECK(rsp_s == nullptr, "responder: already set up");
  TORCH_CHECK(gctl && pt && qcnt && ck && sink && kresp && scratch && resp, "responder: null pointer");
  TORCH_CHECK(G >= 1 && G <= 64 && nlanes >= 16 && nlanes % 16 == 0 && S >= 1 && C >= 1 && S % C == 0, "responder: geometry");
  TORCH_CHECK(!contig || npages % G == 0, "responder: contiguous slices need npages % G == 0");
  TORCH_CHECK(ck_bytes == nlanes * (S / C) * 8 && ck_bytes % 1024 == 0 && ck_bytes >= 2048, "responder: checkpoints");
  TORCH_CHECK(wait_ns > 0, "responder: wait");
  RspState* s = new RspState();
  TORCH_CHECK(cudaGetDevice(&s->dev) == cudaSuccess, "responder: device");
  int lo = 0, hi = 0;
  TORCH_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess
              && cudaStreamCreateWithPriority(&s->st, cudaStreamNonBlocking, hi) == cudaSuccess, "responder: stream");
  void* p = nullptr;
  TORCH_CHECK(cudaHostAlloc(&p, sizeof(RspCtl), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "responder: host alloc");
  memset(p, 0, sizeof(RspCtl));
  s->ctl = (RspCtl*)p;
  void* dp = nullptr;
  TORCH_CHECK(cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess, "responder: device pointer");
  RspCtl* ctl_d = (RspCtl*)dp;
  TORCH_CHECK(cudaMalloc(&p, 64) == cudaSuccess && cudaMemset(p, 0, 64) == cudaSuccess, "responder: device buffer");
  s->dbuf = (u64*)p;
  s->g = (volatile u32*)gctl;
  s->g[2] = 0;
  // the challenge graph: wait for go, lane128, the response root (b3k.py root()), publish
  TORCH_CHECK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "responder: capture");
  rsp_wait<<<1, 32, 0, s->st>>>(ctl_d, s->dbuf, (u32*)qcnt, (u32)G, (u64)wait_ns);
  rsp_chain<1><<<(unsigned)(nlanes / 16), 512, 0, s->st>>>((const u64*)pt, (u64)npages, (u32)G, (u32)nlanes, (u32)S, (u32)C,
                                                          s->dbuf, (u32*)qcnt, (u32)contig, (u64*)ck, (u64*)sink);
  u64 n = (u64)ck_bytes / 1024;
  u32* a = (u32*)scratch; u32* b = a + n * 8;
  chunks_kernel<<<(unsigned)((n + 127) / 128), 128, 0, s->st>>>((const char*)ck, n, (const u32*)kresp, a);
  while (true) {
    const u64 gr = (n + 1023) / 1024;
    reduce_kernel<<<(unsigned)gr, 1024, 0, s->st>>>(a, n, (const u32*)kresp, gr == 1 ? (u32*)resp : b, 1);
    if (gr == 1) break;
    n = gr; std::swap(a, b);
  }
  rsp_end<<<1, 32, 0, s->st>>>(ctl_d, (const u32*)resp, s->dbuf);
  cudaGraph_t graph = nullptr;
  TORCH_CHECK(cudaStreamEndCapture(s->st, &graph) == cudaSuccess && cudaGetLastError() == cudaSuccess, "responder: capture end");
  TORCH_CHECK(cudaGraphInstantiate(&s->gx, graph, 0) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess
              && cudaGraphUpload(s->gx, s->st) == cudaSuccess && cudaStreamSynchronize(s->st) == cudaSuccess, "responder: graph");
  rsp_s = s;
}

// one challenge without the thread (setup check and tests): go is set before the launch. Response root, GPU ns.
std::tuple<pybind11::bytes, int64_t> rsp_run(std::string nonce, int64_t gate, int64_t has_gate) {
  RspState& s = rsp_state();
  TORCH_CHECK(!s.running.load() && !s.failed.load() && nonce.size() == 32, "responder: run");
  u32 resp[8]; long long gpu = 0; bool ok = false;
  {
    pybind11::gil_scoped_release nogil;
    u64 n0, n1;
    rsp_effective((const unsigned char*)nonce.data(), has_gate ? (long long)gate : RSP_NO_GATE, &n0, &n1);
    volatile RspCtl* c = s.ctl;
    c->n0 = n0; c->n1 = n1; c->skip = 0;
    __atomic_store_n(&s.ctl->go, s.seq + 1, __ATOMIC_SEQ_CST);
    if (rsp_launch(s)) ok = rsp_wait_done(s) && !rsp_expired(s);
    if (ok) {
      for (int i = 0; i < 8; i++) resp[i] = c->resp[i];
      gpu = (long long)(c->t_end - c->t_begin);
    }
  }
  TORCH_CHECK(ok, "responder: run failed: ", rsp_error(s));
  return std::make_tuple(pybind11::bytes((const char*)resp, 32), (int64_t)gpu);
}

void rsp_start(int64_t fd) {
  RspState& s = rsp_state();
  TORCH_CHECK(!s.running.load() && !s.failed.load() && fd >= 0, "responder: start");
  s.fd = (int)fd; s.stop.store(false); s.running.store(true);
  s.th = std::thread(rsp_loop, &s);
}

// the engine's step: announcement (waits while a reply between steps is pending), commit gate, commit
int64_t rsp_announce(int64_t t, std::string S, bool decode_entry) {
  RspState& s = rsp_state();
  TORCH_CHECK(S.size() == 32, "responder: announcement size");
  u64 waited = 0; bool ok = false; std::string why;
  {
    pybind11::gil_scoped_release nogil;
    const u64 t0 = rsp_now();
    std::unique_lock<std::mutex> lk(s.mu);
    while ((s.stable_busy.load() || s.unresolved.load()) && !s.failed.load()) {
      lk.unlock();
      while ((s.stable_busy.load() || s.unresolved.load()) && !s.failed.load()) _mm_pause();
      lk.lock();
    }
    waited = rsp_now() - t0;
    if (s.failed.load()) why = "responder failed";
    else if (s.announced || (u64)t != s.t + 1) why = "announcement out of order";
    else if (!rsp_frame_s(s, (u64)t, S)) why = "announcement send failed";
    else { s.announced = true; s.entry_open = decode_entry; s.step = (u64)t; ok = true; }
  }
  TORCH_CHECK(ok, "responder: ", why, " ", rsp_error(s));
  if (waited > 20000) {
    s.announce_waits.fetch_add(1); s.announce_wait_ns.fetch_add(waited);
    u64 m = s.announce_wait_max.load();
    while (waited > m && !s.announce_wait_max.compare_exchange_weak(m, waited)) {}
  }
  return (int64_t)waited;
}
// Close first under the same lock as the claim, so even a queued second nonce will go to a GPU gate.
// The engine must call this before submitting any work that might write the challenged image.
bool rsp_close_entry(int64_t t) {
  RspState& s = rsp_state();
  bool ok = false, busy = false;
  {
    pybind11::gil_scoped_release nogil;
    std::unique_lock<std::mutex> lk(s.mu);
    if (s.announced && s.step == (u64)t && s.entry_open) {
      s.entry_open = false;
      busy = s.stable_busy.load();
      lk.unlock();
      if (busy) {
        const u64 start = rsp_now();
        while (s.stable_busy.load() && !rsp_bad(s)) {
          if (rsp_now() - start > s.park_timeout_ns) { rsp_fail(s, "decode entry timeout"); break; }
          _mm_pause();
        }
      }
      ok = !rsp_bad(s);
    }
  }
  TORCH_CHECK(ok, "responder: invalid or failed decode entry close ", rsp_error(s));
  return busy;
}
void rsp_commit_gate_launch(int64_t stream, int64_t t) {
  RspState& s = rsp_state();
  cudaError_t e;
  {
    pybind11::gil_scoped_release nogil;
    rsp_commit_gate<<<1, 32, 0, (cudaStream_t)stream>>>(s.g, (u32)t);
    e = cudaGetLastError();
  }
  TORCH_CHECK(e == cudaSuccess, "responder: commit gate launch: ", cudaGetErrorString(e));
}
void rsp_commit(int64_t t, std::string R) {
  RspState& s = rsp_state();
  TORCH_CHECK(R.size() == 32, "responder: commit size");
  bool ok = false; std::string why;
  {
    pybind11::gil_scoped_release nogil;
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.failed.load()) why = "responder failed";
    else if (!s.announced || s.step != (u64)t || s.parked || s.entry_open || s.stable_busy.load())
      why = "commit out of order";
    else if (!rsp_frame_c(s, (u64)t, R)) why = "commit send failed";
    else {
      s.t = (u64)t; s.announced = false; ok = true;
      if (s.want_idle) { s.want_idle = false; s.stable_busy.store(true); s.handoff.store(true, std::memory_order_release); }
    }
  }
  TORCH_CHECK(ok, "responder: ", why, " ", rsp_error(s));
}
void rsp_abort() { if (rsp_s) { rsp_s->abort_.store(true); if (rsp_s->g) rsp_s->g[0] = 0; } }
void rsp_stop() {
  RspState& s = rsp_state();
  pybind11::gil_scoped_release nogil;
  s.stop.store(true);
  if (s.th.joinable()) s.th.join();
}
std::string rsp_last_error() { return rsp_s ? rsp_error(*rsp_s) : std::string(); }
std::vector<int64_t> rsp_stages() {
  RspState& s = rsp_state();
  std::lock_guard<std::mutex> lk(s.log_mu);
  return std::vector<int64_t>(s.stages.begin(), s.stages.end());
}
std::vector<int64_t> rsp_stats() {
  RspState& s = rsp_state();
  return {(int64_t)s.replies.load(), (int64_t)s.retries.load(), (int64_t)s.announce_waits.load(),
          (int64_t)s.announce_wait_ns.load(), (int64_t)s.announce_wait_max.load(), (int64_t)s.commit_waits.load(),
          (int64_t)s.parked_unstarted.load(), (int64_t)s.park_start_max.load(), (int64_t)s.released_unstarted.load()};
}
std::vector<int64_t> rsp_nonce_words_py(std::string msg) {
  u64 n0, n1; rsp_nonce_words((const unsigned char*)msg.data(), msg.size(), &n0, &n1);
  return {(int64_t)n0, (int64_t)n1};
}
"""

CPP = """
void rsp_setup(int64_t gctl, int64_t pt, int64_t npages, int64_t G, int64_t nlanes, int64_t S, int64_t C,
               int64_t contig, int64_t qcnt, int64_t ck, int64_t ck_bytes, int64_t sink, int64_t kresp,
               int64_t scratch, int64_t resp, int64_t wait_ns);
std::tuple<pybind11::bytes, int64_t> rsp_run(std::string nonce, int64_t gate, int64_t has_gate);
void rsp_start(int64_t fd);
int64_t rsp_announce(int64_t t, std::string S, bool decode_entry);
bool rsp_close_entry(int64_t t);
void rsp_commit_gate_launch(int64_t stream, int64_t t);
void rsp_commit(int64_t t, std::string R);
void rsp_abort();
void rsp_stop();
std::string rsp_last_error();
std::vector<int64_t> rsp_stages();
std::vector<int64_t> rsp_stats();
std::vector<int64_t> rsp_nonce_words_py(std::string msg);
"""
FUNCTIONS = ["rsp_setup", "rsp_run", "rsp_start", "rsp_announce", "rsp_close_entry", "rsp_commit_gate_launch",
             "rsp_commit", "rsp_abort",
             "rsp_stop", "rsp_last_error", "rsp_stages", "rsp_stats", "rsp_nonce_words_py"]

_ext = {}


def source(p2=False):
    """b3k.py's kernels and chal.py's lane128 kernel, from their own source text, then the responder."""
    b3 = b3k.SRC.replace("@ROUNDS@", b3k._rounds_src())
    if os.environ.get("B3K_DB") == "1":
        b3 = "#define B3K_DB 1\n" + b3
    b3 = b3[:b3.index("void chunk_cvs(")]
    c = chal.SRC
    helpers = c[c.index("#define GOLD"):c.index("@B3@")]
    kernel = c[c.index("template <int MODE>"):c.index("void chain(")]
    body = SRC
    if p2:
        import responder_p2
        kernel, body = responder_p2.specialize(SRC)
    # As in memory_challenges/serving/pause_kernels.cuh: the frozen kernel becomes a device function.
    wrapped = ("#pragma push_macro(\"__global__\")\n#pragma push_macro(\"__launch_bounds__\")\n#undef __global__\n"
               "#define __global__ __device__ __forceinline__\n#undef __launch_bounds__\n#define __launch_bounds__(...)\n"
               + kernel + "#pragma pop_macro(\"__launch_bounds__\")\n#pragma pop_macro(\"__global__\")\n")
    return b3 + helpers + wrapped + body


def digest(p2=False):
    return hashlib.sha256((source(p2) + CPP).encode()).hexdigest()


def ext(p2=False):
    if p2 not in _ext:
        from torch.utils.cpp_extension import load_inline
        src = source(p2)
        tag = hashlib.sha256((src + CPP).encode()).hexdigest()[:10]
        if p2:
            bdir = Path(paths.need("POE_SCRATCH")) / "live-combined-test" / "p2" / "build" / f"rsp_{tag}"
            bdir.mkdir(parents=True, exist_ok=True)
            bdir = str(bdir)
        else:
            bdir = paths.build_dir(f"rsp_{tag}")
        _ext[p2] = load_inline(name=f"rsp_{tag}", cpp_sources=CPP, cuda_sources=src, functions=FUNCTIONS,
                               extra_cuda_cflags=["-O3", "-arch=sm_90", "-lineinfo"], build_directory=bdir, verbose=False)
    return _ext[p2]


def nonce_words(msg: bytes, p2=False):
    """The host BLAKE2b of the native path (chal.nonce_words), for tests."""
    n0, n1 = ext(p2).rsp_nonce_words_py(msg)
    return n0 & (2**64 - 1), n1 & (2**64 - 1)


class Responder:
    """One per process. ctl: the pause gates' host-mapped words (gates.GateBank); ch: a chal.Challenge over the page
    table; key_resp, scratch, response: the response root's key, scratch and output (b3k.root's). wait_ms: how long a
    launched challenge waits for its start before it gives up."""

    def __init__(self, ctl_ptr, ch, key_resp, scratch, response, wait_ms=WAIT_MS, *, p2=False):
        self.x = ext(p2)
        self._keep = (ch, key_resp, scratch, response)
        self.x.rsp_setup(ctl_ptr, ch.pt.data_ptr(), ch.pt.numel(), ch.G, ch.nlanes, ch.S, ch.C, ch.contig,
                         ch.qcnt.data_ptr(), ch.ck.data_ptr(), ch.ck.nbytes, ch.sink.data_ptr(), key_resp.data_ptr(),
                         scratch.data_ptr(), response.data_ptr(), int(wait_ms * 1e6))

    @classmethod
    def for_image(cls, image, gates, wait_ms=WAIT_MS, *, p2=False):
        """The image's challenge buffers; checks the native path against Image.answer before serving."""
        self = cls(gates._ptr, image.ch, image.kt["resp"], image.ch_scratch, image.response, wait_ms, p2=p2)
        for gate in (None, 1000, 64000, -1):
            nonce = secrets.token_bytes(32)
            if p2:
                # The two paths share image.ch.ck and image.response. Save the
                # reference on the host and clear the device buffers so neither
                # an omitted lane nor a stale root could pass a comparison.
                expected = image.answer(nonce, gate)
                checkpoints = image.ch.ck.cpu()
                image.ch.ck.fill_(-1)
                image.response.zero_()
                torch.cuda.current_stream().synchronize()
                root = self.run(nonce, gate)[0]
                if not torch.equal(image.ch.ck.cpu(), checkpoints):
                    raise RuntimeError("p2 checkpoints differ from Image.answer")
            else:
                root = self.run(nonce, gate)[0]
                expected = image.answer(nonce, gate)
            if root != expected:
                raise RuntimeError("the native responder's answer differs from Image.answer")
        return self

    def run(self, nonce, gate):
        """One challenge without the thread: (response root, GPU ns)."""
        return self.x.rsp_run(nonce, 0 if gate is None else gate, int(gate is not None))

    def start(self, fd):
        self.x.rsp_start(fd)

    def announce(self, t, S, *, decode_entry=False):
        """Before resets. Opt in only for stable decode steps with a matching close before model submission."""
        return self.x.rsp_announce(t, S, decode_entry)

    def close_entry(self, t):
        """Drain any claimed entry reply, returning whether dispatch had to wait for one."""
        return self.x.rsp_close_entry(t)

    def commit_gate(self, t):
        """Gate -1 on the current stream: after the forward, before the commit kernels."""
        self.x.rsp_commit_gate_launch(torch.cuda.current_stream().cuda_stream, t)

    def commit(self, t, R):
        self.x.rsp_commit(t, R)

    def abort(self):
        self.x.rsp_abort()

    def stop(self):
        self.x.rsp_stop()

    def check(self):
        err = self.x.rsp_last_error()
        if err:
            raise RuntimeError(f"native responder: {err}")

    def stages(self):
        return np.asarray(self.x.rsp_stages(), np.int64).reshape(-1, STAGE_COLUMNS)

    def stats(self):
        (replies, retries, waits, wait_ns, wait_max, commit_waits, unstarted, start_max,
         released) = self.x.rsp_stats()
        return dict(replies=replies, retries=retries, announce_waits=waits, announce_wait_ms=wait_ns / 1e6,
                    announce_wait_max_ms=wait_max / 1e6, replies_after_commit=commit_waits,
                    parked_before_start=unstarted, start_after_park_max_ms=start_max / 1e6,
                    released_before_start=released)
