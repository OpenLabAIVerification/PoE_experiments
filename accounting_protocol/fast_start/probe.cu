// Device-side clock and trigger for the fast-start microbenchmarks. No engine,
// witness, socket or commit. The input image is immutable. A gate before the
// next KV write and the trigger arbitrate who proceeds first (see window).
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>

@BLAKE3@
@HELPERS@

__device__ __forceinline__ u64 now_ns() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

struct Stamp { u64 start, last, sm; };
@CHAIN@

enum Mode : u64 { DRY, EARLY, WAIT, IDLE, SHADOW };
enum Event : int { BEGIN, BEFORE_KV, AFTER_KV, GATE, LAST };

// Fixed layout in probe.py. One writer per time stamp. All cross-stream
// handshakes are release/acquire. 'owner' is additionally updated by CAS.
struct State {
  u64 mode, delay, block_count, unsafe_at_start;
  u64 armed, blocked, owner, start, request, go, root, park, gate, closed;
  u64 kv_before, kv_after, error, previous, previous_time, last_before_park;
};
static_assert(sizeof(State) == 20 * sizeof(u64));

__device__ __forceinline__ u64 read_word(u64* p) {
  u64 v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void write_word(u64* p, u64 v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ u32 read_flag(u32* p) {
  u32 v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void set_flag(u32* p, u32 v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ bool expired(State* s, u64 t, u64 code) {
  if (now_ns() - t < 2000000000ull) return false;
  atomicOr(&s->error, code);
  return true;
}

// The high-priority graph is already queued. Scheduling from the GPU gives
// both streams the same time origin without a host clock conversion. A shadow
// trial runs just the waiter, so we can also time each span without a stop.
__global__ void __launch_bounds__(32) trigger(State* s, u32* flag, u32* qcnt) {
  if (threadIdx.x != 0) return;
  const u64 t = now_ns();
  const u64 mode = s->mode;
  if (mode == IDLE) {
    while (read_word(&s->blocked) < s->block_count) {
      if (expired(s, t, 1)) return;
      __nanosleep(128);
    }
    s->request = now_ns();
  } else {
    write_word(&s->armed, 1);
    u64 start;
    while ((start = read_word(&s->start)) == 0) {
      if (expired(s, t, 2)) return;
      __nanosleep(128);
    }
    if (mode == SHADOW) {
      while (!read_word(&s->closed)) {
        if (expired(s, t, 4)) return;
        __nanosleep(128);
      }
      return;
    }
    while (now_ns() < start + s->delay) {
      if (expired(s, t, 8)) return;
      __nanosleep(64);
    }
    s->request = now_ns();
    set_flag(flag, 1);
    if (mode == WAIT) {
      while (!read_word(&s->park) && !read_word(&s->closed)) {
        if (expired(s, t, 16)) return;
        __nanosleep(128);
      }
    } else {
      // 0 = free, 1 = forward owns the KV window, 2 = challenger owns it.
      // No new writes can pass a gate with owner 2.
      while (atomicCAS(&s->owner, 0ull, 2ull) == 1) {
        if (expired(s, t, 32)) return;
        __nanosleep(128);
      }
    }
  }
  s->go = now_ns();
  for (int i = 0; i < 16; ++i) qcnt[i] = 0;
}

// A tiny resident gate, like the live mapped-word gate. In the uncut
// attention-to-attention interval the forward owns the KV window from BEGIN.
// Otherwise it takes the window at the final gate before the KV update.
__global__ void __launch_bounds__(32) window(State* s, u32* flag, int event, int gid) {
  if (threadIdx.x != 0) return;
  const u64 t = now_ns();
  if (event == BEGIN) {
    if (s->mode != DRY) {
      while (!read_word(&s->armed)) {
        if (expired(s, t, 64)) return;
        __nanosleep(128);
      }
    }
    if (s->unsafe_at_start) write_word(&s->owner, 1);
    s->previous = gid;
    s->previous_time = now_ns();
    write_word(&s->start, s->previous_time);
    return;
  }
  if (event == AFTER_KV) {
    s->kv_after = now_ns();
    write_word(&s->owner, 0);
    return;
  }
  bool reserved = false;
  if (event == BEFORE_KV) {
    reserved = atomicCAS(&s->owner, 0ull, 1ull) == 2;
  }
  if (!s->park && (reserved || read_flag(flag))) {
    s->gate = gid;
    s->last_before_park = s->previous_time;
    write_word(&s->park, now_ns());
    if (event == BEFORE_KV && !reserved) write_word(&s->owner, 0);
    while (!read_word(&s->root)) {
      if (expired(s, t, 128)) break;
      __nanosleep(128);
    }
    set_flag(flag, 0);
    write_word(&s->owner, 0);
  }
  if (event == BEFORE_KV) s->kv_before = now_ns();
  if (!s->park) {
    s->previous = gid;
    s->previous_time = now_ns();
  }
  if (event == LAST) write_word(&s->closed, now_ns());
}

// Claim a whole SM by keeping registers live, with just one thread polling.
// The host checks both the compiled register counts and the actual SM sets.
__global__ void __launch_bounds__(1024, 1) blocker(State* s, u32* ids, u32* sink) {
  u32 a[48];
  #pragma unroll
  for (int i = 0; i < 48; ++i)
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(a[i])
                 : "l"(sink + blockIdx.x * blockDim.x + ((threadIdx.x + 23*i) & 1023)) : "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    const u64 t = now_ns();
    ids[blockIdx.x] = smid();
    atomicAdd(&s->blocked, 1ull);
    while (!read_word(&s->root)) {
      if (expired(s, t, 256)) break;
      __nanosleep(2048);
    }
  }
  __syncthreads();
  u32 x = 0;
  #pragma unroll
  for (int i = 0; i < 48; ++i)
    asm volatile("xor.b32 %0, %0, %1;" : "+r"(x) : "r"(a[i]));
  sink[blockIdx.x * blockDim.x + threadIdx.x] = x;
}

// Every prefix ends on a 64-byte compression-block boundary. B3's final
// (non-root) chunk can be shorter than 1 KiB even for a whole number of lanes.
__global__ void __launch_bounds__(32) tail_chunk(const char* x, u64 ctr, int blocks,
                                                 const u32* key, u32* out) {
  if (threadIdx.x != 0) return;
  u32 cv[8], m[16];
  for (int j = 0; j < 8; ++j) cv[j] = key[j];
  for (int b = 0; b < blocks; ++b) {
    ld64(x + ctr * 1024 + b * 64, m);
    compress(m, cv, ctr, 64u, F_KEYED | (!b ? F_CHUNK_START : 0u)
             | (b + 1 == blocks ? F_CHUNK_END : 0u));
  }
  for (int j = 0; j < 8; ++j) out[8 * ctr + j] = cv[j];
}

__global__ void __launch_bounds__(32) publish(State* s, const u32* digest, volatile u32* host) {
  if (threadIdx.x != 0) return;
  for (int i = 0; i < 8; ++i) host[i] = digest[i];
  __threadfence_system();
  write_word(&s->root, now_ns());
}

static void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Arguments are raw pointers to preallocated storage owned by Probe. Every
// launch is on the caller's current PyTorch stream, including during capture.
using Args = std::vector<u64>;
static void emit(u64 stream, u64 control, u64 mapped_flag, int event, int gid) {
  window<<<1,32,0,(cudaStream_t)stream>>>((State*)control, (u32*)mapped_flag, event, gid);
  check(cudaGetLastError());
}
static void occupy(u64 stream, u64 control, int n, u64 ids, u64 sink) {
  blocker<<<n,1024,0,(cudaStream_t)stream>>>((State*)control, (u32*)ids, (u32*)sink);
  check(cudaGetLastError());
}
static void respond(u64 stream, const Args& p, u32 lanes, u32 rounds, bool trace, bool shadow) {
  if (p.size() != 13 || lanes < 1 || rounds % 8 || u64(lanes) * rounds < 256)
    throw std::invalid_argument("invalid response geometry");
  auto st = (cudaStream_t)stream;
  auto s = (State*)p[0];
  auto qcnt = (u32*)p[1];
  auto ck = (u64*)p[2];
  auto key = (u32*)p[3];
  auto scratch = (u32*)p[4];
  auto digest = (u32*)p[5];
  auto host = (u32*)p[6];
  auto stamps = (Stamp*)p[7];
  auto flag = (u32*)p[8];
  auto pt = (const u64*)p[9];
  trigger<<<1,32,0,st>>>(s, flag, qcnt);
  check(cudaGetLastError());
  if (shadow) return;
  if (trace)
    traced_chain<1><<<(lanes+15)/16,512,0,st>>>(pt, p[10], 16, lanes, rounds, 1, p[11], p[12],
                                                    qcnt, 1, ck, nullptr, stamps);
  else
    chain_kernel<1><<<(lanes+15)/16,512,0,st>>>(pt, p[10], 16, lanes, rounds, 1, p[11], p[12],
                                                     qcnt, 1, ck, nullptr);
  check(cudaGetLastError());
  u64 bytes = u64(lanes) * rounds * sizeof(u64);
  u64 full = bytes / 1024, tail = bytes % 1024;
  u64 n = full + (tail != 0);
  u32* a = scratch;
  u32* b = a + 8 * n;
  chunks_kernel<<<(full+127)/128,128,0,st>>>((const char*)ck, full, key, a);
  if (tail) tail_chunk<<<1,32,0,st>>>((const char*)ck, full, tail / 64, key, a);
  while (true) {
    u64 groups = (n + 1023) / 1024;
    reduce_kernel<<<groups,1024,0,st>>>(a, n, key, groups == 1 ? digest : b, 1);
    if (groups == 1) break;
    n = groups;
    u32* tmp = a; a = b; b = tmp;
  }
  publish<<<1,32,0,st>>>(s, digest, host);
  check(cudaGetLastError());
}

static Args attributes() {
  cudaDeviceProp d;
  int device;
  check(cudaGetDevice(&device));
  check(cudaGetDeviceProperties(&d, device));
  Args a{u64(d.multiProcessorCount), u64(d.regsPerMultiprocessor), u64(d.maxThreadsPerMultiProcessor)};
  auto add = [&](auto fn, int threads) {
    int blocks;
    cudaFuncAttributes f;
    check(cudaFuncGetAttributes(&f, fn));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, 0));
    a.insert(a.end(), {u64(threads), u64(blocks), u64(f.numRegs), u64(f.sharedSizeBytes), u64(f.localSizeBytes)});
  };
  add(chain_kernel<1>, 512);
  add(traced_chain<1>, 512);
  add(blocker, 1024);
  add(window, 32);
  add(trigger, 32);
  return a;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("emit", emit);
  m.def("respond", respond);
  m.def("occupy", occupy);
  m.def("attributes", attributes);
}
