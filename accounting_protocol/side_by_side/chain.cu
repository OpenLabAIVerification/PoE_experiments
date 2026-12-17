// The lane128 challenge on part of the board, beside prefill kernels on the rest. Microbenchmark only.
// side_chain computes exactly chal.py's chain_kernel (MODE 1, contig = 1, checkpoint every round), with
// two knobs that change only where state lives: K in registers or in shared memory (it depends only on the
// thread's position in the warp, so a block can share it), and one or two lanes per warp (two lanes issue
// their reads together). The host checks every run's checkpoints against chal.py's.
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

typedef unsigned long long u64; typedef unsigned int u32;
@HELPERS@

__device__ __forceinline__ u64 now_ns() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}
__device__ __forceinline__ u64 read_word(const u64* p) {
  u64 v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

// stamp: [0] first warp start, [1] last warp end (ns), [2..4] bitmap of SMs that ran a lane,
// [5] [6] clock64 and time at the start of block 0 warp 0, [7] [8] at its end.
enum { FIRST, LAST, SMS, CLK0 = 5, NS0, CLK1, NS1, NSTAMP = 16 };

// Same claim order as chal.py: the SM group's own slice first, lanes L = i·G + g.
__device__ __forceinline__ u32 claim(u32* qcnt, u32 G, u32 nlanes) {
  u32 L = 0xffffffffu;
  const u32 g0 = min((smid() * G) / nsmid(), G - 1);
  for (u32 k = 0; k < G && L == 0xffffffffu; k++) {
    const u32 g = (g0 + k) % G;
    const u32 i = atomicAdd(qcnt + g, 1u);
    const u64 cand = (u64)i * G + g;
    if (cand < nlanes) L = (u32)cand;
  }
  return L;
}

template <int LPW, int MINB, bool KS>
__global__ void __launch_bounds__(512, MINB) side_chain(const u64* __restrict__ pt, u64 npages, u32 G,
    u32 nlanes, u32 S, u64 n0, u64 n1, u32* __restrict__ qcnt, u64* __restrict__ ck, u64* __restrict__ stamp) {
  __shared__ u64 Ks[KS ? 256 : 1];
  const u32 t = threadIdx.x & 31;
  u64 K[KS ? 1 : 8];
  if (KS) {
    for (u32 i = threadIdx.x; i < 256; i += blockDim.x)
      Ks[i] = mix(n1 + (u64)(8 * (i & 31) + (i >> 5) + 1) * GOLD) | 1ull;
    __syncthreads();
  } else {
    #pragma unroll
    for (int k = 0; k < 8; k++) K[k] = mix(n1 + (u64)(8 * t + k + 1) * GOLD) | 1ull;
  }
  const u64 t0 = now_ns();
  const bool lead = blockIdx.x == 0 && threadIdx.x == 0;
  u64 c0 = lead ? clock64() : 0;
  u32 L[LPW];
  #pragma unroll
  for (int i = 0; i < LPW; i++) {
    u32 c = 0xffffffffu;
    if (t == 0) c = claim(qcnt, G, nlanes);
    L[i] = __shfl_sync(0xffffffffu, c, 0);
  }
  if (L[0] == 0xffffffffu) return;            // claims come in order: a failed first claim means no lanes left
  if (t == 0) {
    const u32 sm = smid();
    atomicMin(stamp + FIRST, t0);
    atomicOr(stamp + SMS + sm / 64, 1ull << (sm % 64));
  }
  const u64 npg = npages / G, nblk = npg * 16384ull;
  u64 x[LPW], padd[LPW];
  #pragma unroll
  for (int i = 0; i < LPW; i++) {             // an unclaimed second lane reads lane 0's slice and writes nothing
    const bool v = L[i] != 0xffffffffu;
    padd[i] = (u64)((v ? L[i] : 0u) % G) * npg;
    x[i] = mix(n0 ^ mix((u64)(v ? L[i] : 0u) + 1));
  }
  for (u32 r = 0; r < S; r++) {
    u64 p[LPW], h[LPW];
    #pragma unroll
    for (int i = 0; i < LPW; i++) {
      p[i] = 0;
      if (t < 16) {
        const u64 m = mix(x[i] + (u64)(t + 1) * GOLD);
        const u64 idx = __umul64hi(m, nblk);
        p[i] = __ldg(pt + (idx >> 14) + padd[i]) + (idx & 16383ull) * 128ull;
      }
    }
    #pragma unroll
    for (int i = 0; i < LPW; i++) {
      h[i] = 0;
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        const u64 pb = __shfl_sync(0xffffffffu, p[i], 4 * j + (t >> 3)) + (u64)(t & 7) * 16;
        const uint4 v = ldcg((const char*)pb);
        const u64 w0 = ((u64)v.y << 32) | v.x, w1 = ((u64)v.w << 32) | v.z;
        const u64 k0 = KS ? Ks[(2 * j) * 32 + t] : K[2 * j];
        const u64 k1 = KS ? Ks[(2 * j + 1) * 32 + t] : K[2 * j + 1];
        h[i] += w0 * k0 + w1 * k1;
      }
    }
    #pragma unroll
    for (int i = 0; i < LPW; i++) {
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) h[i] += __shfl_xor_sync(0xffffffffu, h[i], o);
      x[i] = mix(x[i] ^ h[i]);
      if (t == 0 && L[i] != 0xffffffffu) ck[(u64)L[i] * S + r] = x[i];
    }
  }
  if (t == 0) atomicMax(stamp + LAST, now_ns());
  if (lead) {
    stamp[CLK0] = c0; stamp[NS0] = t0;
    stamp[CLK1] = clock64(); stamp[NS1] = now_ns();
  }
}

__global__ void mark(u64* where) {
  if (threadIdx.x == 0) *where = now_ns();
}

// Forward progress: fwd[0] counts ticks, fwd[1 + i] is tick i's time.
__global__ void tick(u64* fwd, int i) {
  if (threadIdx.x != 0) return;
  fwd[1 + i] = now_ns();
  __threadfence();
  atomicAdd(fwd, 1ull);
}

// On the challenge's part: wait until the forward has finished `after` ticks, then `delay` ns past the last one.
__global__ void await_forward(const u64* fwd, int after, u64 delay, u64* request) {
  if (threadIdx.x != 0) return;
  const u64 t = now_ns();
  while (read_word(fwd) < (u64)after) {
    if (now_ns() - t > 5000000000ull) { *request = 0; return; }
    __nanosleep(256);
  }
  const u64 due = read_word(fwd + after) + delay;
  while (now_ns() < due) __nanosleep(64);
  *request = now_ns();
}

__global__ void sm_ids(u32* out, u64 spin) {
  if (threadIdx.x != 0) return;
  out[blockIdx.x] = smid();
  const u64 t = now_ns();
  while (now_ns() - t < spin) {}
}

static void check(cudaError_t r) {
  if (r != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r));
}
static cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }

template <int LPW, int MINB, bool KS>
static void go(const std::vector<u64>& a, u64 stamp) {
  const u32 nlanes = (u32)a[3];
  const u32 per_block = 16 * LPW;
  side_chain<LPW, MINB, KS><<<(nlanes + per_block - 1) / per_block, 512, 0, cur()>>>(
      (const u64*)a[0], a[1], (u32)a[2], nlanes, (u32)a[4], a[5], a[6], (u32*)a[7], (u64*)a[8], (u64*)stamp);
  check(cudaGetLastError());
}

#define VARIANTS(X) X("s1", 1, 2, false) X("k3", 1, 3, true) X("k4", 1, 4, true) X("p2", 2, 2, true) \
                    X("p2k3", 2, 3, true)

// a: pt, npages, G, nlanes, S, n0, n1, qcnt, ck
void run(const std::string& name, std::vector<u64> a, u64 stamp) {
#define CALL(n, l, b, k) if (name == n) return go<l, b, k>(a, stamp);
  VARIANTS(CALL)
#undef CALL
  throw std::invalid_argument("unknown variant " + name);
}

// name: threads, blocks per SM, registers, shared bytes, local (spill) bytes
std::vector<std::vector<int64_t>> attributes() {
  std::vector<std::vector<int64_t>> out;
  auto add = [&](auto fn) {
    int blocks;
    cudaFuncAttributes f;
    check(cudaFuncGetAttributes(&f, fn));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 512, 0));
    out.push_back({512, blocks, f.numRegs, (int64_t)f.sharedSizeBytes, (int64_t)f.localSizeBytes});
  };
#define ATTR(n, l, b, k) add(side_chain<l, b, k>);
  VARIANTS(ATTR)
#undef ATTR
  return out;
}
std::vector<std::string> names() {
  std::vector<std::string> v;
#define NAME(n, l, b, k) v.push_back(n);
  VARIANTS(NAME)
#undef NAME
  return v;
}

void mark_now(u64 where) { mark<<<1, 32, 0, cur()>>>((u64*)where); check(cudaGetLastError()); }
void tick_now(u64 fwd, int64_t i) { tick<<<1, 32, 0, cur()>>>((u64*)fwd, (int)i); check(cudaGetLastError()); }
void await_now(u64 fwd, int64_t after, int64_t delay, u64 request) {
  await_forward<<<1, 32, 0, cur()>>>((const u64*)fwd, (int)after, (u64)delay, (u64*)request);
  check(cudaGetLastError());
}
void ids_now(u64 out, int64_t blocks, int64_t spin) {
  sm_ids<<<(unsigned)blocks, 32, 0, cur()>>>((u32*)out, (u64)spin);
  check(cudaGetLastError());
}

// Two disjoint SM partitions through green contexts: `n` SMs (rounded up by the driver) and the rest. Driver
// entry points come through the runtime, so the extension needs no link to the driver library.
template <class F> static F sym(const char* name) {
  int driver = 0;
  check(cudaDriverGetVersion(&driver));
  void* p = nullptr;
  cudaDriverEntryPointQueryResult q;
  check(cudaGetDriverEntryPointByVersion(name, &p, (unsigned)std::min(driver, CUDA_VERSION), cudaEnableDefault, &q));
  if (!p || q != cudaDriverEntryPointSuccess) throw std::runtime_error(std::string("no driver symbol ") + name);
  return (F)p;
}
static void drv(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string((int)r));
}
std::vector<int64_t> split(int64_t n) {
  auto getDevice = sym<decltype(&cuDeviceGet)>("cuDeviceGet");   // not cuCtxGetDevice: by name it resolves to _v2
  auto getRes = sym<decltype(&cuDeviceGetDevResource)>("cuDeviceGetDevResource");
  auto splitBy = sym<decltype(&cuDevSmResourceSplitByCount)>("cuDevSmResourceSplitByCount");
  auto desc = sym<decltype(&cuDevResourceGenerateDesc)>("cuDevResourceGenerateDesc");
  auto green = sym<decltype(&cuGreenCtxCreate)>("cuGreenCtxCreate");
  auto stream = sym<decltype(&cuGreenCtxStreamCreate)>("cuGreenCtxStreamCreate");
  auto asCtx = sym<decltype(&cuCtxFromGreenCtx)>("cuCtxFromGreenCtx");
  int ordinal;
  check(cudaFree(nullptr));                    // the runtime's primary context is current
  check(cudaGetDevice(&ordinal));
  CUdevice dev;
  drv(getDevice(&dev, ordinal), "cuDeviceGet");
  CUdevResource all, part, rest;
  drv(getRes(dev, &all, CU_DEV_RESOURCE_TYPE_SM), "cuDeviceGetDevResource");
  unsigned groups = 1;
  drv(splitBy(&part, &groups, &all, &rest, 0, (unsigned)n), "cuDevSmResourceSplitByCount");
  if (groups != 1) throw std::runtime_error("split gave no group");
  std::vector<int64_t> out;
  for (CUdevResource* r : {&part, &rest}) {
    CUdevResourceDesc d;
    CUgreenCtx g;
    CUstream s;
    CUcontext c;
    drv(desc(&d, r, 1), "cuDevResourceGenerateDesc");
    drv(green(&g, d, dev, CU_GREEN_CTX_DEFAULT_STREAM), "cuGreenCtxCreate");
    drv(stream(&s, g, CU_STREAM_NON_BLOCKING, 0), "cuGreenCtxStreamCreate");
    drv(asCtx(&c, g), "cuCtxFromGreenCtx");
    out.push_back((int64_t)s);
    out.push_back((int64_t)r->sm.smCount);
    out.push_back((int64_t)c);
  }
  return out;                                  // stream, SMs, context of the part; the same for the rest
}

// A stream of a green context is synchronized through the driver: the runtime expects its own context.
void sync_stream(int64_t stream) {
  static auto fn = sym<decltype(&cuStreamSynchronize)>("cuStreamSynchronize");
  drv(fn((CUstream)stream), "cuStreamSynchronize");
}

// Make a green context current while work is enqueued on its stream (the runtime expects it), then restore.
void push(int64_t ctx) {
  static auto fn = sym<decltype(&cuCtxPushCurrent)>("cuCtxPushCurrent");
  drv(fn((CUcontext)ctx), "cuCtxPushCurrent");
}
void pop() {
  static auto fn = sym<decltype(&cuCtxPopCurrent)>("cuCtxPopCurrent");
  CUcontext c;
  drv(fn(&c), "cuCtxPopCurrent");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("push", push);
  m.def("pop", pop);
  m.def("sync", sync_stream);
  m.def("run", run);
  m.def("attributes", attributes);
  m.def("names", names);
  m.def("mark", mark_now);
  m.def("tick", tick_now);
  m.def("await_forward", await_now);
  m.def("ids", ids_now);
  m.def("split", split);
}
