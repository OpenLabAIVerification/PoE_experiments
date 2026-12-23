// High-throughput SRP-128K-T512 (512 threads = 16 warps/SM, 64 steps x 2 KiB = 128 KiB ring,
// half_lag = 32 -> W_eff = 64 KiB, D* = 128 KiB, prev_lag = 4 [ILP=4], tap_lag = 5,
// tap_tid = (tid * 139 + 114) & 511 [0 bank conflicts, 15/16 warps in 1 hop]).
//
// Includes:
//   - k_t512_decode_readonly_u4 / k_t512_decode_full_u4 / k_t512_bulk_rebuild_u4
//   - k_t512_generate_checkpoints_and_pad
//   - k_t512_cheater_sparse_throughput / k_t512_cheater_sparse_latency_chain
//   - High-performance matched Plain vs Fused SRP-128K-T512 BF16 GEMV/GEMM (Qwen3-32B gate_up [51200, 5120]):
//       * B = 1: 512t (16 warps = 16 rows/CTA), 4-deep LDG.E.128 prefetch, full X in SMEM
//       * B = 8: 512t (8 M-warps x 2 K-warps, mma.sync.m16n8k16), FULL X[8, 5120] in SMEM (80 KiB!), 4-deep W prefetch!
//       * B = 64: 512t (8 M-warps x 2 K-warps, mma.sync.m16n8k16), double-buffered X[64, 128] in SMEM + 2-deep W prefetch!

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

static constexpr uint32_t PHILOX_M0  = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1  = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0  = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1  = 0xBB67AE85u;
static constexpr uint32_t SRP_DOMAIN = 0x53525031u;
static constexpr uint32_t SRP_WEYL   = 0x9E3779B9u;

__device__ __forceinline__ uint64_t read_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                               uint32_t k0, uint32_t k1) {
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(PHILOX_M0, c0);
        uint32_t lo0 = PHILOX_M0 * c0;
        uint32_t hi1 = __umulhi(PHILOX_M1, c2);
        uint32_t lo1 = PHILOX_M1 * c2;
        uint32_t nc0 = lop3_xor3(hi1, c1, k0);
        uint32_t nc1 = lo1;
        uint32_t nc2 = lop3_xor3(hi0, c3, k1);
        uint32_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ uint32_t tfunc_step(uint32_t r_old, uint32_t r_prev, uint32_t r_tap, uint32_t sc_odd) {
    uint32_t x = r_old + r_prev + r_tap;
    x = __funnelshift_r(x, x, 13);
    return x * (x + x + sc_odd) + r_old;
}

// 4-step ILP=4 SRP-128K-T512 step on R4[16][512] (128 KiB)
__device__ __forceinline__ uint4 t512_step4(
    uint4* __restrict__ base_tid, const uint4* __restrict__ base_tap,
    uint32_t k, uint32_t prev_lane,
    uint4 &prev4, uint32_t &tap_carry, uint32_t &sc_acc, uint4 &half4_out)
{
    uint32_t o_cur  = (k & 15u) << 9;
    uint32_t o_half = ((k ^ 8u) & 15u) << 9;
    uint32_t o_tap  = ((k - 1u) & 15u) << 9;
    uint4 old4  = base_tid[o_cur];
    uint4 half4 = base_tid[o_half];
    uint4 tap4  = base_tap[o_tap];

    uint32_t rp0 = __shfl_sync(0xffffffffu, prev4.x, prev_lane);
    uint32_t rp1 = __shfl_sync(0xffffffffu, prev4.y, prev_lane);
    uint32_t rp2 = __shfl_sync(0xffffffffu, prev4.z, prev_lane);
    uint32_t rp3 = __shfl_sync(0xffffffffu, prev4.w, prev_lane);

    uint32_t sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;

    uint32_t nw0 = tfunc_step(old4.x, rp0, tap_carry, sc0);
    uint32_t nw1 = tfunc_step(old4.y, rp1, tap4.x,    sc1);
    uint32_t nw2 = tfunc_step(old4.z, rp2, tap4.y,    sc2);
    uint32_t nw3 = tfunc_step(old4.w, rp3, tap4.z,    sc3);

    prev4 = make_uint4(nw0, nw1, nw2, nw3);
    tap_carry = tap4.w;
    base_tid[o_cur] = prev4;
    half4_out = half4;
    return prev4;
}

__device__ __forceinline__ void init_t512_ring(uint4 (*R4)[512], uint32_t tid, uint32_t bid,
                                               uint32_t k0, uint32_t k1) {
    #pragma unroll 4
    for (uint32_t q = 0; q < 16u; ++q) {
        R4[q][tid] = philox4x32_10(tid, q, bid, SRP_DOMAIN, k0, k1);
    }
    __syncthreads();
}

// ============================================================================
// 1. STREAMING KERNELS: decode_readonly, decode_full, bulk_rebuild
// ============================================================================

__global__ __launch_bounds__(512, 1)
void k_t512_decode_readonly_u4(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                               uint32_t n_blocks4, uint32_t key0, uint32_t key1,
                               uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_u4);
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_t512_ring(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4 prev4        = R4[15][tid];
    uint32_t tap_carry = R4[14][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;
    uint4* base_tid    = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    const uint4* gbase = src + (size_t)bid * (size_t)n_blocks4 * 512ull + tid;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (uint32_t k = 0; k < n_blocks4; k += 4) {
        uint4 ws[4] = {
            gbase[(size_t)(k + 0u) * 512ull], gbase[(size_t)(k + 1u) * 512ull],
            gbase[(size_t)(k + 2u) * 512ull], gbase[(size_t)(k + 3u) * 512ull]
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 half4;
            uint4 nw4 = t512_step4(base_tid, base_tap, k + (uint32_t)j, prev_lane, prev4, tap_carry, sc_acc, half4);
            a0 ^= lop3_xor3(ws[j].x, nw4.x, half4.x);
            a1 ^= lop3_xor3(ws[j].y, nw4.y, half4.y);
            a2 ^= lop3_xor3(ws[j].z, nw4.z, half4.z);
            a3 ^= lop3_xor3(ws[j].w, nw4.w, half4.w);
            __syncthreads();
        }
    }
    sink[bid * 512u + tid] = (a0 ^ a1) ^ (a2 ^ a3);
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

__global__ __launch_bounds__(512, 1)
void k_t512_decode_full_u4(const uint4* __restrict__ src, uint4* __restrict__ dst,
                           uint32_t n_blocks4, uint32_t key0, uint32_t key1,
                           uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_u4);
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_t512_ring(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4 prev4        = R4[15][tid];
    uint32_t tap_carry = R4[14][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;
    uint4* base_tid    = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    const uint4* sbase = src + (size_t)bid * (size_t)n_blocks4 * 512ull + tid;
    uint4* dbase       = dst + (size_t)bid * (size_t)n_blocks4 * 512ull + tid;

    for (uint32_t k = 0; k < n_blocks4; k += 4) {
        uint4 ws[4] = {
            sbase[(size_t)(k + 0u) * 512ull], sbase[(size_t)(k + 1u) * 512ull],
            sbase[(size_t)(k + 2u) * 512ull], sbase[(size_t)(k + 3u) * 512ull]
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 half4;
            uint4 nw4 = t512_step4(base_tid, base_tap, k + (uint32_t)j, prev_lane, prev4, tap_carry, sc_acc, half4);
            dbase[(size_t)(k + (uint32_t)j) * 512ull] = make_uint4(
                lop3_xor3(ws[j].x, nw4.x, half4.x),
                lop3_xor3(ws[j].y, nw4.y, half4.y),
                lop3_xor3(ws[j].z, nw4.z, half4.z),
                lop3_xor3(ws[j].w, nw4.w, half4.w));
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

__global__ __launch_bounds__(512, 1)
void k_t512_bulk_rebuild_u4(uint4* __restrict__ dst, uint32_t n_blocks4,
                            uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_u4);
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_t512_ring(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4 prev4        = R4[15][tid];
    uint32_t tap_carry = R4[14][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;
    uint4* base_tid    = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    uint4* dbase       = dst + (size_t)bid * (size_t)n_blocks4 * 512ull + tid;

    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 half4;
        uint4 nw4 = t512_step4(base_tid, base_tap, k, prev_lane, prev4, tap_carry, sc_acc, half4);
        dbase[(size_t)k * 512ull] = make_uint4(nw4.x ^ half4.x, nw4.y ^ half4.y, nw4.z ^ half4.z, nw4.w ^ half4.w);
        __syncthreads();
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// ============================================================================
// 2. T512 CHECKPOINT GENERATOR & SPARSE 128-B PROBE CHEATER (throughput & latency)
// ============================================================================

__global__ __launch_bounds__(512, 1)
void k_t512_generate_checkpoints_and_pad(
    uint4* __restrict__ ckpt_Rhi,   // [n_ckpts, 8, 512] uint4 = 64 KiB each
    uint4* __restrict__ ckpt_pad,   // [n_ckpts, 8, 512] uint4 = 64 KiB each
    uint4* __restrict__ full_pad,   // [n_streams, n_blocks4, 512] uint4 (optional)
    uint32_t n_blocks4, uint32_t ckpt_stride_blk4, uint32_t ckpts_per_stream,
    uint32_t key0, uint32_t key1)
{
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_u4);
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    init_t512_ring(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4 prev4        = R4[15][tid];
    uint32_t tap_carry = R4[14][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;
    uint4* base_tid    = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    uint4* pad_out = full_pad ? (full_pad + (size_t)bid * (size_t)n_blocks4 * 512ull + tid) : nullptr;

    uint32_t next_ckpt = 0;
    uint32_t next_ckpt_k = 16u; // t0 = 64 steps (128 KiB)

    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 half4;
        uint4 nw4 = t512_step4(base_tid, base_tap, k, prev_lane, prev4, tap_carry, sc_acc, half4);
        uint4 p4 = make_uint4(nw4.x ^ half4.x, nw4.y ^ half4.y, nw4.z ^ half4.z, nw4.w ^ half4.w);
        if (pad_out) pad_out[(size_t)k * 512ull] = p4;
        __syncthreads();

        if (next_ckpt < ckpts_per_stream && k + 8u >= next_ckpt_k && k < next_ckpt_k) {
            uint32_t cid = bid * ckpts_per_stream + next_ckpt;
            uint32_t q   = k - (next_ckpt_k - 8u);
            ckpt_Rhi[(size_t)cid * (8ull * 512ull) + (size_t)q * 512ull + tid] = nw4;
            ckpt_pad[(size_t)cid * (8ull * 512ull) + (size_t)q * 512ull + tid] = p4;
            if (k + 1u == next_ckpt_k) {
                ++next_ckpt;
                next_ckpt_k += ckpt_stride_blk4;
            }
        }
    }
}

__global__ __launch_bounds__(512, 1)
void k_t512_cheater_sparse_throughput(
    const uint4* __restrict__ ckpt_Rhi,  // [n_ckpts, 8, 512]
    const uint4* __restrict__ ckpt_pad,  // [n_ckpts, 8, 512]
    const uint32_t* __restrict__ p_ckpt,
    const uint32_t* __restrict__ p_step, // 0 .. D_steps-1 (for D*=128 KiB, D_steps=64 steps of 2 KiB!)
    const uint32_t* __restrict__ p_warp, // 0 .. 15
    const uint32_t* __restrict__ p_t0,
    uint32_t* __restrict__ out_128b,
    uint32_t n_probes,
    uint64_t* __restrict__ times)
{
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_u4);
    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    uint32_t tap_tid   = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4* base_tid    = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    for (uint32_t pi = bid; pi < n_probes; pi += gridDim.x) {
        uint32_t cid   = p_ckpt[pi];
        uint32_t t_rel = p_step[pi];
        uint32_t twarp = p_warp[pi];
        uint32_t t0    = p_t0[pi];

        const uint4* rhi_ptr = ckpt_Rhi + (size_t)cid * (8ull * 512ull) + tid;
        const uint4* pad_ptr = ckpt_pad + (size_t)cid * (8ull * 512ull) + tid;

        // Load 64 KiB R_hi + 64 KiB kept pad (128 KiB HBM read, 4-way unrolled!)
        #pragma unroll 4
        for (int q = 0; q < 8; ++q) {
            uint4 rh = rhi_ptr[(size_t)q * 512ull];
            uint4 pk = pad_ptr[(size_t)q * 512ull];
            R4[8 + q][tid] = rh;
            R4[q][tid] = make_uint4(rh.x ^ pk.x, rh.y ^ pk.y, rh.z ^ pk.z, rh.w ^ pk.w);
        }
        __syncthreads();

        uint4 prev4        = R4[15][tid];
        uint32_t tap_carry = R4[14][tap_tid].w;
        uint32_t sc_acc    = (t0 + 1u) * SRP_WEYL;

        uint32_t k_target = t_rel >> 2;
        uint32_t sub_idx  = t_rel & 3u;
        uint4 last_nw = make_uint4(0,0,0,0), last_h = make_uint4(0,0,0,0);

        for (uint32_t k = 0; k <= k_target; ++k) {
            last_nw = t512_step4(base_tid, base_tap, k, prev_lane, prev4, tap_carry, sc_acc, last_h);
            __syncthreads();
        }

        if (warp == twarp) {
            uint32_t val;
            if (sub_idx == 0u)      val = last_nw.x ^ last_h.x;
            else if (sub_idx == 1u) val = last_nw.y ^ last_h.y;
            else if (sub_idx == 2u) val = last_nw.z ^ last_h.z;
            else                    val = last_nw.w ^ last_h.w;
            out_128b[(size_t)pi * 32ull + lane] = val;
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

__global__ __launch_bounds__(512, 1)
void k_t512_cheater_sparse_latency_chain(
    const uint4* __restrict__ ckpt_Rhi,
    const uint4* __restrict__ ckpt_pad,
    uint32_t n_ckpts, uint32_t D_steps, uint32_t n_chain, uint32_t seed,
    uint32_t* __restrict__ out_sink, uint64_t* __restrict__ times)
{
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_u4);
    __shared__ uint32_t s_state;

    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (tid == 0) {
        s_state = seed ^ (bid * 0x9E3779B9u + 1u);
        if (times) times[2 * bid] = read_globaltimer();
    }
    __syncthreads();

    uint32_t tap_tid   = (tid * 139u + 114u) & 511u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4* base_tid    = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    for (uint32_t step_i = 0; step_i < n_chain; ++step_i) {
        uint32_t st    = s_state;
        uint32_t cid   = st % n_ckpts;
        uint32_t t_rel = ((st >> 16) ^ (st * 2654435761u)) % D_steps;
        uint32_t twarp = (st >> 8) & 15u;
        uint32_t t0    = (cid * 64u) & ~3u;

        const uint4* rhi_ptr = ckpt_Rhi + (size_t)cid * (8ull * 512ull) + tid;
        const uint4* pad_ptr = ckpt_pad + (size_t)cid * (8ull * 512ull) + tid;

        #pragma unroll 4
        for (int q = 0; q < 8; ++q) {
            uint4 rh = rhi_ptr[(size_t)q * 512ull];
            uint4 pk = pad_ptr[(size_t)q * 512ull];
            R4[8 + q][tid] = rh;
            R4[q][tid] = make_uint4(rh.x ^ pk.x, rh.y ^ pk.y, rh.z ^ pk.z, rh.w ^ pk.w);
        }
        __syncthreads();

        uint4 prev4        = R4[15][tid];
        uint32_t tap_carry = R4[14][tap_tid].w;
        uint32_t sc_acc    = (t0 + 1u) * SRP_WEYL;

        uint32_t k_target = t_rel >> 2;
        uint32_t sub_idx  = t_rel & 3u;
        uint4 last_nw = make_uint4(0,0,0,0), last_h = make_uint4(0,0,0,0);

        for (uint32_t k = 0; k <= k_target; ++k) {
            last_nw = t512_step4(base_tid, base_tap, k, prev_lane, prev4, tap_carry, sc_acc, last_h);
            __syncthreads();
        }

        if (warp == twarp) {
            uint32_t val;
            if (sub_idx == 0u)      val = last_nw.x ^ last_h.x;
            else if (sub_idx == 1u) val = last_nw.y ^ last_h.y;
            else if (sub_idx == 2u) val = last_nw.z ^ last_h.z;
            else                    val = last_nw.w ^ last_h.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) val ^= __shfl_xor_sync(0xffffffffu, val, off);
            if (lane == 0) s_state = val ^ (st + 0x9E3779B9u);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_sink[bid] = s_state;
        if (times) times[2 * bid + 1] = read_globaltimer();
    }
}

// ============================================================================
// 3. HIGH-PERFORMANCE FUSED SRP-128K-T512 + BF16 GEMV/GEMM (Qwen3-32B [51200, 5120])
// ============================================================================

__device__ __forceinline__ float dot8_bf16(uint4 w_u4, uint4 x_u4, float acc) {
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_u4);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(wp[i]);
        float2 xf = __bfloat1622float2(xp[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// B = 1 BF16 GEMV (512t = 16 warps = 16 rows/CTA, 4-deep LDG.E.128 prefetch, full X in SMEM)
// K = 5120 -> K_tiles = 20 (exact multiple of 4!), M = 51200 -> 3200 16-row groups across 132 CTAs!
template <bool DECODE>
__global__ __launch_bounds__(512, 1)
void k_t512_gemv_b1(const uint4* __restrict__ W_stream, const uint4* __restrict__ X_bf16,
                    __nv_bfloat16* __restrict__ Y_bf16, uint32_t M, uint32_t K,
                    uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_all[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_all);
    uint4* X_smem = DECODE ? (smem_all + 16 * 512) : smem_all;

    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    const uint32_t K_u4 = K >> 3;        // 640
    const uint32_t K_tiles = K_u4 >> 5;  // 20 (multiple of 4!)

    for (uint32_t i = tid; i < K_u4; i += 512u) X_smem[i] = X_bf16[i];

    uint32_t tap_tid = 0, prev_lane = 0, tap_carry = 0, sc_acc = SRP_WEYL;
    uint4 prev4 = make_uint4(0,0,0,0);
    if constexpr (DECODE) {
        init_t512_ring(R4, tid, bid, key0, key1);
        tap_tid   = (tid * 139u + 114u) & 511u;
        prev_lane = (tid + 1u) & 31u;
        prev4     = R4[15][tid];
        tap_carry = R4[14][tap_tid].w;
    } else {
        __syncthreads();
    }

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    uint32_t total_groups = M >> 4; // M / 16 = 3200
    uint32_t g_start = (uint32_t)(((uint64_t)bid * total_groups) / gridDim.x);
    uint32_t g_end   = (uint32_t)(((uint64_t)(bid + 1u) * total_groups) / gridDim.x);

    const uint4* w_ptr = W_stream + (size_t)g_start * (size_t)K_tiles * 512ull + tid;
    uint32_t k_srp = 0;

    for (uint32_t g = g_start; g < g_end; ++g) {
        float acc = 0.0f;
        for (uint32_t kt = 0; kt < K_tiles; kt += 4u) {
            uint4 ws[4] = {
                w_ptr[(size_t)(kt + 0u) * 512ull], w_ptr[(size_t)(kt + 1u) * 512ull],
                w_ptr[(size_t)(kt + 2u) * 512ull], w_ptr[(size_t)(kt + 3u) * 512ull]
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 x4 = X_smem[(kt + (uint32_t)j) * 32u + lane];
                uint4 wp = ws[j];
                if constexpr (DECODE) {
                    uint4 half4;
                    uint4 nw4 = t512_step4(base_tid, base_tap, k_srp, prev_lane, prev4, tap_carry, sc_acc, half4);
                    wp.x = lop3_xor3(ws[j].x, nw4.x, half4.x);
                    wp.y = lop3_xor3(ws[j].y, nw4.y, half4.y);
                    wp.z = lop3_xor3(ws[j].z, nw4.z, half4.z);
                    wp.w = lop3_xor3(ws[j].w, nw4.w, half4.w);
                    ++k_srp;
                    __syncthreads();
                }
                acc = dot8_bf16(wp, x4, acc);
            }
        }
        w_ptr += (size_t)K_tiles * 512ull;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) Y_bf16[g * 16u + warp] = __float2bfloat16(acc);
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// B = 8 Tensor Core BF16 GEMM (512t = 8 M-warps x 2 K-warps = 128 rows/tile, 400 M-tiles across 132 CTAs!)
// ENTIRE X[8, 5120] BF16 (80 KiB!) fits in SMEM alongside the 128 KiB ring (208 KiB <= 228 KiB)!
// ZERO global loads of X inside the K loop! 4-deep W prefetch!
template <bool DECODE>
__global__ __launch_bounds__(512, 1)
void k_t512_gemm_b8(const uint4* __restrict__ W_stream, // [M/128=400, K/32=160, 16 warps (8M x 2K), 32 lanes]
                    const __nv_bfloat16* __restrict__ X_bk, // [8, K=5120]
                    __nv_bfloat16* __restrict__ Y_bm,       // [8, M=51200]
                    uint32_t M, uint32_t K,
                    uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_all[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_all);
    // X_smem[8][2560] uint32 = 80 KiB (K/2 = 2560 bf16x2 per batch row, exact!)
    uint32_t* X_smem = reinterpret_cast<uint32_t*>(DECODE ? (smem_all + 16 * 512) : smem_all);
    // Tiny scratch for 2-K-warp reduction at end of M-tile: 8 M-warps x 32 lanes x 4 floats = 4 KiB
    // Put right after X_smem (208 + 4 = 212 KiB <= 228 KiB!)
    float* Red_smem = reinterpret_cast<float*>(X_smem + 8 * 2560);

    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t m_warp = warp >> 1; // 0..7
    uint32_t k_warp = warp & 1u; // 0..1
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    // Load ALL of X[8, 5120] (80 KiB = 5120 uint4) into SMEM once!
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_bk);
    uint4* Xs_u4 = reinterpret_cast<uint4*>(X_smem);
    const uint32_t X_total_u4 = (8u * K) >> 3; // 5120
    for (uint32_t i = tid; i < X_total_u4; i += 512u) Xs_u4[i] = X_u4[i];

    uint32_t tap_tid = 0, prev_lane = 0, tap_carry = 0, sc_acc = SRP_WEYL;
    uint4 prev4 = make_uint4(0,0,0,0);
    if constexpr (DECODE) {
        init_t512_ring(R4, tid, bid, key0, key1);
        tap_tid   = (tid * 139u + 114u) & 511u;
        prev_lane = (tid + 1u) & 31u;
        prev4     = R4[15][tid];
        tap_carry = R4[14][tap_tid].w;
    } else {
        __syncthreads();
    }

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    const uint32_t total_mtiles = M >> 7; // 400
    const uint32_t mt_start = (uint32_t)(((uint64_t)bid * total_mtiles) / gridDim.x);
    const uint32_t mt_end   = (uint32_t)(((uint64_t)(bid + 1u) * total_mtiles) / gridDim.x);
    const uint32_t k_iters  = K >> 5;     // K / 32 = 160 (exact multiple of 4!)
    const uint32_t K_u32    = K >> 1;     // 2560

    const uint4* w_ptr = W_stream + (size_t)mt_start * (size_t)k_iters * 512ull + tid;
    uint32_t k_srp = 0;

    const uint32_t b_row = lane >> 2;  // 0..7
    const uint32_t b_kp  = lane & 3u;  // 0..3
    const uint32_t* X_lane_base = X_smem + b_row * K_u32 + k_warp * 8u + b_kp;

    for (uint32_t mt = mt_start; mt < mt_end; ++mt) {
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

        for (uint32_t ki = 0; ki < k_iters; ki += 4u) {
            uint4 ws[4] = {
                w_ptr[(size_t)(ki + 0u) * 512ull], w_ptr[(size_t)(ki + 1u) * 512ull],
                w_ptr[(size_t)(ki + 2u) * 512ull], w_ptr[(size_t)(ki + 3u) * 512ull]
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 a4 = ws[j];
                if constexpr (DECODE) {
                    uint4 half4;
                    uint4 nw4 = t512_step4(base_tid, base_tap, k_srp, prev_lane, prev4, tap_carry, sc_acc, half4);
                    a4.x = lop3_xor3(ws[j].x, nw4.x, half4.x);
                    a4.y = lop3_xor3(ws[j].y, nw4.y, half4.y);
                    a4.z = lop3_xor3(ws[j].z, nw4.z, half4.z);
                    a4.w = lop3_xor3(ws[j].w, nw4.w, half4.w);
                    ++k_srp;
                    __syncthreads();
                }
                uint32_t k_u32_off = (ki + (uint32_t)j) * 16u;
                uint32_t b0 = X_lane_base[k_u32_off];
                uint32_t b1 = X_lane_base[k_u32_off + 4u];
                mma_m16n8k16_bf16(c0, c1, c2, c3, a4.x, a4.y, a4.z, a4.w, b0, b1);
            }
        }
        w_ptr += (size_t)k_iters * 512ull;

        // 2-way K-warp reduction via Red_smem
        if (k_warp == 1u) {
            float* dst_r = Red_smem + (m_warp * 32u + lane) * 4u;
            dst_r[0] = c0; dst_r[1] = c1; dst_r[2] = c2; dst_r[3] = c3;
        }
        __syncthreads();
        if (k_warp == 0u) {
            const float* src_r = Red_smem + (m_warp * 32u + lane) * 4u;
            c0 += src_r[0]; c1 += src_r[1]; c2 += src_r[2]; c3 += src_r[3];
            uint32_t m_base = mt * 128u + m_warp * 16u;
            uint32_t r0 = m_base + (lane >> 2);
            uint32_t r1 = r0 + 8u;
            uint32_t n0 = (lane & 3u) * 2u;
            uint32_t n1 = n0 + 1u;
            Y_bm[(size_t)n0 * M + r0] = __float2bfloat16(c0);
            Y_bm[(size_t)n1 * M + r0] = __float2bfloat16(c1);
            Y_bm[(size_t)n0 * M + r1] = __float2bfloat16(c2);
            Y_bm[(size_t)n1 * M + r1] = __float2bfloat16(c3);
        }
        __syncthreads();
    }
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// B = 64 Tensor Core BF16 GEMM (512t = 8 M-warps x 2 K-warps = 128 rows/tile, 400 M-tiles across 132 CTAs!)
// Uses K_CHUNK = 128 (4 iters of K=32 -> X[64, 128] = 16 KiB, double-buffered = 32 KiB -> 160 KiB <= 228 KiB!)
// Prefetches W 2-deep inside each K_CHUNK=128 (stays <= 128 regs/thread with 0 spills!)
template <bool DECODE>
__global__ __launch_bounds__(512, 1)
void k_t512_gemm_b64(const uint4* __restrict__ W_stream,    // [400, 160, 16 warps, 32 lanes]
                     const __nv_bfloat16* __restrict__ X_bk, // [64, 5120]
                     __nv_bfloat16* __restrict__ Y_bm,       // [64, 51200]
                     uint32_t M, uint32_t K,
                     uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_all[];
    uint4 (*R4)[512] = reinterpret_cast<uint4 (*)[512]>(smem_all);
    // Double-buffered X_smem[2][64][68] uint32 (64 bf16x2 + 4 pad = 68 uint32 -> 2 * 64 * 68 * 4 B = 34,816 B)
    constexpr uint32_t X_STRIDE = 68u;
    constexpr uint32_t X_BUF_U32 = 64u * X_STRIDE; // 4352 uint32 = 17,408 B
    uint32_t* X_smem = reinterpret_cast<uint32_t*>(DECODE ? (smem_all + 16 * 512) : smem_all);

    uint32_t tid = threadIdx.x, bid = blockIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t m_warp = warp >> 1; // 0..7
    uint32_t k_warp = warp & 1u; // 0..1
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    uint32_t tap_tid = 0, prev_lane = 0, tap_carry = 0, sc_acc = SRP_WEYL;
    uint4 prev4 = make_uint4(0,0,0,0);
    if constexpr (DECODE) {
        init_t512_ring(R4, tid, bid, key0, key1);
        tap_tid   = (tid * 139u + 114u) & 511u;
        prev_lane = (tid + 1u) & 31u;
        prev4     = R4[15][tid];
        tap_carry = R4[14][tap_tid].w;
    }

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    const uint32_t total_mtiles = M >> 7; // 400
    const uint32_t mt_start = (uint32_t)(((uint64_t)bid * total_mtiles) / gridDim.x);
    const uint32_t mt_end   = (uint32_t)(((uint64_t)(bid + 1u) * total_mtiles) / gridDim.x);
    const uint32_t k_iters  = K >> 5;     // 160 (40 chunks of 4!)
    const uint32_t k_chunks = K >> 7;     // K / 128 = 40
    const uint32_t K_u32    = K >> 1;     // 2560
    const uint32_t* X_u32   = reinterpret_cast<const uint32_t*>(X_bk);

    const uint4* w_ptr = W_stream + (size_t)mt_start * (size_t)k_iters * 512ull + tid;
    uint32_t k_srp = 0;

    const uint32_t b_n_local = lane >> 2; // 0..7
    const uint32_t b_kp      = lane & 3u; // 0..3

    // Helper lambda to load chunk kc (64 x 64 uint32 = 4096 uint32 = 1024 uint4 -> 2 uint4s per thread!)
    auto load_x_chunk = [&](uint32_t kc, uint32_t buf_idx) {
        uint32_t* dst = X_smem + buf_idx * X_BUF_U32;
        uint32_t base_k = kc * 64u;
        // 512 threads load 64 rows x 16 uint4 (= 1024 uint4) -> 2 iterations!
        #pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            uint32_t idx_u4 = pass * 512u + tid;
            uint32_t row    = idx_u4 >> 4;       // 0..63
            uint32_t col_u4 = idx_u4 & 15u;      // 0..15 (each uint4 = 4 uint32)
            uint4 v = *reinterpret_cast<const uint4*>(X_u32 + row * K_u32 + base_k + col_u4 * 4u);
            *reinterpret_cast<uint4*>(dst + row * X_STRIDE + col_u4 * 4u) = v;
        }
    };

    for (uint32_t mt = mt_start; mt < mt_end; ++mt) {
        float c0[8], c1[8], c2[8], c3[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f; }

        load_x_chunk(0u, 0u);
        __syncthreads();

        for (uint32_t kc = 0; kc < k_chunks; ++kc) {
            uint32_t cur_buf = kc & 1u;
            uint32_t nxt_buf = cur_buf ^ 1u;
            const uint32_t* Xc = X_smem + cur_buf * X_BUF_U32;

            // Load next X chunk into nxt_buf while we compute on cur_buf!
            if (kc + 1u < k_chunks) load_x_chunk(kc + 1u, nxt_buf);

            // Process 4 K=32 steps (2 pairs with 2-deep W prefetch)
            #pragma unroll
            for (uint32_t p = 0; p < 4u; p += 2u) {
                uint4 w0 = w_ptr[(size_t)(kc * 4u + p + 0u) * 512ull];
                uint4 w1 = w_ptr[(size_t)(kc * 4u + p + 1u) * 512ull];
                uint4 ws[2] = {w0, w1};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint4 a4 = ws[j];
                    if constexpr (DECODE) {
                        uint4 half4;
                        uint4 nw4 = t512_step4(base_tid, base_tap, k_srp, prev_lane, prev4, tap_carry, sc_acc, half4);
                        a4.x = lop3_xor3(ws[j].x, nw4.x, half4.x);
                        a4.y = lop3_xor3(ws[j].y, nw4.y, half4.y);
                        a4.z = lop3_xor3(ws[j].z, nw4.z, half4.z);
                        a4.w = lop3_xor3(ws[j].w, nw4.w, half4.w);
                        ++k_srp;
                    }
                    uint32_t k_off = (p + (uint32_t)j) * 16u + k_warp * 8u + b_kp;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        uint32_t brow = (uint32_t)(nt * 8) + b_n_local;
                        uint32_t b0 = Xc[brow * X_STRIDE + k_off];
                        uint32_t b1 = Xc[brow * X_STRIDE + k_off + 4u];
                        mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a4.x, a4.y, a4.z, a4.w, b0, b1);
                    }
                    if constexpr (DECODE) __syncthreads();
                }
            }
            if constexpr (!DECODE) __syncthreads();
        }
        w_ptr += (size_t)k_iters * 512ull;

        // Reuse X_smem (34.8 KiB) for 2-K-warp reduction: 8 M-warps x 32 lanes x 32 floats = 32 KiB exact!
        float* Red = reinterpret_cast<float*>(X_smem);
        if (k_warp == 1u) {
            float* dst_r = Red + (m_warp * 32u + lane) * 32u;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                dst_r[nt * 4 + 0] = c0[nt]; dst_r[nt * 4 + 1] = c1[nt];
                dst_r[nt * 4 + 2] = c2[nt]; dst_r[nt * 4 + 3] = c3[nt];
            }
        }
        __syncthreads();
        if (k_warp == 0u) {
            const float* src_r = Red + (m_warp * 32u + lane) * 32u;
            uint32_t m_base = mt * 128u + m_warp * 16u;
            uint32_t r0 = m_base + (lane >> 2);
            uint32_t r1 = r0 + 8u;
            uint32_t n0 = (lane & 3u) * 2u;
            uint32_t n1 = n0 + 1u;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float s0 = c0[nt] + src_r[nt * 4 + 0];
                float s1 = c1[nt] + src_r[nt * 4 + 1];
                float s2 = c2[nt] + src_r[nt * 4 + 2];
                float s3 = c3[nt] + src_r[nt * 4 + 3];
                uint32_t b0_i = (uint32_t)(nt * 8) + n0;
                uint32_t b1_i = (uint32_t)(nt * 8) + n1;
                Y_bm[(size_t)b0_i * M + r0] = __float2bfloat16(s0);
                Y_bm[(size_t)b1_i * M + r0] = __float2bfloat16(s1);
                Y_bm[(size_t)b0_i * M + r1] = __float2bfloat16(s2);
                Y_bm[(size_t)b1_i * M + r1] = __float2bfloat16(s3);
            }
        }
        __syncthreads();
    }
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

extern "C" {
static void sm(const void* fn, int bytes) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

int launch_t512_decode_readonly_u4(const void* src, void* sink, uint32_t n_streams, uint32_t n_blocks4,
                                   uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    sm((const void*)k_t512_decode_readonly_u4, 128*1024);
    k_t512_decode_readonly_u4<<<n_streams, 512, 128*1024, s>>>((const uint4*)src, (uint32_t*)sink, n_blocks4, k0, k1, (uint64_t*)times);
    return (int)cudaGetLastError();
}
int launch_t512_decode_full_u4(const void* src, void* dst, uint32_t n_streams, uint32_t n_blocks4,
                               uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    sm((const void*)k_t512_decode_full_u4, 128*1024);
    k_t512_decode_full_u4<<<n_streams, 512, 128*1024, s>>>((const uint4*)src, (uint4*)dst, n_blocks4, k0, k1, (uint64_t*)times);
    return (int)cudaGetLastError();
}
int launch_t512_bulk_rebuild_u4(void* dst, uint32_t n_streams, uint32_t n_blocks4,
                                uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    sm((const void*)k_t512_bulk_rebuild_u4, 128*1024);
    k_t512_bulk_rebuild_u4<<<n_streams, 512, 128*1024, s>>>((uint4*)dst, n_blocks4, k0, k1, (uint64_t*)times);
    return (int)cudaGetLastError();
}
int launch_t512_generate_checkpoints_and_pad(void* rhi, void* cpad, void* fpad, uint32_t n_streams,
                                             uint32_t n_blocks4, uint32_t stride_blk4, uint32_t ckpts_ps,
                                             uint32_t k0, uint32_t k1, cudaStream_t s) {
    sm((const void*)k_t512_generate_checkpoints_and_pad, 128*1024);
    k_t512_generate_checkpoints_and_pad<<<n_streams, 512, 128*1024, s>>>((uint4*)rhi, (uint4*)cpad, (uint4*)fpad, n_blocks4, stride_blk4, ckpts_ps, k0, k1);
    return (int)cudaGetLastError();
}
int launch_t512_cheater_sparse_throughput(const void* rhi, const void* cpad, const void* pc, const void* ps,
                                          const void* pw, const void* pt0, void* out128, uint32_t n_ctas,
                                          uint32_t n_probes, void* times, cudaStream_t s) {
    sm((const void*)k_t512_cheater_sparse_throughput, 128*1024);
    k_t512_cheater_sparse_throughput<<<n_ctas, 512, 128*1024, s>>>((const uint4*)rhi, (const uint4*)cpad,
        (const uint32_t*)pc, (const uint32_t*)ps, (const uint32_t*)pw, (const uint32_t*)pt0,
        (uint32_t*)out128, n_probes, (uint64_t*)times);
    return (int)cudaGetLastError();
}
int launch_t512_cheater_sparse_latency_chain(const void* rhi, const void* cpad, uint32_t n_ctas,
                                             uint32_t n_ckpts, uint32_t D_steps, uint32_t n_chain,
                                             uint32_t seed, void* out_sink, void* times, cudaStream_t s) {
    sm((const void*)k_t512_cheater_sparse_latency_chain, 128*1024);
    k_t512_cheater_sparse_latency_chain<<<n_ctas, 512, 128*1024, s>>>((const uint4*)rhi, (const uint4*)cpad,
        n_ckpts, D_steps, n_chain, seed, (uint32_t*)out_sink, (uint64_t*)times);
    return (int)cudaGetLastError();
}
int launch_t512_gemv_b1(const void* W, const void* X, void* Y, uint32_t M, uint32_t K,
                        uint32_t n_ctas, int decode, uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    int xb = (int)(K * 2u);
    if (decode) {
        sm((const void*)k_t512_gemv_b1<true>, 128*1024 + xb);
        k_t512_gemv_b1<true><<<n_ctas, 512, 128*1024 + xb, s>>>((const uint4*)W, (const uint4*)X, (__nv_bfloat16*)Y, M, K, k0, k1, (uint64_t*)times);
    } else {
        sm((const void*)k_t512_gemv_b1<false>, xb);
        k_t512_gemv_b1<false><<<n_ctas, 512, xb, s>>>((const uint4*)W, (const uint4*)X, (__nv_bfloat16*)Y, M, K, k0, k1, (uint64_t*)times);
    }
    return (int)cudaGetLastError();
}
int launch_t512_gemm_b8(const void* W, const void* X, void* Y, uint32_t M, uint32_t K,
                        uint32_t n_ctas, int decode, uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    int extra = 8 * 2560 * 4 + 8 * 32 * 4 * 4; // 80 KiB + 4 KiB = 84 KiB (128 + 84 = 212 KiB <= 228 KiB!)
    if (decode) {
        sm((const void*)k_t512_gemm_b8<true>, 128*1024 + extra);
        k_t512_gemm_b8<true><<<n_ctas, 512, 128*1024 + extra, s>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, k0, k1, (uint64_t*)times);
    } else {
        sm((const void*)k_t512_gemm_b8<false>, extra);
        k_t512_gemm_b8<false><<<n_ctas, 512, extra, s>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, k0, k1, (uint64_t*)times);
    }
    return (int)cudaGetLastError();
}
int launch_t512_gemm_b64(const void* W, const void* X, void* Y, uint32_t M, uint32_t K,
                         uint32_t n_ctas, int decode, uint32_t k0, uint32_t k1, void* times, cudaStream_t s) {
    int extra = 2 * 64 * 68 * 4; // 34,816 B (>= 32 KiB for Red) -> 165,888 B <= 228 KiB!
    if (decode) {
        sm((const void*)k_t512_gemm_b64<true>, 128*1024 + extra);
        k_t512_gemm_b64<true><<<n_ctas, 512, 128*1024 + extra, s>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, k0, k1, (uint64_t*)times);
    } else {
        sm((const void*)k_t512_gemm_b64<false>, extra);
        k_t512_gemm_b64<false><<<n_ctas, 512, extra, s>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, k0, k1, (uint64_t*)times);
    }
    return (int)cudaGetLastError();
}
}
