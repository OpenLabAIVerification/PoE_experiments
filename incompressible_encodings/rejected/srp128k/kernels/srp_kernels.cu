// Exhaustive CUDA kernels for SRP-128K evaluation on H100 NVL (sm_90a).
// Implements:
//   - Philox4x32-10 ring initialization (bit-exact with CPU reference)
//   - Honest streaming baselines: read_only_u4, read_only_u32, copy_full_u4
//   - Honest SRP-128K-T (and orig_x2 ablation): decode_readonly_u4, decode_readonly_u32, decode_full_u4
//   - SRP-192K-T (N=192, 192 KiB SMEM): decode_readonly_u4
//   - SRP-256K-Cluster (W_s=256 KiB across 2-SM Hopper Cluster via DSMEM): decode_readonly_u4
//   - Fused BF16 GEMV/GEMM (B=1, 8, 64) on Qwen3-32B gate_up [51200, 5120]:
//       matched plain vs SRP-128K-T fused (vector FMA for B=1; Tensor Core mma.sync.m16n8k16 for B=8, 64)
//   - Cheater kernels:
//       * Optimal checkpointed sparse 128-B probe cheater (throughput & dependent latency chain)
//       * Bulk / time-shared pad rebuild cheater (configurable stream count S)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <stdio.h>

namespace cg = cooperative_groups;

static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;
static constexpr uint32_t SRP_DOMAIN = 0x53525031u; // "SRP1"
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

// Initialize ring R_4[N_BLK4][256] of uint4 in SMEM via Philox4x32-10
// Row r = 4*q + j matches CPU init_ring(stream_id, key0, key1, N=4*N_BLK4, W=256).
template <int N_BLK4>
__device__ __forceinline__ void init_ring_smem_u4(uint4 (*R4)[256], uint32_t tid,
                                                  uint32_t stream_id, uint32_t key0, uint32_t key1) {
    #pragma unroll 4
    for (int q = 0; q < N_BLK4; ++q) {
        R4[q][tid] = philox4x32_10(tid, (uint32_t)q, stream_id, SRP_DOMAIN, key0, key1);
    }
    __syncthreads();
}

// Single SRP step:
//   MODE == 0: SRP-128K-T (finalized Klimov-Shamir T-function: x*(2x + sc_odd) + r_old)
//   MODE == 1: orig_x2_4alu ablation (x*x + r_old, exact 3 update ALU ops + 1 LOP3 = 1.00 ALU op/B)
template <int MODE>
__device__ __forceinline__ uint32_t srp_step_word(uint32_t r_old, uint32_t r_tap,
                                                  uint32_t &prev_reg, uint32_t prev_lane,
                                                  uint32_t sc_odd) {
    uint32_t r_prev = __shfl_sync(0xffffffffu, prev_reg, prev_lane);
    uint32_t x = r_old + r_prev + r_tap;
    x = __funnelshift_r(x, x, 13);
    uint32_t nw;
    if constexpr (MODE == 0) {
        uint32_t y = x + x + sc_odd;
        nw = x * y + r_old;
    } else {
        nw = x * x + r_old;
    }
    prev_reg = nw;
    return nw;
}

// 4-step unrolled SRP update on uint4 block using R_4[32][256] (N=128)
// Uses pre-added per-thread column pointers base_tid=&R4[0][tid], base_tap=&R4[0][tap_tid]
// so Hopper computes (k & 31) << 12 on the Uniform Datapath (UR) with minimal address ALU!
template <int MODE, int LAG>
__device__ __forceinline__ uint4 srp128_step4_u4(
    uint4* __restrict__ base_tid, const uint4* __restrict__ base_tap,
    uint32_t k, uint32_t prev_lane,
    uint32_t &prev_reg, uint32_t &tap_carry, uint32_t &sc_acc, uint4 &half4_out)
{
    uint32_t o_cur  = (k & 31u) << 8;
    uint32_t o_half = ((k ^ 16u) & 31u) << 8;
    constexpr uint32_t TAP_BLK_OFF = (LAG == 5) ? 1u : 2u;
    uint32_t o_tap  = ((k - TAP_BLK_OFF) & 31u) << 8;

    uint4 old4  = base_tid[o_cur];
    uint4 half4 = base_tid[o_half];
    uint4 tap4  = base_tap[o_tap];

    uint32_t sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t nw0 = srp_step_word<MODE>(old4.x, tap_carry, prev_reg, prev_lane, sc0);

    uint32_t sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t nw1 = srp_step_word<MODE>(old4.y, tap4.x, prev_reg, prev_lane, sc1);

    uint32_t sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t nw2 = srp_step_word<MODE>(old4.z, tap4.y, prev_reg, prev_lane, sc2);

    uint32_t sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;
    uint32_t nw3 = srp_step_word<MODE>(old4.w, tap4.z, prev_reg, prev_lane, sc3);

    tap_carry = tap4.w;
    uint4 nw4 = make_uint4(nw0, nw1, nw2, nw3);
    base_tid[o_cur] = nw4;
    half4_out = half4;
    return nw4;
}

// ============================================================================
// GROUP 1: HONEST STREAMING KERNELS
// ============================================================================

__global__ __launch_bounds__(256, 1)
void k_read_only_u4(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                    uint32_t n_blocks4, uint64_t* __restrict__ times) {
    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    const uint4* base = src + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    #pragma unroll 4
    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 v = base[(size_t)k * 256ull];
        acc0 ^= v.x;
        acc1 ^= v.y;
        acc2 ^= v.z;
        acc3 ^= v.w;
    }
    sink[bid * 256u + tid] = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

__global__ __launch_bounds__(256, 1)
void k_read_only_u32(const uint32_t* __restrict__ src, uint32_t* __restrict__ sink,
                     uint32_t n_steps, uint64_t* __restrict__ times) {
    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    const uint32_t* base = src + (size_t)bid * (size_t)n_steps * 256ull + tid;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (uint32_t t = 0; t < n_steps; t += 4) {
        acc0 ^= base[(size_t)(t + 0) * 256ull];
        acc1 ^= base[(size_t)(t + 1) * 256ull];
        acc2 ^= base[(size_t)(t + 2) * 256ull];
        acc3 ^= base[(size_t)(t + 3) * 256ull];
    }
    sink[bid * 256u + tid] = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

__global__ __launch_bounds__(256, 1)
void k_copy_full_u4(const uint4* __restrict__ src, uint4* __restrict__ dst,
                    uint32_t n_blocks4, uint64_t* __restrict__ times) {
    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    const uint4* sbase = src + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;
    uint4* dbase       = dst + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;

    #pragma unroll 4
    for (uint32_t k = 0; k < n_blocks4; ++k) {
        dbase[(size_t)k * 256ull] = sbase[(size_t)k * 256ull];
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// Honest SRP-128K decode_readonly_u4 (no HBM write; software-pipelined LDG.E.128)
template <int MODE, int LAG>
__global__ __launch_bounds__(256, 1)
void k_srp128k_decode_readonly_u4(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                                  uint32_t n_blocks4, uint32_t key0, uint32_t key1,
                                  uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_ring_smem_u4<32>(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R4[31][tid].w;
    constexpr uint32_t INIT_CARRY_BLK = (LAG == 5) ? 30u : 29u;
    uint32_t tap_carry = R4[INIT_CARRY_BLK][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    const uint4* base = src + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    if constexpr (LAG == 5) {
        // Software-pipeline LDG.E.128 cleanly with zero branch inside hot loop
        if (n_blocks4 > 0u) {
            uint4 w_cur = base[0];
            uint32_t k = 0u;
            for (; k + 1u < n_blocks4; ++k) {
                uint4 w_nxt = base[(size_t)(k + 1u) * 256ull];
                uint4 half4;
                uint4 nw4 = srp128_step4_u4<MODE, 5>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, half4);
                acc0 ^= lop3_xor3(w_cur.x, nw4.x, half4.x);
                acc1 ^= lop3_xor3(w_cur.y, nw4.y, half4.y);
                acc2 ^= lop3_xor3(w_cur.z, nw4.z, half4.z);
                acc3 ^= lop3_xor3(w_cur.w, nw4.w, half4.w);
                w_cur = w_nxt;
                __syncthreads();
            }
            uint4 half4;
            uint4 nw4 = srp128_step4_u4<MODE, 5>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, half4);
            acc0 ^= lop3_xor3(w_cur.x, nw4.x, half4.x);
            acc1 ^= lop3_xor3(w_cur.y, nw4.y, half4.y);
            acc2 ^= lop3_xor3(w_cur.z, nw4.z, half4.z);
            acc3 ^= lop3_xor3(w_cur.w, nw4.w, half4.w);
            __syncthreads();
        }
    } else {
        // LAG == 9: 2 blocks (8 steps) per __syncthreads()!
        for (uint32_t k = 0; k < n_blocks4; k += 2) {
            uint4 w0 = base[(size_t)(k + 0u) * 256ull];
            uint4 w1 = base[(size_t)(k + 1u) * 256ull];
            uint4 h0, h1;
            uint4 n0 = srp128_step4_u4<MODE, 9>(base_tid, base_tap, k + 0u, prev_lane, prev_reg, tap_carry, sc_acc, h0);
            acc0 ^= lop3_xor3(w0.x, n0.x, h0.x);
            acc1 ^= lop3_xor3(w0.y, n0.y, h0.y);
            acc2 ^= lop3_xor3(w0.z, n0.z, h0.z);
            acc3 ^= lop3_xor3(w0.w, n0.w, h0.w);
            uint4 n1 = srp128_step4_u4<MODE, 9>(base_tid, base_tap, k + 1u, prev_lane, prev_reg, tap_carry, sc_acc, h1);
            acc0 ^= lop3_xor3(w1.x, n1.x, h1.x);
            acc1 ^= lop3_xor3(w1.y, n1.y, h1.y);
            acc2 ^= lop3_xor3(w1.z, n1.z, h1.z);
            acc3 ^= lop3_xor3(w1.w, n1.w, h1.w);
            __syncthreads();
        }
    }
    sink[bid * 256u + tid] = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// Scalar row-major LDG.E.32 decode_readonly (ablation vs uint4 vectorized!)
__global__ __launch_bounds__(256, 1)
void k_srp128k_decode_readonly_u32(const uint32_t* __restrict__ src, uint32_t* __restrict__ sink,
                                   uint32_t n_steps, uint32_t key0, uint32_t key1,
                                   uint64_t* __restrict__ times) {
    extern __shared__ uint32_t smem_u32[];
    uint32_t (*R)[256] = reinterpret_cast<uint32_t (*)[256]>(smem_u32);

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    for (int q = 0; q < 32; ++q) {
        uint4 v = philox4x32_10(tid, (uint32_t)q, bid, SRP_DOMAIN, key0, key1);
        R[4 * q + 0][tid] = v.x;
        R[4 * q + 1][tid] = v.y;
        R[4 * q + 2][tid] = v.z;
        R[4 * q + 3][tid] = v.w;
    }
    __syncthreads();

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R[127][tid];
    uint32_t sc_acc    = SRP_WEYL;

    const uint32_t* base = src + (size_t)bid * (size_t)n_steps * 256ull + tid;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (uint32_t t = 0; t < n_steps; t += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t tj = t + (uint32_t)j;
            uint32_t w_enc = base[(size_t)tj * 256ull];
            uint32_t r_old = R[tj & 127u][tid];
            uint32_t r_tap = R[(tj - 5u) & 127u][tap_tid];
            uint32_t r_half = R[(tj - 64u) & 127u][tid];
            uint32_t sc = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw = srp_step_word<0>(r_old, r_tap, prev_reg, prev_lane, sc);
            R[tj & 127u][tid] = nw;
            uint32_t p = lop3_xor3(w_enc, nw, r_half);
            if (j == 0) acc0 ^= p;
            else if (j == 1) acc1 ^= p;
            else if (j == 2) acc2 ^= p;
            else acc3 ^= p;
        }
        __syncthreads();
    }
    sink[bid * 256u + tid] = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// Honest SRP-128K decode_full_u4 (8 GiB -> 8 GiB)
template <int MODE, int LAG>
__global__ __launch_bounds__(256, 1)
void k_srp128k_decode_full_u4(const uint4* __restrict__ src, uint4* __restrict__ dst,
                              uint32_t n_blocks4, uint32_t key0, uint32_t key1,
                              uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_ring_smem_u4<32>(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R4[31][tid].w;
    constexpr uint32_t INIT_CARRY_BLK = (LAG == 5) ? 30u : 29u;
    uint32_t tap_carry = R4[INIT_CARRY_BLK][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    const uint4* sbase = src + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;
    uint4* dbase       = dst + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;

    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 w = sbase[(size_t)k * 256ull];
        uint4 half4;
        uint4 nw4 = srp128_step4_u4<MODE, LAG>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, half4);
        uint4 out4;
        out4.x = lop3_xor3(w.x, nw4.x, half4.x);
        out4.y = lop3_xor3(w.y, nw4.y, half4.y);
        out4.z = lop3_xor3(w.z, nw4.z, half4.z);
        out4.w = lop3_xor3(w.w, nw4.w, half4.w);
        dbase[(size_t)k * 256ull] = out4;
        if constexpr (LAG == 5) {
            __syncthreads();
        } else {
            if ((k & 1u) == 1u) __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// SRP-192K-T (N=192 steps = 48 uint4 blocks = 192 KiB SMEM, half_lag=96=24 blocks, tap_lag=5)
__global__ __launch_bounds__(256, 1)
void k_srp192k_decode_readonly_u4(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                                  uint32_t n_blocks4, uint32_t key0, uint32_t key1,
                                  uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_ring_smem_u4<48>(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R4[47][tid].w;
    uint32_t tap_carry = R4[46][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;

    const uint4* base = src + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    uint32_t cur = 0, half_idx = 24, tap_idx = 47;
    uint4 w_cur = base[0];
    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 w_nxt = (k + 1u < n_blocks4) ? base[(size_t)(k + 1u) * 256ull] : make_uint4(0,0,0,0);
        uint4 old4  = R4[cur][tid];
        uint4 half4 = R4[half_idx][tid];
        uint4 tap4  = R4[tap_idx][tap_tid];

        uint32_t sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
        uint32_t nw0 = srp_step_word<0>(old4.x, tap_carry, prev_reg, prev_lane, sc0);
        uint32_t sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
        uint32_t nw1 = srp_step_word<0>(old4.y, tap4.x, prev_reg, prev_lane, sc1);
        uint32_t sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
        uint32_t nw2 = srp_step_word<0>(old4.z, tap4.y, prev_reg, prev_lane, sc2);
        uint32_t sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;
        uint32_t nw3 = srp_step_word<0>(old4.w, tap4.z, prev_reg, prev_lane, sc3);

        tap_carry = tap4.w;
        R4[cur][tid] = make_uint4(nw0, nw1, nw2, nw3);

        acc0 ^= lop3_xor3(w_cur.x, nw0, half4.x);
        acc1 ^= lop3_xor3(w_cur.y, nw1, half4.y);
        acc2 ^= lop3_xor3(w_cur.z, nw2, half4.z);
        acc3 ^= lop3_xor3(w_cur.w, nw3, half4.w);
        w_cur = w_nxt;

        if (++cur == 48u) cur = 0u;
        if (++half_idx == 48u) half_idx = 0u;
        if (++tap_idx == 48u) tap_idx = 0u;
        __syncthreads();
    }
    sink[bid * 256u + tid] = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// SRP-256K-Cluster (W_s = 256 KiB across a 2-SM Hopper Cluster via DSMEM!)
// 132 CTAs = 66 clusters of 2 CTAs. Each CTA holds 128 KiB local SMEM (R4_local[32][256]).
// Cross-CTA tap reads from peer CTA's SMEM via cluster.map_shared_rank!
// Uses tap_lag=9 (1 cluster.sync() per 8 steps = 16 KiB across the 2 CTAs).
template <int LAG>
__global__ __launch_bounds__(256, 1)
void k_srp256k_cluster_decode_readonly_u4(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                                          uint32_t n_blocks4, uint32_t key0, uint32_t key1,
                                          uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4_local)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    cg::cluster_group cluster = cg::this_cluster();
    uint32_t rank      = cluster.block_rank();
    uint32_t peer_rank = rank ^ 1u;
    uint32_t tid       = threadIdx.x;
    uint32_t bid       = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    // Init local 128 KiB half of the 256 KiB ring
    for (int q = 0; q < 32; ++q) {
        R4_local[q][tid] = philox4x32_10(tid, (uint32_t)q, bid, SRP_DOMAIN, key0, key1);
    }
    cluster.sync();

    uint4 (*R4_peer)[256] = reinterpret_cast<uint4 (*)[256]>(cluster.map_shared_rank(smem_u4, peer_rank));

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R4_local[31][tid].w;
    constexpr uint32_t INIT_CARRY_BLK = (LAG == 5) ? 30u : 29u;
    constexpr uint32_t TAP_BLK_OFF    = (LAG == 5) ? 1u : 2u;
    uint32_t tap_carry = R4_peer[INIT_CARRY_BLK][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;

    const uint4* base = src + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    if constexpr (LAG == 5) {
        uint4 w_cur = base[0];
        for (uint32_t k = 0; k < n_blocks4; ++k) {
            uint4 w_nxt = (k + 1u < n_blocks4) ? base[(size_t)(k + 1u) * 256ull] : make_uint4(0,0,0,0);
            uint4 old4  = R4_local[k & 31u][tid];
            uint4 half4 = R4_local[(k - 16u) & 31u][tid];
            uint4 tap4  = R4_peer[(k - TAP_BLK_OFF) & 31u][tap_tid];

            uint32_t sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw0 = srp_step_word<0>(old4.x, tap_carry, prev_reg, prev_lane, sc0);
            uint32_t sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw1 = srp_step_word<0>(old4.y, tap4.x, prev_reg, prev_lane, sc1);
            uint32_t sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw2 = srp_step_word<0>(old4.z, tap4.y, prev_reg, prev_lane, sc2);
            uint32_t sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw3 = srp_step_word<0>(old4.w, tap4.z, prev_reg, prev_lane, sc3);

            tap_carry = tap4.w;
            R4_local[k & 31u][tid] = make_uint4(nw0, nw1, nw2, nw3);

            acc0 ^= lop3_xor3(w_cur.x, nw0, half4.x);
            acc1 ^= lop3_xor3(w_cur.y, nw1, half4.y);
            acc2 ^= lop3_xor3(w_cur.z, nw2, half4.z);
            acc3 ^= lop3_xor3(w_cur.w, nw3, half4.w);
            w_cur = w_nxt;
            cluster.sync();
        }
    } else {
        // LAG == 9: 1 cluster.sync() per 2 blocks (8 steps = 16 KiB across cluster!)
        for (uint32_t k = 0; k < n_blocks4; k += 2) {
            uint4 w0 = base[(size_t)(k + 0u) * 256ull];
            uint4 w1 = base[(size_t)(k + 1u) * 256ull];
            uint4 tap0 = R4_peer[(k - 2u) & 31u][tap_tid];
            uint4 tap1 = R4_peer[(k - 1u) & 31u][tap_tid];

            // Block k+0
            uint4 old0 = R4_local[(k + 0u) & 31u][tid];
            uint4 h0   = R4_local[(k - 16u) & 31u][tid];
            uint32_t sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw0 = srp_step_word<0>(old0.x, tap_carry, prev_reg, prev_lane, sc0);
            uint32_t sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw1 = srp_step_word<0>(old0.y, tap0.x, prev_reg, prev_lane, sc1);
            uint32_t sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw2 = srp_step_word<0>(old0.z, tap0.y, prev_reg, prev_lane, sc2);
            uint32_t sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;
            uint32_t nw3 = srp_step_word<0>(old0.w, tap0.z, prev_reg, prev_lane, sc3);
            tap_carry = tap0.w;
            R4_local[(k + 0u) & 31u][tid] = make_uint4(nw0, nw1, nw2, nw3);
            acc0 ^= lop3_xor3(w0.x, nw0, h0.x);
            acc1 ^= lop3_xor3(w0.y, nw1, h0.y);
            acc2 ^= lop3_xor3(w0.z, nw2, h0.z);
            acc3 ^= lop3_xor3(w0.w, nw3, h0.w);

            // Block k+1
            uint4 old1 = R4_local[(k + 1u) & 31u][tid];
            uint4 h1   = R4_local[(k - 15u) & 31u][tid];
            sc0 = sc_acc | 1u; sc_acc += SRP_WEYL;
            nw0 = srp_step_word<0>(old1.x, tap_carry, prev_reg, prev_lane, sc0);
            sc1 = sc_acc | 1u; sc_acc += SRP_WEYL;
            nw1 = srp_step_word<0>(old1.y, tap1.x, prev_reg, prev_lane, sc1);
            sc2 = sc_acc | 1u; sc_acc += SRP_WEYL;
            nw2 = srp_step_word<0>(old1.z, tap1.y, prev_reg, prev_lane, sc2);
            sc3 = sc_acc | 1u; sc_acc += SRP_WEYL;
            nw3 = srp_step_word<0>(old1.w, tap1.z, prev_reg, prev_lane, sc3);
            tap_carry = tap1.w;
            R4_local[(k + 1u) & 31u][tid] = make_uint4(nw0, nw1, nw2, nw3);
            acc0 ^= lop3_xor3(w1.x, nw0, h1.x);
            acc1 ^= lop3_xor3(w1.y, nw1, h1.y);
            acc2 ^= lop3_xor3(w1.z, nw2, h1.z);
            acc3 ^= lop3_xor3(w1.w, nw3, h1.w);

            cluster.sync();
        }
    }
    sink[bid * 256u + tid] = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    cluster.sync();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// ============================================================================
// GROUP 2: FUSED SRP-128K-T + BF16 GEMV / SMALL-BATCH GEMM (Qwen3-32B gate_up [51200, 5120])
// ============================================================================

// Helper: unpack 1 uint4 = 8 BF16 weights and dot with 1 uint4 = 8 BF16 activations into float acc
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

// B = 1 BF16 GEMV: Y[M] = W[M, K] * X[K], M = 51200, K = 5120 (K/8 = 640 uint4s per row).
// 132 persistent CTAs x 256 threads (8 warps). Each CTA handles groups of 8 rows:
//   8 warps process 8 distinct rows in parallel; each warp's 32 lanes stride 20 steps of 32 uint4s = 640 uint4s = K.
// W is stored in contiguous stream order: for CTA bid, group g, k_tile kt (0..19), tid (0..255) -> uint4!
// Notice: for plain (DECODE=false) and fused (DECODE=true), memory layout, launch grid, and FMA math are 100% IDENTICAL!
template <bool DECODE>
__global__ __launch_bounds__(256, 1)
void k_gemv_b1(const uint4* __restrict__ W_stream, const uint4* __restrict__ X_bf16,
               __nv_bfloat16* __restrict__ Y_bf16, uint32_t M, uint32_t K,
               uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_all[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_all);
    // X_smem sits right after the 128 KiB ring (or at offset 0 if !DECODE, size K/8 = 640 uint4 = 10 KiB)
    uint4* X_smem = DECODE ? (smem_all + 32 * 256) : smem_all;

    uint32_t tid  = threadIdx.x;
    uint32_t bid  = blockIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    const uint32_t K_u4 = K >> 3;          // 640
    const uint32_t K_tiles = K_u4 >> 5;    // 20

    // Load X[K] (10 KiB) into SMEM
    for (uint32_t i = tid; i < K_u4; i += 256u) {
        X_smem[i] = X_bf16[i];
    }

    uint32_t tap_tid = 0, prev_lane = 0, prev_reg = 0, tap_carry = 0, sc_acc = SRP_WEYL;
    if constexpr (DECODE) {
        init_ring_smem_u4<32>(R4, tid, bid, key0, key1); // includes __syncthreads()
        tap_tid   = (tid * 139u + 114u) & 255u;
        prev_lane = (tid + 1u) & 31u;
        prev_reg  = R4[31][tid].w;
        tap_carry = R4[30][tap_tid].w;
    } else {
        __syncthreads();
    }

    // Divide total 8-row groups (M / 8 = 6400) across gridDim.x (132) persistent CTAs
    uint32_t total_groups = M >> 3;
    uint32_t g_start = (uint32_t)(((uint64_t)bid * total_groups) / gridDim.x);
    uint32_t g_end   = (uint32_t)(((uint64_t)(bid + 1u) * total_groups) / gridDim.x);

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    const uint4* w_ptr = W_stream + (size_t)g_start * (size_t)K_tiles * 256ull + tid;
    uint32_t k_srp = 0;

    for (uint32_t g = g_start; g < g_end; ++g) {
        float acc = 0.0f;
        uint4 w_cur = w_ptr[0];
        for (uint32_t kt = 0; kt < K_tiles; ++kt) {
            uint4 w_nxt = (kt + 1u < K_tiles) ? w_ptr[(size_t)(kt + 1u) * 256ull] : make_uint4(0,0,0,0);
            uint4 x4 = X_smem[kt * 32u + lane];
            uint4 w_plain = w_cur;
            if constexpr (DECODE) {
                uint4 half4;
                uint4 nw4 = srp128_step4_u4<0, 5>(base_tid, base_tap, k_srp, prev_lane, prev_reg, tap_carry, sc_acc, half4);
                w_plain.x = lop3_xor3(w_cur.x, nw4.x, half4.x);
                w_plain.y = lop3_xor3(w_cur.y, nw4.y, half4.y);
                w_plain.z = lop3_xor3(w_cur.z, nw4.z, half4.z);
                w_plain.w = lop3_xor3(w_cur.w, nw4.w, half4.w);
                ++k_srp;
                __syncthreads();
            }
            acc = dot8_bf16(w_plain, x4, acc);
            w_cur = w_nxt;
        }
        w_ptr += (size_t)K_tiles * 256ull;

        // Warp reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            Y_bf16[g * 8u + warp] = __float2bfloat16(acc);
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 helper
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

// Tensor Core BF16 GEMM/GEMV for B = 8 (NB_TILES = 1) and B = 64 (NB_TILES = 8)!
// Computes Y[M, B] = W[M, K] * X^T[K, B] (where X is [B, K] row-major BF16).
// Each CTA computes M-tiles of 128 rows (8 warps x 16 rows each).
// Total M-tiles = M / 128 = 400 across 132 persistent CTAs.
// For each K=16 slice (320 slices for K=5120):
//   - Each thread loads 1 uint4 = exact A[16, 16] mma.sync fragment for its warp's 16 rows!
//   - If DECODE: decodes that uint4 in registers via 4 steps of SRP-128K-T (ZERO extra SMEM staging for W!).
//   - Loads B[16, 8*NB_TILES] from SMEM (X tiled in chunks of K_CHUNK=64 -> B*64*2 B = 1 KiB for B=8, 8 KiB for B=64!).
//   - Executes NB_TILES mma.sync.m16n8k16 instructions!
// Output Y is [B, M] row-major BF16 (matching torch.mm(X, W.T)!).
template <bool DECODE, int NB_TILES>
__global__ __launch_bounds__(256, 1)
void k_gemm_mma_bf16(const uint4* __restrict__ W_mma_stream,
                     const __nv_bfloat16* __restrict__ X_bk, // [B, K] row-major
                     __nv_bfloat16* __restrict__ Y_bm,       // [B, M] row-major
                     uint32_t M, uint32_t K,
                     uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    constexpr int B = NB_TILES * 8;
    extern __shared__ uint4 smem_all[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_all);
    // X_smem[B][K_CHUNK] stored as uint32 pairs (bf16x2): B * (K_CHUNK/2) uint32 = B * 32 uint32
    // Stride 36 uint32 (+4 pad) to eliminate bank conflicts on mma B-fragment loads!
    uint32_t* X_smem = reinterpret_cast<uint32_t*>(DECODE ? (smem_all + 32 * 256) : smem_all);
    constexpr int X_STRIDE_U32 = 36;

    uint32_t tid  = threadIdx.x;
    uint32_t bid  = blockIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    uint32_t tap_tid = 0, prev_lane = 0, prev_reg = 0, tap_carry = 0, sc_acc = SRP_WEYL;
    if constexpr (DECODE) {
        init_ring_smem_u4<32>(R4, tid, bid, key0, key1);
        tap_tid   = (tid * 139u + 114u) & 255u;
        prev_lane = (tid + 1u) & 31u;
        prev_reg  = R4[31][tid].w;
        tap_carry = R4[30][tap_tid].w;
    }

    const uint32_t total_mtiles = M >> 7; // M / 128 = 400
    const uint32_t mt_start = (uint32_t)(((uint64_t)bid * total_mtiles) / gridDim.x);
    const uint32_t mt_end   = (uint32_t)(((uint64_t)(bid + 1u) * total_mtiles) / gridDim.x);
    const uint32_t k_slices = K >> 4;     // K / 16 = 320
    const uint32_t k_chunks = K >> 6;     // K / 64 = 80
    const uint32_t K_u32    = K >> 1;     // K / 2 = 2560 bf16x2
    const uint32_t* X_u32   = reinterpret_cast<const uint32_t*>(X_bk);

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    const uint4* w_ptr = W_mma_stream + (size_t)mt_start * (size_t)k_slices * 256ull + tid;
    uint32_t k_srp = 0;

    // Precompute mma B-fragment lane indices (for .row.col, B is [K=16, N=8] col-major = [N=8, K=16] row-major):
    // For m16n8k16 .col B: groupID = lane >> 2 (0..7 = col n), threadID_in_group = lane & 3 (k_pair = 0..3 for b0, 4..7 for b1)
    const uint32_t b_n_local = lane >> 2; // 0..7
    const uint32_t b_k_pair  = lane & 3u; // 0..3

    for (uint32_t mt = mt_start; mt < mt_end; ++mt) {
        float c0[NB_TILES], c1[NB_TILES], c2[NB_TILES], c3[NB_TILES];
        #pragma unroll
        for (int nt = 0; nt < NB_TILES; ++nt) {
            c0[nt] = 0.0f; c1[nt] = 0.0f; c2[nt] = 0.0f; c3[nt] = 0.0f;
        }

        for (uint32_t kc = 0; kc < k_chunks; ++kc) {
            // Cooperatively load X[0..B-1, kc*64 .. kc*64+63] (B * 32 uint32) into X_smem
            const uint32_t base_ku32 = kc * 32u;
            const uint32_t total_load = B * 32u;
            for (uint32_t idx = tid; idx < total_load; idx += 256u) {
                uint32_t b_row = idx >> 5;   // 0..B-1
                uint32_t k_col = idx & 31u;  // 0..31 (bf16x2)
                X_smem[b_row * X_STRIDE_U32 + k_col] = X_u32[b_row * K_u32 + base_ku32 + k_col];
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 4; ++ks) {
                uint4 w_enc = w_ptr[(size_t)(kc * 4u + ks) * 256ull];
                uint4 a4 = w_enc;
                if constexpr (DECODE) {
                    uint4 half4;
                    uint4 nw4 = srp128_step4_u4<0, 5>(base_tid, base_tap, k_srp, prev_lane, prev_reg, tap_carry, sc_acc, half4);
                    a4.x = lop3_xor3(w_enc.x, nw4.x, half4.x);
                    a4.y = lop3_xor3(w_enc.y, nw4.y, half4.y);
                    a4.z = lop3_xor3(w_enc.z, nw4.z, half4.z);
                    a4.w = lop3_xor3(w_enc.w, nw4.w, half4.w);
                    ++k_srp;
                }
                const uint32_t k_off = ks * 8u;
                #pragma unroll
                for (int nt = 0; nt < NB_TILES; ++nt) {
                    uint32_t b_row = (uint32_t)(nt * 8) + b_n_local;
                    uint32_t b0 = X_smem[b_row * X_STRIDE_U32 + k_off + b_k_pair];
                    uint32_t b1 = X_smem[b_row * X_STRIDE_U32 + k_off + 4u + b_k_pair];
                    mma_m16n8k16_bf16(c0[nt], c1[nt], c2[nt], c3[nt], a4.x, a4.y, a4.z, a4.w, b0, b1);
                }
                if constexpr (DECODE) {
                    __syncthreads();
                }
            }
            if constexpr (!DECODE) {
                __syncthreads();
            }
        }
        w_ptr += (size_t)k_slices * 256ull;

        // Store D[16, 8] per warp to Y_bm[B, M]:
        // For m16n8k16: groupID = lane >> 2 (0..7), t_in_g = lane & 3 (0..3)
        // c0 -> (row=groupID,   col=2*t_in_g)
        // c1 -> (row=groupID,   col=2*t_in_g+1)
        // c2 -> (row=groupID+8, col=2*t_in_g)
        // c3 -> (row=groupID+8, col=2*t_in_g+1)
        uint32_t m_base = mt * 128u + warp * 16u;
        uint32_t r0 = m_base + (lane >> 2);
        uint32_t r1 = r0 + 8u;
        uint32_t n0 = (lane & 3u) * 2u;
        uint32_t n1 = n0 + 1u;
        #pragma unroll
        for (int nt = 0; nt < NB_TILES; ++nt) {
            uint32_t b0_idx = (uint32_t)(nt * 8) + n0;
            uint32_t b1_idx = (uint32_t)(nt * 8) + n1;
            Y_bm[(size_t)b0_idx * M + r0] = __float2bfloat16(c0[nt]);
            Y_bm[(size_t)b1_idx * M + r0] = __float2bfloat16(c1[nt]);
            Y_bm[(size_t)b0_idx * M + r1] = __float2bfloat16(c2[nt]);
            Y_bm[(size_t)b1_idx * M + r1] = __float2bfloat16(c3[nt]);
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// ============================================================================
// GROUP 3: CHEATER KERNELS (measured at 400 W cap)
// ============================================================================

// Cheater 1a: Optimal Checkpointed Sparse 128-B Probe Cheater (Throughput)
// Each checkpoint stores:
//   - ckpt_Rhi[ckpt_id]: 64 KiB = 16 uint4 blocks x 256 threads (rows R[t0-64 .. t0-1])
//   - ckpt_pad[ckpt_id]: 64 KiB = 16 uint4 blocks x 256 threads (kept pad[t0-64 .. t0-1])
// To answer probe i = (ckpt_id, target_step in 1..D, target_warp in 0..7, base_t0):
//   1. Load 64 KiB R_hi + 64 KiB kept pad (128 KiB HBM read) -> reconstruct full 128 KiB ring in SMEM:
//        R4[0..15]  = R_hi ^ kept_pad  (reconstructed R[t0-128 .. t0-65])
//        R4[16..31] = R_hi             (stored R[t0-64 .. t0-1])
//   2. Step forward ceil(target_step / 4) 4-step iterations (average D/2 steps!).
//   3. Extract the requested 128-B line (32 uint32 words of target_warp at exact target_step) and write to out_128b!
__global__ __launch_bounds__(256, 1)
void k_cheater_sparse_throughput(
    const uint4* __restrict__ ckpt_Rhi,    // [n_ckpts, 16, 256] uint4
    const uint4* __restrict__ ckpt_pad,    // [n_ckpts, 16, 256] uint4
    const uint32_t* __restrict__ p_ckpt,   // [n_probes]
    const uint32_t* __restrict__ p_step,   // [n_probes], 0-indexed step in [0 .. D-1]
    const uint32_t* __restrict__ p_warp,   // [n_probes], in [0..7]
    const uint32_t* __restrict__ p_t0,     // [n_probes], starting step t0 of checkpoint (multiple of 4)
    uint32_t* __restrict__ out_128b,       // [n_probes, 32] uint32
    uint32_t n_probes,
    uint64_t* __restrict__ times)
{
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    uint32_t tid  = threadIdx.x;
    uint32_t bid  = blockIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    // Static stride across probes (zero atomic contention, best case for cheater!)
    for (uint32_t pi = bid; pi < n_probes; pi += gridDim.x) {
        uint32_t cid   = p_ckpt[pi];
        uint32_t t_rel = p_step[pi]; // 0 .. D-1
        uint32_t twarp = p_warp[pi];
        uint32_t t0    = p_t0[pi];

        const uint4* rhi_ptr = ckpt_Rhi + (size_t)cid * (16ull * 256ull) + tid;
        const uint4* pad_ptr = ckpt_pad + (size_t)cid * (16ull * 256ull) + tid;

        // 1. Reconstruct 128 KiB ring from 64 KiB checkpoint + 64 KiB kept pad (128 KiB coalesced LDG.E.128)
        #pragma unroll 4
        for (int q = 0; q < 16; ++q) {
            uint4 rh = rhi_ptr[(size_t)q * 256ull];
            uint4 pk = pad_ptr[(size_t)q * 256ull];
            R4[16 + q][tid] = rh;
            R4[q][tid] = make_uint4(rh.x ^ pk.x, rh.y ^ pk.y, rh.z ^ pk.z, rh.w ^ pk.w);
        }
        __syncthreads();

        uint32_t prev_reg  = R4[31][tid].w;
        uint32_t tap_carry = R4[30][tap_tid].w;
        uint32_t sc_acc    = (t0 + 1u) * SRP_WEYL;

        // 2. Step forward k_target + 1 blocks of 4 steps
        uint32_t k_target = t_rel >> 2;
        uint32_t sub_idx  = t_rel & 3u;
        uint4 last_nw = make_uint4(0,0,0,0), last_h = make_uint4(0,0,0,0);

        for (uint32_t k = 0; k <= k_target; ++k) {
            last_nw = srp128_step4_u4<0, 5>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, last_h);
            __syncthreads();
        }

        // 3. Emit the requested 128-B line (32 uint32 words of target warp)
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

// Cheater 1b: Dependent Single-Probe Latency Chain (unpipelinable sequential pointer chasing!)
// Each CTA answers `n_chain` dependent probes back-to-back where probe i+1's (ckpt_id, target_step, target_warp)
// is derived from probe i's returned 128-B line!
__global__ __launch_bounds__(256, 1)
void k_cheater_sparse_latency_chain(
    const uint4* __restrict__ ckpt_Rhi,
    const uint4* __restrict__ ckpt_pad,
    uint32_t n_ckpts,
    uint32_t D_steps,
    uint32_t n_chain,
    uint32_t seed,
    uint32_t* __restrict__ out_sink,
    uint64_t* __restrict__ times)
{
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);
    __shared__ uint32_t s_state;

    uint32_t tid  = threadIdx.x;
    uint32_t bid  = blockIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    if (tid == 0) {
        s_state = seed ^ (bid * 0x9E3779B9u + 1u);
        if (times) times[2 * bid] = read_globaltimer();
    }
    __syncthreads();

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];

    for (uint32_t step_i = 0; step_i < n_chain; ++step_i) {
        uint32_t st    = s_state;
        uint32_t cid   = st % n_ckpts;
        uint32_t t_rel = ((st >> 16) ^ (st * 2654435761u)) % D_steps;
        uint32_t twarp = (st >> 8) & 7u;
        uint32_t t0    = (cid * 128u) & ~3u;

        const uint4* rhi_ptr = ckpt_Rhi + (size_t)cid * (16ull * 256ull) + tid;
        const uint4* pad_ptr = ckpt_pad + (size_t)cid * (16ull * 256ull) + tid;

        #pragma unroll 4
        for (int q = 0; q < 16; ++q) {
            uint4 rh = rhi_ptr[(size_t)q * 256ull];
            uint4 pk = pad_ptr[(size_t)q * 256ull];
            R4[16 + q][tid] = rh;
            R4[q][tid] = make_uint4(rh.x ^ pk.x, rh.y ^ pk.y, rh.z ^ pk.z, rh.w ^ pk.w);
        }
        __syncthreads();

        uint32_t prev_reg  = R4[31][tid].w;
        uint32_t tap_carry = R4[30][tap_tid].w;
        uint32_t sc_acc    = (t0 + 1u) * SRP_WEYL;

        uint32_t k_target = t_rel >> 2;
        uint32_t sub_idx  = t_rel & 3u;
        uint4 last_nw = make_uint4(0,0,0,0), last_h = make_uint4(0,0,0,0);

        for (uint32_t k = 0; k <= k_target; ++k) {
            last_nw = srp128_step4_u4<0, 5>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, last_h);
            __syncthreads();
        }

        if (warp == twarp) {
            uint32_t val;
            if (sub_idx == 0u)      val = last_nw.x ^ last_h.x;
            else if (sub_idx == 1u) val = last_nw.y ^ last_h.y;
            else if (sub_idx == 2u) val = last_nw.z ^ last_h.z;
            else                    val = last_nw.w ^ last_h.w;
            // Warp XOR-reduce all 32 words of the 128-B line to feed next dependent probe!
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val ^= __shfl_xor_sync(0xffffffffu, val, off);
            }
            if (lane == 0) s_state = val ^ (st + 0x9E3779B9u);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_sink[bid] = s_state;
        if (times) times[2 * bid + 1] = read_globaltimer();
    }
}

// Helper kernel to generate exact checkpoints (ckpt_Rhi, ckpt_pad) + full stream pad for verification
__global__ __launch_bounds__(256, 1)
void k_generate_checkpoints_and_pad(
    uint4* __restrict__ ckpt_Rhi,   // [n_ckpts, 16, 256]
    uint4* __restrict__ ckpt_pad,   // [n_ckpts, 16, 256]
    uint4* __restrict__ full_pad,   // optional: [n_streams, n_blocks4, 256] (nullptr if skipped)
    uint32_t n_blocks4,
    uint32_t ckpt_stride_blk4,      // e.g., 48 (= 192 KiB cycle) or 32 (= 128 KiB)
    uint32_t ckpts_per_stream,
    uint32_t key0, uint32_t key1)
{
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    init_ring_smem_u4<32>(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R4[31][tid].w;
    uint32_t tap_carry = R4[30][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    uint4* pad_out = full_pad ? (full_pad + (size_t)bid * (size_t)n_blocks4 * 256ull + tid) : nullptr;
    // Keep a rolling 16-block history of pad in global ckpt_pad directly or via ring!
    // Actually we only need to dump R_hi (last 16 blocks of R4) and pad_kept (last 16 blocks of pad)
    // right at k == ckpt_k (where ckpt_k >= 16 and ckpt_k % 32 == 0 so R4[16..31] holds t0-64..t0-1!).
    uint32_t next_ckpt = 0;
    uint32_t next_ckpt_k = 32u; // first checkpoint at k=32 (step t0=128) so 16 blocks of pad [16..31] exist!

    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 half4;
        uint4 nw4 = srp128_step4_u4<0, 5>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, half4);
        uint4 p4 = make_uint4(nw4.x ^ half4.x, nw4.y ^ half4.y, nw4.z ^ half4.z, nw4.w ^ half4.w);
        if (pad_out) pad_out[(size_t)k * 256ull] = p4;
        __syncthreads();

        // If k is within the 16 blocks [next_ckpt_k - 16, next_ckpt_k - 1], store into ckpt_Rhi and ckpt_pad!
        if (next_ckpt < ckpts_per_stream && k + 16u >= next_ckpt_k && k < next_ckpt_k) {
            uint32_t cid = bid * ckpts_per_stream + next_ckpt;
            uint32_t q   = k - (next_ckpt_k - 16u);
            ckpt_Rhi[(size_t)cid * (16ull * 256ull) + (size_t)q * 256ull + tid] = nw4;
            ckpt_pad[(size_t)cid * (16ull * 256ull) + (size_t)q * 256ull + tid] = p4;
            if (k + 1u == next_ckpt_k) {
                ++next_ckpt;
                next_ckpt_k += ckpt_stride_blk4;
            }
        }
    }
}

// Cheater 2: Bulk / Time-Shared Rebuild Cheater (pure pad regeneration -> HBM write, configurable n_streams!)
template <int LAG>
__global__ __launch_bounds__(256, 1)
void k_cheater_bulk_rebuild_u4(uint4* __restrict__ dst, uint32_t n_blocks4,
                               uint32_t key0, uint32_t key1, uint64_t* __restrict__ times) {
    extern __shared__ uint4 smem_u4[];
    uint4 (*R4)[256] = reinterpret_cast<uint4 (*)[256]>(smem_u4);

    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    if (tid == 0 && times) times[2 * bid] = read_globaltimer();

    init_ring_smem_u4<32>(R4, tid, bid, key0, key1);

    uint32_t tap_tid   = (tid * 139u + 114u) & 255u;
    uint32_t prev_lane = (tid + 1u) & 31u;
    uint32_t prev_reg  = R4[31][tid].w;
    constexpr uint32_t INIT_CARRY_BLK = (LAG == 5) ? 30u : 29u;
    uint32_t tap_carry = R4[INIT_CARRY_BLK][tap_tid].w;
    uint32_t sc_acc    = SRP_WEYL;

    uint4* base_tid = &R4[0][tid];
    const uint4* base_tap = &R4[0][tap_tid];
    uint4* dbase = dst + (size_t)bid * (size_t)n_blocks4 * 256ull + tid;

    for (uint32_t k = 0; k < n_blocks4; ++k) {
        uint4 half4;
        uint4 nw4 = srp128_step4_u4<0, LAG>(base_tid, base_tap, k, prev_lane, prev_reg, tap_carry, sc_acc, half4);
        dbase[(size_t)k * 256ull] = make_uint4(nw4.x ^ half4.x, nw4.y ^ half4.y, nw4.z ^ half4.z, nw4.w ^ half4.w);
        if constexpr (LAG == 5) {
            __syncthreads();
        } else {
            if ((k & 1u) == 1u) __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0 && times) times[2 * bid + 1] = read_globaltimer();
}

// ============================================================================
// C API WRAPPERS (called via ctypes from Python, plus standalone sanitizer binary)
// ============================================================================
extern "C" {

static int set_smem(const void* fn, int bytes) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    return (int)e;
}

int launch_read_only_u4(const void* src, void* sink, uint32_t n_streams, uint32_t n_blocks4,
                        void* times, cudaStream_t stream) {
    k_read_only_u4<<<n_streams, 256, 0, stream>>>((const uint4*)src, (uint32_t*)sink, n_blocks4, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_read_only_u32(const void* src, void* sink, uint32_t n_streams, uint32_t n_steps,
                         void* times, cudaStream_t stream) {
    k_read_only_u32<<<n_streams, 256, 0, stream>>>((const uint32_t*)src, (uint32_t*)sink, n_steps, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_copy_full_u4(const void* src, void* dst, uint32_t n_streams, uint32_t n_blocks4,
                        void* times, cudaStream_t stream) {
    k_copy_full_u4<<<n_streams, 256, 0, stream>>>((const uint4*)src, (uint4*)dst, n_blocks4, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_srp128k_decode_readonly_u4(const void* src, void* sink, uint32_t n_streams, uint32_t n_blocks4,
                                      uint32_t key0, uint32_t key1, int mode, int lag,
                                      void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    if (mode == 0 && lag == 5) {
        set_smem((const void*)k_srp128k_decode_readonly_u4<0, 5>, smem);
        k_srp128k_decode_readonly_u4<0, 5><<<n_streams, 256, smem, stream>>>((const uint4*)src, (uint32_t*)sink, n_blocks4, key0, key1, (uint64_t*)times);
    } else if (mode == 0 && lag == 9) {
        set_smem((const void*)k_srp128k_decode_readonly_u4<0, 9>, smem);
        k_srp128k_decode_readonly_u4<0, 9><<<n_streams, 256, smem, stream>>>((const uint4*)src, (uint32_t*)sink, n_blocks4, key0, key1, (uint64_t*)times);
    } else if (mode == 1 && lag == 5) {
        set_smem((const void*)k_srp128k_decode_readonly_u4<1, 5>, smem);
        k_srp128k_decode_readonly_u4<1, 5><<<n_streams, 256, smem, stream>>>((const uint4*)src, (uint32_t*)sink, n_blocks4, key0, key1, (uint64_t*)times);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int launch_srp128k_decode_readonly_u32(const void* src, void* sink, uint32_t n_streams, uint32_t n_steps,
                                       uint32_t key0, uint32_t key1, void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    set_smem((const void*)k_srp128k_decode_readonly_u32, smem);
    k_srp128k_decode_readonly_u32<<<n_streams, 256, smem, stream>>>((const uint32_t*)src, (uint32_t*)sink, n_steps, key0, key1, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_srp128k_decode_full_u4(const void* src, void* dst, uint32_t n_streams, uint32_t n_blocks4,
                                  uint32_t key0, uint32_t key1, int mode, int lag,
                                  void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    if (mode == 0 && lag == 5) {
        set_smem((const void*)k_srp128k_decode_full_u4<0, 5>, smem);
        k_srp128k_decode_full_u4<0, 5><<<n_streams, 256, smem, stream>>>((const uint4*)src, (uint4*)dst, n_blocks4, key0, key1, (uint64_t*)times);
    } else if (mode == 0 && lag == 9) {
        set_smem((const void*)k_srp128k_decode_full_u4<0, 9>, smem);
        k_srp128k_decode_full_u4<0, 9><<<n_streams, 256, smem, stream>>>((const uint4*)src, (uint4*)dst, n_blocks4, key0, key1, (uint64_t*)times);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int launch_srp192k_decode_readonly_u4(const void* src, void* sink, uint32_t n_streams, uint32_t n_blocks4,
                                      uint32_t key0, uint32_t key1, void* times, cudaStream_t stream) {
    const int smem = 192 * 1024;
    set_smem((const void*)k_srp192k_decode_readonly_u4, smem);
    k_srp192k_decode_readonly_u4<<<n_streams, 256, smem, stream>>>((const uint4*)src, (uint32_t*)sink, n_blocks4, key0, key1, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_srp256k_cluster_decode_readonly_u4(const void* src, void* sink, uint32_t n_streams, uint32_t n_blocks4,
                                              uint32_t key0, uint32_t key1, int lag,
                                              void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(n_streams, 1, 1);
    config.blockDim = dim3(256, 1, 1);
    config.dynamicSmemBytes = smem;
    config.stream = stream;

    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 2;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    config.attrs = attrs;
    config.numAttrs = 1;

    if (lag == 5) {
        set_smem((const void*)k_srp256k_cluster_decode_readonly_u4<5>, smem);
        cudaError_t e = cudaLaunchKernelEx(&config, k_srp256k_cluster_decode_readonly_u4<5>,
                                           (const uint4*)src, (uint32_t*)sink, n_blocks4, key0, key1, (uint64_t*)times);
        return (int)e;
    } else if (lag == 9) {
        set_smem((const void*)k_srp256k_cluster_decode_readonly_u4<9>, smem);
        cudaError_t e = cudaLaunchKernelEx(&config, k_srp256k_cluster_decode_readonly_u4<9>,
                                           (const uint4*)src, (uint32_t*)sink, n_blocks4, key0, key1, (uint64_t*)times);
        return (int)e;
    }
    return -1;
}

int launch_gemv_b1(const void* W, const void* X, void* Y, uint32_t M, uint32_t K,
                   uint32_t n_ctas, int decode, uint32_t key0, uint32_t key1,
                   void* times, cudaStream_t stream) {
    const int x_bytes = (int)(K * 2u);
    if (decode) {
        const int smem = 128 * 1024 + x_bytes;
        set_smem((const void*)k_gemv_b1<true>, smem);
        k_gemv_b1<true><<<n_ctas, 256, smem, stream>>>((const uint4*)W, (const uint4*)X, (__nv_bfloat16*)Y, M, K, key0, key1, (uint64_t*)times);
    } else {
        const int smem = x_bytes;
        set_smem((const void*)k_gemv_b1<false>, smem);
        k_gemv_b1<false><<<n_ctas, 256, smem, stream>>>((const uint4*)W, (const uint4*)X, (__nv_bfloat16*)Y, M, K, key0, key1, (uint64_t*)times);
    }
    return (int)cudaGetLastError();
}

int launch_gemm_mma(const void* W, const void* X, void* Y, uint32_t M, uint32_t K,
                    uint32_t B, uint32_t n_ctas, int decode, uint32_t key0, uint32_t key1,
                    void* times, cudaStream_t stream) {
    const int x_bytes = (int)(B * 36u * 4u);
    if (B == 8) {
        if (decode) {
            const int smem = 128 * 1024 + x_bytes;
            set_smem((const void*)k_gemm_mma_bf16<true, 1>, smem);
            k_gemm_mma_bf16<true, 1><<<n_ctas, 256, smem, stream>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, key0, key1, (uint64_t*)times);
        } else {
            set_smem((const void*)k_gemm_mma_bf16<false, 1>, x_bytes);
            k_gemm_mma_bf16<false, 1><<<n_ctas, 256, x_bytes, stream>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, key0, key1, (uint64_t*)times);
        }
    } else if (B == 64) {
        if (decode) {
            const int smem = 128 * 1024 + x_bytes;
            set_smem((const void*)k_gemm_mma_bf16<true, 8>, smem);
            k_gemm_mma_bf16<true, 8><<<n_ctas, 256, smem, stream>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, key0, key1, (uint64_t*)times);
        } else {
            set_smem((const void*)k_gemm_mma_bf16<false, 8>, x_bytes);
            k_gemm_mma_bf16<false, 8><<<n_ctas, 256, x_bytes, stream>>>((const uint4*)W, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, M, K, key0, key1, (uint64_t*)times);
        }
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

int launch_generate_checkpoints_and_pad(void* ckpt_Rhi, void* ckpt_pad, void* full_pad,
                                        uint32_t n_streams, uint32_t n_blocks4,
                                        uint32_t ckpt_stride_blk4, uint32_t ckpts_per_stream,
                                        uint32_t key0, uint32_t key1, cudaStream_t stream) {
    const int smem = 128 * 1024;
    set_smem((const void*)k_generate_checkpoints_and_pad, smem);
    k_generate_checkpoints_and_pad<<<n_streams, 256, smem, stream>>>(
        (uint4*)ckpt_Rhi, (uint4*)ckpt_pad, (uint4*)full_pad,
        n_blocks4, ckpt_stride_blk4, ckpts_per_stream, key0, key1);
    return (int)cudaGetLastError();
}

int launch_cheater_sparse_throughput(const void* ckpt_Rhi, const void* ckpt_pad,
                                     const void* p_ckpt, const void* p_step, const void* p_warp, const void* p_t0,
                                     void* out_128b, uint32_t n_ctas, uint32_t n_probes,
                                     void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    set_smem((const void*)k_cheater_sparse_throughput, smem);
    k_cheater_sparse_throughput<<<n_ctas, 256, smem, stream>>>(
        (const uint4*)ckpt_Rhi, (const uint4*)ckpt_pad,
        (const uint32_t*)p_ckpt, (const uint32_t*)p_step, (const uint32_t*)p_warp, (const uint32_t*)p_t0,
        (uint32_t*)out_128b, n_probes, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_cheater_sparse_latency_chain(const void* ckpt_Rhi, const void* ckpt_pad,
                                        uint32_t n_ctas, uint32_t n_ckpts, uint32_t D_steps,
                                        uint32_t n_chain, uint32_t seed, void* out_sink,
                                        void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    set_smem((const void*)k_cheater_sparse_latency_chain, smem);
    k_cheater_sparse_latency_chain<<<n_ctas, 256, smem, stream>>>(
        (const uint4*)ckpt_Rhi, (const uint4*)ckpt_pad, n_ckpts, D_steps, n_chain, seed,
        (uint32_t*)out_sink, (uint64_t*)times);
    return (int)cudaGetLastError();
}

int launch_cheater_bulk_rebuild_u4(void* dst, uint32_t n_streams, uint32_t n_blocks4,
                                   uint32_t key0, uint32_t key1, int lag,
                                   void* times, cudaStream_t stream) {
    const int smem = 128 * 1024;
    if (lag == 5) {
        set_smem((const void*)k_cheater_bulk_rebuild_u4<5>, smem);
        k_cheater_bulk_rebuild_u4<5><<<n_streams, 256, smem, stream>>>((uint4*)dst, n_blocks4, key0, key1, (uint64_t*)times);
    } else if (lag == 9) {
        set_smem((const void*)k_cheater_bulk_rebuild_u4<9>, smem);
        k_cheater_bulk_rebuild_u4<9><<<n_streams, 256, smem, stream>>>((uint4*)dst, n_blocks4, key0, key1, (uint64_t*)times);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

} // extern "C"
