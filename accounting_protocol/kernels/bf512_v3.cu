// bf512_v3.cu — Standalone bf512 incompressible deterministic filler GPU kernels (zero V2 imports).
//
// Produces bit-for-bit identical bytes to the verified bf512 butterfly construction (L=9, T=512 cells x 64 B = 32 KiB/block):
//   - Linear fill (`bf512_fill_linear`): contiguous pad region in 32-KiB blocks.
//   - KV slot fill/reset (`bf512_fill_kv`): layer-major [L, nslots, slot_bytes] KV pool, per-slot resets.
#include <cuda_runtime.h>
#include <stdint.h>

typedef unsigned long long u64;
typedef unsigned int u32;

__constant__ u32 BF_IV[8] = {
  0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
  0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static constexpr u32 BF_FLAGS = (1u << 0) | (1u << 1) | (1u << 3) | (1u << 4); // START|END|ROOT|KEYED
static constexpr u32 BF_L = 9u;
static constexpr u32 BF_T = 1u << BF_L; // 512 cells * 64 B = 32 KiB per block

struct Seed { u32 k[8]; u32 one; };
using Cell = u32[16];

__device__ __forceinline__ u32 bf_rotr32(u32 x, u32 n) { return (x >> n) | (x << (32u - n)); }

// Hopper dual-pipe offload: route s[a] additions through the disjoint IMAD pipe (mad.lo.u32 with uniform 1u)
// while keeping s[c] additions and XOR/SHF on the INT32 ALU pipe. Bit-identical to s[a] + s[b] + x.
__device__ __forceinline__ u32 bf_fma_add2(u32 a, u32 b, u32 one) {
  u32 r;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(one), "r"(b));
  return r;
}

__device__ __forceinline__ void bf_g(u32* s, int a, int b, int c, int d, u32 x, u32 y, u32 one) {
  s[a] = bf_fma_add2(bf_fma_add2(s[a], s[b], one), x, one); s[d] = bf_rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];                                       s[b] = bf_rotr32(s[b] ^ s[c], 12);
  s[a] = bf_fma_add2(bf_fma_add2(s[a], s[b], one), y, one); s[d] = bf_rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];                                       s[b] = bf_rotr32(s[b] ^ s[c], 7);
}

__device__ __forceinline__ void bf_round(u32* s, const u32* m, u32 one) {
  bf_g(s, 0, 4,  8, 12, m[0],  m[1],  one); bf_g(s, 1, 5,  9, 13, m[2],  m[3],  one);
  bf_g(s, 2, 6, 10, 14, m[4],  m[5],  one); bf_g(s, 3, 7, 11, 15, m[6],  m[7],  one);
  bf_g(s, 0, 5, 10, 15, m[8],  m[9],  one); bf_g(s, 1, 6, 11, 12, m[10], m[11], one);
  bf_g(s, 2, 7,  8, 13, m[12], m[13], one); bf_g(s, 3, 4,  9, 14, m[14], m[15], one);
}

__device__ __forceinline__ void bf_permute(u32* m) {
  u32 t[16];
  t[0]=m[2];  t[1]=m[6];  t[2]=m[3];   t[3]=m[10];
  t[4]=m[7];  t[5]=m[0];  t[6]=m[4];   t[7]=m[13];
  t[8]=m[1];  t[9]=m[11]; t[10]=m[12]; t[11]=m[5];
  t[12]=m[9]; t[13]=m[14];t[14]=m[15]; t[15]=m[8];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = t[i];
}

__device__ __forceinline__ void bf_compress16(const u32 block[16], const Seed& key, u64 counter, u32 block_len, u32 out[16]) {
  u32 s[16];
  #pragma unroll
  for (int i = 0; i < 8; i++) s[i] = key.k[i];
  s[8]  = BF_IV[0]; s[9]  = BF_IV[1]; s[10] = BF_IV[2]; s[11] = BF_IV[3];
  s[12] = (u32)counter; s[13] = (u32)(counter >> 32); s[14] = block_len; s[15] = BF_FLAGS;
  u32 m[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) m[i] = block[i];
  bf_round(s, m, key.one);
  #pragma unroll
  for (int r = 1; r < 7; r++) { bf_permute(m); bf_round(s, m, key.one); }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    out[i]     = s[i] ^ s[i + 8];
    out[i + 8] = s[i + 8] ^ key.k[i];
  }
}

__device__ __forceinline__ void bf_exchange(Cell& x, u32 d, u32 (*buf)[BF_T]) {
  const u32 j = threadIdx.x;
  if (d < 32u) {
    const bool hi = (j & d) != 0u;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
      const u32 y = __shfl_xor_sync(0xffffffffu, hi ? x[w] : x[w + 8], d);
      if (hi) x[w] = y;
      else x[w + 8] = y;
    }
  } else {
    const bool hi = (j & d) != 0u;
    #pragma unroll
    for (int w = 0; w < 8; w++) buf[w][j] = hi ? x[w] : x[w + 8];
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; w++) {
      const u32 y = buf[w][j ^ d];
      if (hi) x[w] = y;
      else x[w + 8] = y;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void bf_compute_block(Cell& x, const Seed& key, u32 cell0, u32 (*buf)[BF_T]) {
  const u32 id = cell0 + threadIdx.x;
  u32 m[16] = {id, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  bf_compress16(m, key, 0ull, 4u, x);
  #pragma unroll 1
  for (u32 s = 0u; s < BF_L; s++) {
    bf_exchange(x, 1u << s, buf);
    bf_compress16(x, key, ((u64)(s + 1u) << 32) | (u64)id, 64u, x);
  }
}

__device__ __forceinline__ void bf_put(uint4* p, const Cell& x) {
  #pragma unroll
  for (int j = 0; j < 4; j++)
    p[j] = make_uint4(x[4 * j], x[4 * j + 1], x[4 * j + 2], x[4 * j + 3]);
}

__global__ void __launch_bounds__(BF_T, 3) bf512_linear_kernel(uint4* __restrict__ out, u32 first_block, Seed key) {
  __shared__ u32 buf[8][BF_T];
  Cell x;
  const u32 b = first_block + blockIdx.x;
  bf_compute_block(x, key, b * BF_T, buf);
  bf_put(out + ((u64)b * BF_T + threadIdx.x) * 4ull, x);
}

__global__ void __launch_bounds__(BF_T, 3) bf512_kv_slots_kernel(
    uint4* __restrict__ out,
    const u32* __restrict__ slot_ids,
    u32 nslots,
    u32 cells_per_layer,
    u32 blocks_per_slot,
    Seed key)
{
  __shared__ u32 buf[8][BF_T];
  const u32 slot_idx = blockIdx.x / blocks_per_slot;
  const u32 blk_in_slot = blockIdx.x - slot_idx * blocks_per_slot;
  const u32 cells_per_slot = blocks_per_slot * BF_T;
  const u32 s = slot_ids[slot_idx];
  const u32 cell0 = s * cells_per_slot + blk_in_slot * BF_T;
  Cell x;
  bf_compute_block(x, key, cell0, buf);
  const u32 local_cell = blk_in_slot * BF_T + threadIdx.x;
  const u32 layer = local_cell / cells_per_layer;
  const u32 cell_in_layer = local_cell - layer * cells_per_layer;
  const u64 phys_cell = ((u64)layer * nslots + (u64)s) * cells_per_layer + cell_in_layer;
  bf_put(out + phys_cell * 4ull, x);
}

extern "C" {

int launch_bf512_linear(uint4* out, u32 first_block, u32 nblocks, const u32* key_words, cudaStream_t stream) {
  if (nblocks == 0u) return 0;
  Seed key;
  for (int i = 0; i < 8; i++) key.k[i] = key_words[i];
  key.one = 1u;
  bf512_linear_kernel<<<nblocks, BF_T, 0, stream>>>(out, first_block, key);
  return (int)cudaGetLastError();
}

int launch_bf512_kv_slots(
    uint4* out, const u32* slot_ids, u32 n_selected, u32 nslots,
    u32 L, u32 slot_bytes, const u32* key_words, cudaStream_t stream)
{
  if (n_selected == 0u) return 0;
  if ((slot_bytes & 63u) != 0u) return -1;
  const u32 cells_per_layer = slot_bytes >> 6;
  const u32 total_cells = L * cells_per_layer;
  if ((total_cells % BF_T) != 0u) return -2;
  const u32 blocks_per_slot = total_cells / BF_T;
  Seed key;
  for (int i = 0; i < 8; i++) key.k[i] = key_words[i];
  key.one = 1u;
  bf512_kv_slots_kernel<<<n_selected * blocks_per_slot, BF_T, 0, stream>>>(
      out, slot_ids, nslots, cells_per_layer, blocks_per_slot, key);
  return (int)cudaGetLastError();
}

} // extern "C"
