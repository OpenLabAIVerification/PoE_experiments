// Read-only controls for the KV challenges. One lane is one warp.
// The sink both forces every load and supplies a dependency in the sparse modes.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

using u32 = uint32_t;
using u64 = uint64_t;
struct Input {
    const unsigned char *base[36];
    u64 key[4];
    u32 slots, lanes, steps, contiguous;
};

constexpr u64 GOLD = 0x9e3779b97f4a7c15ULL;
constexpr u64 DELTA = 0xd6e8feb86659fd93ULL;
constexpr u64 STEP = 0xa0761d6478bd642fULL;

// SplitMix64 output permutation. Used for address arithmetic, never as a commitment.
__device__ __forceinline__ u64 scramble(u64 x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

enum Pattern { BULK, SCATTER, CHUNK, COVER, LAYERS, PAGES };

// Each lane owns the slots congruent to its ID modulo the lane count.
// One private Fisher-Yates bag per warp, held as five registers per thread.
// A sample chooses an as-yet-unseen slot and one canonical chunk within it.
struct Bag {
    u32 count, left;
    u32 reg[5];
    __device__ void init(u32 lane, u32 slots, u32 lanes) {
        count = (slots - 1 - lane) / lanes + 1;
        left = 0;
        #pragma unroll
        for (u32 j=0; j<5; ++j) reg[j]=0;
    }
    __device__ __forceinline__ u32 at(u32 i) {
        u32 v = reg[0];
        #pragma unroll
        for (u32 j=1; j<5; ++j) if (i/32 == j) v = reg[j];
        return __shfl_sync(0xffffffff, v, i%32);
    }
    template<Pattern P>
    __device__ __forceinline__ u32 draw(const Input &a, u32 lane, u64 x, u32 r) {
        u32 t = threadIdx.x % 32;
        if (!left) {
            #pragma unroll
            for (u32 j=0; j<5; ++j) reg[j] = j*32+t;
            left = count;
        }
        u32 pick = __umul64hi(scramble(x+GOLD), left);
        u32 slot = lane + a.lanes * at(pick);
        u32 swap = at(--left);
        #pragma unroll
        for (u32 j=0; j<5; ++j) if (pick == j*32+t) reg[j] = swap;
        if constexpr (P == LAYERS) {
            // Here slot denotes a pair. Shift the order of its nine groups
            // using the seed. A sweep covers four layers of each member.
            u32 shift = __umul64hi(scramble(a.key[0] + (slot+1)*STEP), 9);
            return slot*9 + ((r/count + shift) % 9);
        }
        if constexpr (P == PAGES) {
            // Four groups per physical page. Independently shifted slot
            // order within each group. One common layer shift per page.
            u32 cycle = (r/count)%9;
            u32 rotation = __umul64hi(scramble(a.key[0] + (slot/4+1)*STEP),36);
            u32 layer = (rotation + (slot%4)*9 + cycle) % 36;
            u32 offset = scramble(a.key[1] + (slot+1)*DELTA) >> 62;
            return layer*a.slots + slot*4 + (offset+cycle)%4;
        }
        u32 unit = __umul64hi(scramble(x+2*GOLD), 144);
        return ((unit/4)*a.slots+slot)*4 + unit%4;
    }
};

__device__ __forceinline__ uint4 load16(const unsigned char *p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
                 : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
    return v;
}

// All shapes read native FLASH_ATTN [layer,slot,head,K/V,dim] storage.
// A canonical 1 KiB BLAKE3 chunk joins four heads of K only or V only.
// The launch host validates disjoint extents, strides and 32-bit coordinate bounds.
template<Pattern P, int W, bool TRACE>
__device__ __forceinline__ void fetch(const Input &a, u32 lane, u32 r, u64 x,
                                      uint4 (&data)[W/4], u32 *trace, u32 chosen) {
    const u32 t = threadIdx.x & 31;
    const u32 g = t / 8;
    const u32 u = t % 8;
    if constexpr (P == BULK) {
        const u32 tile = r * a.lanes + lane;
        const u32 per_layer = a.slots * (32 / W);
        const u32 layer = tile / per_layer;
        const u64 pos = u64(tile - layer * per_layer) * (W * 128);
        const auto *p = a.base[layer] + pos + 16 * t;
        #pragma unroll
        for (int j = 0; j < W/4; ++j) data[j] = load16(p + 512 * j);
    } else if constexpr (P == LAYERS) {
        #pragma unroll
        for (u32 j=0; j<W/4; ++j) {
            const u32 b = 4*j + g;
            const u32 slot = (chosen/9)*2 + b/(W/2);
            const u32 layer = (chosen%9)*4 + (b/(W/8))%4;
            const u32 fresh = scramble(x+(b+2)*GOLD) >> 59;
            // W=16 samples K and V separately. W=8 draws from the full layer.
            const u32 inner = W == 16 ? ((fresh & 29) | ((b%2)<<1)) : fresh;
            const u32 sector = (layer*a.slots+slot)*32 + inner;
            const u32 base = a.contiguous ? 0 : layer;
            const u32 offset = a.contiguous ? sector : slot*32 + inner;
            data[j] = load16(a.base[base] + u64(offset)*128 + 16*u);
            if constexpr (TRACE) {
                if (u == 0) trace[(u64(lane)*a.steps + r)*W + b] = sector;
            }
        }
    } else {
        constexpr u32 unit = P == SCATTER ? 32 : 4;
        const u32 count = a.slots * unit;
        #pragma unroll
        for (u32 j = 0; j < W/4; ++j) {
            const u32 b = 4*j + g;
            const u32 draw = P == CHUNK ? b / 8 : b;
            const u32 i = P == PAGES ?
                chosen*4 + 2*(b/8) + (scramble(x+(2+b/8)*GOLD)>>63) :
                P == COVER ? chosen :
                __umul64hi(scramble(x + (draw+1)*GOLD), u64(count)*36);
            const u32 layer = a.contiguous ? 0 : i / count;
            const u32 inner = i - layer * count;
            u32 sector;
            if constexpr (P != SCATTER) {
                sector = (inner/4)*32 + (inner%2)*16 + ((inner/2)%2)*2
                    + ((b%8)/2)*4 + b%2;
            } else {
                sector = inner;
            }
            data[j] = load16(a.base[layer] + u64(sector)*128 + 16*u);
            if constexpr (TRACE) {
                if (u == 0) trace[(u64(lane)*a.steps + r)*W + b] =
                    layer * (a.slots*32) + sector;
            }
        }
    }
}

template<Pattern P, int W>
__global__ void reads(const __grid_constant__ Input a, uint4 *out) {
    const u32 lane = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (lane >= a.lanes) return;
    const u64 init = a.key[0] + lane * DELTA;
    u64 x = scramble(init);
    Bag bag;
    if constexpr (P == COVER) bag.init(lane, a.slots, a.lanes);
    if constexpr (P == LAYERS) bag.init(lane, a.slots/2, a.lanes);
    if constexpr (P == PAGES) bag.init(lane, a.slots/4, a.lanes);
    uint4 acc = {};
    const u32 end = (P == BULK ? a.slots * 36 * (32/W) : a.steps);
    #pragma unroll 1
    for (u32 r = 0; (P == BULK ? r*a.lanes+lane : r) < end; ++r) {
        uint4 data[W/4];
        u32 chosen = 0;
        if constexpr (P == COVER || P == LAYERS || P == PAGES) chosen = bag.draw<P>(a,lane,x,r);
        fetch<P,W,false>(a,lane,r,x,data,nullptr,chosen);
        #pragma unroll
        for (int i=0; i<W/4; ++i) {
            acc.x ^= data[i].x; acc.y ^= data[i].y;
            acc.z ^= data[i].z; acc.w ^= data[i].w;
        }
        if constexpr (P != BULK) {
            u32 s = __reduce_add_sync(0xffffffff, (acc.x ^ acc.y) + (acc.z ^ acc.w));
            x = scramble(init + (r+1)*STEP + s);
        }
    }
    u32 lo = __reduce_xor_sync(0xffffffff, acc.x ^ acc.y);
    u32 hi = __reduce_xor_sync(0xffffffff, acc.z ^ acc.w);
    if ((threadIdx.x & 31) == 0) out[lane] = make_uint4(lo,hi,u32(x),u32(x>>32));
}

#define DISPATCH(f, ...) \
    if (pattern == BULK) { f<BULK,16><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (pattern == COVER) { f<COVER,8><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (pattern == LAYERS && width == 8) { f<LAYERS,8><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (pattern == LAYERS) { f<LAYERS,16><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (pattern == PAGES) { f<PAGES,16><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (pattern == SCATTER && width == 8) { f<SCATTER,8><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (pattern == SCATTER) { f<SCATTER,16><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else if (width == 8) { f<CHUNK,8><<<grid,256,0,stream>>>(__VA_ARGS__); } \
    else { f<CHUNK,16><<<grid,256,0,stream>>>(__VA_ARGS__); }

extern "C" const char *kv_read(const Input *a, int pattern, int width, uint4 *out,
                                cudaStream_t stream) {
    const u32 grid = (a->lanes+7)/8;
    DISPATCH(reads,*a,out)
    auto e = cudaGetLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
