// Same address universe as the read controls. No host routing between rounds.
// Inspired by PoE_experiments/lane_chain mode 15. Two distinct state words:
// consume the raw input even when a change is rounded out by the tensor core.
#include "read.cu"

__device__ __forceinline__ u32 pair16(u32 v) {
    // s eeee mmm -> (-1)^s * (1+m/8) * 2^(e-7). No zeros, NaNs, infinities.
    const u32 p = __byte_perm(v, 0, 0x1404);
    return (p & 0x80008000) | (((p & 0x7f007f00) >> 1) + 0x20002000);
}

__device__ __forceinline__ void project(float (&c)[4], u32 lo, u32 hi, uint2 k) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(pair16(lo)), "r"(pair16(lo>>16)), "r"(pair16(hi)),
                   "r"(pair16(hi>>16)), "r"(k.x), "r"(k.y));
}

__device__ __forceinline__ u64 nh(uint4 v, uint4 k, u32 a, u32 b) {
    return u64(v.x + (k.x ^ a)) * (v.y + (k.y ^ b))
         + u64(v.z + (k.z ^ a)) * (v.w + (k.w ^ b));
}

__device__ __forceinline__ u64 sum_warp(u64 s) {
    // Each 27-bit digit from all 32 threads fits in one unsigned word.
    u32 a = __reduce_add_sync(0xffffffff, u32(s)&0x7ffffffu);
    u32 b = __reduce_add_sync(0xffffffff, u32(s>>27)&0x7ffffffu);
    u32 c = __reduce_add_sync(0xffffffff, u32(s>>54));
    return u64(a) + (u64(b)<<27) + (u64(c)<<54);
}

__device__ __forceinline__ uint4 coeff(u64 key, u32 i) {
    const u64 p = scramble(key + (2*i+1)*GOLD);
    const u64 q = scramble(key + (2*i+2)*GOLD);
    return make_uint4(p, p>>32, q, q>>32);
}

template<Pattern P, int W, bool TRACE, bool USE_RAW=true>
__global__ void answer(const __grid_constant__ Input a, uint4 *out, u32 *trace, u32 *fp) {
    static_assert(USE_RAW || P == BULK, "the projection control is bulk only");
    const u32 lane = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const u32 t = threadIdx.x % 32, k = threadIdx.x;
    __shared__ uint2 B[W*16];
    __shared__ uint4 keys[W*8];
    if (k < W*16) {
        u64 b = scramble(a.key[1] + (k+1)*GOLD);
        b = (b & 0x83ff83ff83ff83ffULL) | 0x3800380038003800ULL;
        B[k] = make_uint2(b, b>>32);
    }
    if constexpr (USE_RAW) {
        if (k < W*8) keys[k] = coeff(a.key[2], k);
    }
    __syncthreads();
    if (lane >= a.lanes) return;
    const uint4 fold = coeff(a.key[3], t);
    u64 raw = scramble(a.key[0] + lane * DELTA);
    u64 f = scramble(a.key[3] + lane * GOLD);
    u64 x = raw;
    Bag bag;
    if constexpr (P == COVER) bag.init(lane, a.slots, a.lanes);
    if constexpr (P == LAYERS) bag.init(lane, a.slots/2, a.lanes);
    if constexpr (P == PAGES) bag.init(lane, a.slots/4, a.lanes);
    const u32 end = (P == BULK ? a.slots * 36 * (32/W) : a.steps);
    #pragma unroll 1
    for (u32 r = 0; (P == BULK ? r*a.lanes+lane : r) < end; ++r) {
        uint4 data[W/4];
        u32 chosen = 0;
        if constexpr (P == COVER || P == LAYERS || P == PAGES) chosen = bag.draw<P>(a,lane,x,r);
        fetch<P,W,TRACE>(a,lane,r,x,data,trace,chosen);
        float c[4] = {0,0,0,0};
        u64 z = 0;
        #pragma unroll
        for (int j = 0; j < W/4; ++j) {
            uint4 v = data[j];
            if constexpr (USE_RAW) z += nh(v, keys[32*j+t], u32(raw), u32(raw>>32));
            project(c,v.x,v.y,B[64*j+t]);
            project(c,v.z,v.w,B[64*j+32+t]);
        }
        uint4 bits = make_uint4(__float_as_uint(c[0]),__float_as_uint(c[1]),
                                __float_as_uint(c[2]),__float_as_uint(c[3]));
        if constexpr (TRACE) {
            if (fp != nullptr) {
                u64 id = P == BULK ? u64(r)*a.lanes+lane : u64(lane)*a.steps+r;
                reinterpret_cast<uint4*>(fp)[id*32+t] = bits;
            }
        }
        u64 y = nh(bits, fold, u32(f), u32(f>>32));
        if constexpr (USE_RAW) raw = scramble(raw + sum_warp(z) + (r+1)*STEP);
        f = scramble(f + sum_warp(y) + (r+1)*DELTA);
        x = scramble(raw + ((f << 23) | (f >> 41)));
    }
    if (!t) out[lane] = make_uint4(USE_RAW ? raw : 0, USE_RAW ? raw>>32 : 0, f, f>>32);
}

// Diagnostic only. Match all tensor operations and the normal 16-byte record
// format, zeroing each lane's raw-byte word. No protocol recipe selects this.
extern "C" const char *kv_projection_control(const Input *a, int pattern, int width, uint4 *out,
                                              cudaStream_t stream) {
    if (pattern != BULK || width != 16 || a->steps) return "bulk control only";
    answer<BULK,16,false,false><<<(a->lanes+7)/8,256,0,stream>>>(*a,out,nullptr,nullptr);
    auto e = cudaGetLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

template<bool Trace>
const char *launch(const Input *a, int pattern, int width, uint4 *out, cudaStream_t stream,
                   u32 *trace, u32 *fp) {
    const u32 grid = (a->lanes+7)/8;
    #define FIRE(p,w) answer<p,w,Trace><<<grid,256,0,stream>>>(*a,out,trace,fp)
    if (pattern == BULK) { FIRE(BULK,16); }
    else if (pattern == COVER) { FIRE(COVER,8); }
    else if (pattern == LAYERS && width == 8) { FIRE(LAYERS,8); }
    else if (pattern == LAYERS) { FIRE(LAYERS,16); }
    else if (pattern == PAGES) { FIRE(PAGES,16); }
    else if (pattern == SCATTER && width == 8) { FIRE(SCATTER,8); }
    else if (pattern == SCATTER) { FIRE(SCATTER,16); }
    else if (width == 8) { FIRE(CHUNK,8); }
    else { FIRE(CHUNK,16); }
    #undef FIRE
    auto e = cudaGetLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

extern "C" const char *kv_answer(const Input *a, int pattern, int width, uint4 *out,
                                  cudaStream_t stream) {
    return launch<false>(a,pattern,width,out,stream,nullptr,nullptr);
}

extern "C" const char *kv_trace(const Input *a, int pattern, int width, uint4 *out,
                                 cudaStream_t stream, u32 *trace, u32 *fp) {
    return launch<true>(a,pattern,width,out,stream,trace,fp);
}
