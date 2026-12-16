// Whole-image challenge. The 4B implementation supplies byte conversion,
// the FP16 MMA instruction, both folds, scramble, and load16. The address
// universe, scheduling, inline state commitments and row digests are new.
#include "kvproof/challenges/answer.cu"
#include "kvproof/kvhash_core.h"

using Byte = unsigned char;
struct Image {
    const Byte *direct;                // contiguous VMM control, optional
    const Byte *const *pages;          // 256 KiB pages then 256 B norm fragments
    u64 key[4];                        // seed derived from witness inputs
    u32 seal[8];                       // keyed BLAKE3, includes the secret
    u32 sectors, large, lanes, steps, slices, stride;
    u32 *queue;
    uint4 *records;
    u32 *tmp, *digest;
    u32 *trace;
};

template<bool DIRECT>
__device__ __forceinline__ const Byte *address(const Image &a, u32 sector) {
    if constexpr (DIRECT) return a.direct+128ull*sector;
    const u32 page = sector < a.large ? sector>>11 : (a.large>>11)+((sector-a.large)>>1);
    const u32 slot = sector & (sector < a.large ? 2047u : 1u);
    return a.pages[page]+128*slot;
}

// Logical lane determines the slice. The hardware group only determines who
// tries to claim that lane first. All claims use atomics. No device ID is
// mixed into any output. Based on the scheduling idea in PoE lane_chain.
__device__ __forceinline__ u32 claim(const Image &a, u32 thread) {
    u32 sm, count;
    asm("mov.u32 %0, %%smid;" : "=r"(sm));
    asm("mov.u32 %0, %%nsmid;" : "=r"(count));
    u32 lane=a.lanes;
    if (!thread) {
        u32 start=sm*a.slices/count;
        for (u32 j=0;j<a.slices;++j) {
            u32 sl=(start+j)%a.slices;
            u32 i=atomicAdd(a.queue+sl,1u);
            if (i<a.lanes/a.slices) { lane=i*a.slices+sl; break; }
        }
    }
    return __shfl_sync(0xffffffff,lane,0);
}

// Pattern 0 is sequential bulk. Pattern 1 reads 16 independent 128 B sectors
// per round. Pattern 2 reads one complete 1024 B BLAKE3 chunk per round.
template<int P, bool READ, bool DIRECT>
__global__ void lanes32(const __grid_constant__ Image a) {
    constexpr u32 W = P==2 ? 8 : 16;
    constexpr u32 sectors_per_draw = P==2 ? 8 : 1;
    const u32 k=threadIdx.x, t=k&31;
    const u32 worker=(blockIdx.x*blockDim.x+k)>>5;
    __shared__ uint2 matrix[W*16];
    __shared__ uint4 coeffs[W*8];
    if constexpr (!READ) {
        if (k<W*16) {
            u64 b=scramble(a.key[1]+(k+1)*GOLD);
            b=(b & 0x83ff83ff83ff83ffULL)|0x3800380038003800ULL;
            matrix[k]=make_uint2(b,b>>32);
        }
        if (k<W*8) coeffs[k]=coeff(a.key[2],k);
        __syncthreads();
    }
    const u32 lane=a.queue ? claim(a,t) : worker;
    if (lane>=a.lanes) return;
    const u32 g=lane%a.slices;
    const u32 units=a.sectors/sectors_per_draw;
    // Floor endpoints assign the remainder, so no tail is excluded.
    const u32 begin=u64(units)*g/a.slices;
    const u32 count=u64(units)*(g+1)/a.slices-begin;
    const u64 init=a.key[0]+lane*DELTA;
    u64 raw=scramble(init), f=scramble(a.key[3]+lane*GOLD), x=raw;
    const uint4 final_key=coeff(a.key[3],t);
    uint4 acc={};
    const u32 end=P==0 ? (a.sectors/W+a.lanes-1-lane)/a.lanes : a.steps;
    #pragma unroll 1
    for (u32 r=0;r<end;++r) {
        // Each candidate address computed once and distributed by shuffles.
        u32 index=0;
        if constexpr (P!=0) index=begin+__umul64hi(scramble(x+(t+1)*GOLD),u64(count));
        uint4 data[W/4];
        #pragma unroll
        for (u32 j=0;j<W/4;++j) {
            u32 b=4*j+(t>>3);
            u32 sector;
            if constexpr(P==0) sector=(r*a.lanes+lane)*W+b;
            if constexpr(P==1) sector=__shfl_sync(0xffffffff,index,b);
            if constexpr(P==2) sector=__shfl_sync(0xffffffff,index,0)*8+b;
            data[j]=load16(address<DIRECT>(a,sector)+(t&7)*16);
            if (a.trace && !(t&7)) {
                u64 id=P==0 ? u64(r)*a.lanes+lane : u64(lane)*a.steps+r;
                a.trace[id*W+b]=sector;
            }
        }
        if constexpr (READ) {
            #pragma unroll
            for (u32 j=0;j<W/4;++j) {
                acc.x^=data[j].x; acc.y^=data[j].y;
                acc.z^=data[j].z; acc.w^=data[j].w;
            }
            if constexpr(P!=0) {
                u32 s=__reduce_add_sync(0xffffffff,(acc.x^acc.y)+(acc.z^acc.w));
                x=scramble(init+(r+1)*STEP+s);
            }
        } else {
            u64 z=0;
            float c[4]={};
            #pragma unroll
            for (u32 j=0;j<W/4;++j) {
                uint4 v=data[j];
                z+=nh(v,coeffs[32*j+t],u32(raw),u32(raw>>32));
                project(c,v.x,v.y,matrix[64*j+t]);
                project(c,v.z,v.w,matrix[64*j+32+t]);
            }
            uint4 bits=make_uint4(__float_as_uint(c[0]),__float_as_uint(c[1]),
                                   __float_as_uint(c[2]),__float_as_uint(c[3]));
            u64 y=nh(bits,final_key,u32(f),u32(f>>32));
            raw=scramble(raw+sum_warp(z)+(r+1)*STEP);
            f=scramble(f+sum_warp(y)+(r+1)*DELTA);
            x=scramble(raw+((f<<23)|(f>>41)));
            if (!t && a.stride && (r+1)%a.stride==0)
                a.records[(r/a.stride)*a.lanes+lane]=make_uint4(raw,raw>>32,f,f>>32);
        }
    }
    if constexpr (READ) {
        u32 lo=__reduce_xor_sync(0xffffffff,acc.x^acc.y);
        u32 hi=__reduce_xor_sync(0xffffffff,acc.z^acc.w);
        if (!t) a.records[lane]=make_uint4(lo,hi,x,x>>32);
    } else if (!t && !a.stride) {
        a.records[lane]=make_uint4(raw,raw>>32,f,f>>32);
    }
}

namespace b3 {
using namespace kvhash;

// Aligned full chunks only. The keyed leaf counter is relative to the committed object.
__device__ __forceinline__ void chunk(const uint4 *src,const u32 *key,u32 id,u32 *out) {
    u32 cv[8];
    #pragma unroll
    for (int j=0;j<8;++j) cv[j]=key[j];
    #pragma unroll 1
    for (int i=0;i<16;++i) {
        u32 m[16];
        #pragma unroll
        for (int j=0;j<4;++j) {
            uint4 v=src[i*4+j];
            m[4*j]=v.x; m[4*j+1]=v.y; m[4*j+2]=v.z; m[4*j+3]=v.w;
        }
        compress(m,cv,id,(i==0 ? CHUNK_START:0)|(i==15 ? CHUNK_END:0));
    }
    #pragma unroll
    for (int j=0;j<8;++j) out[j]=cv[j];
}

__device__ __forceinline__ void reduce(u32 *tree,u32 count,const u32 *key,u32 *out,bool top) {
    for (u32 stride=1;stride<count;stride*=2) {
        __syncthreads();
        u32 pos=threadIdx.x*2*stride;
        if (pos+stride<count) {
            u32 cv[8];
            join(tree+pos*9,tree+(pos+stride)*9,key,cv,top && 2*stride>=count);
            #pragma unroll
            for (int j=0;j<8;++j) tree[pos*9+j]=cv[j];
        }
    }
    if (!threadIdx.x) {
        #pragma unroll
        for (int j=0;j<8;++j) out[j]=tree[j];
    }
}

template<bool LEAF>
__global__ void treehash(const __grid_constant__ Image a,const u32 *in,u32 n,u32 *out) {
    __shared__ u32 tree[256*9];
    const u32 i=blockIdx.x*256+threadIdx.x;
    if (i<n) {
        u32 *row=tree+9*threadIdx.x;
        if constexpr (LEAF) chunk(a.records+64*i,a.seal,i,row);
        else {
            #pragma unroll
            for(int j=0;j<8;++j) row[j]=in[8*i+j];
        }
    }
    reduce(tree,min(256u,n-blockIdx.x*256u),a.seal,out+blockIdx.x*8,gridDim.x==1);
}
} // namespace b3

extern "C" const char *q32_launch(const Image *a,int pattern,int read,cudaStream_t stream) {
    if(a->queue) {
        auto err=cudaMemsetAsync(a->queue,0,a->slices*4,stream);
        if(err!=cudaSuccess) return cudaGetErrorString(err);
    }
    u32 grid=(a->lanes+7)/8;
    #define FIRE(P,R,D) lanes32<P,R,D><<<grid,256,0,stream>>>(*a)
    #define PLACE(P,R) if (a->direct) { FIRE(P,R,true); } else { FIRE(P,R,false); }
    #define ROUTE(P) if(read) { PLACE(P,true) } else { PLACE(P,false) }
    if(pattern==0) { ROUTE(0) }
    else if(pattern==1) { ROUTE(1) }
    else if(pattern==2) { ROUTE(2) }
    else return "unknown pattern";
    auto e=cudaGetLastError();
    return e==cudaSuccess ? nullptr : cudaGetErrorString(e);
}

extern "C" const char *q32_hash(const Image *a,cudaStream_t stream) {
    u32 n=a->lanes/64*(a->stride?a->steps/a->stride:1);
    if(n<2 || n>65536) return "hash requires from 2 to 65536 chunks";
    u32 grid=(n+255)/256;
    b3::treehash<true><<<grid,min(256u,((n+31)/32)*32),0,stream>>>
        (*a,nullptr,n,grid==1?a->digest:a->tmp);
    if(grid>1)
        b3::treehash<false><<<1,((grid+31)/32)*32,0,stream>>>(*a,a->tmp,grid,a->digest);
    auto e=cudaGetLastError();
    return e==cudaSuccess ? nullptr : cudaGetErrorString(e);
}

// Synthetic timing control. Seeds for this generator are public. Never used as pad evidence.
__global__ void fixture(uint4 *dst,u64 n,u64 seed) {
    for(u64 i=u64(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        u64 p=scramble(seed+2*i*GOLD),q=scramble(seed+(2*i+1)*GOLD);
        dst[i]=make_uint4(p,p>>32,q,q>>32);
    }
}
extern "C" const char *q32_fixture(void *dst,u64 n,u64 seed,cudaStream_t stream) {
    fixture<<<4096,256,0,stream>>>((uint4*)dst,n/16,seed);
    auto e=cudaGetLastError();
    return e==cudaSuccess ? nullptr : cudaGetErrorString(e);
}
