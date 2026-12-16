// Per-token keyed BLAKE3 trees. Consecutive groups of two KV heads in
// physical layout form one 1 KiB leaf. A full row has 256 leaves.
#include <cuda_runtime.h>
#include "kvproof/kvhash_core.h"
using namespace kvhash;
struct Rows {
    const uint4 *layer[64];
    U32 kvkey[8], hkey[8];
    U32 capacity;
};
struct RowOut {
    U32 slot, token;
    U32 kv[8], hidden[8];
};

__device__ __forceinline__ void hash_leaf(const uint4 *src,const U32 *key,U32 id,U32 *out) {
    U32 cv[8];
    #pragma unroll
    for(int j=0;j<8;++j) cv[j]=key[j];
    #pragma unroll 1
    for(int i=0;i<16;++i) {
        U32 m[16];
        #pragma unroll
        for(int j=0;j<4;++j) {
            uint4 v=src[i*4+j];
            m[4*j]=v.x; m[4*j+1]=v.y; m[4*j+2]=v.z; m[4*j+3]=v.w;
        }
        compress(m,cv,id,(i==0 ? CHUNK_START:0)|(i==15 ? CHUNK_END:0));
    }
    #pragma unroll
    for (int j=0;j<8;++j) out[j]=cv[j];
}

template<int count>
__device__ __forceinline__ void treehash(U32 *tree,const U32 *key,U32 *out){
    #pragma unroll 1
    for(U32 stride=1;stride<count;stride*=2) {
        __syncthreads();
        U32 pos=threadIdx.x*2*stride;
        if(pos+stride<count){
            U32 cv[8];
            join(tree+pos*9,tree+(pos+stride)*9,key,cv,2*stride>=count);
            #pragma unroll
            for(int j=0;j<8;++j) tree[pos*9+j]=cv[j];
        }
    }
    if(!threadIdx.x) {
        #pragma unroll
        for (int j=0;j<8;++j) out[j]=tree[j];
    }
}

template<bool INIT>
__global__ void hash_kv(const __grid_constant__ Rows a,const int64_t *slots,
                        const U32 *token,RowOut *out,U32 start) {
    __shared__ U32 tree[256*9];
    const U32 t=threadIdx.x, row=blockIdx.x;
    const U64 s=INIT ? start+row : U64(slots[row]);
    if(t==0) {
        out[row].slot=s<a.capacity ? U32(s) : ~0u;
        out[row].token=INIT ? 0 : token[row];
    }
    if(s>=a.capacity) return;
    hash_leaf(a.layer[t>>2]+s*256+(t&3)*64,a.kvkey,t,&tree[t*9]);
    treehash<256>(tree,a.kvkey,out[row].kv);
}

__global__ void hash_hidden(const __grid_constant__ Rows a,const uint4 *hidden,RowOut *out) {
    __shared__ U32 tree[10*9];
    U32 t=threadIdx.x,row=blockIdx.x;
    if(t<10) hash_leaf(hidden+(row*10+t)*64,a.hkey,t,&tree[t*9]);
    treehash<10>(tree,a.hkey,out[row].hidden);
}

extern "C" const char *q32_rows(const Rows *a,const int64_t *slots,const U32 *tokens,
                    const uint4 *hidden,U32 n,RowOut *records,U32 start,cudaStream_t stream) {
    if(slots) {
        hash_kv<false><<<n,256,0,stream>>>(*a,slots,tokens,records,0);
        hash_hidden<<<n,32,0,stream>>>(*a,hidden,records);
    } else hash_kv<true><<<n,256,0,stream>>>(*a,nullptr,nullptr,records,start);
    auto e=cudaGetLastError();
    return e==cudaSuccess ? nullptr : cudaGetErrorString(e);
}
