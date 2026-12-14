// Four-layer rendezvous for an eager Qwen forward. The mapped request/acknowledgement
// idea comes from Claude's HBM accounting study. This implementation uses a private
// native responder, pre-nonce gate binding, a bounded wait, and our existing
// compiled tensor/BLAKE3 entry points. The weight and KV pointers never change.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <atomic>
#include <sys/socket.h>
#include <cerrno>
#include "blake3.h"

namespace layer_control {
using u32 = uint32_t;
using u64 = uint64_t;
struct Image {
    const void *direct, *pages;
    u64 key[4];
    u32 seal[8];
    u32 sectors, large, lanes, steps, slices, stride;
    void *queue, *records, *tmp, *digest, *trace;
};
using launch_t = const char *(*)(const Image *, int, int, cudaStream_t);
using hash_t = const char *(*)(const Image *, cudaStream_t);
struct Door {
    alignas(64) volatile u32 request;
    alignas(64) volatile u32 parked;
    alignas(64) volatile u32 failed;
};
struct Context {
    Door *host = nullptr, *gpu = nullptr;
    std::atomic<u32> final_step{0};
    unsigned char *reply = nullptr;
    cudaStream_t answer = nullptr;
    cudaEvent_t ev[3] = {};
    int device;
    Image targets[3];
    unsigned char headers[3][28], blind[32];
    launch_t launch;
    hash_t hash;
};
inline u32 load(volatile u32 &v) {return __atomic_load_n(&v, __ATOMIC_ACQUIRE);}
inline void store(volatile u32 &v, u32 x) {__atomic_store_n(&v,x,__ATOMIC_RELEASE);}

__device__ __forceinline__ u64 stamp() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void point(Door *d, u32 token) {
    if (threadIdx.x || !d->request) return;
    const auto start = stamp();
    d->parked = token;
    __threadfence_system();
    while (d->request) {
        if (stamp() - start > 3000000000ULL) {
            d->failed = 1;
            __threadfence_system();
            break;
        }
        __nanosleep(1500);
    }
    d->parked = 0;
    __threadfence_system();
}
void field(blake3_hasher &h, const void *data, u64 n) {
    blake3_hasher_update(&h, &n, sizeof(n));
    blake3_hasher_update(&h, data, n);
}
bool send_packet(int fd, const unsigned char *p, size_t n) {
    ssize_t r;
    do r = send(fd,p,n,MSG_NOSIGNAL); while (r < 0 && errno == EINTR);
    return r == ssize_t(n);
}
ssize_t receive(int fd, unsigned char *p, size_t n) {
    ssize_t r;
    do r = recv(fd,p,n,MSG_TRUNC); while (r < 0 && errno == EINTR);
    return r;
}
void release(Context *c) {
    if (!c) return;
    if (c->host) store(c->host->request, 0);
    if (c->answer) cudaStreamDestroy(c->answer);
    for(auto e:c->ev) if (e) cudaEventDestroy(e);
    if (c->reply) cudaFreeHost(c->reply);
    if (c->host) cudaFreeHost(c->host);
    delete c;
}
}

using namespace layer_control;
// Exposed to the CPU tests. All fields are fixed size and little endian.
extern "C" void gate_keys(const void *header, const void *root, const void *nonce,
                          const void *blind, void *key, void *seal) {
    blake3_hasher h;
    blake3_hasher_init_derive_key(&h, "kvproof v1 q32/v1/seed");
    field(h,header,28); field(h,root,32); field(h,nonce,32);
    blake3_hasher_finalize(&h,(uint8_t*)key,32);
    blake3_hasher_init_derive_key(&h, "kvproof v1 q32/v1/reply");
    field(h,key,32); field(h,blind,32);
    blake3_hasher_finalize(&h,(uint8_t*)seal,32);
}
#define CHECK(x) do {cudaError_t err=(x); if(err!=cudaSuccess)return cudaGetErrorString(err);} while(0)
extern "C" const char *gate_create(Context **handle, const Image *im, size_t bytes,
                                  const unsigned char *headers, const unsigned char *blind,
                                  launch_t launch, hash_t hash) {
    if (bytes != sizeof(Image) || !launch || !hash) return "unexpected image ABI";
    Context *c = new Context;
    *handle = c;
    CHECK(cudaGetDevice(&c->device));
    CHECK(cudaHostAlloc((void**)&c->host,sizeof(Door),cudaHostAllocMapped));
    memset(c->host,0,sizeof(Door));
    CHECK(cudaHostGetDevicePointer((void**)&c->gpu,c->host,0));
    CHECK(cudaMallocHost((void**)&c->reply,32));
    CHECK(cudaStreamCreateWithFlags(&c->answer,cudaStreamNonBlocking));
    for(auto &e:c->ev) CHECK(cudaEventCreate(&e));
    memcpy(c->targets,im,sizeof(c->targets));
    memcpy(c->headers,headers,sizeof(c->headers));
    memcpy(c->blind,blind,32);
    c->launch=launch; c->hash=hash;
    return nullptr;
}
extern "C" const char *gate_point(Context *c,u32 token,cudaStream_t stream) {
    if (load(c->host->failed)) return "previous pause timed out";
    point<<<1,32,0,stream>>>(c->gpu,token);
    CHECK(cudaGetLastError());
    return nullptr;
}
extern "C" void gate_done(Context *c,u32 step) {c->final_step.store(step);}
extern "C" u32 gate_requested(Context *c) {return load(c->host->request);}
extern "C" void gate_close(Context *c) {release(c);}

namespace {
const char *respond(Context *c,int fd) {
    CHECK(cudaSetDevice(c->device));
    CHECK(cudaStreamSynchronize(c->answer));
    unsigned char req[66], ret[49];
    Door &d=*c->host;
    if (!send_packet(fd,(const unsigned char*)"Y",1)) return "missing witness";
    for (;;) {
        ssize_t n=receive(fd,req,sizeof(req));
        if (n==1 && req[0]=='D') return load(d.failed) ? "device watchdog expired" : nullptr;
        if (n!=1 || req[0]!='P') return "expected pause request";
        if (load(d.failed) || load(d.parked)) return "gate not ready";
        store(d.request,1);
        u32 token=0;
        auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        // Request may arrive between two launches, while stopping, or during a step.
        while (!(token=load(d.parked))) {
            if (u32 final=c->final_step.load()) {token=final<<7;break;}
            if (load(d.failed) || std::chrono::steady_clock::now() >= until)
                return "no pause acknowledgement";
            std::this_thread::yield();
        }
        ret[0]='G';
        memcpy(ret+1,&token,4);
        if (!send_packet(fd,ret,5)) return "gate announcement failed";
        n=receive(fd,req,sizeof(req));
        if (n!=66 || req[0]!='N' || req[1]>=3) return "invalid challenge";
        if (load(d.failed)) return "pause expired before issuance";
        const int which=req[1];
        const bool terminal=c->final_step.load()!=0;
        if (!terminal && load(d.parked)!=token) return "unstable gate";
        Image a=c->targets[which];
        gate_keys(c->headers[which],req+2,req+34,c->blind,a.key,a.seal);
        CHECK(cudaEventRecord(c->ev[0],c->answer));
        if (auto err=c->launch(&a,which,0,c->answer)) return err;
        CHECK(cudaEventRecord(c->ev[1],c->answer));
        if (auto err=c->hash(&a,c->answer)) return err;
        CHECK(cudaEventRecord(c->ev[2],c->answer));
        CHECK(cudaMemcpyAsync(c->reply,a.digest,32,cudaMemcpyDeviceToHost,c->answer));
        CHECK(cudaStreamSynchronize(c->answer));
        if (load(d.failed) || (!terminal && load(d.parked)!=token))
            return "forward moved while answering";
        ret[0]='R';
        memcpy(ret+1,c->reply,32);
        for(int i=1;i<=2;++i) {
            float ms=0;
            CHECK(cudaEventElapsedTime(&ms,c->ev[0],c->ev[i]));
            u64 ns=(u64)(ms*1e6+0.5);
            memcpy(ret+33+(i-1)*8,&ns,8);
        }
        if (!send_packet(fd,ret,sizeof(ret))) return "response failed";
        store(d.request,0);
        until=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        while (load(d.parked)) {
            if (load(d.failed) || std::chrono::steady_clock::now() >= until)
                return "gate did not resume";
            std::this_thread::yield();
        }
    }
}
}
extern "C" const char *gate_pump(Context *c,int fd) {
    // All socket I/O and GPU work during a pause stay outside Python.
    auto result=respond(c,fd);
    store(c->host->request,0);
    if (result) shutdown(fd,SHUT_RDWR);
    return result;
}
