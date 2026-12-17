// One writer on one stream. Record GPU time without an event node in the graph.
#include <cuda_runtime.h>
using Tick = unsigned long long;
__global__ void stamp(Tick* ticks, int capacity) {
    Tick now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    const Tick i = ticks[0] + 1;
    if (i <= capacity) ticks[i] = now;
    ticks[0] = i;
}

extern "C" int mark(Tick* ticks, int capacity, cudaStream_t stream) {
    stamp<<<1, 1, 0, stream>>>(ticks, capacity);
    return cudaGetLastError();
}
