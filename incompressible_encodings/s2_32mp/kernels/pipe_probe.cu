#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

template<int MODE>
__global__ void probe2(uint64_t* out, int iters) {
    uint32_t a0 = threadIdx.x + 1, b0 = threadIdx.x + 3, a1 = threadIdx.x + 5, b1 = threadIdx.x + 7;
    uint32_t a2 = threadIdx.x + 9, b2 = threadIdx.x + 11, a3 = threadIdx.x + 13, b3 = threadIdx.x + 15;
    uint64_t w0 = a0, w1 = a1, w2 = a2, w3 = a3, w4 = a0+1, w5 = a1+1, w6 = a2+1, w7 = a3+1;
    double d0 = 1.0001 + threadIdx.x*1e-5, d1 = 1.0002 + threadIdx.x*1e-5, d2 = 1.0003 + threadIdx.x*1e-5, d3 = 1.0004 + threadIdx.x*1e-5;
    double d4 = 1.0005 + threadIdx.x*1e-5, d5 = 1.0006 + threadIdx.x*1e-5, d6 = 1.0007 + threadIdx.x*1e-5, d7 = 1.0008 + threadIdx.x*1e-5;
    double c = 0.9999999;
    float f0 = 1.001f, f1 = 1.002f, f2 = 1.003f, f3 = 1.004f, f4 = 1.005f, f5 = 1.006f, f6 = 1.007f, f7 = 1.008f, fc = 0.9999f;
    for (int i = 0; i < iters; ++i) {
        if constexpr (MODE == 0) { // pure IMAD.WIDE (8 chains)
            asm volatile("mad.wide.u32 %0,%8,%9,%0; mad.wide.u32 %1,%8,%10,%1; mad.wide.u32 %2,%8,%11,%2; mad.wide.u32 %3,%8,%12,%3;"
                         "mad.wide.u32 %4,%9,%10,%4; mad.wide.u32 %5,%9,%11,%5; mad.wide.u32 %6,%9,%12,%6; mad.wide.u32 %7,%10,%11,%7;"
                         :"+l"(w0),"+l"(w1),"+l"(w2),"+l"(w3),"+l"(w4),"+l"(w5),"+l"(w6),"+l"(w7):"r"(a0),"r"(b0),"r"(a1),"r"(b1),"r"(a2));
        } else if constexpr (MODE == 1) { // pure DFMA (8 chains)
            asm volatile("fma.rn.f64 %0,%0,%8,%0; fma.rn.f64 %1,%1,%8,%1; fma.rn.f64 %2,%2,%8,%2; fma.rn.f64 %3,%3,%8,%3;"
                         "fma.rn.f64 %4,%4,%8,%4; fma.rn.f64 %5,%5,%8,%5; fma.rn.f64 %6,%6,%8,%6; fma.rn.f64 %7,%7,%8,%7;"
                         :"+d"(d0),"+d"(d1),"+d"(d2),"+d"(d3),"+d"(d4),"+d"(d5),"+d"(d6),"+d"(d7):"d"(c));
        } else if constexpr (MODE == 2) { // pure FFMA (8 chains)
            asm volatile("fma.rn.f32 %0,%0,%8,%0; fma.rn.f32 %1,%1,%8,%1; fma.rn.f32 %2,%2,%8,%2; fma.rn.f32 %3,%3,%8,%3;"
                         "fma.rn.f32 %4,%4,%8,%4; fma.rn.f32 %5,%5,%8,%5; fma.rn.f32 %6,%6,%8,%6; fma.rn.f32 %7,%7,%8,%7;"
                         :"+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3),"+f"(f4),"+f"(f5),"+f"(f6),"+f"(f7):"f"(fc));
        } else if constexpr (MODE == 3) { // 4 IMAD.WIDE + 4 DFMA interleaved
            asm volatile("mad.wide.u32 %0,%8,%9,%0; fma.rn.f64 %4,%4,%10,%4;"
                         "mad.wide.u32 %1,%8,%9,%1; fma.rn.f64 %5,%5,%10,%5;"
                         "mad.wide.u32 %2,%8,%9,%2; fma.rn.f64 %6,%6,%10,%6;"
                         "mad.wide.u32 %3,%8,%9,%3; fma.rn.f64 %7,%7,%10,%7;"
                         :"+l"(w0),"+l"(w1),"+l"(w2),"+l"(w3),"+d"(d0),"+d"(d1),"+d"(d2),"+d"(d3):"r"(a0),"r"(b0),"d"(c));
        } else if constexpr (MODE == 4) { // 4 FFMA + 4 DFMA interleaved
            asm volatile("fma.rn.f32 %0,%0,%8,%0; fma.rn.f64 %4,%4,%9,%4;"
                         "fma.rn.f32 %1,%1,%8,%1; fma.rn.f64 %5,%5,%9,%5;"
                         "fma.rn.f32 %2,%2,%8,%2; fma.rn.f64 %6,%6,%9,%6;"
                         "fma.rn.f32 %3,%3,%8,%3; fma.rn.f64 %7,%7,%9,%7;"
                         :"+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3),"+d"(d0),"+d"(d1),"+d"(d2),"+d"(d3):"f"(fc),"d"(c));
        } else if constexpr (MODE == 5) { // 4 IADD3 + 4 DFMA interleaved
            asm volatile("add.u32 %0,%0,%8; fma.rn.f64 %4,%4,%9,%4;"
                         "add.u32 %1,%1,%8; fma.rn.f64 %5,%5,%9,%5;"
                         "add.u32 %2,%2,%8; fma.rn.f64 %6,%6,%9,%6;"
                         "add.u32 %3,%3,%8; fma.rn.f64 %7,%7,%9,%7;"
                         :"+r"(a0),"+r"(a1),"+r"(a2),"+r"(a3),"+d"(d0),"+d"(d1),"+d"(d2),"+d"(d3):"r"(b0),"d"(c));
        } else if constexpr (MODE == 6) { // Warpsplit (even=IMAD.WIDE, odd=DFMA)
            if ((threadIdx.x >> 5) & 1) {
                asm volatile("fma.rn.f64 %0,%0,%8,%0; fma.rn.f64 %1,%1,%8,%1; fma.rn.f64 %2,%2,%8,%2; fma.rn.f64 %3,%3,%8,%3;"
                             "fma.rn.f64 %4,%4,%8,%4; fma.rn.f64 %5,%5,%8,%5; fma.rn.f64 %6,%6,%8,%6; fma.rn.f64 %7,%7,%8,%7;"
                             :"+d"(d0),"+d"(d1),"+d"(d2),"+d"(d3),"+d"(d4),"+d"(d5),"+d"(d6),"+d"(d7):"d"(c));
            } else {
                asm volatile("mad.wide.u32 %0,%8,%9,%0; mad.wide.u32 %1,%8,%10,%1; mad.wide.u32 %2,%8,%11,%2; mad.wide.u32 %3,%8,%12,%3;"
                             "mad.wide.u32 %4,%9,%10,%4; mad.wide.u32 %5,%9,%11,%5; mad.wide.u32 %6,%9,%12,%6; mad.wide.u32 %7,%10,%11,%7;"
                             :"+l"(w0),"+l"(w1),"+l"(w2),"+l"(w3),"+l"(w4),"+l"(w5),"+l"(w6),"+l"(w7):"r"(a0),"r"(b0),"r"(a1),"r"(b1),"r"(a2));
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
        out[0] = w0+w1+w2+w3+w4+w5+w6+w7+a0+a1+a2+a3+(uint64_t)(d0+d1+d2+d3+d4+d5+d6+d7+f0+f1+f2+f3+f4+f5+f6+f7);
}

template<int MODE>
void bench(const char* name, uint64_t* out) {
    int grid = 132 * 2, blk = 512, iters = 4000;
    probe2<MODE><<<grid, blk>>>(out, 20);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    probe2<MODE><<<grid, blk>>>(out, iters);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double ops = (double)grid * blk * iters * 8.0;
    double tops = ops / (ms * 1e9);
    double ops_per_clk_sm = ops / (ms * 1e-3 * 132.0 * 1.785e9);
    printf("%-24s : %6.3f ms | %6.2f Tops/s | %5.1f ops/clk/SM\n", name, ms, tops, ops_per_clk_sm);
}

int main() {
    uint64_t* out; cudaMalloc(&out, 64);
    bench<0>("pure IMAD.WIDE", out);
    bench<1>("pure DFMA", out);
    bench<2>("pure FFMA", out);
    bench<3>("interleaved WIDE+DFMA", out);
    bench<4>("interleaved FFMA+DFMA", out);
    bench<5>("interleaved IADD3+DFMA", out);
    bench<6>("warpsplit WIDE+DFMA", out);
    cudaFree(out);
    return 0;
}
