// The live demo's bf512 filler outside the KV pool (live/seedfill.py appends this file after reset_lab/fill.cu, whose
// butterfly it reuses unchanged). A linear region (the pad, the output-digest array) is cut into 32 KiB blocks of
// consecutive bytes: block b holds the cells 512 b .. 512 b + 511 at byte offset 32 KiB * b, each cell computed as
// fill.cu's bf512 (a leaf H(key; cell id), then 9 butterfly stages). The KV pool goes through fill.cu's run() as
// measured in reset_lab.
constexpr u32 LIN_L = 9, LIN_T = 1u << LIN_L;   // 512 cells of 64 B (1,024 entries of 32 B) per block

__device__ __forceinline__ void lin_block(Cell& x, const Seed& key, u32 block, u32 (*buf)[LIN_T], u32 (*sh)[17]) {
    u32 id = block * LIN_T + threadIdx.x;
    start<false, LIN_T>(x, key, block * LIN_T, sh);
    #pragma unroll 1
    for (u32 s = 0; s < LIN_L; ++s) {
        exchange_any<LIN_T>(x, 1u << s, buf);
        node(x, key, s, id);
    }
}

// Blocks first .. first + gridDim.x - 1 of the linear region at out.
__global__ void __launch_bounds__(LIN_T) lin_fill(uint4* out, u32 first, Seed key) {
    __shared__ u32 buf[8][LIN_T];
    __shared__ u32 sh[1][17];
    Cell x;
    u32 b = first + blockIdx.x;
    lin_block(x, key, b, buf, sh);
    put(out + ((u64)b * LIN_T + threadIdx.x) * 4, x);
}

// Only the 32-byte entries [lo, hi) of block b, for each unit (b, lo, hi) of the list (one CUDA block per unit;
// entries numbered from the region's start, lo and hi within block b). Cell j of the block holds entries 2j, 2j + 1.
__global__ void __launch_bounds__(LIN_T) lin_entries(uint4* out, const u32* units, Seed key) {
    __shared__ u32 buf[8][LIN_T];
    __shared__ u32 sh[1][17];
    const u32* u = units + 3 * blockIdx.x;
    u32 b = u[0], lo = u[1], hi = u[2];
    Cell x;
    lin_block(x, key, b, buf, sh);
    u32 e = 2 * (b * LIN_T + threadIdx.x);
    if (e >= lo && e < hi) {
        out[2*e] = make_uint4(x[0], x[1], x[2], x[3]);
        out[2*e+1] = make_uint4(x[4], x[5], x[6], x[7]);
    }
    if (e + 1 >= lo && e + 1 < hi) {
        out[2*e+2] = make_uint4(x[8], x[9], x[10], x[11]);
        out[2*e+3] = make_uint4(x[12], x[13], x[14], x[15]);
    }
}

// op 1: fill n blocks of a linear region from block `first`; op 2: the entries of n units (b, lo, hi) at `units`.
extern "C" int live_fill(int op, uint4* out, const u32* units, u32 n, u32 first, const Seed* key, cudaStream_t stream) {
    if (!n) return 0;
    if (op == 1) lin_fill<<<n, LIN_T, 0, stream>>>(out, first, *key);
    else if (op == 2) lin_entries<<<n, LIN_T, 0, stream>>>(out, units, *key);
    else return -1;
    return cudaGetLastError();
}
