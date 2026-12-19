// Qwen3-32B FP8 record scratch, independent of the slot-indexed image.
// staged.py prepends the exact BLAKE3 and gate primitives from src/b3k.py.
constexpr int THREADS = 160;
constexpr int KV_CHUNKS = 128, HIDDEN_CHUNKS = 10;
constexpr int LAYER_BYTES_PER_TOKEN = 2048;

// One block for a row of 128 KiB of KV plus 10 KiB of hidden state.
// Imported rows have zero hidden stride and all use the same zero vector.
__global__ void __launch_bounds__(THREADS) stage_rows(
    const char* __restrict__ kv, u64 layer_bytes, const char* __restrict__ hidden, u64 stride,
    const int* ids, const long long* pos, const long long* slots, const int* req,
    const u32* __restrict__ key, u32* __restrict__ rec, u32* __restrict__ hiddig,
    u32* __restrict__ kvd) {
    constexpr int N = KV_CHUNKS, H = HIDDEN_CHUNKS;
    __shared__ u32 tree[(N + H) * 9];
    const unsigned j = blockIdx.x;
    const unsigned t = threadIdx.x;
    const long long slot = slots[j];
    u32 kw[8], cv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) kw[i] = __ldg(key + i);

    if (t < N && slot >= 0) {
        const char* base = kv + (t >> 1) * layer_bytes + slot * LAYER_BYTES_PER_TOKEN;
        chunk_cv(base + (t & 1) * 1024, t, kw, cv);
    } else if (t < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) cv[i] = 0;
    } else if (t < N + H) {
        chunk_cv(hidden + j * stride + (t - N) * 1024, t - N, kw, cv);
    }
    if (t < N + H) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) tree[t * 9 + i] = cv[i];
    }
    __syncthreads();
    tree_reduce(tree, N, kw, true);
    tree_reduce(tree + N * 9, H, kw, true);
    if (t < 8) {
        hiddig[8*j + t] = tree[N*9 + t];
        kvd[8*j + t] = tree[t];
        __syncwarp(0xff);  // finish reading the KV root before lane zero reuses tree[0..7]
    }
    if (t == 0) {
        u32 m[16], out[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m[i] = tree[i];
            m[8 + i] = tree[N*9 + i];
            out[i] = kw[i];
        }
        compress(m, out, 0, 64, F_KEYED | F_CHUNK_START);
        #pragma unroll
        for (int i = 4; i < 16; ++i) m[i] = 0;
        m[0] = (u32)req[j]; m[1] = (u32)pos[j]; m[2] = (u32)ids[j]; m[3] = (u32)slot;
        compress(m, out, 0, 16, F_KEYED | F_CHUNK_END | F_ROOT);
        #pragma unroll
        for (int i = 0; i < 8; ++i) tree[i] = out[i];
    }
    __syncthreads();
    if (t < 8) rec[8*j + t] = tree[t];
}

// Only after the last park opportunity, following any metadata resets.
// Slots must be unique within the whole write set. Negative slots denote padding.
__global__ void publish_rows(int n, int nslots, const long long* slots,
                             const uint4* rec, const uint4* hiddig, uint4* ledger, uint4* hid) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2*n) return;
    long long slot = slots[i >> 1];
    if (slot < 0 || slot >= nslots) return;
    unsigned k = 2 * (unsigned)slot + (i & 1);
    ledger[k] = rec[i];
    hid[k] = hiddig[i];
}

// For microbenchmarks a numbered gate tells which chunk acknowledged a request.
// In commit mode, all intermediate gates write 0x80000000 and leave ctl[2] alone.
extern "C" int staged_launch(const char* kv, u64 layer_bytes, const char* hidden, u64 stride,
    const int* ids, const long long* pos, const long long* slots, const int* req,
    const u32* key, u32* rec, u32* hiddig, u32* kvd, volatile u32* ctl, int n, int chunk, int last_gate,
    int base, cudaStream_t stream) {
    for (int i = 0, g = 0; i < n; i += chunk, ++g) {
        int count = n - i < chunk ? n - i : chunk;
        stage_rows<<<count, THREADS, 0, stream>>>(kv, layer_bytes, hidden + i * stride, stride,
            ids+i, pos+i, slots+i, req+i, key, rec+8*i, hiddig+8*i, kvd+8*i);
        if (ctl && (last_gate || i + count < n)) {
            const u32 id = base < 0 ? 0x7fffffffu : (u32)(base+g);
            gate_kernel<<<1, 32, 0, stream>>>(ctl, id);
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int staged_publish(int n, int nslots, const long long* slots,
    const uint4* rec, const uint4* hiddig, uint4* ledger, uint4* hid, cudaStream_t stream) {
    publish_rows<<<(2*n+255)/256, 256, 0, stream>>>(n, nslots, slots, rec, hiddig, ledger, hid);
    return (int)cudaGetLastError();
}
