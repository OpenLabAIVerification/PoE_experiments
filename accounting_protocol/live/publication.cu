// Compiled with the original stage_rows, gate_kernel and BLAKE3 reductions.
// The inputs are private arrays. The challenge sees the old ledger and hidden
// digests until the native responder's final commit gate has passed.
// CPU, before announcing the schedule. Merge the duplicate check with the
// existing gather into pinned columns. An epoch avoids clearing the entire
// slot table on tiny decode steps.
extern "C" int prepare_headers(const int* rows, int n, int nslots, unsigned* seen, unsigned epoch,
                               int* req, long long* pos, int* tok, long long* slots) {
    for (int i = 0; i < n; ++i) {
        int s = rows[4*i+3];
        if (s < 16 || s >= nslots || seen[s] == epoch) return -1;
        seen[s] = epoch;
        req[i] = rows[4*i];
        pos[i] = rows[4*i+1];
        tok[i] = rows[4*i+2];
        slots[i] = s;
    }
    return 0;
}

extern "C" int prepare_rows(const char* kv, u64 pitch, const char* hidden, u64 stride,
    const int* ids, const long long* pos, const long long* slots, const int* req,
    const u32* key, u32* rec, u32* hiddig, u32* scratch, volatile u32* ctl,
    int n, int chunk, cudaStream_t stream) {
    if (chunk <= 0 || !ctl) return -1;
    for (int i = 0; i < n; i += chunk) {
        int count = n - i < chunk ? n - i : chunk;
        // The KV digest is already in rec. Recycle the same scratch after
        // every launch, then use it for the step and ledger reductions.
        stage_rows<<<count, THREADS, 0, stream>>>(kv, pitch, hidden + i * stride, stride,
            ids+i, pos+i, slots+i, req+i, key, rec+8*i, hiddig+8*i, scratch);
        gate_kernel<<<1, 32, 0, stream>>>(ctl, 0x7fffffffu);
    }
    return (int)cudaGetLastError();
}

// D_t covers exactly n records. Only the last chunk can be short, by a
// multiple of 32 bytes. Never read or hash extra records from a prior step.
__global__ void __launch_bounds__(128) record_chunks(const u32* in, unsigned n,
                                                     const u32* key, u32* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (32*i >= n) return;
    u32 kw[8], cv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) kw[j] = __ldg(key + j);
    in += i * 256;
    if (32*i + 32 <= n) {
        chunk_cv(reinterpret_cast<const char*>(in), i, kw, cv);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) cv[j] = kw[j];
        const unsigned count = n - 32*i;
        #pragma unroll 1
        for (unsigned j = 0; j < count; j += 2) {
            u32 m[16];
            unsigned length = j+1 == count ? 32 : 64;
            #pragma unroll
            for (int k = 0; k < 16; ++k)
                m[k] = 4*k < length ? in[j*8+k] : 0;
            compress(m, cv, i, length, F_KEYED | (!j ? F_CHUNK_START : 0u)
                                      | (j+2 >= count ? F_CHUNK_END : 0u));
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[i*8+j] = cv[j];
}

extern "C" int export_rows(const u32* rec, int n, const u32* key, u32* scratch, u32* digest,
                           u32* host, u32* host_digest, volatile u32* ctl, cudaStream_t stream) {
    if (n <= 0 || !ctl) return -1;
    if (n > 32) {
        unsigned size = (n+31)/32;
        u32* a = scratch;
        u32* b = a + 8*size;
        record_chunks<<<(size+127)/128, 128, 0, stream>>>(rec, n, key, a);
        while (true) {
            unsigned groups = (size + 1023)/1024;
            reduce_kernel<<<groups, 1024, 0, stream>>>(a, size, key, groups == 1 ? digest : b, 1);
            if (groups == 1) break;
            size = groups;
            u32* tmp = a; a = b; b = tmp;
        }
        cudaError_t rc = cudaMemcpyAsync(host_digest, digest, 32, cudaMemcpyDeviceToHost, stream);
        if (rc) return (int)rc;
        gate_kernel<<<1, 32, 0, stream>>>(ctl, 0x7fffffffu);
    }
    for (int i = 0; i < n; i += 8192) {
        int count = n-i < 8192 ? n-i : 8192;
        cudaError_t rc = cudaMemcpyAsync(host+8*i, rec+8*i, 32*count, cudaMemcpyDeviceToHost, stream);
        if (rc) return (int)rc;
        if (i + count < n) gate_kernel<<<1, 32, 0, stream>>>(ctl, 0x7fffffffu);
    }
    return (int)cudaGetLastError();
}
