// A device-side WHILE, with the same pause id at every pass. Only the
// moving cursor and reply timing identify which pass stopped in this test.
// The old tile-step ABI reserves 256 int32 words for CTA cursors + relay.
#include <cuda_runtime.h>
#include <climits>

namespace {
struct State {
    cudaGraph_t root{}, body{};
    cudaGraphConditionalHandle handle{};
    cudaGraphExec_t exec{};
    cudaStream_t stream{};
    unsigned int n{};
    int *progress{}, *ctl{};
    int gate{};
};

__global__ void finish_pass(cudaGraphConditionalHandle handle, int* p, int n,
                            volatile int* ctl, int gate, int first) {
    // All producer and consumer groups in the preceding kernel have exited.
    // The least advanced CTA is a good polling candidate if more work remains.
    unsigned best = UINT_MAX;
    for (int i = threadIdx.x; i < n; i += 32) {
        const int cursor = p[i];
        if (cursor != INT_MAX) best = min(best, (unsigned(cursor) << 8) | unsigned(i));
    }
    best = __reduce_min_sync(0xffffffffu, best);
    if (threadIdx.x == 0) {
        const int pass = first ? 1 : p[254]+1;
        p[253] = int(best & 255);
        p[254] = pass;
        p[255] = 0;
        if (ctl[0]) {
            // The final two words are diagnostics only, sampled when parked.
            ctl[2] = pass;
            ctl[3] = best != UINT_MAX;
            __threadfence_system();
            ctl[1] = gate + 1;
            __threadfence_system();
            while (ctl[0]) __nanosleep(2000);
            ctl[1] = 0;
            __threadfence_system();
        }
        cudaGraphSetConditional(handle, best != UINT_MAX);
    }
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) return int(e); } while (0)

// The Torch launch captured for each pass must be a single CUTLASS kernel.
int append_gate(State& s, cudaGraph_t graph, int first, cudaGraphNode_t* gate) {
    size_t count = 0;
    CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    if (count != 1) return -1;
    cudaGraphNode_t gemm;
    CHECK(cudaGraphGetNodes(graph, &gemm, &count));
    cudaKernelNodeParams args{};
    CHECK(cudaGraphKernelNodeGetParams(gemm, &args));
    auto d = args.gridDim;
    unsigned n = d.x * d.y * d.z;
    if (n == 0 || n >= 253 || (n & 1) || (!first && s.n != n)) return -2;
    s.n = n;
    void* values[] = {&s.handle, &s.progress, &s.n, &s.ctl, &s.gate, &first};
    cudaKernelNodeParams k{};
    k.func = reinterpret_cast<void*>(finish_pass);
    k.gridDim = dim3(1);
    k.blockDim = dim3(32);
    k.kernelParams = values;
    CHECK(cudaGraphAddKernelNode(gate, graph, &gemm, 1, &k));
    return 0;
}
}  // namespace

extern "C" int first_pass(void** out, cudaStream_t stream, int* progress, int* ctl, int gate) {
    auto* s = new State;
    *out = s;
    s->stream = stream;
    s->progress = progress;
    s->ctl = ctl;
    s->gate = gate;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    return 0;
}

extern "C" int resume_pass(void* ptr) {
    auto& s = *static_cast<State*>(ptr);
    CHECK(cudaStreamEndCapture(s.stream, &s.root));
    CHECK(cudaGraphConditionalHandleCreate(&s.handle, s.root, 0, 0));
    cudaGraphNode_t gate{}, loop{};
    int rc = append_gate(s, s.root, 1, &gate);
    if (rc) return rc;
    cudaGraphNodeParams node{};
    node.type = cudaGraphNodeTypeConditional;
    node.conditional.handle = s.handle;
    node.conditional.type = cudaGraphCondTypeWhile;
    node.conditional.size = 1;
#if CUDART_VERSION >= 13000
    CHECK(cudaGraphAddNode(&loop, s.root, &gate, nullptr, 1, &node));
#else
    CHECK(cudaGraphAddNode(&loop, s.root, &gate, 1, &node));
#endif
    s.body = node.conditional.phGraph_out[0];
    CHECK(cudaStreamBeginCaptureToGraph(s.stream, s.body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    return 0;
}

extern "C" int instantiate(void* ptr, unsigned* ctas) {
    auto& s = *static_cast<State*>(ptr);
    cudaGraph_t end{};
    CHECK(cudaStreamEndCapture(s.stream, &end));
    cudaGraphNode_t gate{};
    int rc = append_gate(s, s.body, 0, &gate);
    if (rc) return rc;
    CHECK(cudaGraphInstantiate(&s.exec, s.root, 0));
    *ctas = s.n;
    return 0;
}

extern "C" int replay_loop(void* ptr) {
    auto& s = *static_cast<State*>(ptr);
    CHECK(cudaGraphLaunch(s.exec, s.stream));
    return 0;
}

extern "C" int release_loop(void* ptr) {
    auto* s = static_cast<State*>(ptr);
    if (s->exec) CHECK(cudaGraphExecDestroy(s->exec));
    if (s->root) CHECK(cudaGraphDestroy(s->root));
    delete s;
    return 0;
}

// Host-only stress probe. There are no CUDA calls on the thread responsible
// for triggering and releasing requests. Delay one starts on enqueue return.
// Subsequent delays start when the preceding park acknowledgement clears.
#include <atomic>
#include <cstdint>
#include <thread>
#include <ctime>

static int64_t now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}

extern "C" int series(void* ptr, const int64_t* delays, int n, int64_t hold, int64_t* events) {
    auto& s = *static_cast<State*>(ptr);
    auto* words = s.ctl;
    std::atomic<bool> ready{false}, done{false};
    std::atomic<int64_t> launch{0};
    std::thread worker([&]{
        ready.store(true);
        int64_t start;
        while (!(start = launch.load())) if (done.load()) return;
        int64_t released = start;
        for (int i = 0; i < n; ++i) {
            while (now_ns() < released + delays[i]) if (done.load()) return;
            if (done.load()) return;
            int64_t* row = events + 6*i;
            int64_t request = now_ns();
            row[0] = request-start;
            __atomic_store_n(words, 1, __ATOMIC_RELEASE);
            int word;
            while (!(word = __atomic_load_n(words + 1, __ATOMIC_ACQUIRE))) {
                if (done.load()) break;
            }
            if (word) {
                int64_t parked = now_ns();
                row[1] = parked-request;
                row[2] = word-1;
                row[3] = __atomic_load_n(words+2, __ATOMIC_ACQUIRE);
                row[4] = __atomic_load_n(words+3, __ATOMIC_ACQUIRE);
                while (now_ns() < parked+hold) {}
                row[5] = now_ns()-parked;
            }
            __atomic_store_n(words, 0, __ATOMIC_RELEASE);
            if (!word) return;
            while (__atomic_load_n(words + 1, __ATOMIC_ACQUIRE)) if (done.load()) return;
            released = now_ns();
        }
    });
    while (!ready.load()) std::this_thread::yield();
    int rc = replay_loop(ptr);
    if (!rc) {
        launch.store(now_ns());
        rc = int(cudaStreamSynchronize(s.stream));
    }
    done.store(true);
    worker.join();
    return rc;
}
