// A serial worker owns one mutable graph per schedule. During vLLM graph
// capture, insert the same nodes directly into the caller's dependency
// chain. Conditional nodes cannot be cloned into a child graph.
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <climits>
#include <stdexcept>
#include <string>

namespace py = pybind11;
namespace {
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e)); } while (0)

// Cooperative and ping-pong kernels both persist whole-tile cursors. The
// previous kernel has drained every store. Select the least advanced live
// CTA as the relay, since CTA zero can itself already be done.
__global__ void finish_pass(cudaGraphConditionalHandle handle, int* p, int n,
                            volatile int* ctl, int gid, int first) {
    unsigned best = UINT_MAX;
    for (int i = threadIdx.x; i < n; i += 32) {
        const int cursor = p[i];
        if (cursor != INT_MAX) best = min(best, (unsigned(cursor) << 8) | unsigned(i));
    }
    best = __reduce_min_sync(0xffffffffu, best);
    if (threadIdx.x == 0) {
        p[253] = int(best & 255);
        p[254] = first ? 1 : min(p[254], INT_MAX - 1) + 1;
        p[255] = 0;
        // Only the two live gate words participate. The passed-step
        // counter next to them belongs to the commitment stream.
        if (ctl[0]) {
            ctl[1] = gid + 1;
            __threadfence_system();
            while (ctl[0]) __nanosleep(2000);
            ctl[1] = 0;
            __threadfence_system();
        }
        cudaGraphSetConditional(handle, best != UINT_MAX);
    }
}

struct Gemm {
    cudaKernelNodeParams k{};
    void* arg;
    int ctas;

    explicit Gemm(py::tuple const& t) {
        k.func = reinterpret_cast<void*>(t[0].cast<uintptr_t>());
        k.gridDim = dim3(t[1].cast<unsigned>(), t[2].cast<unsigned>(), t[3].cast<unsigned>());
        k.blockDim = dim3(t[4].cast<unsigned>(), t[5].cast<unsigned>(), t[6].cast<unsigned>());
        k.sharedMemBytes = t[7].cast<unsigned>();
        arg = PyBytes_AsString(t[8].ptr());
        if (!arg) throw py::error_already_set();
        k.kernelParams = &arg;
        ctas = int(k.gridDim.x * k.gridDim.y * k.gridDim.z);
        if (ctas <= 0 || ctas >= 253 || (k.gridDim.x & 1))
            throw std::runtime_error("invalid GEMM cursor count or cluster geometry");
    }
};

struct Pass {
    cudaGraphNode_t gemm{}, gate{};

    void bind(cudaGraph_t graph, const cudaGraphNode_t* deps, size_t count,
              Gemm const& g, cudaGraphConditionalHandle handle, int* p, int* ctl, int gid, int first) {
        if (!gemm) {
            CHECK(cudaGraphAddKernelNode(&gemm, graph, deps, count, &g.k));
            cudaKernelNodeAttrValue cluster{};
            cluster.clusterDim = {2, 1, 1};
            CHECK(cudaGraphKernelNodeSetAttribute(gemm, cudaKernelNodeAttributeClusterDimension, &cluster));
        } else {
            CHECK(cudaGraphKernelNodeSetParams(gemm, &g.k));
        }
        int n = g.ctas;
        void* args[] = {&handle, &p, &n, &ctl, &gid, &first};
        cudaKernelNodeParams k{};
        k.func = reinterpret_cast<void*>(finish_pass);
        k.gridDim = dim3(1);
        k.blockDim = dim3(32);
        k.kernelParams = args;
        if (gate) CHECK(cudaGraphKernelNodeSetParams(gate, &k));
        else CHECK(cudaGraphAddKernelNode(&gate, graph, &gemm, 1, &k));
    }
};

struct Loop {
    Pass first{}, more{};
    cudaGraphNode_t loop{};
    cudaGraphConditionalHandle handle{};
    cudaGraph_t body{};

    void bind(cudaGraph_t root, const cudaGraphNode_t* deps, size_t count,
              Gemm const& start, Gemm const& resume, int* p, int* ctl, int gid) {
        if (!loop) CHECK(cudaGraphConditionalHandleCreate(&handle, root, 0, 0));
        first.bind(root, deps, count, start, handle, p, ctl, gid, 1);
        if (!loop) {
            cudaGraphNodeParams node{};
            node.type = cudaGraphNodeTypeConditional;
            node.conditional.handle = handle;
            node.conditional.type = cudaGraphCondTypeWhile;
            node.conditional.size = 1;
#if CUDART_VERSION >= 13000
            CHECK(cudaGraphAddNode(&loop, root, &first.gate, nullptr, 1, &node));
#else
            CHECK(cudaGraphAddNode(&loop, root, &first.gate, 1, &node));
#endif
            body = node.conditional.phGraph_out[0];
        }
        more.bind(body, nullptr, 0, resume, handle, p, ctl, gid, 0);
    }
};

struct Schedule {
    Loop eager{};
    cudaGraph_t root{};
    cudaGraphExec_t exec{};

    ~Schedule() {
        if (exec) cudaGraphExecDestroy(exec);
        if (root) cudaGraphDestroy(root);
    }

    // Returns the dispatch kind for accounting. Captures retain no
    // references to the eager graph and replay without calling the host.
    int launch(uintptr_t stream_ptr, uintptr_t progress, uintptr_t control, int gid,
               py::tuple const& first, py::tuple const& more) {
        auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        auto p = reinterpret_cast<int*>(progress);
        auto ctl = reinterpret_cast<int*>(control);
        Gemm start(first), resume(more);
        if (start.ctas != resume.ctas) throw std::runtime_error("GEMM resume grid differs");

        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cudaGraph_t outer{};
        const cudaGraphNode_t* deps{};
        size_t count = 0;
        if (stream) {
#if CUDART_VERSION >= 13000
            CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &outer, &deps, nullptr, &count));
#else
            CHECK(cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &outer, &deps, &count));
#endif
        }
        if (status == cudaStreamCaptureStatusActive) {
            Loop captured;
            captured.bind(outer, deps, count, start, resume, p, ctl, gid);
#if CUDART_VERSION >= 13000
            CHECK(cudaStreamUpdateCaptureDependencies(stream, &captured.loop, nullptr, 1, cudaStreamSetCaptureDependencies));
#else
            CHECK(cudaStreamUpdateCaptureDependencies(stream, &captured.loop, 1, cudaStreamSetCaptureDependencies));
#endif
            return 2;
        }
        if (status != cudaStreamCaptureStatusNone) throw std::runtime_error("invalid stream capture");
        if (!root) CHECK(cudaGraphCreate(&root, 0));
        eager.bind(root, nullptr, 0, start, resume, p, ctl, gid);
        int update = exec != nullptr;
        if (update) {
            // Update the whole graph. Single-node executable updates do
            // not suffice for the nodes inside the WHILE body.
            cudaGraphExecUpdateResultInfo result{};
            CHECK(cudaGraphExecUpdate(exec, root, &result));
        } else {
            CHECK(cudaGraphInstantiate(&exec, root, 0));
        }
        CHECK(cudaGraphLaunch(exec, stream));
        return update;
    }
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Schedule>(m, "Schedule", py::module_local()).def(py::init<>()).def("launch", &Schedule::launch);
}
