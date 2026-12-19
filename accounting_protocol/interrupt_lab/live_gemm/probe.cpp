// Host-only request thread, independent of Python and the CUDA stream.
// No diagnostics on the worker side. Sample both adjacent words while parked.
#include <atomic>
#include <cstdint>
#include <ctime>
#include <thread>

namespace {
int64_t now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}

struct Probe {
    std::atomic<bool> ready{false}, done{false};
    std::atomic<int64_t> launch{0};
    std::thread thread;
};
}

extern "C" Probe* begin_probe(int* ctl, int64_t* events, int count, int64_t gap, int64_t hold) {
    auto p = new Probe;
    p->thread = std::thread([=] {
        p->ready.store(true);
        int64_t start;
        while (!(start = p->launch.load())) if (p->done.load()) return;
        int64_t released = start;
        for (int i = 0; i < count; ++i) {
            while (now_ns() < released + gap) if (p->done.load()) return;
            if (p->done.load()) return;
            auto row = events + 6*i;
            int64_t request = now_ns();
            row[0] = request - start;
            __atomic_store_n(ctl, 1, __ATOMIC_RELEASE);
            int word;
            while (!(word = __atomic_load_n(ctl+1, __ATOMIC_ACQUIRE))) {
                if (p->done.load()) break;
            }
            if (word) {
                int64_t parked = now_ns();
                row[1] = parked - request;
                row[2] = word - 1;
                row[3] = __atomic_load_n(ctl+2, __ATOMIC_ACQUIRE);
                row[4] = __atomic_load_n(ctl+3, __ATOMIC_ACQUIRE);
                while (now_ns() < parked + hold) {}
                row[5] = now_ns() - parked;
            }
            __atomic_store_n(ctl, 0, __ATOMIC_RELEASE);
            if (!word) return;
            while (__atomic_load_n(ctl+1, __ATOMIC_ACQUIRE)) if (p->done.load()) return;
            released = now_ns();
        }
    });
    while (!p->ready.load()) std::this_thread::yield();
    return p;
}

extern "C" void arm_probe(Probe* p) { p->launch.store(now_ns()); }

extern "C" void finish_probe(Probe* p) {
    p->done.store(true);
    p->thread.join();
    delete p;
}
