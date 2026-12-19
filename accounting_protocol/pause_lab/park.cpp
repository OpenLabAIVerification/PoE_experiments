// Host only. Read and write the pinned control words of b3k.gate_kernel.
// No Python or CUDA calls on the thread responsible for releasing a park.
#include <atomic>
#include <cstdint>
#include <ctime>
#include <thread>

using ns = int64_t;
static ns now(clockid_t clock = CLOCK_MONOTONIC) {
    timespec t;
    clock_gettime(clock, &t);
    return ns(t.tv_sec) * 1000000000 + t.tv_nsec;
}

struct Trial {
    std::atomic<bool> ready{false}, done{false};
    std::atomic<ns> launch{0};
    ns request = 0, parked = 0, release = 0, gate_id = -1, cpu = 0;
    std::thread worker;

    Trial(int* words, ns delay, ns hold) : worker([=] {
        ready.store(true);
        ns start;
        while (!(start = launch.load())) {
            if (done.load()) return;
        }
        while (now() < start + delay) {
            if (done.load()) return;
        }
        if (done.load()) return;
        const auto cpu_start = now(CLOCK_THREAD_CPUTIME_ID);
        request = now();
        __atomic_store_n(words, 1, __ATOMIC_RELEASE);
        // A missed request is cancelled after stream synchronization.
        // Never need the launcher or a CUDA lock to clear an observed park.
        int word;
        while (!(word = __atomic_load_n(words + 1, __ATOMIC_ACQUIRE))) {
            if (done.load()) break;
        }
        if (word) {
            parked = now();
            cpu = now(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
            gate_id = word - 1;
            while (now() < parked + hold) {}
        }
        release = now();
        __atomic_store_n(words, 0, __ATOMIC_RELEASE);
    }) {}
};

extern "C" Trial* arm(int* words, ns delay, ns hold, ns* start) {
    auto p = new Trial(words, delay, hold);
    while (!p->ready.load()) std::this_thread::yield();
    *start = now();
    p->launch.store(*start);
    return p;
}

extern "C" void finish(Trial* p, ns* result) {
    p->done.store(true);
    p->worker.join();
    result[0] = p->gate_id;
    result[1] = p->request;
    result[2] = p->parked;
    result[3] = p->release;
    result[4] = p->cpu;
    delete p;
}
