// CPU only. Trigger a synthetic nonce over the responder's private local socket.
// Independently timestamp the device's final-gate pass word, even on quiet trials.
#include <atomic>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <sys/socket.h>
#include <thread>

using ns = int64_t;
static ns now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return ns(t.tv_sec) * 1000000000 + t.tv_nsec;
}

struct Watch {
    std::atomic<bool> ready{false}, cancel{false};
    std::atomic<ns> start{0};
    ns passed = 0, trigger = 0;
    bool ok = true;
    unsigned char frame[57];
    std::thread worker;

    Watch(const uint32_t* words, uint32_t step, int fd, const unsigned char* packet, ns delay) {
        const bool inject = packet != nullptr;
        if (inject) std::memcpy(frame, packet, sizeof frame);
        worker = std::thread([=] {
            ready.store(true);
            ns t;
            while (!(t = start.load())) _mm_pause();
            while ((!passed || (inject && !trigger)) && !cancel.load()) {
                const bool open = __atomic_load_n(words + 2, __ATOMIC_ACQUIRE) == step;
                const ns at = now();
                if (open && !passed) passed = at;
                if (inject && !trigger && (delay == -1 ? open : at >= t + delay)) {
                    trigger = at;
                    if (send(fd, frame, sizeof frame, MSG_NOSIGNAL) != sizeof frame) {
                        ok = false;
                        break;
                    }
                }
                if (at - t > 5000000000LL) { ok = false; break; }
                _mm_pause();
            }
        });
    }
};

extern "C" Watch* arm(const uint32_t* words, uint32_t step, int fd,
                      const unsigned char* packet, ns delay, ns* begin) {
    auto w = new Watch(words, step, fd, packet, delay);
    while (!w->ready.load()) std::this_thread::yield();
    *begin = now();
    w->start.store(*begin);
    return w;
}

extern "C" int finish(Watch* w, ns* result, int cancel) {
    if (cancel) w->cancel.store(true);
    w->worker.join();
    result[0] = w->passed;
    result[1] = w->trigger;
    const bool ok = w->ok;
    delete w;
    return ok;
}
