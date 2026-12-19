// CPU only. Subscribe inside the worker. Retain the function name and clocks,
// never arguments, return values, addresses or external activity.
#include <cupti_callbacks.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <thread>

namespace {
struct Event {
    uint64_t start, end;
    const char* name;
    int engine;
};
constexpr int capacity = 4096;
Event rows[capacity];
std::atomic<int> count{0};
std::atomic<bool> enabled{false};
std::thread::id engine;
CUpti_SubscriberHandle subscriber;

uint64_t clock_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

void CUPTIAPI callback(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void* data) {
    auto cb = static_cast<const CUpti_CallbackData*>(data);
    if (!cb->correlationData) return;
    if (cb->callbackSite == CUPTI_API_ENTER) {
        *cb->correlationData = enabled.load(std::memory_order_relaxed) ? clock_ns() : 0;
        return;
    }
    const uint64_t start = *cb->correlationData;
    if (!start) return;
    const uint64_t end = clock_ns();
    if (end < start + 500000) return;
    const int k = count.fetch_add(1);
    if (k < capacity) rows[k] = {start, end, cb->functionName, std::this_thread::get_id()==engine};
}
}

extern "C" int observe_apis() {
    engine = std::this_thread::get_id();
    auto status = cuptiSubscribe(&subscriber, callback, nullptr);
    if (status) return status;
    status = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
    if (status) return status;
    status = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
    enabled.store(status == 0);
    return status;
}

extern "C" void end_ramp() { enabled.store(false); }

extern "C" int finish_apis(const char* path) {
    end_ramp();
    auto status = cuptiUnsubscribe(subscriber);
    if (status) return status;
    if (count > capacity) return -1;
    FILE* f = fopen(path, "wx");
    if (!f) return -2;
    for (int i=0; i<count; ++i) {
        const auto& r = rows[i];
        fprintf(f, "%lu %lu %s %d\n", r.start, r.end, r.name, r.engine);
    }
    return fclose(f);
}
