// Process-local CUPTI collector. No kernel replay or per-launch Python callback.
// The private binary file never goes in the repository. See kernels.py for its reader.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <string>

namespace {
struct Row {
    uint64_t start, end, bytes;
    uint32_t name, stream, graph, x, y, z, bx, by, bz, kind;
};
static_assert(sizeof(Row) == 64);
std::mutex lock;
FILE *events, *names;
uint64_t dropped, invalid, count;
int error;
std::unordered_map<std::string, unsigned> ids;
constexpr CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET
};

void CUPTIAPI allocate(uint8_t** buffer, size_t* size, size_t* max) {
    *max = 0;
    *size = 8 << 20;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer) *size = 0;
}

void CUPTIAPI ready(CUcontext ctx, uint32_t stream, uint8_t* buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    if (events && valid) {
        CUpti_Activity* act = nullptr;
        CUptiResult rc;
        while ((rc = cuptiActivityGetNextRecord(buf, valid, &act)) == CUPTI_SUCCESS) {
            Row row{};
            const char* symbol;
            char label[32];
            if (act->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || act->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
                auto k = reinterpret_cast<const CUpti_ActivityKernel9*>(act);
                symbol = k->name;
                row = {k->start, k->end, 0, 0, k->streamId, k->graphId, unsigned(k->gridX),
                       unsigned(k->gridY), unsigned(k->gridZ), unsigned(k->blockX),
                       unsigned(k->blockY), unsigned(k->blockZ), 0};
            } else if (act->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                auto k = reinterpret_cast<const CUpti_ActivityMemcpy6*>(act);
                std::snprintf(label, sizeof label, "memcpy_%u", unsigned(k->copyKind));
                symbol = label;
                row = {k->start, k->end, k->bytes, 0, k->streamId, k->graphId, 0, 0, 0, 0, 0, 0, 1};
            } else if (act->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
                auto k = reinterpret_cast<const CUpti_ActivityMemset4*>(act);
                symbol = "memset";
                row = {k->start, k->end, k->bytes, 0, k->streamId, k->graphId, 0, 0, 0, 0, 0, 0, 2};
            } else {
                error = -1;
                continue;
            }
            if (!symbol || !*symbol || !row.start || row.end <= row.start) ++invalid;
            auto [it, fresh] = ids.try_emplace(symbol ? symbol : "missing", ids.size());
            row.name = it->second;
            if (fresh && std::fprintf(names, "%u\t%s\n", row.name, it->first.c_str()) < 0) error = -2;
            if (std::fwrite(&row, sizeof row, 1, events) != 1) error = -3;
            ++count;
        }
        if (rc != CUPTI_ERROR_MAX_LIMIT_REACHED) error = rc;
    }
    size_t lost = 0;
    auto rc = cuptiActivityGetNumDroppedRecords(ctx, stream, &lost);
    if (rc != CUPTI_SUCCESS) error = rc;
    dropped += lost;
    std::free(buf);
}
} // namespace

extern "C" int start_collection(const char* data, const char* symbols) {
    events = std::fopen(data, "wbx");
    names = std::fopen(symbols, "wx");
    if (!events || !names) return -4;
    auto rc = cuptiActivityRegisterCallbacks(allocate, ready);
    if (rc != CUPTI_SUCCESS) return rc;
    for (auto k : kinds) {
        rc = cuptiActivityEnable(k);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    return 0;
}

extern "C" int stop_collection(uint64_t* stats) {
    // All streams have completed. Finish delivery before disabling activity kinds.
    auto rc = cuptiActivityFlushAll(0);
    if (rc != CUPTI_SUCCESS) return 1000 + rc;
    for (auto k : kinds) {
        rc = cuptiActivityDisable(k);
        if (rc != CUPTI_SUCCESS) return 2000 + 100*k + rc;
    }
    std::lock_guard<std::mutex> guard(lock);
    if (std::fclose(events) || std::fclose(names)) error = -5;
    events = nullptr;
    names = nullptr;
    stats[0] = count;
    stats[1] = dropped;
    stats[2] = invalid;
    return error;
}
