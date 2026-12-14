// Private retrospective openings at standard BLAKE3 chunk granularity.
// See ../kvhash_core.h for the shared compression primitive and attribution.
#include "../kvhash_core.h"
#include <cstring>

extern "C" void chunk_cvs(const uint8_t *input, const uint32_t *ids, uint32_t n,
                           const uint8_t *key, uint8_t *out) {
    using namespace kvhash;
    #pragma omp parallel for schedule(static) if(n >= 2048)
    for (U32 j = 0; j < n; ++j) {
        U32 cv[8];
        std::memcpy(cv,key,32);
        for (U32 i=0; i<16; ++i) {
            U32 m[16];
            std::memcpy(m,input + 1024*U64(j) + 64*i,64);
            const U32 flags = (i == 0 ? CHUNK_START : 0) | (i == 15 ? CHUNK_END : 0);
            compress(m,cv,ids[j],flags);
        }
        std::memcpy(out + U64(j)*32,cv,32);
    }
}

extern "C" void parent_cvs(const uint8_t *pairs, uint32_t n, const uint8_t *key,
                            uint8_t *out, bool root) {
    using namespace kvhash;
    #pragma omp parallel for schedule(static) if(n >= 4096)
    for (U32 j=0; j<n; ++j) {
        U32 m[16], cv[8];
        std::memcpy(m,pairs + U64(j)*64,64);
        std::memcpy(cv,key,32);
        compress(m,cv,0,PARENT | (root ? ROOT : 0));
        std::memcpy(out + U64(j)*32,cv,32);
    }
}
