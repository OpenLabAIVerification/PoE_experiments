// CPU BLAKE3 multiproofs for full 144 KiB token rows. See kvhash_core.h
// for the compression function's provenance. External buffers are byte arrays.
#include "kvhash_core.h"
#include <algorithm>
#include <array>
#include <cstring>

namespace {
using namespace kvhash;
using Bytes = const unsigned char *;
using CV = std::array<U32, 8>;
constexpr U32 GROUP = 16;
constexpr U32 PER_ROW = CHUNKS_PER_TOKEN / GROUP;
constexpr U32 ROW_SIZE = CHUNKS_PER_TOKEN * 1024;
static_assert(PER_ROW * GROUP == CHUNKS_PER_TOKEN);

CV combine(const CV& key, const CV& left, const CV& right, bool root) {
    CV out;
    join(left.data(),right.data(),key.data(),out.data(),root);
    return out;
}

CV group_cv(const CV& key, Bytes data, U32 start) {
    CV nodes[GROUP];
    for (U32 j = 0; j < GROUP; ++j) {
        nodes[j] = key;
        for (U32 i = 0; i < 16; ++i) {
            U32 m[16];
            std::memcpy(m,data + 1024*j + 64*i,64);
            const U32 flags = (i == 0 ? CHUNK_START : 0) | (i == 15 ? CHUNK_END : 0);
            compress(m,nodes[j].data(),start+j,flags);
        }
    }
    for (U32 s = 1; s < GROUP; s *= 2)
        for (U32 i = 0; i < GROUP; i += 2*s)
            nodes[i] = combine(key,nodes[i],nodes[i+s],false);
    return nodes[0];
}

U32 split(U32 n) { // Largest power of two strictly smaller than n. n >= 2.
    return U32(1) << (31 - __builtin_clz(n-1));
}

struct Proof {
    CV key;
    Bytes data;
    const U32 *ids;
    unsigned char *output;
    Bytes input;
    U32 limit;
    U32 used = 0;
    bool ok = true;
    U32 indexed = 0;
    U32 taken = 0;

    static bool in_row(U32 pos, U32 n) {
        // The aligned dyadic tree is traversed from the top. Stop at
        // the first complete subtree contained in one whole token row.
        return (n & (n-1)) == 0 && pos/PER_ROW == (pos+n-1)/PER_ROW;
    }

    // During generation, all group roots are known. During verification,
    // the only raw input is the verifier's own set of recomputed rows.
    CV known(U32 pos, U32 n) {
        if (n == 1 || (indexed && in_row(pos,n))) {
            if (indexed && taken == indexed) { ok = false; return {}; }
            CV value;
            const U32 offset = indexed ? taken++ : pos;
            std::memcpy(value.data(),data + 32*U64(offset),32);
            return value;
        }
        const U32 k = split(n);
        // The order matters for an index consumed from left to right.
        const CV a = known(pos,k);
        const CV b = known(pos+k,n-k);
        return combine(key,a,b,false);
    }

    CV walk(U32 pos, U32 n, bool root, U32 lo, U32 hi) {
        if (!ok) return {};
        if (lo == hi) {
            if (used == limit) { ok = false; return {}; }
            CV value;
            if (output) {
                value = known(pos,n);
                std::memcpy(output + 32*U64(used), value.data(), 32);
            } else {
                std::memcpy(value.data(), input + 32*U64(used), 32);
            }
            ++used;
            return value;
        }
        if (indexed && in_row(pos,n)) return known(pos,n);
        if (n == 1) {
            if (output) return known(pos,1);
            if (lo+1 != hi || ids[lo] != pos/PER_ROW) { ok = false; return {}; }
            Bytes raw = data + U64(lo)*ROW_SIZE + U64(pos%PER_ROW)*GROUP*1024;
            return group_cv(key,raw,pos*GROUP);
        }
        const U32 k = split(n);
        // A selected token can intersect both children. Keep it in both.
        const U32 left_hi = std::lower_bound(ids+lo,ids+hi,(pos+k+PER_ROW-1)/PER_ROW)-ids;
        const U32 right_lo = std::lower_bound(ids+lo,ids+hi,(pos+k)/PER_ROW)-ids;
        const CV a = walk(pos,k,false,lo,left_hi);
        const CV b = walk(pos+k,n-k,false,right_lo,hi);
        return combine(key,a,b,root);
    }
};
} // namespace

// Called only after the wrapper validates all sizes, indices and byte order.
extern "C" void groups_cpu(Bytes key, Bytes raw, U32 count, unsigned char *out) {
    CV k;
    std::memcpy(k.data(),key,32);
    for (U32 i=0; i<count*PER_ROW; ++i) {
        CV node = group_cv(k,raw + U64(i)*GROUP*1024,i*GROUP);
        std::memcpy(out + 32*U64(i),node.data(),32);
    }
}

extern "C" int64_t walk_tree(Bytes key, U32 rows, const U32 *selected, U32 n,
        Bytes data, Bytes proof_in, unsigned char *proof_out, U32 cvs,
        unsigned char *root, U32 indexed) {
    if (!rows || rows>UINT32_MAX/CHUNKS_PER_TOKEN || !n || n>rows) return -1;
    for (U32 i=0; i<n; ++i)
        if (selected[i]>=rows || (i && selected[i-1]>=selected[i])) return -1;
    Proof t{{},data,selected,proof_out,proof_in,cvs};
    if (indexed && !proof_out) return -1;
    t.indexed = indexed;
    std::memcpy(t.key.data(),key,32);
    CV result = t.walk(0,rows*PER_ROW,true,0,n);
    if (!t.ok || t.taken != indexed || (!proof_out && t.used!=cvs)) return -1;
    std::memcpy(root,result.data(),32);
    return t.used;
}

// Independent CPU construction for testing the fused CUDA output.
extern "C" int64_t pack_index(Bytes key, U32 rows, Bytes groups, U32 capacity,
                             unsigned char *out) {
    if (!rows || rows>UINT32_MAX/CHUNKS_PER_TOKEN) return -1;
    Proof t{{},groups,nullptr,nullptr,nullptr,0};
    std::memcpy(t.key.data(),key,32);
    U32 used = 0;
    for (U32 pos=0; pos<rows*PER_ROW;) {
        U32 size = 1;
        while (pos % (size*2) == 0 && Proof::in_row(pos,size*2)) size *= 2;
        if (used == capacity) return -1;
        CV node = t.known(pos,size);
        std::memcpy(out+32*U64(used++),node.data(),32);
        pos += size;
    }
    return used;
}
