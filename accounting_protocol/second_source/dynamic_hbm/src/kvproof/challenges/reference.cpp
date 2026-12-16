// Independent CPU challenge interpreter, no CUDA functions or host floating point.
// The SM90 dot-product model follows Khattak & Mikaitis (arXiv:2512.07004)
// and the FP16->FP32 H100 parameters in the decode PoC's emulator/tc_profiles.py.
// Only normal, nonzero half operands and bounded normal or zero sums occur here.
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>

namespace {
using U = uint32_t;
using L = uint64_t;
using Byte = uint8_t;
constexpr L G=0x9e3779b97f4a7c15ULL, D=0xd6e8feb86659fd93ULL, S=0xa0761d6478bd642fULL;

L mix(L a) {
    a ^= a >> 30; a *= 0xbf58476d1ce4e5b9ULL;
    a ^= a >> 27; a *= 0x94d049bb133111ebULL;
    return a ^ (a >> 31);
}
U word(const Byte *x) { U v; std::memcpy(&v,x,4); return v; }
L term(U a,U b,U c,U d,L key,U i,L salt) {
    L left = mix(key + (2*i+1)*G) ^ salt, right = mix(key + (2*i+2)*G) ^ salt;
    return L(a + U(left)) * (b + U(left >> 32)) + L(c + U(right)) * (d + U(right >> 32));
}

// A = +/- (8+m) * 2^(e-7-3), B = +/- (1024+f) * 2^(-1-10).
// Form each exact product. Align to the largest raw exponent with 25 fraction
// bits, discard excess low bits on magnitudes and add signs afterwards.
// Normalize once per 16 products, truncating to 24 significand bits.
U dot(U prior, const Byte *a, const uint16_t *b) {
    int ep = int((prior >> 23) & 255) - 127;
    int top = ep;
    for (int j=0; j<16; j++) top=std::max(top, int(a[j]>>3 & 15)-8);
    int64_t sum = 0;
    if (prior && top-ep < 26) {
        sum = ((prior & 0x7fffffU) | 0x800000U) << 2;
        sum >>= top-ep;
        if (prior>>31) sum = -sum;
    }
    for (int j=0; j<16; j++) {
        U prod = (8 + (a[j]&7)) * (1024 + (b[j]&1023));
        int gap = top - (int(a[j]>>3 & 15)-8);
        int64_t p = gap >= 26 ? 0 : (prod << 12) >> gap;
        sum += ((a[j]>>7) ^ (b[j]>>15)) ? -p : p;
    }
    if (!sum) return 0;
    L mag = sum < 0 ? -sum : sum;
    int leading = 63 - __builtin_clzll(mag);
    U frac = ((mag << 23) >> leading) & 0x7fffff;
    return (U(sum < 0)<<31) | (U(top-25+leading+127)<<23) | frac;
}

struct Matrices {
    uint16_t key[8][8][16];
    Matrices(L secret) {
        for (U j=0; j<8; ++j) for (U col=0; col<8; ++col) for (U i=0; i<16; ++i) {
            U thread = col*4 + i%8/2;
            L bits = mix(secret + (j*32+thread+1)*G);
            key[j][col][i] = (bits >> (16*(i%2+2*(i/8)))) & 0x83ff;
        }
    }

    // Undo PTX's register mapping into ordinary 16x16 and 16x8 matrices.
    void project(const Byte *tile,U width,U *out) const {
        U c[16][8]={};
        for (U j=0; j<width/2; ++j) {
            Byte a[16][16];
            for (U row=0; row<16; ++row) for (U i=0; i<16; ++i) {
                U thread = (row%8)*4 + i%8/2;
                U offset = i%2 + (row/8)*2 + (i/8)*4;
                a[row][i] = tile[(j/2)*512 + thread*16 + (j%2)*8 + offset];
            }
            for (U row=0; row<16; ++row) for (U col=0; col<8; ++col)
                c[row][col] = dot(c[row][col],a[row],key[j][col]);
        }
        for (U t=0;t<32;t++) for (U i=0;i<4;i++)
            out[4*t+i] = c[t/4+8*(i/2)][2*(t%4)+i%2];
    }
};

U select(U pattern, U slots, L x, U i) {
    const L word = mix(x + G*(1+(pattern == 2 ? i/8 : i)));
    U chosen = (__uint128_t(word) * (L(slots)*36*(pattern==2?4:32))) >> 64;
    if (pattern == 1) return chosen;
    const U kv = (chosen % 4) / 2;
    const U head = 4*(chosen % 2) + (i%8)/2;
    return chosen/4*32 + head*4 + kv*2 + i%2;
}
} // namespace

// In gathered mode the input has exactly the presumed reads in lane,round
// order. Recompute the full route. The caller must authenticate *all* reads
// against the addresses returned from this function before accepting them.
extern "C" void interpret(const Byte *input,U slots,const Byte *seed,U pattern,U width,U steps,
                          U lanes,L *out,U *indices,U *fp,bool read,bool gathered) {
    L k[4]; std::memcpy(k,seed,32);
    const Matrices m(k[1]);
    const U count = slots * 36 * (32/width);
    #pragma omp parallel for schedule(static) if(lanes >= 32)
    for (U lane=0; lane<lanes; ++lane) {
        L id = k[0]+lane*D, x = mix(id), raw=x, f=mix(k[3]+lane*G);
        U acc[32][4]={};
        Byte block[2048];
        U bag[160], remaining=0, sweep=0;
        for (U r=0; pattern ? r < steps : (r*lanes+lane < count); ++r) {
            const L tid = pattern ? L(lane)*steps+r : L(r)*lanes+lane;
            U tile = 0;
            if (pattern == 3 || pattern == 4 || pattern == 5) {
                if (!remaining) {
                    if (r) ++sweep;
                    U n = slots >> (pattern-3);
                    for (U slot=lane;slot<n;slot+=lanes) bag[remaining++]=slot;
                }
                U choice=(__uint128_t(mix(x+G))*remaining)>>64;
                if (pattern == 3) {
                    U unit=(__uint128_t(mix(x+2*G))*144)>>64;
                    tile=((unit/4)*slots+bag[choice])*32+(unit%2)*16+((unit/2)%2)*2;
                } else if (pattern==4) {
                    U rot=(__uint128_t(mix(k[0]+S*(1+bag[choice])))*9)>>64;
                    tile=4*((rot+sweep)%9)*slots+2*bag[choice];
                } else {
                    U group=bag[choice];
                    U layer0=(__uint128_t(mix(k[0]+S*(group/4+1)))*36)>>64;
                    U slot0=mix(k[1]+D*(group+1))>>62;
                    U layer=(layer0+9*(group%4)+sweep%9)%36;
                    tile=32*(layer*slots+group*4+(slot0+sweep%9)%4);
                }
                bag[choice]=bag[--remaining];
            }
            for (U i=0;i<width;++i) {
                U addr;
                if (pattern == 5) {
                    U kv=i/8;
                    U head=(mix(x+(2+kv)*G)>>63)*4+(i%8)/2;
                    addr=tile+4*head+kv*2+i%2;
                } else if (pattern == 4) {
                    U value=mix(x+(i+2)*G)>>59;
                    U item=width==16?i/2:i;
                    U head=value/4, kv=width==16?i%2:value/2%2;
                    addr=(tile+item%4*slots+item/4)*32 + 4*head+kv*2+value%2;
                } else {
                    addr = pattern == 3 ? tile+4*(i/2)+i%2 :
                        (pattern ? select(pattern,slots,x,i) : U(tid*width+i));
                }
                if (indices) indices[tid*width+i]=addr;
                L pos = gathered ? tid*width+i : addr;
                std::memcpy(block + i*128, input + pos*128,128);
            }
            L z=0,y=0;
            for (U i=0; i<width*8; ++i) {
                const Byte *p = block + i*16;
                if (read) {
                    for (int j=0;j<4;++j) acc[i%32][j] ^= word(p+4*j);
                } else {
                    z += term(word(p),word(p+4),word(p+8),word(p+12),k[2],i,raw);
                }
            }
            if (read) {
                U dep=0;
                for (auto &v:acc) dep += (v[0]^v[1])+(v[2]^v[3]);
                if (pattern) x = mix(id+(r+1)*S+dep);
                continue;
            }
            U bits[128];
            m.project(block,width,bits);
            if (fp) std::memcpy(fp + tid*128,bits,512);
            for (U i=0; i<32; ++i) {
                const U *p = bits + i*4;
                y += term(p[0],p[1],p[2],p[3],k[3],i,f);
            }
            raw = mix(raw+z+(r+1)*S);
            f = mix(f+y+(r+1)*D);
            x = mix(raw + ((f<<23) | (f>>41)));
        }
        if (read) {
            raw = 0;
            for (auto &v:acc) raw ^= (v[0]^v[1]) | (L(v[2]^v[3])<<32);
            f = x;
        }
        out[2*lane]=raw; out[2*lane+1]=f;
    }
}
