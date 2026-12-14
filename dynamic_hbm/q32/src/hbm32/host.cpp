// Bit-level CPU emulator. No CUDA headers, floating point or GPU outputs.
// Reuse the independently developed integer H100 dot model from the 4B tests.
#include "kvproof/challenges/reference.cpp"

extern "C" void run32(const Byte *input,L fixture,const Byte *seed,U sectors,
                       U pattern,U steps,U lanes,U slices,U stride,U read,
                       const U *selection,U selected,L *out,U *indices) {
    L k[4]; std::memcpy(k,seed,32);
    const Matrices m(k[1]);
    const U width=pattern==2 ? 8:16;
    const U group=pattern==2 ? 8:1;
    const U units=sectors/group;
    #pragma omp parallel for schedule(static) if(selected>=8)
    for (U q=0;q<selected;++q) {
        const U lane=selection[q], g=lane%slices;
        const U lo=L(units)*g/slices, hi=L(units)*(g+1)/slices;
        const L id=k[0]+lane*D;
        L x=mix(id), raw=x, f=mix(k[3]+lane*G);
        U acc[32][4]={};
        Byte block[2048];
        for(U r=0;pattern ? r<steps : (L(r)*lanes+lane<sectors/width);++r){
            const L tid=pattern ? L(q)*steps+r : L(r)*lanes+lane;
            for(U i=0;i<width;++i) {
                U addr;
                if(pattern) {
                    const L uniform=mix(x+G*(1+i/group));
                    const U rank=(__uint128_t(uniform)*(hi-lo))>>64;
                    addr=(lo+rank)*group+i%group;
                } else addr=U(tid*width+i);
                if(indices) indices[tid*width+i]=addr;
                if(input) std::memcpy(block+128*i,input+128ull*addr,128);
                else for(int j=0;j<16;++j){
                    L z=mix(fixture+(L(addr)*16+j)*G);
                    std::memcpy(block+128*i+8*j,&z,8);
                }
            }
            L z=0,y=0;
            for(U i=0;i<width*8;++i) {
                const Byte *p=block+i*16;
                if(read) {
                    for(int j=0;j<4;++j) acc[i%32][j]^=word(p+4*j);
                } else {
                    z+=term(word(p),word(p+4),word(p+8),word(p+12),k[2],i,raw);
                }
            }
            if(read){
                U dep=0;
                for(auto &v:acc) dep+=(v[0]^v[1])+(v[2]^v[3]);
                if(pattern) x=mix(id+(r+1)*S+dep);
                continue;
            }
            U bits[128];
            m.project(block,width,bits);
            for(U i=0;i<32;++i) {
                const U *p=bits+4*i;
                y+=term(p[0],p[1],p[2],p[3],k[3],i,f);
            }
            raw=mix(raw+z+(r+1)*S);
            f=mix(f+y+(r+1)*D);
            x=mix(raw+((f<<23)|(f>>41)));
            if(stride && !((r+1)%stride)) {
                L *v=out+2*(L(r/stride)*selected+q);
                v[0]=raw; v[1]=f;
            }
        }
        if(read) {
            raw=0;
            for(auto &v:acc) raw^=(v[0]^v[1])|(L(v[2]^v[3])<<32);
            f=x;
        }
        if(read || !stride) { out[2*q]=raw; out[2*q+1]=f; }
    }
}
