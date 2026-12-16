#include "kvproof/challenges/reference.cpp"
extern "C" void edge32(const Byte *seed,const Byte *block,L *state,U r) {
    L k[4]; std::memcpy(k,seed,32);
    const Matrices m(k[1]);
    L z=0,y=0;
    for(U i=0;i<64;++i) {
        const Byte *p=block+i*16;
        z+=term(word(p),word(p+4),word(p+8),word(p+12),k[2],i,state[0]);
    }
    U bits[128];
    m.project(block,8,bits);
    for(U i=0;i<32;++i) {
        const U *p=bits+4*i;
        y+=term(p[0],p[1],p[2],p[3],k[3],i,state[1]);
    }
    state[0]=mix(state[0]+z+L(r)*S);
    state[1]=mix(state[1]+y+L(r)*D);
}
