#include "active_class.h"

// One packed, candidate-local pair per thread. Class and four-bit active-vertex
// mask preserve repeated contributions from distinct generating primitives.
kernel void active_simplex(device const DF* rows,constant uint& ee,device uint2* flags,
                           uint i [[thread_position_in_grid]]) {
    device const DF* row=rows+16*i;
    Vec<DF> p[4];
    for(uint j=0;j<4;++j)p[j]={row[3*j],row[3*j+1],row[3*j+2]};
    flags[i]=classify_active(p,ee,row[12],row[13],row[15]);
}
