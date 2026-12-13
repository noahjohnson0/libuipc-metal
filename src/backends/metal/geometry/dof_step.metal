#include "../contact/float_float.h"

struct PairTrialLayout {
    uint global_vertices,bodies,fem_vertices,fem_offset,abd_offset;
    DF alpha;
};

// Numerical trial map for a paired PCG direction. Output layout matches trial_step.
kernel void paired_trial_step(device const DF* initial,device const DF* solution,
                              device const uint* body,device const DF* local,
                              device const uint* fixed,constant PairTrialLayout& layout,
                              device DF* result,uint i [[thread_position_in_grid]]) {
    uint ng=3*layout.global_vertices,na=12*layout.bodies;
    DF change;
    if(i<ng) {
        uint v=i/3,axis=i%3,b=body[v];
        if(b<layout.bodies && !fixed[b]) {
            uint start=layout.abd_offset+12*b;
            change=solution[start+axis];
            for(uint j=0;j<3;++j)change=change+solution[start+3+3*axis+j]*local[3*v+j];
        } else if(b>=layout.bodies) change=solution[layout.fem_offset+3*(b-layout.bodies)+axis];
    } else if(i<ng+na) {
        uint j=i-ng;
        if(!fixed[j/12])change=solution[layout.abd_offset+j];
    } else change=solution[layout.fem_offset+i-ng-na];
    result[i]=initial[i]-layout.alpha*change;
}
