#include "../contact/float_float.h"

// Global vertex increments agree with the FEM increments or the affine
// Jacobian applied to a body's 12 solved coordinates. Fixed ABDs retain q0.
struct TrialLayout {uint globalVertices,bodies,femVertices,femOffset,abdOffset;float alpha;};
kernel void trial_step(device const DF* initial,device const float* solution,
                       device const uint* body,device const packed_float3* local,
                       device const uint* fixed,constant TrialLayout& l,
                       device DF* result,uint i [[thread_position_in_grid]]) {
    uint ng=3*l.globalVertices,na=12*l.bodies;
    float dq;
    if(i<ng) {
        uint v=i/3,axis=i%3,b=body[v];
        if(b<l.bodies) {
            uint offset=l.abdOffset+12*b;
            float3 a=float3(solution[offset+3+3*axis],solution[offset+4+3*axis],solution[offset+5+3*axis]);
            dq=fixed[b]?0.f:-(solution[offset+axis]+dot(a,float3(local[v])));
        } else {
            uint fem=b-l.bodies;
            dq=-solution[l.femOffset+3*fem+axis];
        }
    } else if(i<ng+na) {
        uint j=i-ng;dq=fixed[j/12]?0.f:-solution[l.abdOffset+j];
    } else {
        dq=-solution[l.femOffset+i-ng-na];
    }
    result[i]=initial[i]+DF(l.alpha)*DF(dq);
}
