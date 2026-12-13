#include "../contact/float_float.h"

// Each list collects the FEM scalar entries mapped to one cluster coefficient.
// Coarse banks can combine many signed entries into a small diagonal value.
kernel void mas_galerkin(device const DF* values, device const uint* offsets,
                         device const uint* entries, device float2* dense,
                         uint i [[thread_position_in_grid]]) {
    DF sum;
    for (uint j=offsets[i]; j<offsets[i+1]; ++j) sum=sum+values[entries[j]];
    dense[i]=float2(sum.h,sum.l);
}

inline DF pair_value(float2 v) { return DF(v.x,v.y); }
inline float2 as_vec(DF v) { return float2(v.h,v.l); }

// One group per 48x48 symmetric block. Sweep each pivot using an immutable
// copy of its column. Padded diagonal entries receive the identity.
kernel void mas_inverse(device const float2* dense, constant uint& bank_count, device float* inverse,
                        device uint* failure, uint bank [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint width [[threads_per_threadgroup]]) {
    threadgroup float2 a[48*48];
    threadgroup float2 column[48];
    threadgroup float2 reciprocal;
    threadgroup uint failed;
    if (bank>=bank_count) return;
    uint base=bank*48*48;
    if (lane==0) failed=0;
    for (uint i=lane; i<48*48; i+=width) {
        uint row=i/48,col=i%48;
        float2 v=dense[base+48*min(row,col)+max(row,col)];
        a[i]=(row==col && all(v==0)) ? float2(1,0) : v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k=0; k<48; ++k) {
        for (uint i=lane; i<48; i+=width) column[i]=a[i*48+k];
        if (lane==0) {
            DF pivot=pair_value(a[k*48+k]);
            if (pivot.h<=0 || !isfinite(pivot.h)) failed=k+1;
            reciprocal=as_vec(DF(1)/pivot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=lane; i<48*48; i+=width) {
            uint r=i/48,c=i%48;
            DF d=pair_value(reciprocal);
            if (r==k && c==k) a[i]=as_vec(DF(0)-d);
            else if (r==k || c==k) a[i]=as_vec(pair_value(column[r==k?c:r])*d);
            else a[i]=as_vec(pair_value(a[i])-pair_value(column[r])*(pair_value(column[c])*d));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane==0) failure[bank]=failed;
    for (uint i=lane; i<48*48; i+=width) inverse[base+i]=-(a[i].x+a[i].y);
}
