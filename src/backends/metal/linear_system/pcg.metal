#include "csr_lanes.h"
#include <metal_stdlib>
using namespace metal;

// All FEM lengths and offsets are scalar DOFs unless the name specifies vertices.
struct Layout { uint dofs, vertices, levels, clusters, bodies, femOffset, abdOffset; };
struct Control { float rz, previous, curvature, threshold, tolerance; uint state, iterations; };
kernel void restrict_fem(device const float* r, device const uint* offsets,
                         device const uint* vertices, device float* restricted,
                         constant Layout& l, uint i [[thread_position_in_grid]]) {
    uint node=i/3, axis=i%3;
    float sum=0;
    for(uint j=offsets[node]; j<offsets[node+1]; ++j)
        sum+=r[l.femOffset+3*vertices[j]+axis];
    restricted[i]=sum;
}
kernel void apply_clusters(device const float* inverse,device const float* restricted,
                           device float* correction,uint i [[thread_position_in_grid]]) {
    uint base=(i/48)*48;
    float sum=0;
    for(uint j=0;j<48;++j)sum+=inverse[48*i+j]*restricted[base+j];
    correction[i]=sum;
}
kernel void prolongate(device const float* correction,device const uint* mapping,
                       device const float* inverse,device const float* r,device float* z,
                       constant Layout& l,uint i [[thread_position_in_grid]]) {
    float sum=0;
    if(i>=l.femOffset && i-l.femOffset<3*l.vertices) {
        uint j=i-l.femOffset;
        for(uint k=0;k<l.levels;++k)
            sum+=correction[3*mapping[k*l.vertices+j/3]+j%3];
    } else {
        uint j=i-l.abdOffset, base=l.abdOffset+(j/12)*12;
        for(uint k=0;k<12;++k)sum+=inverse[j*12+k]*r[base+k];
    }
    z[i]=sum;
}
kernel void multiply_csr(device const uint* row,device const uint* col,device const float* a,
                         device const float* p,device float* ap,uint i [[thread_position_in_grid]]) {
    float sum=0;
    for(uint j=row[i];j<row[i+1];++j)sum+=a[j]*p[col[j]];
    ap[i]=sum;
}
kernel void partial_dot(device const float* x,device const float* y,device float* partial,
                        constant Layout& l,uint i [[thread_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],uint g [[threadgroup_position_in_grid]]) {
    threadgroup float terms[128];
    terms[lane]=i<l.dofs?x[i]*y[i]:0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint offset=64;offset;offset/=2) {
        if(lane<offset)terms[lane]+=terms[lane+offset];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane)partial[g]=terms[0];
}
// The final reduction uses the same ordered partials in each mode.
kernel void finish_dot(device const float* partial,device Control& c,constant Layout& l,
                       constant uint& mode,uint i [[thread_position_in_grid]]) {
    if(i || c.state==2) return;
    float value=0;
    for(uint j=0;j<(l.dofs+127)/128;++j)value+=partial[j];
    if(mode==1) {
        c.curvature=value;
        if(!(value>0) || !isfinite(value))c.state=2;
        return;
    }
    c.previous=c.rz;c.rz=value;
    if(mode==0)c.threshold=c.tolerance*abs(value);
    else c.iterations++;
    if(!isfinite(value) || value<0)c.state=2;
    else if(abs(value)<=c.threshold)c.state=1;
}
kernel void update_xr(device float* x,device float* r,device const float* p,
                      device const float* ap,device const Control& c,uint i [[thread_position_in_grid]]) {
    if(c.state)return;
    float alpha=c.rz/c.curvature;
    x[i]+=alpha*p[i]; r[i]-=alpha*ap[i];
}
kernel void direction(device float* p,device const float* z,device const Control& c,
                      constant uint& first,uint i [[thread_position_in_grid]]) {
    if(c.state)return;
    if(first)p[i]=z[i];
    else p[i]=z[i]+(c.rz/c.previous)*p[i];
}

kernel void multiply_csr_lanes(device const uint* row, device const uint* col,
    device const float* a, device const float* p, device float* ap,
    constant uint& teamSize, uint i [[thread_position_in_grid]]) {
    csr_lane_product(row, col, a, p, ap, teamSize, i);
}
