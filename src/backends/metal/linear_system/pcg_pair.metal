#include "csr_lanes.h"
#include "../contact/float_float.h"

// Accumulate outer PCG and the affine inverse in paired floats. Keep the
// restricted residual, MAS matrix, cluster product and prolongation in FP32.
struct PairLayout { uint dofs, vertices, levels, clusters, bodies, femOffset, abdOffset; };
struct PairControl { DF rz,previous,curvature,threshold; float tolerance; uint state,iterations; };

kernel void restrict_fem_pair(device const DF* r,device const uint* offsets,
                              device const uint* vertices,device float* restricted,
                              constant PairLayout& l,uint i [[thread_position_in_grid]]) {
    uint node=i/3,axis=i%3,j=offsets[node],end=offsets[node+1];
    float sum=0;
    // Coarse nodes span thousands of vertices: issue each batch's gathers before
    // its adds. The adds keep the same order and expressions as one at a time.
    for(;j+8<=end;j+=8) {
        DF v[8];
        for(uint k=0;k<8;++k) v[k]=r[l.femOffset+3*vertices[j+k]+axis];
        for(uint k=0;k<8;++k) sum+=v[k].h+v[k].l;
    }
    for(;j<end;++j) {
        DF v=r[l.femOffset+3*vertices[j]+axis];
        sum+=v.h+v.l;
    }
    restricted[i]=sum;
}

kernel void prolongate_pair(device const float* correction,device const uint* mapping,
                            device const DF* inverse,device const DF* r,device DF* z,
                            constant PairLayout& l,uint i [[thread_position_in_grid]]) {
    if(i>=l.femOffset && i-l.femOffset<3*l.vertices) {
        uint j=i-l.femOffset;
        float sum=0;
        for(uint k=0;k<l.levels;++k) sum+=correction[3*mapping[k*l.vertices+j/3]+j%3];
        z[i]=DF(sum);
    } else {
        uint j=i-l.abdOffset,base=l.abdOffset+j/12*12;
        DF sum;
        for(uint k=0;k<12;++k) sum=sum+inverse[j*12+k]*r[base+k];
        z[i]=sum;
    }
}

kernel void multiply_csr_pair(device const uint* row,device const uint* col,device const DF* a,
                              device const DF* p,device DF* ap,uint i [[thread_position_in_grid]]) {
    DF sum;
    for(uint j=row[i];j<row[i+1];++j) sum=sum+a[j]*p[col[j]];
    ap[i]=sum;
}

kernel void partial_dot_pair(device const DF* x,device const DF* y,device DF* partial,
                             constant PairLayout& l,uint i [[thread_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    threadgroup float2 terms[128];
    DF value=i<l.dofs ? x[i]*y[i] : DF(0);
    terms[lane]=float2(value.h,value.l);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=64;step;step/=2) {
        if(lane<step) {
            float2 a=terms[lane],b=terms[lane+step];
            DF s=DF(a.x,a.y)+DF(b.x,b.y);
            terms[lane]=float2(s.h,s.l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane) {float2 a=terms[0];partial[group]=DF(a.x,a.y);}
}

kernel void finish_dot_pair(device const DF* partial,device PairControl& c,constant PairLayout& l,
                            constant uint& mode,uint i [[thread_position_in_grid]]) {
    if(i || c.state==2)return;
    DF value;
    for(uint j=0;j<(l.dofs+127)/128;++j) value=value+partial[j];
    bool valid=isfinite(value.h)&&isfinite(value.l);
    if(mode==1) {
        c.curvature=value;
        if(!valid || value<=DF(0))c.state=2;
        return;
    }
    c.previous=c.rz;c.rz=value;
    if(mode==0)c.threshold=DF(c.tolerance)*value;
    else if(mode==2)++c.iterations;
    if(!valid || value<DF(0))c.state=2;
    else c.state=value<=c.threshold?1:0;
}

kernel void update_xr_pair(device DF* x,device DF* r,device const DF* p,
                           device const DF* ap,device const PairControl& c,uint i [[thread_position_in_grid]]) {
    if(c.state)return;
    DF alpha=c.rz/c.curvature;
    x[i]=x[i]+alpha*p[i];r[i]=r[i]-alpha*ap[i];
}

kernel void direction_pair(device DF* p,device const DF* z,device const PairControl& c,
                           constant uint& first,uint i [[thread_position_in_grid]]) {
    if(c.state)return;
    p[i]=first ? z[i] : z[i]+(c.rz/c.previous)*p[i];
}

// A second control changes only local MAS arithmetic order. A three-component
// product is computed per vertex, followed by a balanced 16-vertex sum.
kernel void apply_clusters_blockwise(device const float* inverse,device const float* restricted,
                                     device float* correction,uint i [[thread_position_in_grid]]) {
    uint base=i/48*48;
    float terms[16];
    for(uint j=0;j<16;++j) {
        uint a=48*i+3*j,b=base+3*j;
        terms[j]=fma(inverse[a],restricted[b],
                     fma(inverse[a+1],restricted[b+1],inverse[a+2]*restricted[b+2]));
    }
    for(uint stride=1;stride<16;stride*=2)
        for(uint j=0;j<16;j+=2*stride)terms[j]+=terms[j+stride];
    correction[i]=terms[0];
}

kernel void multiply_csr_pair_lanes(device const uint* row, device const uint* col,
    device const DF* a, device const DF* p, device DF* ap,
    constant uint& teamSize, uint i [[thread_position_in_grid]]) {
    csr_lane_product(row, col, a, p, ap, teamSize, i);
}
