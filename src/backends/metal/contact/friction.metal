#include <metal_stdlib>
#include "float_float.h"
using namespace metal;

// Lagged normal load and tangent basis come from the beginning of the frame.
// Current-minus-previous position is formed before conversion to FP32.
inline void friction_force_at(device const float* p,uint kind,device packed_float3* forces) {
    float u=p[13],v=p[14];
    float4 w;
    if(kind==0)w=float4(1,u+v-1,-u,-v);
    else if(kind==1)w=float4(1-u,u,v-1,-v);
    else if(kind==2)w=float4(1,u-1,-u,0);
    else w=float4(1,-1,0,0);
    float3 displacement=0;
    for(uint j=0;j<4;j++)displacement+=w[j]*float3(p[3*j],p[3*j+1],p[3*j+2]);
    float3 s=float3(p[15],p[16],p[17]),t=float3(p[18],p[19],p[20]);
    float2 local=float2(dot(s,displacement),dot(t,displacement));
    float norm=length(local),eps=p[22];
    float slope=norm>=eps ? 1/norm : (2-norm/eps)/eps;
    float3 f=(kind==1 && p[21]!=0)?float3(0):-p[12]*p[23]*slope*(s*local.x+t*local.y);
    for(uint j=0;j<4;j++)forces[j]=w[j]*f;
}

// One assembled upper triangle per contact. Scalars in row[23] are the physical mu
// here. Frame load already includes dt squared. Each 3x3 block is row-major.
inline void store_friction(device float* r,uint i,float v){r[i]=v;}
inline void store_friction(device DF* r,uint i,float v){r[i]=DF(v);}
template<class T>
inline void friction_blocks_at(device const float* p,uint kind,device T* blocks) {
    float u=p[13], v=p[14];
    float4 w;
    uint n=4;
    if (kind==0) w=float4(1,u+v-1,-u,-v);
    else if (kind==1) w=float4(1-u,u,v-1,-v);
    else if (kind==2) { w=float4(1,u-1,-u,0); n=3; }
    else { w=float4(1,-1,0,0); n=2; }
    float3 s=float3(p[15],p[16],p[17]), t=float3(p[18],p[19],p[20]);
    float3 dx=0;
    for(uint j=0;j<n;++j) dx+=w[j]*float3(p[j*3],p[j*3+1],p[j*3+2]);
    float2 slip=float2(dot(dx,s),dot(dx,t));
    float r=length(slip), eps=p[22];
    float2 direction=r>0 ? slip/r : float2(1,0);
    float3 radial=s*direction.x+t*direction.y, tangent=t*direction.x-s*direction.y;
    float scale=p[21]!=0 ? 0 : p[12]*p[23];
    float dr=scale*2*max(1-r/eps,0.f)/eps;
    float ds=scale*(r>=eps ? 1/r : (2-r/eps)/eps);
    uint offset=0;
    for(uint a=0;a<n;++a) for(uint b=a;b<n;++b)
        for(uint row=0;row<3;++row) for(uint col=0;col<3;++col)
            store_friction(blocks,offset++,w[a]*w[b]*(dr*radial[row]*radial[col]+ds*tangent[row]*tangent[col]));
}

kernel void friction_force(device const float* rows,constant uint& kind,device packed_float3* forces,
                           uint i [[thread_position_in_grid]]){
    friction_force_at(rows+24*i,kind,forces+4*i);
}
kernel void friction_blocks(device const float* rows,constant uint& kind,device float* blocks,
                            uint i [[thread_position_in_grid]]){
    uint n=kind<2?4:kind==2?3:2;
    friction_blocks_at(rows+24*i,kind,blocks+i*n*(n+1)/2*9);
}
kernel void surface_friction_derivatives(device const float* rows,device const uint* kinds,
                                         device const uint& count,device const uint& normals,
                                         device DF* blocks,device packed_float3* forces,
                                         uint i [[thread_position_in_grid]]){
    if(i>=count)return;
    device const float* row=rows+24*(normals+i);
    friction_blocks_at(row,kinds[i],blocks+90*(normals+i));
    friction_force_at(row,kinds[i],forces+4*(normals+i));
}
