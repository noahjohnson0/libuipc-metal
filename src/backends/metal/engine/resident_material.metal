// Convert the material energy row layout to the native derivative kernel inputs.
#include <metal_stdlib>
using namespace metal;
struct MaterialLayout {uint fem, bend, membrane, affine, femScalarOffset; float stretchMode;};
kernel void resident_material_rows(device const float* rows,device const uint4* ids,
                                  device const uint* kind,constant MaterialLayout& m,
                                  device float4* inertia,device packed_float3* edges,
                                  device uint4* stencil,device float2* bending,
                                  device float* membrane,device float* affine,device uint* affineKind,
                                  uint i [[thread_position_in_grid]]){
    device const float* r=rows+32*i;
    if(i<m.fem){inertia[i]=float4(r[0],r[1],r[2],r[3]);return;}
    uint j=i-m.fem;
    if(j<m.bend){
        for(uint k=0;k<3;k++)edges[3*j+k]=packed_float3(r[3*k],r[3*k+1],r[3*k+2]);
        stencil[j]=(ids[i]-m.femScalarOffset)/3;
        bending[j]=float2(2*r[9],r[10]);return;
    }
    j-=m.bend;
    if(j<m.membrane){
        for(uint k=0;k<32;k++)membrane[32*j+k]=r[k];
        membrane[32*j+25]=m.stretchMode;return;
    }
    j-=m.membrane;
    for(uint k=0;k<32;k++)affine[32*j+k]=r[k];
    affineKind[j]=kind[i];
}
kernel void resident_route_material(device const float* fem,device const float* membrane,
                                    device const float* bending,device const float* affine,
                                    device const uint2* routes,device float4* terms,
                                    uint i [[thread_position_in_grid]]){
    uint2 route=routes[i];
    uint src=route.y & 0x0fffffffu;
    float value;
    switch(route.y>>28){
        case 0:value=fem[src];break;
        case 1:value=membrane[src];break;
        case 2:value=bending[src];break;
        default:value=affine[src];break;
    }
    terms[route.x]=float4(value,0,1,0);
}

kernel void resident_affine_blocks(device const float2* matrix,device const uint* entries,
                                    device float* blocks,uint i [[thread_position_in_grid]]){
    uint j=entries[i];blocks[i]=j==0xffffffffu?0:matrix[j].x;
}
kernel void resident_affine_pair(device const float* inverse,device float2* pair,
                                uint i [[thread_position_in_grid]]){
    pair[i]=float2(inverse[i],0);
}
kernel void resident_validate_inverse(device const uint* masErrors,constant uint& banks,
                                      device const uint* affineErrors,constant uint& bodies,device uint& fatal){
    for(uint j=0;j<banks;j++)if(masErrors[j])fatal=1;
    for(uint j=0;j<bodies;j++)if(affineErrors[j])fatal=1;
}
