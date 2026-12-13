#include <metal_stdlib>
using namespace metal;

// Stable reduction of the contact blocks mapped to each Newton 3x3 block.
// A body contributes translation (slot 0) and the three rows of its affine map.
kernel void assemble_contact_blocks(device const float* blocks, device const uint* offsets,
                                    device const uint4* terms, device const packed_float3* local,
                                    device float* out, uint i [[thread_position_in_grid]]) {
    uint block=i/9, row=(i%9)/3, col=i%3;
    float sum=0;
    for(uint j=offsets[block];j<offsets[block+1];++j) {
        uint4 term=terms[j];
        uint left=term.w&3u, right=(term.w>>2)&3u;
        uint a=left ? left-1 : row, b=right ? right-1 : col;
        bool transposed=(term.w&16u)!=0;
        float h=blocks[9*term.x+(transposed ? 3*b+a : 3*a+b)];
        float l=left ? float3(local[term.y])[row] : 1;
        float r=right ? float3(local[term.z])[col] : 1;
        sum+=l*h*r;
    }
    out[i]=sum;
}

#include "../contact/float_float.h"

// Rigid-body diagonal blocks receive many surface contributions. Preserve
// both words through the Jacobian product and stable segmented reduction.
kernel void assemble_contact_blocks_pair(device const float* blocks,device const uint* offsets,
                                         device const uint4* terms,device const DF* local,
                                         device DF* out,uint i [[thread_position_in_grid]]) {
    uint block=i/9,row=i%9/3,col=i%3;
    DF sum;
    for(uint j=offsets[block];j<offsets[block+1];++j) {
        uint4 t=terms[j];
        uint left=t.w&3u,right=(t.w>>2)&3u;
        uint a=left?left-1:row,b=right?right-1:col;
        float h=blocks[9*t.x+((t.w&16u)?3*b+a:3*a+b)];
        DF l=left?local[3*t.y+row]:DF(1),r=right?local[3*t.z+col]:DF(1);
        sum=sum+l*DF(h)*r;
    }
    out[i]=sum;
}

// All bulk material terms, projected contact blocks and contact gradient
// weights are grouped by scalar sparse-matrix or RHS destination.
kernel void assemble_scalar_contributions(device const float4* terms,device const uint* offsets,
                                          device DF* output,uint i [[thread_position_in_grid]]) {
    DF sum;
    for(uint j=offsets[i];j<offsets[i+1];++j) {
        float4 p=terms[j];
        sum=sum+DF(p.x,p.y)*DF(p.z,p.w);
    }
    output[i]=sum;
}
// The same reduction with each routed term read from its material array instead
// of a scattered copy. sources[j] is the route's family<<28|index, or ~0u for a
// template term. terms holds the template with y/z/w of routed terms preset to
// (0,1,0), the values resident_route_material writes, so every p is the same.
kernel void assemble_routed_contributions(device const float4* terms,device const uint* sources,
                                          device const uint* offsets,device const float* fem,
                                          device const float* membrane,device const float* bending,
                                          device const float* affine,device DF* output,
                                          uint i [[thread_position_in_grid]]) {
    DF sum;
    for(uint j=offsets[i];j<offsets[i+1];++j) {
        float4 p=terms[j];
        uint source=sources[j];
        if(source!=0xffffffffu) {
            uint src=source & 0x0fffffffu;
            switch(source>>28){
                case 0:p.x=fem[src];break;
                case 1:p.x=membrane[src];break;
                case 2:p.x=bending[src];break;
                default:p.x=affine[src];break;
            }
        }
        sum=sum+DF(p.x,p.y)*DF(p.z,p.w);
    }
    output[i]=sum;
}
