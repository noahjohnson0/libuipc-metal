#include <metal_stdlib>
using namespace metal;
struct ProductLayout{uint dofs,vertices,levels,banks,bodies,femOffset,abdOffset;};
struct ProductArgs{device const uint* row;device const uint* col;device const float* matrix;
    device const float* p;device float* ap;device float* partial;constant ProductLayout* layout;uint width,reserved;};
kernel void batch_multiply_dot(device const ProductArgs* table,device const uint* selected,constant uint& lanes,
                              uint2 grid [[thread_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                              uint2 group [[threadgroup_position_in_grid]]){
    uint page=selected[grid.y];if(page==0xffffffffu)return;
    device const auto& args=table[page*lanes+grid.y];uint i=grid.x;
    if(i>=args.width)return;
    threadgroup float sums[128];float term=0;
    if(i<args.layout->dofs){
        float sum=0;
        for(uint j=args.row[i];j<args.row[i+1];j++)sum+=args.matrix[j]*args.p[args.col[j]];
        args.ap[i]=sum;term=args.p[i]*sum;
    }
    sums[tid]=term;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint n=64;n;n/=2){if(tid<n)sums[tid]+=sums[tid+n];threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!tid)args.partial[group.x]=sums[0];
}
