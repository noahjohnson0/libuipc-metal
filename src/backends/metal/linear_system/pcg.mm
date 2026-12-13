#include "pcg.h"
#include <algorithm>
#include <initializer_list>
#include <stdexcept>
namespace uipc::backend::metal {
namespace {
template<class Scalar> struct NumericalControl {
    Scalar rz, previous, curvature, threshold;
    float tolerance;
    uint32_t state, iterations;
};
struct FloatPair {float high, low;};
inline float high_part(float v) {return v;}
inline float high_part(FloatPair v) {return v.high;}
class Encoder {
  public:
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString*,id<MTLComputePipelineState>>* pipelines;
    id<MTLCommandBuffer> buffer;
    id<MTLComputeCommandEncoder> encoder;

    Encoder(id<MTLCommandQueue> q, id<MTLLibrary> library, bool paired, bool blockwise, uint32_t lanes) : queue(q) {
        pipelines=[NSMutableDictionary new];
        for(NSString* name in @[@"restrict_fem",@"apply_clusters",@"prolongate",@"multiply_csr",
                                @"partial_dot",@"finish_dot",@"update_xr",@"direction"]) {
            NSError* error=nil;
            NSString* function=name;
            if([name isEqualToString:@"apply_clusters"]) {
                if(blockwise)function=@"apply_clusters_blockwise";
            } else if(paired)function=[name stringByAppendingString:@"_pair"];
            if(lanes > 1 && [name isEqualToString:@"multiply_csr"])
                function = [function stringByAppendingString:@"_lanes"];
            auto fn=[library newFunctionWithName:function];
            if(!fn)throw std::runtime_error(function.UTF8String);
            auto pipeline=[q.device newComputePipelineStateWithFunction:fn error:&error];
            if(!pipeline)throw std::runtime_error(error.localizedDescription.UTF8String);
            pipelines[name]=pipeline;
        }
    }
    void begin() { buffer=[queue commandBuffer]; encoder=[buffer computeCommandEncoder]; }
    void run(NSString* name, uint32_t n, std::initializer_list<id<MTLBuffer>> args,
             const PcgLayout* layout=nullptr, const uint32_t* flag=nullptr) {
        auto p=pipelines[name];
        [encoder setComputePipelineState:p];
        NSUInteger i=0;
        for(auto arg:args)[encoder setBuffer:arg offset:0 atIndex:i++];
        if(layout)[encoder setBytes:layout length:sizeof(*layout) atIndex:i++];
        if(flag)[encoder setBytes:flag length:sizeof(*flag) atIndex:i++];
        [encoder dispatchThreads:MTLSizeMake(n,1,1)
             threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(128,n),1,1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    double finish() {
        [encoder endEncoding];[buffer commit];[buffer waitUntilCompleted];
        if(buffer.status!=MTLCommandBufferStatusCompleted)
            throw std::runtime_error(buffer.error.localizedDescription.UTF8String);
        return 1000.0*(buffer.GPUEndTime-buffer.GPUStartTime);
    }
};
}
template<class Scalar> static PcgReport solve_numeric(id<MTLCommandQueue> queue,id<MTLLibrary> lib,const PcgBuffers& b,
                    const PcgLayout& l,float tolerance,uint32_t max_iterations,id<MTLBuffer> x,bool blockwise,uint32_t lanes) {
    using Control=NumericalControl<Scalar>;
    const size_t vector_bytes=sizeof(Scalar)*l.dofs;
    if(!l.dofs || !l.clusters || !l.levels || 3*l.vertices+12*l.bodies!=l.dofs
       || x.length<vector_bytes || b.rhs.length<vector_bytes || !(tolerance>0))
        throw std::invalid_argument("invalid PCG dimensions or tolerance");
    if(lanes != 1 && lanes != 4 && lanes != 8 && lanes != 16)
        throw std::invalid_argument("CSR row width must be 1, 4, 8 or 16");
    PcgReport report;
    auto allocate=[&](size_t bytes,MTLResourceOptions storage) {
        id<MTLBuffer> tmp=[queue.device newBufferWithLength:bytes options:storage];
        if(!tmp)throw std::bad_alloc();
        report.temporary_bytes+=tmp.allocatedSize;
        return tmp;
    };
    auto floats=[&](size_t count){return allocate(count*4,MTLResourceStorageModePrivate);};
    auto scalars=[&](size_t n){return allocate(sizeof(Scalar)*n,MTLResourceStorageModePrivate);};
    auto r=scalars(l.dofs),p=scalars(l.dofs),ap=scalars(l.dofs),z=scalars(l.dofs);
    auto restricted=floats(48*l.clusters),correction=floats(48*l.clusters);
    auto partial=scalars((l.dofs+127)/128);
    auto state=allocate(sizeof(Control),MTLResourceStorageModeShared);
    auto control=static_cast<Control*>(state.contents);
    *control={};control->tolerance=tolerance;
    Encoder e(queue,lib,sizeof(Scalar)==sizeof(FloatPair),blockwise,lanes);
    auto apply=[&]{
        e.run(@"restrict_fem",48*l.clusters,{r,b.restriction_offsets,b.restriction_vertices,restricted},&l);
        e.run(@"apply_clusters",48*l.clusters,{b.cluster_inverse,restricted,correction});
        e.run(@"prolongate",l.dofs,{correction,b.mapping,b.affine_inverse,r,z},&l);
    };
    auto dot=[&](id<MTLBuffer> a,id<MTLBuffer> v,uint32_t mode) {
        e.run(@"partial_dot",128*((l.dofs+127)/128),{a,v,partial},&l);
        e.run(@"finish_dot",1,{partial,state},&l,&mode);
    };
    auto init=[queue commandBuffer];auto blit=[init blitCommandEncoder];
    [blit fillBuffer:x range:NSMakeRange(0,vector_bytes) value:0];
    [blit copyFromBuffer:b.rhs sourceOffset:0 toBuffer:r destinationOffset:0 size:vector_bytes];
    [blit endEncoding];[init commit];
    uint32_t first=1;
    e.begin(); apply();dot(r,z,0);e.run(@"direction",l.dofs,{p,z,state},nullptr,&first);
    report.gpu_ms+=e.finish();
    if(init.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("PCG initialization failed");
    report.gpu_ms+=1000*(init.GPUEndTime-init.GPUStartTime);
    report.rz.push_back(high_part(control->rz));first=0;
    while(!control->state && control->iterations<max_iterations) {
        @autoreleasepool {
            e.begin();e.run(@"multiply_csr",l.dofs*lanes,{b.row,b.col,b.values,p,ap},nullptr,lanes>1?&lanes:nullptr);
            dot(p,ap,1);e.run(@"update_xr",l.dofs,{x,r,p,ap,state});apply();dot(r,z,2);
            e.run(@"direction",l.dofs,{p,z,state},nullptr,&first);
            report.gpu_ms+=e.finish();
            report.rz.push_back(high_part(control->rz));
        }
    }
    report.iterations=control->iterations;report.state=control->state;
    return report;
}

PcgReport solve_pcg_numerical(id<MTLCommandQueue> queue,id<MTLLibrary> lib,const PcgBuffers& b,
                              const PcgLayout& l,float tolerance,uint32_t cap,id<MTLBuffer> x,
                              PcgArithmetic arithmetic,MasProduct product,uint32_t lanes) {
    bool blockwise=product==MasProduct::BlockTree;
    if(arithmetic==PcgArithmetic::FloatPair)return solve_numeric<FloatPair>(queue,lib,b,l,tolerance,cap,x,blockwise,lanes);
    return solve_numeric<float>(queue,lib,b,l,tolerance,cap,x,blockwise,lanes);
}
PcgReport solve_pcg_numerical(id<MTLCommandQueue> queue,id<MTLLibrary> lib,const PcgBuffers& b,
                              const PcgLayout& l,float tolerance,uint32_t cap,id<MTLBuffer> x,
                              PcgArithmetic arithmetic,MasProduct product) {
    return solve_pcg_numerical(queue,lib,b,l,tolerance,cap,x,arithmetic,product,1);
}
PcgReport solve_pcg(id<MTLCommandQueue> queue,id<MTLLibrary> lib,const PcgBuffers& b,
                    const PcgLayout& l,float tolerance,uint32_t cap,id<MTLBuffer> x) {
    return solve_numeric<float>(queue,lib,b,l,tolerance,cap,x,false,1);
}
}
