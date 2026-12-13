#include "dispatch.h"
#include "surface.h"
#include "linear.h"
#include "step.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace py = pybind11;

py::object metal_dispatcher(const std::filesystem::path& metallib)
{
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if(!device)
        throw std::runtime_error("No Metal device");
    NSError* error = nil;
    NSURL* url = [NSURL fileURLWithPath:@(metallib.c_str())];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    if(!library)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSMutableDictionary* pipelines = [NSMutableDictionary dictionary];
    auto kernel = py::cpp_function([=](std::string name, size_t n, py::list inputs,
                                 std::vector<size_t> sizes) -> py::list {
        @autoreleasepool {
            NSString* key = @(name.c_str());
            id<MTLComputePipelineState> pipeline = pipelines[key];
            if(!pipeline) {
                NSError* err = nil;
                id<MTLFunction> fn = [library newFunctionWithName:key];
                if(!fn) throw std::runtime_error("Missing kernel " + name);
                pipeline = [device newComputePipelineStateWithFunction:fn error:&err];
                if(!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
                pipelines[key] = pipeline;
            }
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            size_t index = 0;
            for(auto input : inputs) {
                auto a = py::array::ensure(input, py::array::c_style);
                if(!a || !a.nbytes()) throw std::runtime_error("Missing Metal kernel operand");
                id<MTLBuffer> b = [device newBufferWithBytes:a.data() length:a.nbytes()
                                                    options:MTLResourceStorageModeShared];
                if(!b) throw std::bad_alloc();
                [enc setBuffer:b offset:0 atIndex:index++];
            }
            NSMutableArray<id<MTLBuffer>>* outputs = [NSMutableArray array];
            for(size_t size : sizes) {
                id<MTLBuffer> b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                if(!b) throw std::bad_alloc();
                [outputs addObject:b];
                [enc setBuffer:b offset:0 atIndex:index++];
            }
            NSUInteger width = std::min<NSUInteger>(128, pipeline.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if(cmd.error) throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
            py::list result;
            for(id<MTLBuffer> b in outputs)
                result.append(py::bytes(static_cast<const char*>(b.contents), b.length));
            return result;
        }
    });
    auto surface = py::cpp_function([=](py::list arrays, unsigned columns, float margin) {
        auto impl = std::make_shared<metal_host::Surface>(device, queue, library, arrays, columns, margin);
        return py::cpp_function([impl](unsigned stage, py::array_t<float, py::array::c_style> pose) {
            return impl->run(stage, pose);
        });
    });
    auto linear = py::cpp_function([=](metal_host::U32 layout,metal_host::U32 mapping,
                                       metal_host::U32 offsets,metal_host::U32 vertices) {
        auto impl=std::make_shared<metal_host::Linear>(queue,library,layout,mapping,offsets,vertices);
        return py::cpp_function([impl](metal_host::U32 row,metal_host::U32 col,metal_host::F64 values,
                                      metal_host::F64 rhs,float tol,unsigned limit) {
            return impl->solve(row,col,values,rhs,tol,limit);
        });
    });
    auto scene = py::cpp_function([=](py::dict data,unsigned columns,float margin,
                                      unsigned maxNewton,unsigned trials,float xtol,float qtol,
                                      float ccd,float pcg) {
        auto impl=std::make_shared<metal_host::Step>(queue,library,data,columns,margin,
                                                     maxNewton,trials,xtol,qtol,ccd,pcg);
        return py::cpp_function([impl](py::array pose,py::array previous,py::array pred,
                                       py::array constants,unsigned minimum){
            return impl->advance(pose,previous,pred,constants,minimum);
        });
    });
    return py::make_tuple(kernel, surface, linear, scene);
}
