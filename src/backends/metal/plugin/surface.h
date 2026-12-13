#pragma once
#include "../engine/resident_surface.h"
#include <pybind11/numpy.h>
#include <memory>

namespace metal_host
{
namespace py = pybind11;
using namespace resident;

struct Surface
{
    id<MTLCommandQueue> queue;
    Builder builder;
    std::unique_ptr<SurfaceProgram> stages;
    Program program;
    Buffer state, previous, base, end, cap, ccd;

    Surface(id<MTLDevice> device, id<MTLCommandQueue> q, id<MTLLibrary> lib, py::list arrays,
            unsigned columns, float margin)
        : queue(q), builder(device, 256)
    {
        std::vector<Buffer> operands;
        for(auto obj : arrays) {
            auto a = py::array::ensure(obj, py::array::c_style);
            if(!a || !a.nbytes()) throw std::invalid_argument("empty surface mesh operand");
            operands.push_back(SurfaceProgram::bytes(device, a.data(), a.nbytes()));
        }
        if(operands.size()!=10) throw std::invalid_argument("incomplete surface mesh");
        SurfaceMesh mesh{operands[0],operands[1],operands[2],operands[3],operands[4],
                         operands[5],operands[6],operands[7],operands[8],operands[9],columns,margin};
        mesh.canonicalEdgeInZ=true;
        NSMutableDictionary* ps = [NSMutableDictionary dictionary];
        for(NSString* name in lib.functionNames)
            if([name hasPrefix:@"surface_"])
                ps[name] = make_pipeline(device,lib,name);
        stages = std::make_unique<SurfaceProgram>(device,builder,ps,mesh);
        previous=SurfaceProgram::alloc(device,mesh.rest.length);
        base=SurfaceProgram::alloc(device,mesh.rest.length);
        end=SurfaceProgram::alloc(device,mesh.rest.length);
        cap=SurfaceProgram::alloc(device,4);
        ccd=SurfaceProgram::alloc(device,4);
        state=SurfaceProgram::alloc(device,sizeof(State));
        stages->begin_tick(previous);
        builder.end_stage();
        stages->energy(base,previous);
        builder.end_stage();
        stages->step_cap(base,end,cap,ccd);
        builder.end_stage();
        for(unsigned i=3;i<PhaseCount;i++) builder.end_stage();
        program=builder.finish(state);
    }

    py::tuple run(unsigned stage, py::array_t<float,py::array::c_style> pose)
    {
        if(stage>2 || size_t(pose.nbytes())!=base.length)
            throw std::invalid_argument("invalid packed surface pose");
        Buffer output = stage==0 ? previous : (stage==1 ? base : end);
        std::memcpy(output.contents,pose.data(),output.length);
        static_cast<State*>(state.contents)->phase=stage;
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            encode_host_wave(cmd,{program});
            [cmd commit];
            [cmd waitUntilCompleted];
            if(cmd.error) throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
            if(*static_cast<unsigned*>(stages->fatal.contents))
                throw std::overflow_error("Metal surface list overflow");
            if(stage==2)
                return py::make_tuple(*static_cast<float*>(cap.contents),*static_cast<float*>(ccd.contents));
            auto& list=stage==0?stages->friction:stages->active;
            unsigned count=*static_cast<unsigned*>(list.count.contents);
            if(count>list.capacity) throw std::overflow_error("invalid surface count");
            auto bytes=[](Buffer b, size_t size){ return py::bytes(static_cast<const char*>(b.contents),size); };
            if(stage==0) {
                auto invalid=static_cast<const unsigned*>(stages->invalid.contents);
                if(std::any_of(invalid,invalid+count,[](unsigned x){return x!=0;}))
                    throw std::runtime_error("invalid initial friction frame");
                return py::make_tuple(bytes(list.ids,16*count),bytes(list.kinds,4*count),
                                      bytes(stages->frames,40*count));
            }
            unsigned n=*static_cast<unsigned*>(stages->energyN.contents);
            return py::make_tuple(bytes(list.ids,16*count),bytes(list.kinds,4*count),bytes(stages->energies,4*n));
        }
    }
};
}
