#pragma once
#include "surface_options.h"
#include "../engine/resident_step.h"
#include <pybind11/numpy.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace metal_host
{
namespace py = pybind11;
using namespace resident;

class Step
{
    id<MTLCommandQueue> queue;
    NSDictionary* ps;
    Buffer base,previous,predicted,constants;
    StepScene scene;
    StepResult step;
    unsigned waves = 128;
    unsigned regrowths = 0;
    bool orderedContacts;
    SurfaceMesh::Search search;

    static size_t update(Buffer dst,const py::array& src)
    {
        if(!(src.flags()&py::array::c_style) || size_t(src.nbytes())!=dst.length)
            throw std::invalid_argument("resident tick operand size or stride changed");
        if(src.data()==dst.contents) return 0;
        std::memcpy(dst.contents,src.data(),dst.length);
        return dst.length;
    }

    static py::array shared_input(Buffer buffer, const py::array& original)
    {
        auto info = original.request();
        // The view is valid even if Python retains it after the solver dies.
        py::capsule owner((__bridge_retained void*)buffer, [](void* ptr) {
            id<MTLBuffer> ref = (__bridge_transfer id<MTLBuffer>)ptr;
            (void)ref;
        });
        return py::array(original.dtype(),info.shape,buffer.contents,owner);
    }

public:
    Step(id<MTLCommandQueue> q,id<MTLLibrary> lib,py::dict arrays,unsigned columns,
         float margin,unsigned maxNewton,unsigned maxTrials,float xtol,float qtol,float ccdTol,float pcgTol)
        : queue(q),ps(make_step_pipelines(q.device,lib))
    {
        auto get=[&](const char* name){
            auto a=py::array::ensure(arrays[name],py::array::c_style);
            if(!a || !a.nbytes())throw std::invalid_argument(name);
            return SurfaceProgram::bytes(q.device,a.data(),a.nbytes());
        };
        SurfaceMesh mesh{get("points"),get("edges"),get("triangles"),get("rest"),get("params"),
                         get("ownership"),get("mask"),get("self"),get("coeff"),get("surfaceSettings"),columns,margin};
        mesh.canonicalEdgeInZ=true;
        orderedContacts=surface_option("UIPC_ORDERED_CONTACTS", true);
        search=surface_search_options(orderedContacts, ps[@"surface_device_coherence"] != nil);
        mesh.search=search;
        MaterialPattern pattern{get("row"),get("col"),get("matrixIndices"),get("rhsIndices"),
                                get("termOffsets"),get("terms"),get("routes")};
        base=get("base"); previous=get("previous"); predicted=get("predicted"); constants=get("constants");
        Buffer layout=get("layout");
        auto n=static_cast<const unsigned*>(layout.contents)[0];
        Settings limits{maxNewton,2*n,maxTrials,0,xtol,qtol,ccdTol,pcgTol};
        scene=StepScene{mesh,pattern,get("stiffness"),base,previous,get("ids"),get("modes"),
                        get("kinds"),predicted,constants,layout,get("trialLayout"),get("body"),
                        get("local"),get("fixed"),get("mapping"),get("clusterOffsets"),
                        get("clusterVertices"),limits};
        scene.orderedContacts = orderedContacts;
        // Test hooks: start from smaller lists to exercise the overflow repeat.
        for(auto [name,field]:{std::pair{"UIPC_METAL_ACTIVE_CAPACITY",&scene.activeCapacity},
                               std::pair{"UIPC_METAL_SWEPT_CAPACITY",&scene.sweptCapacity}})
            if(const char* v=std::getenv(name)){
                unsigned long c=std::stoul(v);
                if(!c || c%128 || c>(1ul<<28))throw std::invalid_argument(name);
                *field=unsigned(c);
            }
        scene.fusedEnergy = true;
        scene.maskedGalerkin = true;
        // Opt-in float-pair contact arithmetic (resident_step.h); 0 keeps the FP32 path.
        if(const char* precision = std::getenv("UIPC_CONTACT_PRECISION"))
            scene.contactPrecision = static_cast<unsigned>(std::strtoul(precision, nullptr, 10));
        step=make_step(q.device,ps,scene);
        arrays["predicted"] = shared_input(predicted,arrays["predicted"].cast<py::array>());
        arrays["constants"] = shared_input(constants,arrays["constants"].cast<py::array>());
    }

    // A candidate list that overflows leaves {count 0, overflow 1}; the surface TOI
    // then reports -1 and the scheduler stops. Native IPC grows its candidate
    // buffers and repeats detection. Do the same at tick granularity: rebuild with
    // the overflowing lists doubled and repeat the tick from its saved start pose.
    bool grow_overflowed_lists()
    {
        auto overflow=[&](NSString* k){return static_cast<const unsigned*>(step.surface[k].contents)[1]!=0;};
        bool active=overflow(@"active")||overflow(@"friction"),swept=overflow(@"sweep");
        if(!active && !swept)return false;
        if((active && scene.activeCapacity>(1u<<28)) || (swept && scene.sweptCapacity>(1u<<28)))
            throw std::overflow_error("Metal surface candidate capacity limit");
        if(active)scene.activeCapacity*=2;
        if(swept)scene.sweptCapacity*=2;
        step=make_step(queue.device,ps,scene);
        ++regrowths;
        return true;
    }

    py::tuple advance(py::array pose,py::array prior,py::array pred,py::array material,unsigned minNewton)
    {
        auto start = std::chrono::steady_clock::now();
        size_t uploaded = update(previous,prior);
        uploaded += update(predicted,pred);
        uploaded += update(constants,material);
        uploaded += update(base,pose);
        auto upload_us = std::chrono::duration<double,std::micro>(
            std::chrono::steady_clock::now() - start).count();
        // The step commits accepted poses into base; keep the start pose for a repeat.
        std::vector<char> startPose(static_cast<const char*>(base.contents),
                                    static_cast<const char*>(base.contents)+base.length);
        unsigned submissions=0, repeats=0;
        double gpu_ms=0;
    repeat:
        auto settings=static_cast<Settings*>(step.settings.contents);
        settings->minNewton=minNewton;
        Program program=step.program;
        for(unsigned budget=waves;;budget=std::min(2*budget,8192u)) {
            @autoreleasepool {
                auto cmd=[queue commandBuffer];
                encode_resident(cmd,ps[@"resident_schedule"],{program},budget);
                [cmd commit];[cmd waitUntilCompleted];
                if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
                gpu_ms+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            }
            ++submissions;
            auto state=static_cast<const State*>(step.program.state.contents);
            if(state->phase==Failed && grow_overflowed_lists()){
                std::memcpy(base.contents,startPose.data(),base.length);
                ++repeats;
                goto repeat;
            }
            if(state->phase==Failed)
                throw std::runtime_error("resident Newton failure "+std::to_string(state->error)+
                                         " at solve "+std::to_string(state->solve)+
                                         ", trial "+std::to_string(state->trial));
            if(state->phase!=Done){
                // Continue at the live scheduler state, without resetting friction or Newton.
                program.prelude.length=0;
                continue;
            }
            auto counts=static_cast<const unsigned*>(step.contactCounts.contents);
            size_t n=size_t(counts[0])+counts[1];
            if(n>step.incidence.length/48 || n>step.force.length/48)
                throw std::overflow_error("invalid public contact count");
            auto trace=static_cast<const Trace*>(step.trace.contents);
            unsigned iterations=0;
            for(unsigned i=0;i<state->solve;i++)iterations+=trace[i].iterations;
            // Begin, PCG iterations, check, trial and accept dispatch ranges.
            unsigned used=iterations+3*state->solve+state->evaluations+1;
            waves=std::clamp(used+used/3,32u,8192u);
            auto bytes=[](Buffer b,size_t len){return py::bytes(static_cast<const char*>(b.contents),len);};
            py::dict stats;
            stats["converged"]=true;
            stats["metal_ordered_contacts"]=orderedContacts;
            stats["metal_surface_slots"]=search.slots;
            stats["metal_surface_atomic_refit"]=search.atomicRefit;
            stats["metal_surface_simd"]=search.simd;
            stats["metal_surface_stride"]=search.stride;
            stats["newton_iterations"]=state->solve;
            stats["linear_solver_iterations"]=iterations;
            stats["line_search_trials"]=state->evaluations;
            stats["line_search_backtracks"]=state->backtracks;
            stats["metal_submissions"]=submissions;
            stats["metal_overflow_repeats"]=repeats;
            stats["metal_list_regrowths"]=regrowths;
            stats["metal_active_capacity"]=scene.activeCapacity;
            stats["metal_swept_capacity"]=scene.sweptCapacity;
            auto list=[&](NSString* k){return static_cast<const unsigned*>(step.surface[k].contents)[0];};
            stats["metal_active_candidates"]=list(@"active");
            stats["metal_swept_candidates"]=list(@"sweep");
            stats["metal_input_upload_bytes"]=uploaded;
            stats["metal_input_upload_us"]=upload_us;
            stats["metal_shared_input_bytes"]=previous.length+predicted.length+constants.length+base.length-uploaded;
            stats["metal_output_readback_bytes"]=base.length+2*n*48;
            stats["metal_gpu_ms"]=gpu_ms;
            stats["metal_device_allocated_bytes"]=queue.device.currentAllocatedSize;
            return py::make_tuple(bytes(base,base.length),counts[0],bytes(step.incidence,n*48),
                                  bytes(step.force,n*48),stats);
        }
    }
};
}
