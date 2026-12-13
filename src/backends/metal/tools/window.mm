#import "../engine/resident_step.h"
#include "../engine/batch/encoder.h"
#include "../plugin/surface_options.h"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
using namespace resident;
namespace fs = std::filesystem;
#include "read_scene.h"

static auto ns()
{
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

static id<MTLLibrary> load_library(id<MTLDevice> device, const char* path)
{
    NSError* error = nil;
    auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
    if(!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
    return lib;
}

struct Frame
{
    std::array<NSData*, 5> inputs;
    std::array<NSData*, 4> outputs;
};

static NSData* load(const fs::path& folder, const char* name)
{
    auto data = [NSData dataWithContentsOfFile:@((folder / name).c_str())];
    if(!data) throw std::runtime_error((folder / name).string());
    return data;
}

static void replay(const fs::path& root, const char* library, const char* gridLibrary,
                   unsigned lanes, unsigned first, unsigned length)
{
    if(!lanes || !length) throw std::invalid_argument("empty batch or frame window");
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    auto q = [d newCommandQueue];
    auto pipelines = make_step_pipelines(d, load_library(d, library));
    auto [scene, initial] = load_scene(d, root/("tick-"+std::to_string(first)));
    scene.orderedContacts = true;
    scene.surface.search = surface_search_options(true, pipelines[@"surface_device_coherence"] != nil);
    scene.fusedEnergy = true;
    scene.maskedGalerkin = true;
    auto step = make_step(d, pipelines, scene);
    std::unique_ptr<Batch> batch;
    if(lanes > 1)
        batch = std::make_unique<Batch>(d, load_library(d, gridLibrary), step.program, lanes);

    std::vector<Frame> frames;
    std::array<Buffer, 5> inputs = {scene.base, scene.previous, scene.materialPredicted,
                                    scene.materialConstants, step.settings};
    std::array<Buffer, 4> outputs = {step.contactCounts,scene.base,step.incidence,step.force};
    for(unsigned i=0; i<length; ++i) {
        auto dir = root / ("tick-" + std::to_string(first+i));
        Frame frame{{load(dir,"initial"), load(dir,"previous"), load(dir,"mat_pred"),
                     load(dir,"mat_static"), load(dir,"newton")},
                    {load(dir,"expected_counts"), load(dir,"expected_pose"),
                     load(dir,"expected_incidence"), load(dir,"expected_forces")}};
        for(unsigned j=0; j<inputs.size(); ++j)
            if(frame.inputs[j].length != inputs[j].length) throw std::runtime_error("input extent changed");
        if(frame.outputs[0].length != 8 || frame.outputs[1].length != scene.base.length)
            throw std::runtime_error("invalid expected counts or pose");
        const auto* counts = static_cast<const uint32_t*>(frame.outputs[0].bytes);
        size_t bytes = (size_t(counts[0])+counts[1])*48;
        for(unsigned j=2; j<outputs.size(); ++j)
            if(frame.outputs[j].length != bytes || bytes>outputs[j].length)
                throw std::runtime_error("invalid expected public contact extent");
        frames.push_back(frame);
    }
    auto address = [&](Buffer field, unsigned lane) {
        return batch ? batch->contents(field,lane) : field.contents;
    };
    // Each lane visits every frame exactly once. Distinct offsets exercise divergence.
    auto frameAt = [&](unsigned t, unsigned lane) -> const Frame& {
        return frames[(t+size_t(lane)*length/lanes)%length];
    };
    for(unsigned pass=0; pass<=length; ++pass) @autoreleasepool {
        unsigned t = pass ? pass-1 : 0;
        auto begin = ns();
        for(unsigned lane=0; lane<lanes; ++lane) {
            const auto& f = frameAt(t,lane);
            for(unsigned j=0; j<inputs.size(); ++j)
                memcpy(address(inputs[j],lane), f.inputs[j].bytes, inputs[j].length);
        }
        auto submitted = ns();
        auto cb = [q commandBuffer];
        // One submission per step: the scheduler budget must cover the step's longest
        // phase sequence (PCG iterations + 3 per Newton solve + trials + 1). The default
        // covers the recorded workload. WINDOW_WAVES raises it for harder scenes.
        static const unsigned waves = std::getenv("WINDOW_WAVES") ? std::stoul(std::getenv("WINDOW_WAVES")) : 384;
        if(batch) batch->encode(cb,waves);
        else encode_resident(cb,pipelines[@"resident_schedule"],{step.program},waves);
        [cb commit];
        [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        auto complete = ns();
        unsigned newton=0, pcg=0, trials=0;
        for(unsigned lane=0; lane<lanes; ++lane) {
            const auto& f = frameAt(t,lane);
            auto st=static_cast<const State*>(address(step.program.state,lane));
            if(st->phase!=Done || st->error)
                throw std::runtime_error("unfinished solve at frame "+std::to_string(t)+" lane "+std::to_string(lane));
            newton+=st->solve; pcg+=st->pcgIterations; trials+=st->evaluations;
            for(unsigned j=0; j<outputs.size(); ++j)
                if(f.outputs[j].length && memcmp(address(outputs[j],lane),f.outputs[j].bytes,f.outputs[j].length))
                    throw std::runtime_error("public output mismatch at tick "+std::to_string(first+(t+size_t(lane)*length/lanes)%length)
                                             +" lane "+std::to_string(lane)+" field "+std::to_string(j));
        }
        auto end = ns();
        std::cout << "{\"warmup\":" << (pass ? "false" : "true") << ",\"index\":" << t
                  << ",\"lanes\":" << lanes << ",\"verified_lanes\":" << lanes
                  << ",\"begin_ns\":" << begin << ",\"encode_ns\":" << submitted
                  << ",\"complete_ns\":" << complete << ",\"end_ns\":" << end
                  << ",\"gpu_ms\":" << 1000*(cb.GPUEndTime-cb.GPUStartTime)
                  << ",\"newton\":" << newton << ",\"pcg\":" << pcg << ",\"trials\":" << trials << "}\n";
    }
}

int main(int argc, char** argv)
{
    @autoreleasepool {
        try {
            if(argc!=7) throw std::invalid_argument("window frames library grid-library lanes first count");
            replay(argv[1],argv[2],argv[3],std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]));
        } catch(const std::exception& e) {
            std::cerr<<e.what()<<"\n"; return 1;
        }
    }
    return 0;
}
