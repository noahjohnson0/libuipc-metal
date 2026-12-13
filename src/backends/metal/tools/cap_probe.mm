// Replay one exported scene tick on the resident step and report why it stopped.
//   cap_probe <tick-dir> <uipc.metallib> [active-capacity swept-capacity]
// Prints one JSON object: scheduler state, the line-search cap inputs, every surface
// list's {count, overflow} and capacity, and, when the folder has expected_* outputs,
// whether the public outputs are byte-identical to them.
#import "../engine/resident_step.h"
#include "../plugin/surface_options.h"
#include <CommonCrypto/CommonDigest.h>
#include <cstring>
#include <filesystem>
#include <iostream>
using namespace resident;
namespace fs = std::filesystem;
#include "read_scene.h"

static NSData* optional(const fs::path& p)
{
    return [NSData dataWithContentsOfFile:@(p.c_str())];
}

int main(int argc, char** argv)
{
    @autoreleasepool {
        try {
            if(argc != 3 && argc != 5)
                throw std::invalid_argument("cap_probe tick-dir library [active-capacity swept-capacity]");
            fs::path dir = argv[1];
            id<MTLDevice> d = MTLCreateSystemDefaultDevice();
            auto q = [d newCommandQueue];
            NSError* error = nil;
            auto lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error];
            if(!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
            auto ps = make_step_pipelines(d, lib);
            auto [scene, initial] = load_scene(d, dir);
            bool ordered = surface_option("UIPC_ORDERED_CONTACTS", true);
            scene.orderedContacts = ordered;
            scene.surface.search = surface_search_options(ordered, ps[@"surface_device_coherence"] != nil);
            scene.fusedEnergy = true;
            scene.maskedGalerkin = true;
            if(argc == 5) {
                scene.activeCapacity = std::stoul(argv[3]);
                scene.sweptCapacity = std::stoul(argv[4]);
            }
            auto step = make_step(d, ps, scene);
            std::memcpy(scene.base.contents, initial.contents, initial.length);
            unsigned submissions = 0;
            double gpu_ms = 0;
            Program program = step.program;
            const State* st = nullptr;
            for(unsigned budget = 128;; budget = std::min(2 * budget, 8192u)) {
                @autoreleasepool {
                    auto cb = [q commandBuffer];
                    encode_resident(cb, ps[@"resident_schedule"], {program}, budget);
                    [cb commit];
                    [cb waitUntilCompleted];
                    if(cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
                    gpu_ms += 1000 * (cb.GPUEndTime - cb.GPUStartTime);
                }
                ++submissions;
                st = static_cast<const State*>(step.program.state.contents);
                if(st->phase == Done || st->phase == Failed || submissions > 64) break;
                program.prelude.length = 0;
            }
            auto u = [&](NSString* k, unsigned i) { return static_cast<const unsigned*>(step.surface[k].contents)[i]; };
            auto f = [&](NSString* k) { return *static_cast<const float*>(step.surface[k].contents); };
            std::cout.precision(9);
            std::cout << "{\"tick_dir\":\"" << dir.string() << "\",\"ordered\":" << ordered
                      << ",\"phase\":" << st->phase << ",\"error\":" << st->error << ",\"solve\":" << st->solve
                      << ",\"trial\":" << st->trial << ",\"evaluations\":" << st->evaluations
                      << ",\"pcg\":" << st->pcgIterations << ",\"alpha\":" << st->alpha
                      << ",\"submissions\":" << submissions << ",\"gpu_ms\":" << gpu_ms
                      << ",\"feasible\":" << f(@"feasible") << ",\"ccd\":" << f(@"ccd") << ",\"cap\":" << f(@"cap")
                      << ",\"fatal\":" << u(@"fatal", 0)
                      << ",\"capacity\":{\"active\":" << scene.activeCapacity << ",\"swept\":" << scene.sweptCapacity << "}";
            for(NSString* k : @[@"active", @"friction", @"sweep"])
                std::cout << ",\"" << k.UTF8String << "\":[" << u(k, 0) << "," << u(k, 1) << "]";
            if(st->phase == Done) {
                // SHA-256 over counts, accepted pose, incidence and forces.
                auto c = static_cast<const unsigned*>(step.contactCounts.contents);
                size_t n = (size_t(c[0]) + c[1]) * 48;
                CC_SHA256_CTX h;
                CC_SHA256_Init(&h);
                CC_SHA256_Update(&h, c, 8);
                CC_SHA256_Update(&h, step.base.contents, CC_LONG(step.base.length));
                CC_SHA256_Update(&h, step.incidence.contents, CC_LONG(n));
                CC_SHA256_Update(&h, step.force.contents, CC_LONG(n));
                unsigned char md[32];
                CC_SHA256_Final(md, &h);
                char hex[65];
                for(int i = 0; i < 32; ++i) snprintf(hex + 2 * i, 3, "%02x", md[i]);
                std::cout << ",\"outputs_sha256\":\"" << hex << "\"";
            }
            if(auto counts = optional(dir / "expected_counts")) {
                auto c = static_cast<const unsigned*>(counts.bytes);
                size_t n = (size_t(c[0]) + c[1]) * 48;
                auto pose = optional(dir / "expected_pose"), inc = optional(dir / "expected_incidence"),
                     force = optional(dir / "expected_forces");
                bool done = st->phase == Done;
                bool same_counts = done && !std::memcmp(step.contactCounts.contents, counts.bytes, 8);
                bool same_pose = done && pose.length == step.base.length
                                 && !std::memcmp(step.base.contents, pose.bytes, pose.length);
                bool same_inc = same_counts && inc.length == n && !std::memcmp(step.incidence.contents, inc.bytes, n);
                bool same_force = same_counts && force.length == n && !std::memcmp(step.force.contents, force.bytes, n);
                std::cout << ",\"expected\":{\"counts\":" << same_counts << ",\"pose\":" << same_pose
                          << ",\"incidence\":" << same_inc << ",\"forces\":" << same_force << "}";
            }
            std::cout << "}\n";
        } catch(const std::exception& e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    return 0;
}
