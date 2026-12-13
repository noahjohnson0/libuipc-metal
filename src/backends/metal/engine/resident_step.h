#pragma once
#include "resident_matrix.h"
namespace resident
{
struct StepScene
{
    SurfaceMesh     surface;
    MaterialPattern pattern;
    // Paired pose uses [global XYZ, body affine coordinates, FEM XYZ]. The
    // caller updates base, frame-start XYZ and predicted material coordinates
    // before submitting each frame, on the same queue or through a Metal event.
    Buffer stiffness, base, previous, materialIds, materialModes, materialKinds,
        materialPredicted, materialConstants;
    Buffer layout, trialLayout, body, local, fixed, mapping, clusterOffsets, clusterVertices;
    Settings settings;
    unsigned blockCapacity   = 131072;
    // Candidate list capacities. A query that overflows fails the step;
    // callers may rebuild with larger lists and repeat the tick.
    unsigned activeCapacity  = 32768;
    unsigned sweptCapacity   = 524288;
    bool     orderedContacts = false;
    Buffer previousInitial = nil, previousFinal = nil, previousDirection = nil;
    bool fuseProduct=false;
    unsigned rowLanes = 1;
    bool fusedEnergy = false;
    bool maskedGalerkin = false;
    // Bits 0-1, normal contact blocks: 0 FP32, 1 float pairs for contacts touching a free
    // affine body, 2 float pairs for all. Bit 2: float-pair lagged friction frames.
    unsigned contactPrecision = 0;
};
struct StepResult
{
    Program program;
    Buffer base, trace, poseHistory, force, incidence, contactCounts, settings, firstDirection;
    // First Newton matrix is retained only for diagnostic runs.
    NSDictionary<NSString*, id<MTLBuffer>>* firstSystem;
    // Surface list counts {count, overflow}, the line-search cap inputs and
    // the surface error flag, for host diagnosis of a failed step.
    NSDictionary<NSString*, id<MTLBuffer>>* surface = nil;
};
NSDictionary* make_step_pipelines(id<MTLDevice> device, id<MTLLibrary> lib);
StepResult    make_step(id<MTLDevice>    device,
                        NSDictionary*    pipelines,
                        const StepScene& scene,
                        bool             recordAcceptedPoses = false,
                        bool             recordFirstSystem   = false);
}  // namespace resident
