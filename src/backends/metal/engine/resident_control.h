// Shared ABI for the GPU scheduler and the encoder that builds its command table.
#pragma once
#ifdef __METAL_VERSION__
using ResidentUInt = metal::uint;
#else
#include <cstdint>
using ResidentUInt = uint32_t;
#endif

namespace resident
{
enum Phase : ResidentUInt
{
    Begin,
    Iterate,
    Check,
    Trial,
    Accept,
    PhaseCount,
    Done,
    Failed
};
struct Range
{
    ResidentUInt location, length;
};
struct State
{
    ResidentUInt phase, solve, trial, converged, pcgIterations, evaluations,
        backtracks, error;
    float alpha;
};
struct PcgState
{
    float        rz, previous, curvature, threshold, tolerance;
    ResidentUInt state, iterations;
};
struct Settings
{
    ResidentUInt solves, pcgLimit, trials, minNewton;
    float translationTolerance, affineTolerance, ccdTolerance, pcgTolerance;
};
struct TrialLayout
{
    ResidentUInt vertices, bodies, femVertices, femOffset, abdOffset;
    float        alpha;
};
struct Trace
{
    ResidentUInt iterations, trials, converged, accepted;
    float        alpha;
};
}  // namespace resident
