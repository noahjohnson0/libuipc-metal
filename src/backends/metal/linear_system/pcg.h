#pragma once
#import <Metal/Metal.h>
#include <array>
#include <cstdint>
#include <vector>

namespace uipc::backend::metal {
struct PcgLayout {
    uint32_t dofs, vertices, levels, clusters, bodies, fem_offset, abd_offset;
};
struct PcgBuffers {
    id<MTLBuffer> row, col, values, rhs, cluster_inverse, affine_inverse;
    id<MTLBuffer> mapping, restriction_offsets, restriction_vertices;
};
struct PcgReport {
    std::vector<float> rz;
    double gpu_ms = 0;
    uint32_t iterations = 0;
    uint32_t state = 0; // 1 converged, 2 invalid curvature/residual, 0 iteration cap
    uint64_t temporary_bytes = 0;
};
PcgReport solve_pcg(id<MTLCommandQueue> queue, id<MTLLibrary> library,
                    const PcgBuffers& buffers, const PcgLayout& layout,
                    float tolerance, uint32_t max_iterations, id<MTLBuffer> solution);
enum class PcgArithmetic { Float32, FloatPair };
enum class MasProduct { ScalarOrder, BlockTree };

// rhs, values, affine_inverse and solution use (high, low) FP32 pairs for
// the paired variant. Cluster data and hierarchy indices keep their usual layout.
PcgReport solve_pcg_numerical(id<MTLCommandQueue> queue, id<MTLLibrary> library,
                              const PcgBuffers& buffers, const PcgLayout& layout,
                              float tolerance, uint32_t max_iterations, id<MTLBuffer> solution,
                              PcgArithmetic arithmetic, MasProduct product);
PcgReport solve_pcg_numerical(id<MTLCommandQueue> queue, id<MTLLibrary> library,
                              const PcgBuffers& buffers, const PcgLayout& layout,
                              float tolerance, uint32_t max_iterations, id<MTLBuffer> solution,
                              PcgArithmetic arithmetic, MasProduct product, uint32_t row_lanes);
}
