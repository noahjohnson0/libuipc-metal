#pragma once
#include "resident_surface.h"
namespace resident
{
// The solver supplies the current pose and stable material connectivity/parameters.
struct MaterialProgram
{
    struct Layout
    {
        unsigned fem, bend, membrane, affine, femScalarOffset;
        float    stretchMode;
    };
    Layout m;
    Buffer layout, inertia, edges, stencil, bendCoeffs, membrane, affine, kind,
        df, dm, db, da, bendCount;
    MaterialProgram(id<MTLDevice> device, Buffer modes, Buffer ids)
    {
        auto mode = static_cast<const unsigned*>(modes.contents);
        auto n    = modes.length / 4;
        m         = {};
        for(size_t i = 0; i < n; ++i)
        {
            if(mode[i] == 0)
                ++m.fem;
            else if(mode[i] == 1)
                ++m.bend;
            else if(mode[i] == 2)
                ++m.membrane;
            else
                ++m.affine;
            if(mode[i] > 5 || (i && mode[i] < mode[i - 1]))
                throw std::invalid_argument("invalid material row order");
        }
        m.femScalarOffset = static_cast<const unsigned*>(ids.contents)[0];
        m.stretchMode     = 2.f;
        layout            = SurfaceProgram::bytes(device, &m, sizeof(m));
        bendCount         = SurfaceProgram::bytes(device, &m.bend, sizeof(m.bend));
        auto floats       = [&](unsigned count)
        { return SurfaceProgram::alloc(device, 4ull * count); };
        inertia    = floats(4 * m.fem);
        edges      = floats(9 * m.bend);
        stencil    = floats(4 * m.bend);
        bendCoeffs = floats(2 * m.bend);
        membrane   = floats(32 * m.membrane);
        affine     = floats(32 * m.affine);
        kind       = floats(m.affine);
        df         = floats(4 * m.fem);
        dm         = floats(63 * m.membrane);
        db         = floats(102 * m.bend);
        da         = floats(156 * m.affine);
    }
    template <class Dispatch>
    void assemble(Dispatch& run, Buffer rows, Buffer ids, Buffer types, Buffer routes, Buffer terms)
    {
        run(@"resident_material_rows",
            m.fem + m.bend + m.membrane + m.affine,
            {rows, ids, types, layout, inertia, edges, stencil, bendCoeffs, membrane, affine, kind});
        run(@"fem_inertia", m.fem, {inertia, df});
        // 16 lanes per hinge, padded to whole 32-lane SIMD groups (see cloth.metal).
        run(@"resident_bending_coop", (16 * m.bend + 31) / 32 * 32,
            {edges, stencil, bendCoeffs, db, bendCount});
        run(@"membrane_derivatives", m.membrane, {membrane, dm});
        run(@"affine_derivatives", m.affine, {affine, kind, da});
        // The matrix reads the routed terms straight from df/dm/db/da
        // (assemble_routed_contributions); resident_route_material is not dispatched.
    }
};
}  // namespace resident
