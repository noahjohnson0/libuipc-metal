#pragma once
#include "resident_surface.h"
namespace resident
{
// The material graph and partition are scene inputs. The numerical matrix,
// contact graph, both inverses and RHS are overwritten at each Newton base.
struct MaterialPattern
{
    Buffer row, col, indices, rhs, offsets, terms, routes;
};
struct ResidentMatrix
{
    Buffer heads, incident, blocks, forces, invalid, normalRows, mask, counts,
        row, col, owner, values, cap, dense, banks, masError, affError, bodyN,
        affBlocks, affInv, sums, stiffness, precision;
    // Routed scalar assembly: preset template, per-term source and material arrays.
    Buffer routedTerms, termSources, routedFem, routedMembrane, routedBending, routedAffine;
    Buffer          contactCounts;
    // Ordered incidence lists by counting sort (matrix_order_*).
    Buffer orderSizes, orderRanges, orderTotal, orderKeys, orderOwners, orderSorted, orderPartial,
        orderChunks, orderTasks, orderLimits;
    Buffer          restrictionMasks = nil;
    MaterialPattern material;
    SurfaceProgram& surface;
    unsigned        dofs, vertices, nBanks, nBodies, capacity;
    ResidentMatrix(id<MTLDevice>   d,
                   SurfaceProgram& s,
                   MaterialPattern m,
                   Buffer          k,
                   unsigned        n,
                   unsigned        v,
                   unsigned        bankCount,
                   unsigned        bodyCount,
                   unsigned        maxBlocks,
                   size_t          restrictionEntries = 0,
                   unsigned        contactPrecision   = 0)
        : material(m)
        , surface(s)
        , dofs(n)
        , vertices(v)
        , nBanks(bankCount)
        , nBodies(bodyCount)
        , capacity(maxBlocks)
    {
        if(restrictionEntries)
            restrictionMasks = SurfaceProgram::alloc(d, 18 * sizeof(uint32_t) * restrictionEntries);
        stiffness     = k;
        unsigned normalPrecision = contactPrecision & 3;
        precision     = SurfaceProgram::bytes(d, &normalPrecision, 4);
        contactCounts = SurfaceProgram::alloc(d, 8);
        auto allocate = [&](size_t length)
        { return SurfaceProgram::alloc(d, length); };
        auto number = [&](unsigned x) { return SurfaceProgram::bytes(d, &x, 4); };
        unsigned contacts = s.active.capacity + s.friction.capacity, blockRows = n / 3;
        heads      = allocate(4ull * v);
        incident   = allocate(48ull * contacts);
        orderSizes   = allocate(4ull * v);
        orderRanges  = allocate(8ull * v);
        orderTotal   = allocate(4);
        orderKeys    = allocate(16ull * contacts);
        orderOwners  = allocate(orderKeys.length);
        orderSorted  = allocate(orderKeys.length);
        orderPartial = allocate(orderKeys.length);
        orderChunks  = allocate(4);
        // At most one chunk per 4096 links plus one per list longer than 256.
        orderTasks = allocate(8ull * (4ull * contacts / 256 + 2));
        uint32_t limits[4] = {s.active.capacity, s.friction.capacity, contacts, v};
        orderLimits = SurfaceProgram::bytes(d, limits, sizeof(limits));
        blocks     = allocate(720ull * contacts);
        forces     = allocate(48ull * contacts);
        invalid    = allocate(4ull * s.active.capacity);
        normalRows = allocate(128ull * s.active.capacity);
        mask       = allocate(4ull * blockRows * ((blockRows + 31) / 32));
        counts     = allocate(4ull * blockRows);
        row        = allocate(4ull * (blockRows + 1));
        col        = allocate(4ull * capacity);
        owner      = allocate(col.length);
        values     = allocate(72ull * capacity);
        cap        = number(capacity);
        dense      = allocate(8ull * 48 * 48 * nBanks);
        banks      = number(nBanks);
        masError   = allocate(4 * nBanks);
        affError   = allocate(4 * nBodies);
        bodyN      = number(nBodies);
        affBlocks  = allocate(4ull * 144 * nBodies);
        affInv     = allocate(affBlocks.length);
        sums       = allocate(8 * (m.offsets.length / 4 - 1));
        // Invert the routes once. Routed terms keep the template copy's x and get
        // the y/z/w that resident_route_material would write.
        size_t nTerms = m.terms.length / 16;
        routedTerms   = SurfaceProgram::bytes(d, m.terms.contents, m.terms.length);
        termSources   = allocate(4 * nTerms);
        auto source   = static_cast<uint32_t*>(termSources.contents);
        auto preset   = static_cast<float*>(routedTerms.contents);
        std::fill(source, source + nTerms, 0xffffffffu);
        auto route = static_cast<const uint32_t*>(m.routes.contents);
        for(size_t r = 0; r < m.routes.length / 8; ++r)
        {
            uint32_t term = route[2 * r];
            if(term >= nTerms || source[term] != 0xffffffffu)
                throw std::invalid_argument("invalid material route");
            source[term]        = route[2 * r + 1];
            preset[4 * term + 1] = 0.f;
            preset[4 * term + 2] = 1.f;
            preset[4 * term + 3] = 0.f;
        }
    }
    template <class Dispatch>
    void assemble(Dispatch& run,
                  Buffer    x,
                  Buffer    previous,
                  Buffer    local,
                  Buffer    fixed,
                  Buffer    layout,
                  Buffer    rhs,
                  Buffer    inverse,
                  Buffer    affine,
                  Buffer    mapping,
                  Buffer    offsets,
                  Buffer    verticesInBank)
    {
        // The caller has run s.energy(x, previous): the prelude for the first
        // solve, and the accepted trial (committed bitwise into x) afterwards.
        auto& s = surface;
        run(@"matrix_counts", 1, {s.active.count, s.friction.count, contactCounts});
        run(@"surface_refined_rows",
            s.active.capacity,
            {x, s.rest, s.active.ids, s.active.kinds, s.active.count, s.params, s.ownership, stiffness, s.cols, normalRows});
        run(@"surface_normal_derivatives",
            s.active.capacity,
            {normalRows, s.active.kinds, s.active.count, blocks, forces, invalid, s.active.ids, fixed, layout, precision});
        run(@"surface_friction_derivatives",
            s.friction.capacity,
            {s.rows, s.friction.kinds, s.friction.count, s.active.count, blocks, forces});
        run(@"matrix_clear_heads", vertices, {heads});
        run(@"matrix_link",
            s.active.capacity,
            {s.active.ids, s.active.kinds, s.active.count, s.zero, heads, incident});
        run(@"matrix_link",
            s.friction.capacity,
            {s.friction.ids, s.friction.kinds, s.friction.count, s.active.count, heads, incident});
        if(s.ordered)
        {
            // Same lists as matrix_order_links (each vertex's links ascending),
            // without the per-vertex serial mergesort.
            unsigned links = 4 * (s.active.capacity + s.friction.capacity);
            unsigned w     = std::min(links, 16384u);
            w              = (w + 127) / 128 * 128;
            run(@"matrix_order_clear", vertices, {orderSizes, orderChunks});
            run(@"matrix_order_count",
                w,
                {incident, s.active.count, s.friction.count, orderLimits, orderSizes});
            run(@"matrix_order_scan", 128, {orderSizes, orderRanges, orderLimits, orderTotal});
            run(@"matrix_order_scatter",
                w,
                {incident, s.active.count, s.friction.count, orderLimits, orderRanges, orderSizes, orderKeys, orderOwners});
            run(@"matrix_order_rank",
                w,
                {orderKeys, orderOwners, orderRanges, orderTotal, orderSorted, orderChunks, orderTasks});
            run(@"matrix_order_chunks", 128 * 64, {orderKeys, orderChunks, orderTasks, orderPartial});
            run(@"matrix_order_merge", w, {orderPartial, orderOwners, orderRanges, orderTotal, orderSorted});
            run(@"matrix_order_relink", w, {orderSorted, orderOwners, orderRanges, orderTotal, heads, incident});
        }
        run(@"matrix_pattern",
            dofs / 3,
            {heads, incident, material.row, material.col, fixed, layout, mask, counts});
        run(@"matrix_scan", 1, {counts, layout, cap, row, s.fatal});
        run(@"matrix_columns", dofs / 3, {mask, row, layout, col, owner});
        run(@"assemble_routed_contributions",
            sums.length / 8,
            {routedTerms, termSources, material.offsets, routedFem, routedMembrane, routedBending, routedAffine, sums});
        run(@"matrix_values",
            9 * capacity,
            {heads,
             incident,
             blocks,
             local,
             fixed,
             layout,
             material.row,
             material.col,
             material.indices,
             sums,
             row,
             col,
             owner,
             values});
        run(@"matrix_rhs",
            dofs,
            {heads, incident, forces, local, fixed, layout, material.rhs, sums, rhs});
        if(restrictionMasks)
        {
            run(@"matrix_galerkin_masks", verticesInBank.length / sizeof(uint32_t),
                {row, col, layout, mapping, offsets, verticesInBank, restrictionMasks});
            run(@"matrix_galerkin_masked", nBanks * 48 * 48,
                {row, col, values, layout, mapping, offsets, verticesInBank, restrictionMasks, dense});
        }
        else
        {
            run(@"matrix_galerkin", nBanks * 48 * 48,
                {row, col, values, layout, mapping, offsets, verticesInBank, dense});
        }
        run(@"mas_inverse", 128 * nBanks, {dense, banks, inverse, masError});
        run(@"matrix_affine", 144 * nBodies, {row, col, values, layout, affBlocks});
        run(@"affine_inverse", nBodies, {affBlocks, affInv, affError});
        run(@"resident_affine_pair", 144 * nBodies, {affInv, affine});
        run(@"resident_validate_inverse", 1, {masError, banks, affError, bodyN, s.fatal});
    }
};
}  // namespace resident
