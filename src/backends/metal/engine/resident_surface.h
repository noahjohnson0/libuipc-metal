#pragma once
#include "resident_encoder.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace resident
{
// Mesh indices stay fixed for the lifetime of the program. Positions and rest
// positions are interleaved high/low float pairs per component. Edges and
// triangles are uint4 leaves in spatial order, with the source index in w.
struct SurfaceMesh
{
    Buffer points, edges, triangles, rest, vertexParams, ownership, mask,
        selfContact, coefficients, settings;
    unsigned bodyCount;
    float    margin;
    bool     canonicalEdgeInZ = false;
    struct Search {
        bool slots = false, atomicRefit = false, simd = false, stride = false;
        unsigned sweptSlots = 32, discreteSlots = 32;
    } search;
};
struct SurfaceProgram
{
    struct List
    {
        Buffer   ids, kinds, count;
        unsigned capacity;
    };
    struct Config
    {
        unsigned ee, left, right, leaves, capacity, cols, swept;
        float    margin;
        unsigned canonicalEdgeInZ, cacheSlots, replay, cooperative;
    };
    id<MTLDevice> d;
    Builder&      build;
    NSDictionary* ps;
    Buffer points, edges, tri, rest, params, ownership, mask, self, coeff,
        settings, tree, cols;
    Buffer frames, invalid, frameRows, rows, types, energies, energyN, partial,
        feasible, one, zero, fatal, go, differ, edgeStart, edgeList, trialConfigs;
    List     active, friction, sweep;
    Buffer   sortIds, sortTypes, arrivals, ranges, totals, cachedIds, cachedTypes, bins;
    SurfaceMesh::Search search;
    unsigned simdWidth = 0, vertices = 0;
    Buffer slotStats = nil;
    bool     ordered;
    bool     evaluateContactEnergy = true;
    // Float-pair friction frames need the kappa*dt^2 table used by the derivative rows.
    Buffer   frameStiffness = nil, refinedFrameRows = nil;
    unsigned canonicalEdgeInZ;
    float    margin;
    unsigned ncols;
    SurfaceProgram(id<MTLDevice>      device,
                   Builder&           builder,
                   NSDictionary*      pipelines,
                   const SurfaceMesh& mesh,
                   unsigned           activeCapacity = 32768,
                   unsigned           sweptCapacity  = 524288,
                   bool               orderContacts  = false)
        : d(device)
        , build(builder)
        , ps(pipelines)
    {
        search = mesh.search;
        ordered = orderContacts;
        vertices = mesh.ownership.length / 8;
        if(search.atomicRefit && !ps[@"surface_device_coherence"])
            throw std::invalid_argument("atomic surface refit requires the Metal 3.2 surface shader");
        if(search.simd){
            id<MTLComputePipelineState> pipeline=ps[@"surface_simd_query"];
            simdWidth=pipeline.threadExecutionWidth;
            if(!simdWidth || simdWidth>128 || 128%simdWidth)
                throw std::invalid_argument("unsupported surface SIMD width");
        }
        canonicalEdgeInZ = mesh.canonicalEdgeInZ;
        if(ordered)
        {
            sortIds   = alloc(d, 16ull * activeCapacity);
            sortTypes = alloc(d, 4ull * activeCapacity);
        }
        points    = mesh.points;
        edges     = mesh.edges;
        tri       = mesh.triangles;
        rest      = mesh.rest;
        params    = mesh.vertexParams;
        ownership = mesh.ownership;
        mask      = mesh.mask;
        self      = mesh.selfContact;
        coeff     = mesh.coefficients;
        settings  = mesh.settings;
        margin    = mesh.margin;
        ncols     = mesh.bodyCount;
        if(!points.length || !edges.length || !tri.length || !ncols
           || mask.length != 4ull * ncols * ncols || !activeCapacity
           || !sweptCapacity || activeCapacity % 128 || sweptCapacity % 128)
            throw std::invalid_argument("invalid surface layout or reduction capacity");
        cols = bytes(d, &ncols, 4);
        tree = alloc(d, 64 * std::bit_ceil((unsigned)std::max(tri.length, edges.length) / 16));
        if(search.atomicRefit){
            arrivals=alloc(d,tree.length/16);
            std::memset(arrivals.contents,0,arrivals.length);
        }
        if(search.slots){
            size_t primitives=std::max(points.length/4,edges.length/16);
            size_t buckets=ordered?4ull*vertices:0;
            size_t maxRanges=std::max(primitives,buckets);
            ranges=alloc(d,8*maxRanges);
            totals=alloc(d,4*((maxRanges+63)/64));
            size_t cacheSlots=std::max(search.discreteSlots,search.sweptSlots);
            if(!search.discreteSlots || !search.sweptSlots || primitives>UINT32_MAX/cacheSlots)
                throw std::invalid_argument("invalid per-primitive slot allocation");
            cachedIds=alloc(d,16*primitives*cacheSlots);
            cachedTypes=alloc(d,4*primitives*cacheSlots);
            if(ordered)bins=alloc(d,4*buckets);
        }
        auto list = [&](unsigned capacity)
        {
            return List{alloc(d, capacity * 16), alloc(d, capacity * 4), alloc(d, 8), capacity};
        };
        active            = list(activeCapacity);
        friction          = list(activeCapacity);
        sweep             = list(sweptCapacity);
        frames            = alloc(d, friction.capacity * 40);
        invalid           = alloc(d, friction.capacity * 4);
        frameRows         = alloc(d, friction.capacity * 64);
        unsigned capacity = active.capacity + friction.capacity;
        rows              = alloc(d, capacity * 96);
        types             = alloc(d, capacity * 4);
        energies          = alloc(d, capacity * 4);
        energyN           = alloc(d, 4);
        partial           = alloc(d, std::max(active.capacity,sweep.capacity) / 128 * 8);
        feasible          = alloc(d, 4);
        fatal             = alloc(d, 4);
        float unity       = 1;
        one               = bytes(d, &unity, 4);
        unsigned z        = 0;
        zero              = bytes(d, &z, 4);
        {
            // Vertex-to-edge index for surface_trial_filter, keyed by the edge's first vertex.
            unsigned  nv = unsigned(ownership.length / 8), ne = unsigned(edges.length / 16);
            auto*     e = static_cast<const uint32_t*>(edges.contents);
            std::vector<uint32_t> start(nv + 1, 0), at(ne);
            for(unsigned k = 0; k < ne; ++k)
            {
                if(e[4 * k] >= nv)
                    throw std::invalid_argument("edge vertex out of range");
                ++start[e[4 * k] + 1];
            }
            for(unsigned v = 0; v < nv; ++v)
                start[v + 1] += start[v];
            std::vector<uint32_t> cursor(start.begin(), start.end() - 1);
            for(unsigned k = 0; k < ne; ++k)
                at[cursor[e[4 * k]]++] = k;
            edgeStart = bytes(d, start.data(), start.size() * 4);
            edgeList  = ne ? bytes(d, at.data(), at.size() * 4) : alloc(d, 4);
            Config c[2];
            for(unsigned ee = 0; ee < 2; ee++)
            {
                unsigned n = unsigned((ee ? edges : tri).length / 16);
                c[ee] = Config{ee, ee ? n : unsigned(points.length / 4), n, std::bit_ceil(n),
                               active.capacity, ncols, 0, margin, canonicalEdgeInZ, 0, 0, unsigned(search.simd)};
            }
            trialConfigs = bytes(d, c, sizeof(c));
        }
        unsigned always   = 1;
        go                = bytes(d, &always, 4);
        differ            = alloc(d, 4);
    }
    static Buffer alloc(id<MTLDevice> d, size_t length)
    {
        Buffer b = [d newBufferWithLength:length
                                  options:MTLResourceStorageModeShared];
        if(!b)
            throw std::bad_alloc();
        return b;
    }
    static Buffer bytes(id<MTLDevice> d, const void* data, size_t length)
    {
        Buffer b = [d newBufferWithBytes:data
                                  length:length
                                 options:MTLResourceStorageModeShared];
        if(!b)
            throw std::bad_alloc();
        return b;
    }
    void run(NSString* name, unsigned n, std::initializer_list<Buffer> args)
    {
        build.dispatch(ps[name], n, args);
    }
    unsigned workers(unsigned n) const {return search.stride?std::min(n,4096u):n;}
    void query(Buffer x, Buffer full, Buffer alpha, List& list, bool swept, Buffer gate = nil)
    {
        run(@"surface_reset", 1, {list.count});
        for(unsigned ee = 0; ee < 2; ee++)
        {
            auto     right = ee ? edges : tri;
            unsigned n = right.length / 16, left = ee ? n : points.length / 4,
                     leaves = std::bit_ceil(n);
            Config c{ee,left,n,leaves,list.capacity,ncols,static_cast<unsigned>(swept),
                     margin,canonicalEdgeInZ,search.slots?(swept?search.sweptSlots:search.discreteSlots):0,0,unsigned(search.simd)};
            auto config = bytes(d, &c, sizeof(c));
            if(search.atomicRefit){
                run(@"surface_refit",leaves,{x,full,right,config,alpha,tree,arrivals});
            }else{
                run(@"surface_leaves", leaves, {x, full, right, config, alpha, tree});
                for(unsigned k = leaves / 2; k; k /= 2)
                    run(@"surface_parents", k, {tree, bytes(d, &k, 4)});
            }
            auto queryPass=[&](Buffer metadata,Buffer ids,Buffer types){
                NSString* kernel=search.simd?@"surface_simd_query":search.slots?@"surface_slot_query":@"surface_query";
                run(kernel,search.simd?left*simdWidth:left,
                    {x,full,right,points,tree,ownership,mask,self,config,alpha,metadata,ids,types,params,rest,gate?gate:go});
            };
            if(search.slots){
                queryPass(ranges,cachedIds,cachedTypes);
                if(slotStats){
                    unsigned bucket=2*unsigned(swept)+ee;
                    run(@"surface_slot_stats",left,{ranges,slotStats,bytes(d,&bucket,4)});
                }
                unsigned blocks=(left+63)/64;
                run(@"surface_scan_ranges",blocks,{ranges,totals,bytes(d,&left,4)});
                run(@"surface_scan_totals",1,{totals,bytes(d,&blocks,4),bytes(d,&list.capacity,4),list.count});
                run(@"surface_pack_slots",left,{ranges,totals,cachedIds,cachedTypes,list.ids,list.kinds,config,list.count});
                c.replay=1;
                config=bytes(d,&c,sizeof(c));
                queryPass(ranges,list.ids,list.kinds);
            }else queryPass(list.count,list.ids,list.kinds);
        }
        run(@"surface_validate", 1, {list.count, fatal});
        if(!swept)
            order(list);
    }
    void order(List& list)
    {
        if(ordered && search.slots){
            unsigned n=4*vertices,blocks=(n+63)/64;
            auto nv=bytes(d,&vertices,4);
            run(@"surface_bin_clear",n,{bins});
            run(@"surface_bin_count",workers(list.capacity),{list.ids,list.kinds,list.count,bins,nv});
            run(@"surface_bin_scan",blocks,{bins,ranges,totals,bytes(d,&n,4)});
            run(@"surface_bin_prefix",1,{totals,bytes(d,&blocks,4)});
            run(@"surface_bin_scatter",workers(list.capacity),{list.ids,list.kinds,list.count,ranges,totals,bins,nv,sortIds,sortTypes});
            run(@"surface_bin_finish",workers(list.capacity),{sortIds,sortTypes,ranges,totals,nv,list.ids,list.kinds,list.count});
        }else if(ordered)
        {
            bool ping = false;
            for(unsigned span = 1; span < list.capacity; span *= 2)
            {
                run(@"surface_merge",
                    workers(list.capacity),
                    {ping ? sortIds : list.ids,
                     ping ? sortTypes : list.kinds,
                     list.count,
                     bytes(d, &span, 4),
                     ping ? list.ids : sortIds,
                     ping ? list.kinds : sortTypes});
                ping = !ping;
            }
            if(ping)
            {
                unsigned span = list.capacity;
                run(@"surface_merge",
                    workers(list.capacity),
                    {sortIds, sortTypes, list.count, bytes(d, &span, 4), list.ids, list.kinds});
            }
        }
    }
    void begin_tick(Buffer previous)
    {
        run(@"surface_reset_error", 1, {fatal});
        query(previous, previous, zero, friction, false);
        run(@"surface_frame_rows",
            workers(friction.capacity),
            {previous, rest, friction.ids, friction.kinds, friction.count, params, ownership, coeff, cols, settings, frameRows});
        if(frameStiffness)
        {
            if(!refinedFrameRows)
                refinedFrameRows = alloc(d, friction.capacity * 128ull);
            run(@"surface_refined_rows",
                friction.capacity,
                {previous, rest, friction.ids, friction.kinds, friction.count, params, ownership, frameStiffness, cols, refinedFrameRows});
            run(@"surface_friction_frame_refined",
                friction.capacity,
                {refinedFrameRows, friction.kinds, friction.count, frames, invalid});
        }
        else
            run(@"surface_friction_frame",
                friction.capacity,
                {frameRows, friction.kinds, friction.count, frames, invalid});
    }
    // reuse: x's vertex coordinates usually equal previous's at the start of a
    // tick, and then the active query repeats begin_tick's friction query.
    // The GPU compares them bit for bit and copies that list only on a match.
    void energy(Buffer x, Buffer previous, bool reuse = false, bool fromSweep = false)
    {
        if(reuse)
        {
            run(@"surface_flag_reset", 1, {differ});
            run(@"surface_same_pose", unsigned(previous.length / 8), {x, previous, differ});
        }
        if(fromSweep)
        {
            // Trial: the step_cap just swept this segment; filter its candidates.
            run(@"surface_reset", 1, {active.count});
            run(@"surface_trial_filter",
                workers(sweep.capacity),
                {x, edges, edgeStart, edgeList, ownership, mask, self, trialConfigs, params, rest,
                 sweep.ids, sweep.kinds, sweep.count, active.count, active.ids, active.kinds, fatal});
            run(@"surface_validate", 1, {active.count, fatal});
            order(active);
        }
        else
            query(x, x, zero, active, false, reuse ? differ : nil);
        if(reuse)
            run(@"surface_copy_list",
                workers(active.capacity),
                {differ, friction.ids, friction.kinds, friction.count, active.ids, active.kinds, active.count});
        unsigned capacity = active.capacity + friction.capacity;
        run(@"surface_energy_size",
            1,
            {active.count, friction.count, bytes(d, &capacity, 4), energyN});
        run(@"surface_normal_rows",
            workers(active.capacity),
            {x, rest, active.ids, active.kinds, active.count, params, ownership, coeff, cols, settings, rows, types});
        run(@"surface_friction_rows",
            workers(friction.capacity),
            {x,
             previous,
             friction.ids,
             friction.kinds,
             friction.count,
             active.count,
             frames,
             invalid,
             ownership,
             coeff,
             cols,
             settings,
             rows,
             types});
        if(evaluateContactEnergy)
            run(@"surface_contact_energy", capacity, {rows, types, energies, energyN});
    }
    void min_toi(Buffer base, Buffer full, List& l, Buffer alpha, unsigned swept, Buffer out)
    {
        unsigned groups = workers(l.capacity) / 128;
        run(@"surface_toi",
            workers(l.capacity),
            {base, full, l.ids, l.kinds, params, l.count, alpha, partial, bytes(d, &l.capacity, 4), bytes(d, &swept, 4)});
        run(@"surface_minimum", 1, {partial, bytes(d, &groups, 4), out});
    }
    // energy(base) publishes its discrete set. Use it to bound the full sweep.
    void step_cap(Buffer base, Buffer full, Buffer cap, Buffer ccd)
    {
        min_toi(base, full, active, one, 0, feasible);
        query(base, full, feasible, sweep, true);
        min_toi(base, full, sweep, feasible, 1, ccd);
        run(@"surface_compose", 1, {feasible, ccd, cap});
    }
};
}  // namespace resident
