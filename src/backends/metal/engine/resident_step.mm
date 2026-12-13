#include "resident_step.h"
#include "resident_material.h"
namespace resident
{
NSDictionary* make_step_pipelines(id<MTLDevice> d, id<MTLLibrary> lib)
{
    auto   dict  = [NSMutableDictionary new];
    NSSet* names = [NSSet setWithArray:@[
        @"gather_material",    @"material_energy",
        @"energy_tiles",       @"energy_finish",
        @"reset_pair_solve",   @"publish_pair_status",
        @"paired_trial_alpha", @"paired_trial_step",
        @"restrict_fem_pair",  @"apply_clusters_blockwise",
        @"prolongate_pair",    @"partial_dot_pair",
        @"finish_dot_pair",    @"direction_pair",
        @"update_xr_pair",     @"mas_inverse",
        @"affine_inverse",     @"fem_inertia",
        @"bending_local",      @"membrane_derivatives",
        @"affine_derivatives", @"assemble_scalar_contributions",
        @"assemble_routed_contributions"
    ]];
    for(NSString* name in lib.functionNames)
        if([names containsObject:name] || [name hasPrefix:@"surface_"] ||
           [name hasPrefix:@"matrix_"] || [name hasPrefix:@"resident_"])
            dict[name] = make_pipeline(d, lib, name);
    return dict;
}
StepResult make_step(id<MTLDevice> d, NSDictionary* ps, const StepScene& s, bool history, bool diagnostic)
{
    struct Layout
    {
        unsigned n, vertices, levels, banks, bodies, femOffset, abdOffset;
    };
    auto l = *static_cast<const Layout*>(s.layout.contents);
    auto g = *static_cast<const TrialLayout*>(s.trialLayout.contents);
    if(l.n != 3 * l.vertices + 12 * l.bodies || g.vertices != l.vertices + 8 * l.bodies
       || s.base.length != 8ull * (3 * g.vertices + l.n)
       || s.previous.length != 24ull * g.vertices || s.local.length != 24ull * g.vertices
       || !s.settings.solves || !s.settings.trials)
        throw std::invalid_argument("inconsistent scene buffers");
    Builder builder(d, 512);
    SurfaceProgram surface(d, builder, ps, s.surface, s.activeCapacity, s.sweptCapacity, s.orderedContacts);
    surface.evaluateContactEnergy = !s.fusedEnergy;
    if(s.contactPrecision & 4)
        surface.frameStiffness = s.stiffness;
    MaterialProgram material(d, s.materialModes, s.materialIds);
    ResidentMatrix  matrix(
        d, surface, s.pattern, s.stiffness, l.n, g.vertices, l.banks, l.bodies, s.blockCapacity,
        s.maskedGalerkin ? s.clusterVertices.length / sizeof(uint32_t) : 0, s.contactPrecision);
    matrix.routedFem      = material.df;
    matrix.routedMembrane = material.dm;
    matrix.routedBending  = material.db;
    matrix.routedAffine   = material.da;
    auto alloc  = [&](size_t size) { return SurfaceProgram::alloc(d, size); };
    auto scalar = [&](unsigned x) { return SurfaceProgram::bytes(d, &x, 4); };
    auto run = [&](NSString* key, unsigned size, std::initializer_list<Buffer> buffers)
    {
        if(!ps[key])
            throw std::invalid_argument(key.UTF8String);
        builder.dispatch(ps[key], size, buffers);
    };
    auto settings = SurfaceProgram::bytes(d, &s.settings, sizeof(Settings));
    auto state = alloc(sizeof(State)), pcg = alloc(sizeof(PcgState)),
         numeric = alloc(44);
    auto trace = alloc(s.settings.solves * sizeof(Trace)), pass = alloc(4);
    auto pose     = alloc(s.base.length),
         accepted = history ? alloc(s.settings.solves * s.base.length) : nil;
    auto poseLen = scalar(s.base.length / 8), cfg = alloc(28);
    memcpy(cfg.contents, s.trialLayout.contents, 20);
    auto     matRows   = alloc(s.materialConstants.length);
    unsigned nm        = s.materialKinds.length / 4;
    auto     matEnergy = s.fusedEnergy ? nil : alloc(4 * nm), nmBuf = scalar(nm);
    unsigned tiles =
        (nm + surface.active.capacity + surface.friction.capacity + 127) / 128;
    auto energies = alloc(tiles * 8), tileN = scalar(tiles),
         initialE = alloc(8), trialE = alloc(8);
    unsigned groups = (l.n + 127) / 128;
    auto     x = alloc(8 * l.n), r = alloc(x.length), p = alloc(x.length),
         ap = alloc(x.length), z = alloc(x.length), rhs = alloc(x.length);
    auto restricted = alloc(4ull * 48 * l.banks),
         correction = alloc(restricted.length), dotSums = alloc(8 * groups);
    auto inverse = alloc(4ull * l.banks * 48 * 48), affine = alloc(8ull * l.bodies * 144);
    auto   cap = alloc(4), ccd = alloc(4), pairCap = alloc(8);
    Buffer modes[] = {scalar(0), scalar(1), scalar(2), scalar(3)};
    auto   gather  = [&](Buffer pos)
    {
        run(@"gather_material",
            nm,
            {pos, s.materialIds, s.materialModes, s.materialPredicted, s.materialConstants, matRows});
    };
    auto energy = [&](Buffer out)
    {
        if(s.fusedEnergy) {
            run(@"resident_energy_tiles", tiles * 128,
                {surface.rows, surface.types, surface.energyN, matRows, s.materialKinds, nmBuf, energies});
            run(@"resident_energy_finish", 1, {energies, tileN, surface.fatal, out});
            return;
        }
        run(@"material_energy", nm, {matRows, s.materialKinds, matEnergy});
        run(@"energy_tiles",
            tiles * 128,
            {surface.energies, surface.energyN, matEnergy, nmBuf, energies});
        run(@"energy_finish", 1, {energies, tileN, out});
        run(@"surface_check_energy", 1, {surface.fatal, out});
    };
    if(s.rowLanes != 1 && s.rowLanes != 4 && s.rowLanes != 8 && s.rowLanes != 16)
        throw std::invalid_argument("unsupported resident CSR row width");
    auto width = scalar(s.rowLanes);
    auto multiply = [&](Buffer input) {
        if(s.rowLanes == 1)
            run(@"matrix_product", l.n, {matrix.row, matrix.col, matrix.values, input, ap});
        else
            run(@"matrix_product_lanes", l.n*s.rowLanes, {matrix.row, matrix.col, matrix.values, input, ap, width});
    };
    auto precondition = [&]()
    {
        run(@"restrict_fem_pair",
            48 * l.banks,
            {r, s.clusterOffsets, s.clusterVertices, restricted, s.layout});
        run(@"apply_clusters_blockwise", 48 * l.banks, {inverse, restricted, correction});
        run(@"prolongate_pair", l.n, {correction, s.mapping, affine, r, z, s.layout});
    };
    auto dot = [&](Buffer left, Buffer right, unsigned mode)
    {
        run(@"partial_dot_pair", 128 * groups, {left, right, dotSums, s.layout});
        run(@"finish_dot_pair", 1, {dotSums, numeric, s.layout, modes[mode]});
    };
    auto endPCG = [&]()
    {
        run(@"publish_pair_status", 1, {numeric, pcg});
        run(@"resident_after_pcg", 1, {state, pcg, settings, cfg});
        builder.end_stage();
    };
    auto trial = [&]()
    {
        run(@"paired_trial_alpha", 1, {state, pairCap, cfg});
        run(@"paired_trial_step",
            s.base.length / 8,
            {s.base, x, s.body, s.local, s.fixed, cfg, pose});
    };
    run(@"resident_begin_tick", 1, {state});
    if(s.previousInitial || s.previousFinal)
    {
        if(s.previousInitial.length != s.base.length
           || s.previousFinal.length != s.base.length)
            throw std::invalid_argument("wrong warm Newton state length");
        run(@"resident_predict_newton",
            s.base.length / 8,
            {s.base, s.previousInitial, s.previousFinal});
    }
    surface.begin_tick(s.previous);
    // Contact set and rows of the starting pose. Each later solve begins from
    // the pose its accepted trial evaluated, so Begin reuses that trial's set.
    surface.energy(s.base, s.previous, true);
    builder.end_prelude();
    // A later solve must start from exactly that trial pose; any other base fails the tick.
    run(@"resident_reuse_check", s.base.length / 8, {state, s.base, pose, surface.fatal});
    gather(s.base);
    material.assemble(run,
                      matRows,
                      s.materialIds,
                      s.materialKinds,
                      s.pattern.routes,
                      s.pattern.terms);
    matrix.assemble(
        run, s.base, s.previous, s.local, s.fixed, s.layout, rhs, inverse, affine, s.mapping, s.clusterOffsets, s.clusterVertices);
    energy(initialE);
    NSMutableDictionary* first = [NSMutableDictionary new];
    if(diagnostic)
    {
        NSDictionary* buffers = @{
            @"row" : matrix.row,
            @"col" : matrix.col,
            @"matrix" : matrix.values,
            @"rhs" : rhs,
            @"inverse" : inverse,
            @"affine" : affine,
            @"fem" : material.df,
            @"bend" : material.db,
            @"membrane" : material.dm,
            @"body" : material.da
        };
        for(NSString* key in buffers)
        {
            Buffer src = buffers[key], dest = alloc(src.length);
            run(@"resident_first_system", src.length / 4, {state, src, dest});
            first[key] = dest;
        }
    }
    run(@"reset_pair_solve", l.n, {rhs, x, r, numeric, state, pass, settings});
    precondition();
    dot(r, z, 0);
    if(s.previousDirection)
    {
        if(s.previousDirection.length != x.length)
            throw std::invalid_argument("wrong warm direction length");
        run(@"resident_seed_direction", l.n, {state, s.previousDirection, x});
        multiply(x);
        run(@"resident_seed_residual", l.n, {rhs, ap, r});
        precondition();
        dot(r, z, 3);
    }
    run(@"direction_pair", l.n, {p, z, numeric, modes[1]});
    endPCG();
    if(s.fuseProduct && s.rowLanes == 1){
        run(@"matrix_product_dot",128*groups,{matrix.row,matrix.col,matrix.values,p,ap,dotSums,s.layout});
        run(@"finish_dot_pair",1,{dotSums,numeric,s.layout,modes[1]});
    }else{
        multiply(p);
        dot(p, ap, 1);
    }
    run(@"update_xr_pair", l.n, {x, r, p, ap, numeric});
    precondition();
    dot(r, z, 2);
    run(@"direction_pair", l.n, {p, z, numeric, modes[0]});
    endPCG();
    auto firstDirection = alloc(x.length);
    run(@"resident_save_direction", l.n, {state, x, firstDirection});
    trial();
    run(@"resident_tolerance",
        3 * g.vertices + 12 * g.bodies,
        {s.base, pose, cfg, settings, pass});
    surface.step_cap(s.base, pose, cap, ccd);
    run(@"surface_pair_cap", 1, {cap, pairCap});
    run(@"resident_start_search", 1, {state, cfg, settings, cap, ccd, pass});
    builder.end_stage();
    trial();
    gather(pose);
    surface.energy(pose, s.previous, false, true);
    energy(trialE);
    run(@"resident_decide", 1, {state, cfg, initialE, trialE, settings});
    builder.end_stage();
    run(@"resident_commit_pose", s.base.length / 8, {pose, s.base});
    if(history)
        run(@"resident_save_pose", s.base.length / 8, {state, pose, accepted, poseLen});
    run(@"resident_next", 1, {state, pcg, trace, settings});
    builder.end_stage();
    return {builder.finish(state),
            s.base,
            trace,
            accepted,
            matrix.forces,
            matrix.incident,
            matrix.contactCounts,
            settings,
            firstDirection,
            first,
            @{@"active" : surface.active.count,
              @"friction" : surface.friction.count,
              @"sweep" : surface.sweep.count,
              @"feasible" : surface.feasible,
              @"ccd" : ccd,
              @"cap" : cap,
              @"fatal" : surface.fatal}};
}
}  // namespace resident
