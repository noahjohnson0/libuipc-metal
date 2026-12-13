#include "../contact/float_float.h"
#include "resident_control.h"
using namespace resident;

kernel void resident_schedule(device const State& s, device const Range* table,
                              device Range& range, constant uint& pages) {
    range = s.phase < PhaseCount && (pages==1 || s.solve<pages) ? table[(pages==1?0:s.solve)*PhaseCount+s.phase] : Range{0,0};
}
kernel void resident_reset_pcg(device const float* b, device float* x, device float* r,
                               device PcgState& p, device State& s, device uint& pass, device const Settings& cfg, uint i [[thread_position_in_grid]]) {
    x[i]=0; r[i]=b[i];
    if (!i) { p=PcgState{0,0,0,0,cfg.pcgTolerance,0,0}; s.trial=0; pass=1; }
}
kernel void resident_after_pcg(device State& s, device const PcgState& p,
                              device const Settings& cfg, device TrialLayout& layout) {
    if(p.state==1) { s.phase=Check; s.pcgIterations+=p.iterations; layout.alpha=1; }
    else if(p.state==2 || p.iterations>=cfg.pcgLimit) { s.error=1; s.phase=Failed; }
    else s.phase=Iterate;
}
// The caller supplies the full-step trial and unmodified base. Test all global
// translation components and the nine nontranslation entries of every ABD.
kernel void resident_tolerance(device const DF* base, device const DF* next,
                               device const TrialLayout& layout, device const Settings& cfg,
                               device atomic_uint& converged, uint i [[thread_position_in_grid]]) {
    uint n=3*layout.vertices;
    if(i>=n && (i-n)%12<3)return;
    DF d=next[i]-base[i];
    float v=abs(d.h+d.l),limit=i<n?cfg.translationTolerance:cfg.affineTolerance;
    if(!(v<=limit))atomic_store_explicit(&converged,0,memory_order_relaxed);
}
kernel void resident_start_search(device State& s, device TrialLayout& layout,
                                  device const Settings& cfg, device const float& cap, device const float& ccd, device const uint& pass) {
    if(!(cap>0 && cap<=1)) {s.error=2;s.phase=Failed;return;}
    s.converged=pass && ccd>=cfg.ccdTolerance;
    s.alpha=cap; layout.alpha=cap; s.phase=Trial;
}
kernel void resident_decide(device State& s, device TrialLayout& layout,
                            device const DF& initial, device const DF& energy,
                            device const Settings& cfg) {
    ++s.evaluations; ++s.trial;
    if(!isfinite(initial.h) || !isfinite(initial.l) || !isfinite(energy.h) || !isfinite(energy.l)){
        s.phase=Failed; s.error=3;return;
    }
    if(energy<=initial || s.converged){s.phase=Accept;return;}
    if(s.trial>=cfg.trials){s.phase=Failed;s.error=4;return;}
    ++s.backtracks; s.alpha*=0.5f; layout.alpha=s.alpha;
}
// Begin of a later solve reuses the contact set its accepted trial built on pose.
// Mark the surface fatal (NaN energy, failed tick) unless base is bitwise that pose.
kernel void resident_reuse_check(device const State& s, device const uint2* base, device const uint2* pose,
                                 device uint& fatal, uint i [[thread_position_in_grid]]) {
    if(s.solve && any(base[i]!=pose[i])) fatal=1;
}
kernel void resident_commit_pose(device const DF* pose, device DF* base,
                                 uint i [[thread_position_in_grid]]) { base[i]=pose[i]; }
kernel void resident_next(device State& s, device const PcgState& p, device Trace* trace,
                          device const Settings& cfg) {
    trace[s.solve]=Trace{p.iterations,s.trial,s.converged,1,s.alpha};
    ++s.solve;
    if(s.converged && s.solve-1>=cfg.minNewton)s.phase=Done;
    else if(s.solve==cfg.solves){s.phase=Failed;s.error=5;}
    else s.phase=Begin;
}

// Reduce the additive CCD producer's fractions. Groups may read a GPU-produced
// count smaller than their reserved capacity. An empty set permits the full sweep.
kernel void resident_ccd_groups(device const DF* times,device const uint* status,
                                device const uint& count,device DF* partial,
                                uint i [[thread_position_in_grid]],uint local [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]]){
    threadgroup float2 values[128];
    DF v(1);
    if(i<count){
        DF t=times[i];
        if(status[i]>1 || !isfinite(t.h) || !isfinite(t.l) || t<=DF(0))v=DF(-1);
        else if(t<v)v=t;
    }
    values[local]=float2(v.h,v.l);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint width=64;width;width/=2){
        if(local<width){
            float2 a=values[local],b=values[local+width];
            if(DF(b.x,b.y)<DF(a.x,a.y))values[local]=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!local)partial[group]=DF(values[0].x,values[0].y);
}
kernel void resident_ccd_cap(device const DF* partial,device const uint& count,
                             device const DF& feasible,device const float& cfl,
                             device float& ccd,device float& cap){
    DF f(1);
    for(uint g=0;g<(count+127)/128;++g)if(partial[g]<f)f=partial[g];
    ccd=f.h+f.l;
    DF swept=feasible*f;
    cap=swept.h+swept.l;
    if(f<DF(1))cap=min(cap,cfl);
}
