#include "../contact/energy.h"
#include "material_value.h"
#include "../contact/float_float.h"
#include "resident_control.h"
// Coordinate maps and invariant coefficients use the existing energy shader row ABI.
kernel void gather_material(device const DF* pose,device const uint4* ids,device const uint* modes,
                            device const DF* pred,device const float* coeff,device float* rows,
                            uint i [[thread_position_in_grid]]) {
    device float* row=rows+32*i;
    for(uint j=0;j<32;j++)row[j]=coeff[32*i+j];
    uint mode=modes[i];uint4 v=ids[i];
    if(mode==0 || mode>=4){
        for(uint j=0;j<(mode==0?3u:12u);j++)row[j]=(pose[v.x+j]-pred[12*i+j]).h;
    }else if(mode==3){
        for(uint j=0;j<9;j++){DF a=pose[v.x+3+j];row[2*j]=a.h;row[2*j+1]=a.l;}
    }else{
        for(uint j=0;j<(mode==1?9u:6u);j++){
            uint c=j%3;
            uint a=mode==1?(j<3?v.z:j<6?v.x:v.w):(j<3?v.y:v.z);
            DF edge=pose[a+c]-pose[(mode==1?v.y:v.x)+c];
            row[j]=edge.h;
            if(mode==2)row[15+j]=edge.l;
        }
    }
}
// Adapters for the numerical library's paired-float Control and trial layout.
struct PairStatus {DF rz,previous,curvature,threshold;float tolerance;uint state,iterations;};
kernel void reset_pair_solve(device const DF* b, device DF* x, device DF* r, device PairStatus& p,
                             device resident::State& s,device uint& pass, device const resident::Settings& cfg,
                             uint i [[thread_position_in_grid]]){
    x[i]=DF(0); r[i]=b[i];
    if(!i){p=PairStatus{DF(),DF(),DF(),DF(),cfg.pcgTolerance,0,0};s.trial=0;pass=1;}
}
kernel void publish_pair_status(device const PairStatus& p,device resident::PcgState& out){
    out.state=p.state;out.iterations=p.iterations;
}
struct PairLayoutConfig {uint vertices,bodies,femVertices,femOffset,abdOffset; DF alpha;};
kernel void paired_trial_alpha(device const resident::State& s,device const DF& cap,device PairLayoutConfig& layout){
    layout.alpha=s.phase==resident::Check?DF(1):cap*DF(exp2(-float(s.trial)));
}
inline void reduce_energy_tile(float x, threadgroup float2* tile, uint lane, uint group, device DF* partial) {
    tile[lane]=float2(x,0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=64;k;k/=2){
        if(lane<k){float2 a=tile[lane],b=tile[lane+k];DF v=DF(a.x,a.y)+DF(b.x,b.y);tile[lane]=float2(v.h,v.l); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane)partial[group]=DF(tile[0].x,tile[0].y);
}
// Two-float reduction used by the throughput control. Each tile preserves all
// input terms, with a fixed pairwise tree and one final sum in tile order.
kernel void energy_tiles(device const float* contacts,device const uint& nc,
                         device const float* materials,device const uint& nm,
                         device DF* partial,uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]){
    threadgroup float2 tile[128];
    float x=0;
    if(i<nc)x=contacts[i];
    else if(i-nc<nm)x=materials[i-nc];
    reduce_energy_tile(x, tile, lane, group, partial);
}
kernel void energy_finish(device const DF* partial,device const uint& n,device DF& energy){
    DF sum;
    for(uint i=0;i<n;i++)sum=sum+partial[i];
    energy=sum;
}

kernel void resident_begin_tick(device resident::State& state){state={};}
kernel void resident_save_pose(device const resident::State& state,device const DF* pose,
                               device DF* history,constant uint& length,uint i [[thread_position_in_grid]]){
    history[state.solve*length+i]=pose[i];
}
kernel void resident_first_system(device const resident::State& state,device const uint* src,device uint* dest,uint i [[thread_position_in_grid]]){
    if(!state.solve)dest[i]=src[i];
}
kernel void resident_launch_placeholder(device atomic_uint& witness,uint i [[thread_position_in_grid]]){
    if(!i)atomic_fetch_add_explicit(&witness,1,memory_order_relaxed);
}
kernel void resident_launch_schedule(device const resident::Range* ranges,device uint& cursor,device resident::Range& out){
    out=ranges[cursor++];
}
kernel void resident_predict_newton(device DF* base,device const DF* previousInitial,
                                    device const DF* previousFinal,uint i [[thread_position_in_grid]]){
    base[i]=base[i]+(previousFinal[i]-previousInitial[i]);
}
kernel void resident_seed_direction(device const resident::State& s,device const DF* previous,
                                    device DF* x,uint i [[thread_position_in_grid]]){
    x[i]=s.solve==0?previous[i]:DF(0);
}
kernel void resident_seed_residual(device const DF* b,device const DF* ax,device DF* r,uint i [[thread_position_in_grid]]){
    r[i]=b[i]-ax[i];
}
kernel void resident_save_direction(device const resident::State& s,device const DF* x,device DF* first,
                                   uint i [[thread_position_in_grid]]){
    if(s.solve==0)first[i]=x[i];
}

// Concatenate normal, lagged friction, then material rows in the original
// order. Use identical zero padding and tree shape in both energy paths.
kernel void resident_energy_tiles(device const float* contacts, device const uint* contactKinds,
    device const uint& nc, device const float* materials, device const uint* materialKinds,
    device const uint& nm, device DF* partial, uint i [[thread_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup float2 tile[128];
    float value = 0;
    if(i < nc)
        value = contact_energy_at(contacts + 24*i, contactKinds[i]);
    else if(i - nc < nm)
        value = material_value(materials + 32*(i-nc), materialKinds[i-nc]);
    reduce_energy_tile(value, tile, lane, group, partial);
}
kernel void resident_energy_finish(device const DF* partial, device const uint& n,
                                  device const uint& fatal, device DF& out) {
    DF sum;
    for(uint i = 0; i < n; ++i) sum = sum + partial[i];
    out = fatal ? DF(NAN) : sum;
}
