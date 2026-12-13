#include "../contact/active_class.h"
#include "../contact/additive_ccd.h"

// Triangle and edge trees have a stable, Morton-sorted rest-mesh leaf order.
// Every query refits them at the current pose; padded leaves have empty bounds.
struct Box { float4 lo,hi; };
struct SurfaceConfig {uint ee,leftCount,rightCount,leaves,capacity,cols,swept;float margin;uint canonicalEdgeInZ,cacheSlots,replay,cooperative;};
struct SurfaceCount {atomic_uint count,overflow;};
inline Vec<DF> position(device const DF* xyz,uint v){return {xyz[3*v],xyz[3*v+1],xyz[3*v+2]};}
inline float3 high(Vec<DF> v){return float3(v.x.h,v.y.h,v.z.h);}
inline Box box_for(uint4 v,uint n,device const DF* base,device const DF* full,float alpha){
    Box box={float4(INFINITY),float4(-INFINITY)};
    for(uint j=0;j<n;++j){
        auto a=position(base,v[j]);float3 x=high(a);
        float3 y=alpha==0 ? x : high(a+(position(full,v[j])-a)*DF(alpha));
        box.lo.xyz=min(box.lo.xyz,min(x,y));box.hi.xyz=max(box.hi.xyz,max(x,y));
    }
    return box;
}
kernel void surface_reset(device SurfaceCount& s){atomic_store_explicit(&s.count,0,memory_order_relaxed);atomic_store_explicit(&s.overflow,0,memory_order_relaxed);}
kernel void surface_leaves(device const DF* base,device const DF* full,device const uint4* right,
                           constant SurfaceConfig& cfg,device const float& alpha,device Box* nodes,uint i [[thread_position_in_grid]]){
    nodes[cfg.leaves+i]=i<cfg.rightCount?box_for(right[i],cfg.ee?2:3,base,full,cfg.swept?alpha:0):Box{float4(INFINITY),float4(-INFINITY)};
    if(cfg.ee && i<cfg.rightCount)nodes[cfg.leaves+i].hi.w=float(right[i].w);
}
kernel void surface_parents(device Box* nodes,constant uint& first,uint i [[thread_position_in_grid]]){
    uint k=first+i;nodes[k]=Box{min(nodes[2*k].lo,nodes[2*k+1].lo),max(nodes[2*k].hi,nodes[2*k+1].hi)};
}
inline uint next_node(uint k){while(k&1)k>>=1;return k?k+1:0;}
inline uint4 active_ids(uint4 ids,uint mask,bool ee){
    uint4 out=uint4(0);uint n=0;
    for(uint k=0;k<4;k++)if(mask&(1u<<k))out[n++]=ids[k];
    if(ee && n==3 && (mask&3)==3)out.xyz=out.zxy;
    return out;
}

inline bool surface_hit(uint4 l,uint4 r,uint2 left,device const uint2* ownership,
                        device const uint* mask,device const uint* self,constant SurfaceConfig& cfg,
                        device const DF* base,device const DF* params,device const DF* rest,
                        thread uint4& ids,thread uint& kind){
        uint2 other=ownership[r.x];
        bool reverse=cfg.ee && cfg.canonicalEdgeInZ && l.z>r.z;
        uint channel=reverse?other.y*cfg.cols+left.y:left.y*cfg.cols+other.y;
        if((left.x==other.x&&!self[left.x])||!mask[channel])return false;
        if(l.x==r.x || l.x==r.y || (cfg.ee?(l.y==r.x || l.y==r.y):l.x==r.z))return false;
        ids=cfg.ee?(reverse?uint4(r.xy,l.xy):uint4(l.xy,r.xy)):uint4(l.x,r.xyz);
        kind=cfg.ee;
        if(!cfg.swept){
            Vec<DF> p[4];for(uint a=0;a<4;a++)p[a]=position(base,ids[a])-position(base,ids[0]);
            DF xi=params[2*l.x]+params[2*r.x],dh=(params[2*l.x+1]+params[2*r.x+1])*DF(0.5f),moll;
            if(cfg.ee)moll=DF(.001f)*norm2v(position(rest,l.x)-position(rest,l.y))*norm2v(position(rest,r.x)-position(rest,r.y));
            auto c=classify_active(p,cfg.ee,xi,dh,moll);if(!c.x)return false;
            kind=c.x-1;ids=active_ids(ids,c.y,cfg.ee);
        }
    return true;
}
inline bool outside(Box b,Box q,float pad,uint rank,constant SurfaceConfig& cfg){
    return (cfg.ee && cfg.rightCount<=16777216u && b.hi.w<=float(rank)) ||
           any(b.lo.xyz>q.hi.xyz+pad) || any(b.hi.xyz+pad<q.lo.xyz);
}
inline uint cached_slot(uint primitive,uint hit,constant SurfaceConfig& cfg){
    // Neighboring serial query threads write the same hit plane together.
    // Cooperative threads instead write consecutive hits of one primitive.
    return cfg.cooperative?primitive*cfg.cacheSlots+hit:hit*cfg.leftCount+primitive;
}
template<bool slots> inline void serial_query(device const DF* base,device const DF* full,device const uint4* right,
                          device const uint* points,device const Box* nodes,device const uint2* ownership,
                          device const uint* mask,device const uint* self,constant SurfaceConfig& cfg,
                          device const float& alpha,device uint2* ranges,device uint4* output,
                          device uint* kinds,device const DF* params,device const DF* rest,uint i){
    if(slots && cfg.replay && ranges[i].x<=cfg.cacheSlots)return;
    uint hits=0;
    uint4 l=cfg.ee?right[i]:uint4(points[i]);uint2 left=ownership[l.x];
    Box q=box_for(l,cfg.ee?2:1,base,full,cfg.swept?alpha:0);
    // Inflate the FP32 filter only. The actual distance/reach predicates use paired coordinates.
    float pad=cfg.margin+16*FLT_EPSILON*max(1.f,max(length(q.lo.xyz),length(q.hi.xyz)));
    uint k=1;
    while(k){
        Box b=nodes[k];
        if(outside(b,q,pad,l.w,cfg)){k=next_node(k);continue;}
        if(k<cfg.leaves){k*=2;continue;}
        uint j=k-cfg.leaves;k=next_node(k);
        if(j>=cfg.rightCount || (cfg.ee && l.w>=right[j].w))continue;
        uint4 ids;uint kind;
        if(!surface_hit(l,right[j],left,ownership,mask,self,cfg,base,params,rest,ids,kind))continue;
        if(!slots){
            device auto& count=*reinterpret_cast<device SurfaceCount*>(ranges);
            uint slot=atomic_fetch_add_explicit(&count.count,1u,memory_order_relaxed);
            if(slot<cfg.capacity){output[slot]=ids;kinds[slot]=kind;}
            else atomic_store_explicit(&count.overflow,1u,memory_order_relaxed);
        }else if(cfg.replay || hits<cfg.cacheSlots){
            uint slot=cfg.replay?ranges[i].y+hits:cached_slot(i,hits,cfg);
            output[slot]=ids;kinds[slot]=kind;
        }
        ++hits;
    }
    if(slots && !cfg.replay)ranges[i]=uint2(hits,0);
}
kernel void surface_query(device const DF* base,device const DF* full,device const uint4* right,
                          device const uint* points,device const Box* nodes,device const uint2* ownership,
                          device const uint* mask,device const uint* self,constant SurfaceConfig& cfg,
                          device const float& alpha,device uint2* ranges,device uint4* output,
                          device uint* kinds,device const DF* params,device const DF* rest,device const uint& go,uint i [[thread_position_in_grid]]){
    if(go)serial_query<false>(base,full,right,points,nodes,ownership,mask,self,cfg,alpha,ranges,output,kinds,params,rest,i);
}
kernel void surface_slot_query(device const DF* base,device const DF* full,device const uint4* right,
                          device const uint* points,device const Box* nodes,device const uint2* ownership,
                          device const uint* mask,device const uint* self,constant SurfaceConfig& cfg,
                          device const float& alpha,device uint2* ranges,device uint4* output,
                          device uint* kinds,device const DF* params,device const DF* rest,device const uint& go,uint i [[thread_position_in_grid]]){
    if(go)serial_query<true>(base,full,right,points,nodes,ownership,mask,self,cfg,alpha,ranges,output,kinds,params,rest,i);
    else if(!cfg.replay)ranges[i]=uint2(0);
}
inline DF small_pair_toi(thread Vec<DF>* p,thread Vec<DF>* v,uint kind,DF xi,DF eta){
    uint n=kind==2?3:2;Vec<DF> mean={DF(),DF(),DF()};
    for(uint j=0;j<n;j++)mean=mean+v[j];
    mean=mean*(DF(1)/DF(float(n)));
    for(uint j=0;j<n;j++)v[j]=v[j]-mean;
    DF bound=corrected_sqrt(norm2v(v[0]))+corrected_sqrt(n==3?upper(norm2v(v[1]),norm2v(v[2])):norm2v(v[1]));
    if(bound<=DF(0))return DF(1);
    DF t,target;
    for(uint k=0;k<1000;++k){
        DF d=n==3?segment2(p[0],p[1],p[2]):norm2v(p[0]-p[1]);
        DF gap=(d-xi*xi)/(corrected_sqrt(d)+xi);
        if(k==0)target=eta*gap;

        // Native CCD tests the new gap before accepting the latest lower bound.
        DF advance=(DF(1)-eta)*gap/bound;
        if(advance<=DF(0))return DF(-1);
        for(uint j=0;j<n;j++)p[j]=p[j]+v[j]*advance;
        DF next=n==3?segment2(p[0],p[1],p[2]):norm2v(p[0]-p[1]);
        if(t>DF(0) && (next-xi*xi)/(corrected_sqrt(next)+xi)<target)return t;
        t=t+advance;if(t>DF(1))return DF(1);
    }
    return DF(-1);
}
kernel void surface_toi(device const DF* base,device const DF* full,device const uint4* ids,
                        device const uint* kinds,device const DF* params,device const SurfaceCount& count,
                        device const float& alpha,device DF* partial,constant uint& capacity,constant uint& swept,
                        uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]],uint lane [[thread_index_in_threadgroup]],uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 terms[128];DF f(1);
    if(atomic_load_explicit(&count.overflow,memory_order_relaxed))f=DF(-1);
    else for(uint n=min(atomic_load_explicit(&count.count,memory_order_relaxed),capacity);i<n;i+=workers){
        uint4 v=ids[i];uint kind=kinds[i];bool ee=kind==1;DF row[28];
        for(uint j=0;j<12;j++){uint b=3*v[j/3]+j%3;row[j]=base[b]-base[3*v.x+j%3];row[12+j]=(full[b]-base[b])*DF(alpha);}
        uint r=ee?v.z:v.y;
        row[24]=params[2*v.x]+params[2*r];row[25]=(params[2*v.x+1]+params[2*r+1])*DF(.5f);
        row[26]=swept?DF(.1f,-1.4901161e-9f):DF(.2f,-2.9802322e-9f);row[27]=DF(1);
        uint status=0;DF t;
        if(kind<2)t=additive<DF>(row,ee,status);
        else{
            Vec<DF> p[4],vel[4];
            for(uint j=0;j<4;j++){
                p[j]={row[3*j],row[3*j+1],row[3*j+2]};
                vel[j]={row[12+3*j],row[13+3*j],row[14+3*j]};
            }
            t=small_pair_toi(p,vel,kind,row[24],row[26]);
        }
        if(status==2 || !isfinite(t.h)||t<=DF(0))f=DF(-1);else f=lower(f,t);
    }
    terms[lane]=float2(f.h,f.l);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint w=64;w;w/=2){if(lane<w){float2 a=terms[lane],b=terms[lane+w];if(DF(b.x,b.y)<DF(a.x,a.y))terms[lane]=b;}threadgroup_barrier(mem_flags::mem_threadgroup);}
    if(!lane)partial[g]=DF(terms[0].x,terms[0].y);
}
kernel void surface_minimum(device const DF* partial,constant uint& groups,device float& fraction){
    DF f(1);for(uint j=0;j<groups;j++)f=lower(f,partial[j]);fraction=f.h+f.l;
}
kernel void surface_compose(device const float& pre,device const float& ccd,device float& alpha){
    // These captured scenes have cfl/enable=0.
    alpha=pre*ccd;
}
inline void normal_row(device float* out,uint4 ids,uint kind,device const DF* x,device const DF* rest,
                       device const DF* params,device const uint2* ownership,device const float2* coeff,
                       constant uint& cols,float dt){
    uint split=kind==1?2:1,n=kind<2?4:kind==2?3:2;
    for(uint j=0;j<12;j++)out[j]=j<3*n?(x[3*ids[j/3]+j%3]-x[3*ids.x+j%3]).h:0;
    out[12]=(params[2*ids.x]+params[2*ids[split]]).h;
    out[13]=((params[2*ids.x+1]+params[2*ids[split]+1])*DF(.5f)).h;
    out[14]=dt*dt*coeff[ownership[ids.x].y*cols+ownership[ids[split]].y].x;
    out[15]=kind==1?(.001f*norm2v(position(rest,ids.x)-position(rest,ids.y)).h*norm2v(position(rest,ids.z)-position(rest,ids.w)).h):0;
}
kernel void surface_frame_rows(device const DF* x,device const DF* rest,device const uint4* ids,device const uint* kinds,
                               device const uint& count,device const DF* params,device const uint2* ownership,
                               device const float2* coeff,constant uint& cols,device const float2& settings,
                               device float* rows,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<count;i+=workers)normal_row(rows+16*i,ids[i],kinds[i],x,rest,params,ownership,coeff,cols,settings.x);
}
kernel void surface_energy_size(device const SurfaceCount& normals,device const SurfaceCount& friction,
                                constant uint& capacity,device uint& count){
    uint n=atomic_load_explicit(&normals.count,memory_order_relaxed)+atomic_load_explicit(&friction.count,memory_order_relaxed);
    count=n>capacity?0:n;
}
kernel void surface_normal_rows(device const DF* x,device const DF* rest,device const uint4* ids,device const uint* kinds,
                                device const uint& count,device const DF* params,device const uint2* ownership,
                                device const float2* coeff,constant uint& cols,device const float2& settings,
                                device float* rows,device uint* outKinds,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<count;i+=workers){
    normal_row(rows+24*i,ids[i],kinds[i],x,rest,params,ownership,coeff,cols,settings.x);
    outKinds[i]=kinds[i];
    }
}
kernel void surface_friction_rows(device const DF* x,device const DF* previous,device const uint4* ids,
                                  device const uint* kinds,device const uint& n,device const uint& normals,
                                  device const float* frames,device const uint* invalid,device const uint2* ownership,
                                  device const float2* coeff,constant uint& cols,device const float2& settings,
                                  device float* rows,device uint* outKinds,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<n;i+=workers){
    uint k=kinds[i],num=k<2?4:k==2?3:2;uint4 v=ids[i];device float* r=rows+24*(normals+i);
    for(uint j=0;j<12;j++)r[j]=j<3*num?(x[3*v[j/3]+j%3]-previous[3*v[j/3]+j%3]).h:0;
    for(uint j=0;j<10;j++)r[12+j]=frames[10*i+j];
    if(invalid[i])r[12]=NAN;
    r[22]=settings.x*settings.y;r[23]=coeff[ownership[v.x].y*cols+ownership[v[k==1?2:1]].y].y;
    outKinds[normals+i]=4+k;
    }
}
// Clears differ when two poses have the same vertex coordinates bit for bit.
kernel void surface_same_pose(device const uint2* a,device const uint2* b,device uint& differ,uint i [[thread_position_in_grid]]){
    if(any(a[i]!=b[i]))differ=1;
}
kernel void surface_flag_reset(device uint& differ){differ=0;}
// Copies list a into b when the poses matched; a is the same query of the same pose.
kernel void surface_copy_list(device const uint& differ,device const uint4* ids,device const uint* kinds,
    device const SurfaceCount& count,device uint4* outIds,device uint* outKinds,device SurfaceCount& out,
    uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    if(differ)return;
    uint n=atomic_load_explicit(&count.count,memory_order_relaxed);
    for(uint j=i;j<n;j+=workers){outIds[j]=ids[j];outKinds[j]=kinds[j];}
    if(i==0){
        atomic_store_explicit(&out.count,n,memory_order_relaxed);
        atomic_store_explicit(&out.overflow,atomic_load_explicit(&count.overflow,memory_order_relaxed),memory_order_relaxed);
    }
}
// Trial's discrete set from Check's swept candidates. The trial pose lies on
// the swept segment (alpha <= feasible), and every active pair's box gap is
// below the margin with 16 ulp of slack, so the swept list holds every pair the
// discrete query keeps. Each candidate gets the discrete query's leaf test and
// surface_hit at x; the ordered sort then fixes the order.
inline uint find_edge(uint a,uint b,device const uint* start,device const uint* list,device const uint4* edges){
    for(uint k=start[a];k<start[a+1];++k){uint e=list[k];if(edges[e].x==a && edges[e].y==b)return e;}
    return 0xffffffffu;
}
kernel void surface_trial_filter(device const DF* x,device const uint4* edges,device const uint* edgeStart,
    device const uint* edgeList,device const uint2* ownership,device const uint* mask,device const uint* self,
    constant SurfaceConfig* cfgs,device const DF* params,device const DF* rest,device const uint4* sweepIds,
    device const uint* sweepKinds,device SurfaceCount& sweepCount,device SurfaceCount& count,
    device uint4* output,device uint* kinds,device uint& fatal,
    uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    uint n=atomic_load_explicit(&sweepCount.count,memory_order_relaxed);
    for(uint t=i;t<n;t+=workers){
        uint4 s=sweepIds[t];uint ee=sweepKinds[t]!=0;
        constant SurfaceConfig& cfg=cfgs[ee];
        uint4 l,r;
        if(!ee){l=uint4(s.x);r=uint4(s.yzw,0);}
        else{
            uint a=find_edge(s.x,s.y,edgeStart,edgeList,edges),b=find_edge(s.z,s.w,edgeStart,edgeList,edges);
            if(a==0xffffffffu || b==0xffffffffu){fatal=1;continue;}
            uint4 ea=edges[a],eb=edges[b];
            l=ea.w<eb.w?ea:eb;r=ea.w<eb.w?eb:ea;
        }
        Box q=box_for(l,ee?2:1,x,x,0);
        float pad=cfg.margin+16*FLT_EPSILON*max(1.f,max(length(q.lo.xyz),length(q.hi.xyz)));
        Box b=box_for(r,ee?2:3,x,x,0);
        if(ee)b.hi.w=float(r.w);
        if(outside(b,q,pad,l.w,cfg))continue;
        uint4 ids;uint kind;
        if(!surface_hit(l,r,ownership[l.x],ownership,mask,self,cfg,x,params,rest,ids,kind))continue;
        uint slot=atomic_fetch_add_explicit(&count.count,1u,memory_order_relaxed);
        if(slot<cfg.capacity){output[slot]=ids;kinds[slot]=kind;}
        else atomic_store_explicit(&count.overflow,1u,memory_order_relaxed);
    }
}
kernel void surface_validate(device SurfaceCount& count,device uint& fatal){
    if(atomic_load_explicit(&count.overflow,memory_order_relaxed)){
        atomic_store_explicit(&count.count,0,memory_order_relaxed);fatal=1;
    }
}
kernel void surface_check_energy(device const uint& fatal,device DF& energy){if(fatal)energy=DF(NAN);}
kernel void surface_reset_error(device uint& fatal){fatal=0;}
kernel void surface_pair_cap(device const float& cap,device DF& pair){pair=DF(cap);}

// The derivative kernel consumes all 16 entries in two-float precision. The
// table stores kappa*dt^2 and the EE mollifier coefficient once at scene setup.
kernel void surface_refined_rows(device const DF* x,device const DF* rest,device const uint4* ids,device const uint* kind,
                                 device const uint& count,device const DF* params,device const uint2* ownership,
                                 device const DF* stiffness,constant uint& cols,device DF* rows,
                                 uint i [[thread_position_in_grid]]){
    if(i>=count)return;
    uint4 v=ids[i];uint k=kind[i],n=k<2?4:k==2?3:2,b=k==1?2:1;
    device DF* r=rows+16*i;
    for(uint j=0;j<12;j++)r[j]=j<3*n?x[3*v[j/3]+j%3]-x[3*v.x+j%3]:DF(0);
    r[12]=params[2*v.x]+params[2*v[b]];
    r[13]=(params[2*v.x+1]+params[2*v[b]+1])*DF(.5f);
    r[14]=stiffness[ownership[v.x].y*cols+ownership[v[b]].y];
    r[15]=k==1?DF(.001f,-4.749745e-11f)*norm2v(position(rest,v.x)-position(rest,v.y))*norm2v(position(rest,v.z)-position(rest,v.w)):DF(0);
}

inline bool contact_less(uint type,uint4 ids,uint other,uint4 rhs){
    if(type!=other)return type<other;
    for(uint k=0;k<4;k++)if(ids[k]!=rhs[k])return ids[k]<rhs[k];
    return false;
}
// Stable merge by primitive type and its ordered vertex tuple. Identical
// stencils remain distinct and contribute with their original multiplicity.
kernel void surface_merge(device const uint4* ids,device const uint* kinds,device const uint& count,
                          constant uint& span,device uint4* output,device uint* types,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<count;i+=workers){
    uint group=i/(2*span)*(2*span),mid=min(group+span,count),end=min(group+2*span,count);
    bool right=i>=mid;
    uint a=right?group:mid,z=right?mid:end,begin=a;
    uint k=kinds[i];uint4 v=ids[i];
    while(a<z){
        uint m=(a+z)/2;
        bool prior=right ? !contact_less(k,v,kinds[m],ids[m]) : contact_less(kinds[m],ids[m],k,v);
        if(prior)a=m+1;else z=m;
    }
    uint dest=group+(i-(right?mid:group))+(a-begin);
    output[dest]=v;types[dest]=k;
    }
}

// A single SIMD group walks the upper tree in DFS order. At the frontier
// its lanes test consecutive Morton leaves against the same query bounds.
kernel void surface_simd_query(device const DF* base,device const DF* full,device const uint4* right,
    device const uint* points,device const Box* nodes,device const uint2* ownership,
    device const uint* mask,device const uint* self,constant SurfaceConfig& cfg,
    device const float& alpha,device uint2* ranges,device uint4* output,
    device uint* kinds,device const DF* params,device const DF* rest,device const uint& go,
    uint t [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]){
    uint i=t/width;
    // A skipped pass reports no hits; the caller copies an identical list instead.
    if(!go){if(cfg.cacheSlots && !cfg.replay && lane==0)ranges[i]=uint2(0);return;}
    if(cfg.cacheSlots && cfg.replay && ranges[i].x<=cfg.cacheSlots)return;
    uint hits=0;
    uint4 l=cfg.ee?right[i]:uint4(points[i]);
    uint2 left=ownership[l.x];
    Box q=box_for(l,cfg.ee?2:1,base,full,cfg.swept?alpha:0);
    float pad=cfg.margin+16*FLT_EPSILON*max(1.f,max(length(q.lo.xyz),length(q.hi.xyz)));
    uint span=min(width,cfg.leaves),frontier=cfg.leaves/span,k=1;
    while(k){
        if(lane==0){
            while(k){
                if(outside(nodes[k],q,pad,l.w,cfg)){k=next_node(k);continue;}
                if(k>=frontier)break;
                k*=2;
            }
        }
        k=simd_broadcast_first(k);
        if(!k)break;
        uint j=(k-frontier)*span+lane;
        bool hit=false;
        uint4 ids=0;uint kind=0;
        if(lane<span && j<cfg.rightCount && (!cfg.ee || l.w<right[j].w) &&
           !outside(nodes[cfg.leaves+j],q,pad,l.w,cfg))
            hit=surface_hit(l,right[j],left,ownership,mask,self,cfg,base,params,rest,ids,kind);
        uint n=simd_sum(uint(hit)),baseSlot=0;
        uint local=simd_prefix_exclusive_sum(uint(hit));
        if(cfg.cacheSlots){
            if(hit && (cfg.replay || hits+local<cfg.cacheSlots)){
                uint slot=cfg.replay?ranges[i].y+hits+local:cached_slot(i,hits+local,cfg);
                output[slot]=ids;kinds[slot]=kind;
            }
            hits+=n;
        }else{
            device auto& count=*reinterpret_cast<device SurfaceCount*>(ranges);
            if(n && lane==0)baseSlot=atomic_fetch_add_explicit(&count.count,n,memory_order_relaxed);
            uint slot=simd_broadcast_first(baseSlot)+local;
            if(hit){
                if(slot<cfg.capacity){output[slot]=ids;kinds[slot]=kind;}
                else atomic_store_explicit(&count.overflow,1,memory_order_relaxed);
            }
        }
        k=next_node(k);
    }
    if(cfg.cacheSlots && !cfg.replay && lane==0)ranges[i]=uint2(hits,0);
}

#if __METAL_VERSION__ >= 320
kernel void surface_device_coherence(device uint& marker){marker=1;}
inline void refit_from_leaf(coherent(device) device Box* nodes,device atomic_uint* counters,uint k,Box b){
    while(true){
        nodes[k].lo=b.lo;nodes[k].hi=b.hi;
        if(k==1)return;
        // Release the subtree, then acquire the sibling's subtree on second arrival.
        atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
        // The second arrival restores zero. Every padded leaf participates,
        // so the complete tree is ready for the next refit at the command barrier.
        uint previous=atomic_fetch_xor_explicit(counters+(k>>1),1u,memory_order_relaxed);
        if(previous==0)return;
        atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device);
        b.lo=min(b.lo,nodes[k^1].lo);b.hi=max(b.hi,nodes[k^1].hi);
        k>>=1;
    }
}
#endif
kernel void surface_refit(device const DF* base,device const DF* full,device const uint4* right,
    constant SurfaceConfig& cfg,device const float& alpha,device Box* nodes,device atomic_uint* counters,
    uint i [[thread_position_in_grid]]){
#if __METAL_VERSION__ >= 320
    Box b=i<cfg.rightCount?box_for(right[i],cfg.ee?2:3,base,full,cfg.swept?alpha:0):Box{float4(INFINITY),float4(-INFINITY)};
    if(cfg.ee && i<cfg.rightCount)b.hi.w=float(right[i].w);
    refit_from_leaf(nodes,counters,cfg.leaves+i,b);
#endif
}

// Exclusive prefix over counts in 64-element blocks, then over block totals.
kernel void surface_scan_ranges(device uint2* ranges,device uint* totals,constant uint& n,uint b [[thread_position_in_grid]]){
    uint sum=0;
    for(uint j=b*64;j<min(n,(b+1)*64);++j){ranges[j].y=sum;sum+=ranges[j].x;}
    totals[b]=sum;
}
kernel void surface_scan_totals(device uint* totals,constant uint& blocks,constant uint& capacity,device SurfaceCount& s){
    uint sum=atomic_load_explicit(&s.count,memory_order_relaxed);
    for(uint j=0;j<blocks;++j){
        uint size=totals[j];totals[j]=sum;
        if(size>capacity-sum){atomic_store_explicit(&s.overflow,1,memory_order_relaxed);sum=capacity;}
        else sum+=size;
    }
    atomic_store_explicit(&s.count,sum,memory_order_relaxed);
}
kernel void surface_pack_slots(device uint2* ranges,device const uint* totals,device const uint4* cache,
    device const uint* types,device uint4* output,device uint* kinds,constant SurfaceConfig& cfg,
    device const SurfaceCount& count,uint i [[thread_position_in_grid]]){
    if(atomic_load_explicit(&count.overflow,memory_order_relaxed)){ranges[i]=0;return;}
    uint2 range=ranges[i];range.y+=totals[i/64];ranges[i]=range;
    if(range.x<=cfg.cacheSlots)for(uint j=0;j<range.x;++j){
        uint from=cached_slot(i,j,cfg);
        output[range.y+j]=cache[from];kinds[range.y+j]=types[from];
    }
}

// The canonical key is (type, first vertex, remaining three IDs). Generating
// primitives can project onto identical stencils, including across PT and EE.
kernel void surface_bin_clear(device atomic_uint* bins,uint i [[thread_position_in_grid]]){
    atomic_store_explicit(bins+i,0,memory_order_relaxed);
}
kernel void surface_bin_count(device const uint4* ids,device const uint* kinds,device const uint& n,
    device atomic_uint* bins,constant uint& vertices,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<n;i+=workers)atomic_fetch_add_explicit(bins+kinds[i]*vertices+ids[i].x,1,memory_order_relaxed);
}
kernel void surface_bin_scan(device atomic_uint* bins,device uint2* ranges,device uint* totals,
    constant uint& n,uint b [[thread_position_in_grid]]){
    uint sum=0;
    for(uint j=b*64;j<min(n,(b+1)*64);++j){
        uint size=atomic_exchange_explicit(bins+j,0,memory_order_relaxed);
        ranges[j]=uint2(size,sum);sum+=size;
    }
    totals[b]=sum;
}
kernel void surface_bin_prefix(device uint* totals,constant uint& blocks){
    uint sum=0;
    for(uint j=0;j<blocks;++j){uint size=totals[j];totals[j]=sum;sum+=size;}
}
kernel void surface_bin_scatter(device const uint4* ids,device const uint* kinds,device const uint& n,
    device const uint2* ranges,device const uint* totals,device atomic_uint* bins,constant uint& vertices,
    device uint4* tmp,device uint* binIndex,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<n;i+=workers){
        uint bin=kinds[i]*vertices+ids[i].x;
        uint slot=atomic_fetch_add_explicit(bins+bin,1,memory_order_relaxed);
        uint dest=totals[bin/64]+ranges[bin].y+slot;
        tmp[dest]=ids[i];binIndex[dest]=bin;
    }
}
inline void sift_contact(device uint4* a,uint k,uint n){
    uint4 v=a[k];
    while(2*k+1<n){
        uint j=2*k+1;
        if(j+1<n && contact_less(0,a[j],0,a[j+1]))++j;
        if(!contact_less(0,v,0,a[j]))break;
        a[k]=a[j];k=j;
    }
    a[k]=v;
}
kernel void surface_bin_finish(device uint4* tmp,device const uint* binIndex,device const uint2* ranges,
    device const uint* totals,constant uint& vertices,device uint4* ids,device uint* kinds,
    device const uint& count,uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;i<count;i+=workers){
        uint bin=binIndex[i],offset=totals[bin/64]+ranges[bin].y,n=ranges[bin].x;
        device uint4* a=tmp+offset;
        if(n<=256){
            uint rank=0;uint4 v=tmp[i];
            for(uint j=0;j<n;++j)
                rank+=contact_less(0,a[j],0,v) || (all(a[j]==v) && offset+j<i);
            ids[offset+rank]=v;kinds[offset+rank]=bin/vertices;
        }else if(i==offset){
            // Keep worst-case work bounded for an unusually crowded first vertex.
            for(uint j=n/2;j>0;--j)sift_contact(a,j-1,n);
            for(uint j=n-1;j>0;--j){uint4 v=a[j];a[j]=a[0];a[0]=v;sift_contact(a,0,j);}
            for(uint j=0;j<n;++j){ids[offset+j]=a[j];kinds[offset+j]=bin/vertices;}
        }
    }
}

// Query multiplicity diagnostics run only in the geometry gate.
kernel void surface_slot_stats(device const uint2* ranges,device atomic_uint* stats,
                               constant uint& bucket,uint i [[thread_position_in_grid]]){
    uint n=ranges[i].x;device atomic_uint* out=stats+6*bucket;
    atomic_fetch_max_explicit(out,n,memory_order_relaxed);
    atomic_fetch_add_explicit(out+1,1u,memory_order_relaxed);
    atomic_fetch_add_explicit(out+2,n,memory_order_relaxed);
    if(n>8)atomic_fetch_add_explicit(out+3,1u,memory_order_relaxed);
    if(n>32)atomic_fetch_add_explicit(out+4,1u,memory_order_relaxed);
    if(n>64)atomic_fetch_add_explicit(out+5,1u,memory_order_relaxed);
}
