#include <metal_stdlib>
using namespace metal;

#include "energy.h"
// One local-coordinate stencil per row, followed by xi, d_hat, kappa, eps_x.
// The factor kappa is in physical units. Output -grad(E) is a force in N.
kernel void normal_force(device const float* rows,constant uint& kind,device packed_float3* force,
                         device uint* invalid,uint i [[thread_position_in_grid]]){
    device const float* row=rows+16*i;
    float3 p[4];for(uint j=0;j<4;j++)p[j]=float3(row[3*j],row[3*j+1],row[3*j+2]);
    Closest c=evaluate(p,kind);
    float xi=row[12],dh=row[13],k=row[14],eps=row[15];
    float h=dh*(dh+2*xi),s=c.squared-xi*xi;
    float energy=0,slope=0,moll=1;float3 gradM[4]={};
    invalid[i]=s>0?0:1;
    if(s>0 && s<h){
        float delta=s-h,l=log(s/h);
        energy=k*delta*delta*l*l;slope=2*k*delta*l*(l+delta/s);
        if(kind==1 && eps>0){
            float3 a=p[1]-p[0],b=p[3]-p[2],n=cross(a,b);
            float q=dot(n,n)/eps;
            if(q<1){
                moll=q*(2-q);
                float factor=4*(1-q)/eps;
                gradM[1]=factor*cross(b,n);gradM[0]=-gradM[1];
                gradM[3]=factor*cross(n,a);gradM[2]=-gradM[3];
            }
        }
    }
    for(uint j=0;j<4;j++)force[4*i+j]=-2*moll*slope*c.w[j]*c.delta-energy*gradM[j];
}

// Frame-start friction data, packed as [normal load, weights(2), tangents(6), mollified].
// Positions are relative to the first primitive vertex. Kappa includes dt squared.
inline void friction_frame_at(device const float* row,uint kind,device float* out,device uint& invalid){
    float3 p[4];
    for (uint j = 0; j < 4; ++j)
        p[j] = float3(row[3*j], row[3*j+1], row[3*j+2]);
    for (uint j = 0; j < 10; ++j) out[j] = 0;
    invalid = 0;
    float3 a, b;
    float2 weights = 0;
    if (kind == 0 || kind == 1) {
        a = kind == 0 ? p[2]-p[1] : p[1]-p[0];
        b = kind == 0 ? p[3]-p[1] : p[3]-p[2];
        float3 n = cross(a,b);
        float den = dot(n,n);
        if (kind == 1 && den < row[15]) { out[9] = 1; return; }
        float3 relative = kind == 0 ? p[0]-p[1] : p[2]-p[0];
        weights.x = dot(cross(relative,b),n)/den;
        weights.y = kind == 0 ? dot(cross(a,relative),n)/den : dot(cross(relative,a),n)/den;
        b = cross(n,a);
    } else if (kind == 2) {
        a = p[2]-p[1];
        weights.x = dot(p[0]-p[1],a)/dot(a,a);
        b = cross(a,p[0]-p[1]);
    } else {
        float3 d = p[1]-p[0];
        float3 x = cross(float3(1,0,0),d), y = cross(float3(0,1,0),d);
        a = dot(x,x)>dot(y,y) ? x : y;
        b = cross(d,a);
    }
    a = normalize(a); b = normalize(b);
    float squared = evaluate(p,kind).squared;
    float xi = row[12], dh = row[13], h = dh*(dh+2*xi);
    float s = squared-xi*xi;
    if (s <= 0 || !all(isfinite(float4(weights,a.x,b.x)))) { invalid=1; return; }
    if (s < h) {
        float delta = s-h, l = log(s/h);
        out[0] = -4*sqrt(squared)*row[14]*delta*l*(l+delta/s);
    }
    out[1] = weights.x; out[2] = weights.y;
    for (uint axis = 0; axis < 3; ++axis) {
        out[3+axis] = a[axis]; out[6+axis] = b[axis];
    }
}
kernel void friction_frame(device const float* rows,constant uint& kind,device float* frames,
                           device uint* invalid,uint i [[thread_position_in_grid]]){
    friction_frame_at(rows+16*i,kind,frames+10*i,invalid[i]);
}
kernel void surface_friction_frame(device const float* rows,device const uint* kinds,device const uint& count,
                                   device float* frames,device uint* invalid,uint i [[thread_position_in_grid]]){
    if(i<count)friction_frame_at(rows+16*i,kinds[i],frames+10*i,invalid[i]);
}

#include "../geometry/project_psd.h"

#include "normal_geometry.h"

// Differentiate the closest-point least-squares problem on its active simplex.
// Eliminating its one or two barycentric degrees gives the spatial distance Hessian.
inline void store_block(device float* r,uint i,float v){r[i]=v;}
inline void store_block(device DF* r,uint i,float v){r[i]=DF(v);}
template<class T>
inline void projected_normal(thread const float3* p,uint kind,uint n,uint output,Closest c,float eps,
                             float energy,float slope,float curvature,device T* result) {
    float3 edge[2]={}; float4 coeff[2]={};
    uint rank=0;
    for(int sign=-1;sign<=1;sign+=2) {
        int first=-1;
        for(uint b=0;b<n;++b) if(c.w[b]*sign>0) {
            if(first<0) first=b;
            else {
                edge[rank]=p[b]-p[first]; coeff[rank][first]=-1; coeff[rank][b]=1;
                ++rank;
            }
        }
    }
    // Orthonormalize both the geometric columns and the coefficient columns together.
    for(uint j=0;j<rank;++j) {
        if(j==1) {
            float proj=dot(edge[0],edge[1]);
            edge[1]-=proj*edge[0]; coeff[1]-=proj*coeff[0];
        }
        float inv=rsqrt(dot(edge[j],edge[j]));
        edge[j]*=inv; coeff[j]*=inv;
    }
    float3 a=p[1]-p[0], b=p[3]-p[2], crossAB=cross(a,b);
    float q=kind==1 && eps>0 ? dot(crossAB,crossAB)/eps : 1;
    float moll=q<1 ? q*(2-q) : 1;
    float4 da=float4(-1,1,0,0), db=float4(0,0,-1,1);
    float3 axis[3]={float3(1,0,0),float3(0,1,0),float3(0,0,1)};
    float3 dn[12]; float dq[12]; float2 reduced[12];
    for(uint t=0;t<3*n;++t) {
        uint v=t/3, j=t%3;
        reduced[t]=0;
        for(uint e=0;e<rank;++e) reduced[t][e]=c.w[v]*edge[e][j]+coeff[e][v]*c.delta[j];
        dn[t]=da[v]*cross(axis[j],b)+db[v]*cross(a,axis[j]);
        dq[t]=q<1 ? 2*dot(crossAB,dn[t])/eps : 0;
    }
    float h[12][12]={}, vectors[12][12];
    for(uint t=0;t<3*n;++t) for(uint u=t;u<3*n;++u) {
        uint v=t/3,z=u/3,j=t%3,m=u%3;
        float gt=2*c.w[v]*c.delta[j], gu=2*c.w[z]*c.delta[m];
        float hdist=2*(float(j==m)*c.w[v]*c.w[z]-dot(reduced[t],reduced[u]));
        float value=moll*(curvature*gt*gu+slope*hdist);
        if(q<1) {
            float3 d2n=(da[v]*db[z]-da[z]*db[v])*cross(axis[j],axis[m]);
            float d2q=2*(dot(dn[t],dn[u])+dot(crossAB,d2n))/eps;
            value+=energy*(2*(1-q)*d2q-2*dq[t]*dq[u])+
                   slope*2*(1-q)*(gt*dq[u]+gu*dq[t]);
        }
        h[t][u]=h[u][t]=value;
    }
    projectPSD(h,vectors);
    for(uint v=0;v<n;++v) for(uint z=v;z<n;++z)
        for(uint j=0;j<3;++j) for(uint m=0;m<3;++m) {
            float val=0;
            for(uint e=0;e<3*n;++e) val+=vectors[3*v+j][e]*max(0.f,h[e][e])*vectors[3*z+m][e];
            store_block(result,output++,val);
        }
}

kernel void normal_blocks(device const float* rows, constant uint& kind,
                          device float* result, device uint* invalid,
                          uint i [[thread_position_in_grid]]) {
    device const float* row=rows+16*i;
    uint n=kind<=1 ? 4 : (kind==2 ? 3 : 2);
    float3 p[4];
    for(uint j=0;j<4;++j) p[j]=float3(row[3*j],row[3*j+1],row[3*j+2]);
    Closest c=evaluate(p,kind);
    float xi=row[12], dh=row[13], k=row[14], eps=row[15];
    float scale=dh*(dh+2*xi), s=c.squared-xi*xi;
    invalid[i]=s>0 ? 0 : 1;
    uint output=i*n*(n+1)/2*9;
    if(s<=0 || s>=scale) {
        for(uint j=0;j<n*(n+1)/2*9;++j) result[output+j]=0;
        return;
    }
    float delta=s-scale, l=log(s/scale), g=delta*l, dg=l+delta/s;
    float energy=k*g*g, slope=2*k*g*dg, curvature=2*k*(dg*dg+g*(2-delta/s)/s);
    projected_normal(p,kind,n,output,c,eps,energy,slope,curvature,result);
}

// Extended input consists of 16 consecutive (high, low) float pairs.
inline Closest refined_input(device const DF* row,uint kind,thread float3* p,
                             thread float& energy,thread float& slope,thread float& curvature,thread uint& state) {
    Vec<DF> x[4];
    for(uint j=0;j<4;++j) {
        x[j]={row[3*j],row[3*j+1],row[3*j+2]};
        p[j]=float3(rounded(x[j].x),rounded(x[j].y),rounded(x[j].z));
    }
    PairClosest c=refined_closest(x,kind);
    refined_barrier(c.squared,row[12],row[13],row[14],energy,slope,curvature,state);
    return {float4(rounded(c.weights[0]),rounded(c.weights[1]),rounded(c.weights[2]),rounded(c.weights[3])),
            float3(rounded(c.separation.x),rounded(c.separation.y),rounded(c.separation.z)),rounded(c.squared)};
}
kernel void normal_blocks_refined(device const DF* rows,constant uint& kind,
                                  device float* result,device uint* invalid,uint i [[thread_position_in_grid]]) {
    device const DF* row=rows+16*i;float3 p[4];
    float energy,slope,curvature;uint state;
    Closest c=refined_input(row,kind,p,energy,slope,curvature,state);
    uint n=kind<=1?4:(kind==2?3:2),size=n*(n+1)/2*9;
    invalid[i]=state==2;
    if(state!=1) {for(uint j=0;j<size;++j)result[i*size+j]=0;return;}
    projected_normal(p,kind,n,i*size,c,rounded(row[15]),energy,slope,curvature,result);
}
inline void refined_force_row(device const DF* row,uint kind,device packed_float3* forces,device uint& invalid) {
    float3 p[4];
    float energy,slope,curvature;uint state;
    Closest c=refined_input(row,kind,p,energy,slope,curvature,state);
    invalid=state==2;
    float moll=1,eps=rounded(row[15]);float3 g[4]={};
    if(kind==1 && eps>0 && state==1) {
        float3 a=p[1]-p[0],b=p[3]-p[2],n=cross(a,b);float q=dot(n,n)/eps;
        if(q<1) {
            moll=q*(2-q);float factor=4*(1-q)/eps;
            g[1]=factor*cross(b,n);g[0]=-g[1];g[3]=factor*cross(n,a);g[2]=-g[3];
        }
    }
    for(uint j=0;j<4;++j)forces[j]=-2*moll*slope*c.w[j]*c.delta-energy*g[j];
}

kernel void normal_force_refined(device const DF* rows,constant uint& kind,device packed_float3* forces,
                                 device uint* invalid,uint i [[thread_position_in_grid]]) {
    refined_force_row(rows+16*i,kind,forces+4*i,invalid[i]);
}
#include "project_psd_pair.h"
inline DF pair_component(Vec<DF> v,uint j){return j==0?v.x:(j==1?v.y:v.z);}
inline Vec<DF> unit_axis(uint j){return {DF(float(j==0)),DF(float(j==1)),DF(float(j==2))};}

// Float-pair form of projected_normal: geometry, barrier scalars, the 12 x 12
// Hessian, its eigen-projection and the stored blocks all stay in pairs.
inline void projected_normal_pair(thread const Vec<DF>* p,uint kind,uint n,uint output,thread const PairClosest& c,
                                  DF eps,DF energy,DF slope,DF curvature,device DF* result) {
    Vec<DF> edge[2]={unit_axis(3),unit_axis(3)};
    DF coeff[2][4];
    for(uint e=0;e<2;++e) for(uint v=0;v<4;++v) coeff[e][v]=DF();
    uint rank=0;
    for(int sign=-1;sign<=1;sign+=2) {
        int first=-1;
        for(uint b=0;b<n;++b) if(c.weights[b].h*sign>0) {
            if(first<0) first=b;
            else {
                edge[rank]=p[b]-p[first]; coeff[rank][first]=DF(-1); coeff[rank][b]=DF(1);
                ++rank;
            }
        }
    }
    for(uint j=0;j<rank;++j) {
        if(j==1) {
            DF proj=inner(edge[0],edge[1]);
            edge[1]=edge[1]-edge[0]*proj;
            for(uint v=0;v<4;++v) coeff[1][v]=coeff[1][v]-proj*coeff[0][v];
        }
        DF inv=DF(1)/corrected_sqrt(inner(edge[j],edge[j]));
        edge[j]=edge[j]*inv;
        for(uint v=0;v<4;++v) coeff[j][v]=coeff[j][v]*inv;
    }
    Vec<DF> a=p[1]-p[0],b=p[3]-p[2],crossAB=normal(a,b);
    DF q=kind==1 && eps.h>0 ? inner(crossAB,crossAB)/eps : DF(1);
    bool soft=q<DF(1);
    DF moll=soft ? q*(DF(2)-q) : DF(1);
    float4 da=float4(-1,1,0,0),db=float4(0,0,-1,1);
    Vec<DF> dn[12]; DF dq[12],reduced[12][2];
    for(uint t=0;t<3*n;++t) {
        uint v=t/3,j=t%3;
        for(uint e=0;e<2;++e)
            reduced[t][e]=e<rank ? c.weights[v]*pair_component(edge[e],j)+coeff[e][v]*pair_component(c.separation,j) : DF();
        Vec<DF> axis=unit_axis(j);
        dn[t]=normal(axis,b)*DF(da[v])+normal(a,axis)*DF(db[v]);
        dq[t]=soft ? DF(2)*inner(crossAB,dn[t])/eps : DF();
    }
    DF h[12][12],vectors[12][12];
    uint m=3*n;
    for(uint t=0;t<m;++t) for(uint u=t;u<m;++u) {
        uint v=t/3,z=u/3,j=t%3,k=u%3;
        DF gt=DF(2)*c.weights[v]*pair_component(c.separation,j),gu=DF(2)*c.weights[z]*pair_component(c.separation,k);
        DF same=j==k ? c.weights[v]*c.weights[z] : DF();
        DF hdist=DF(2)*(same-(reduced[t][0]*reduced[u][0]+reduced[t][1]*reduced[u][1]));
        DF value=moll*(curvature*gt*gu+slope*hdist);
        if(soft) {
            Vec<DF> d2n=normal(unit_axis(j),unit_axis(k))*DF(da[v]*db[z]-da[z]*db[v]);
            DF d2q=DF(2)*(inner(dn[t],dn[u])+inner(crossAB,d2n))/eps;
            value=value+energy*(DF(2)*(DF(1)-q)*d2q-DF(2)*dq[t]*dq[u])+
                  slope*DF(2)*(DF(1)-q)*(gt*dq[u]+gu*dq[t]);
        }
        h[t][u]=h[u][t]=value;
    }
    project_psd_pair(h,vectors,m);
    for(uint v=0;v<n;++v) for(uint z=v;z<n;++z)
        for(uint j=0;j<3;++j) for(uint k=0;k<3;++k) {
            DF val;
            for(uint e=0;e<m;++e) if(h[e][e].h>0) val=val+vectors[3*v+j][e]*h[e][e]*vectors[3*z+k][e];
            result[output++]=val;
        }
}

// Contact precision: 0 evaluates every block in FP32 (stored exactly as pairs),
// 1 evaluates normal contacts touching a free affine body in pairs, 2 all of them.
// Layout words follow SparseLayout; word 4 is the body count.
kernel void surface_normal_derivatives(device const DF* rows,device const uint* kinds,device const uint& count,
                                       device DF* blocks,device packed_float3* forces,device uint* invalid,
                                       device const uint4* ids,device const uint* fixed,
                                       device const uint* layout,device const uint& precision,
                                       uint i [[thread_position_in_grid]]){
    if(i>=count)return;
    device const DF* row=rows+16*i;uint k=kinds[i],n=k<2?4:k==2?3:2;
    refined_force_row(row,k,forces+4*i,invalid[i]);
    bool pair=precision==2;
    if(precision==1) for(uint a=0;a<n;++a) {
        uint v=ids[i][a];
        if(v<8*layout[4] && !fixed[v/8]) pair=true;
    }
    if(pair) {
        Vec<DF> x[4];
        for(uint j=0;j<4;++j) x[j]={row[3*j],row[3*j+1],row[3*j+2]};
        PairClosest c=refined_closest(x,k);
        DF energy,slope,curvature;uint state;
        refined_barrier_pair(c.squared,row[12],row[13],row[14],energy,slope,curvature,state);
        if(state!=1){for(uint j=0;j<n*(n+1)/2*9;j++)blocks[90*i+j]=DF();return;}
        projected_normal_pair(x,k,n,90*i,c,row[15],energy,slope,curvature,blocks);
        return;
    }
    float3 p[4];float energy,slope,curvature;uint state;
    Closest c=refined_input(row,k,p,energy,slope,curvature,state);
    if(state!=1){for(uint j=0;j<n*(n+1)/2*9;j++)blocks[90*i+j]=DF();return;}
    projected_normal(p,k,n,90*i,c,rounded(row[15]),energy,slope,curvature,blocks);
}

// Float-pair form of friction_frame_at. Rows are surface_refined_rows at the
// frame-start pose; outputs keep the FP32 frame layout and are rounded once.
inline Vec<DF> unit_pair(Vec<DF> a){return a*(DF(1)/corrected_sqrt(inner(a,a)));}
inline void friction_frame_refined_at(device const DF* row,uint kind,device float* out,device uint& invalid){
    Vec<DF> p[4];
    for(uint j=0;j<4;++j) p[j]={row[3*j],row[3*j+1],row[3*j+2]};
    for(uint j=0;j<10;++j) out[j]=0;
    invalid=0;
    Vec<DF> a,b;
    DF wx,wy;
    if(kind==0 || kind==1) {
        a=kind==0 ? p[2]-p[1] : p[1]-p[0];
        b=kind==0 ? p[3]-p[1] : p[3]-p[2];
        Vec<DF> n=normal(a,b);
        DF den=inner(n,n);
        if(kind==1 && den<row[15]) {out[9]=1;return;}
        Vec<DF> relative=kind==0 ? p[0]-p[1] : p[2]-p[0];
        wx=inner(normal(relative,b),n)/den;
        wy=kind==0 ? inner(normal(a,relative),n)/den : inner(normal(relative,a),n)/den;
        b=normal(n,a);
    } else if(kind==2) {
        a=p[2]-p[1];
        wx=inner(p[0]-p[1],a)/inner(a,a);
        b=normal(a,p[0]-p[1]);
    } else {
        Vec<DF> d=p[1]-p[0],x=normal(unit_axis(0),d),y=normal(unit_axis(1),d);
        a=inner(x,x)>inner(y,y) ? x : y;
        b=normal(d,a);
    }
    a=unit_pair(a);b=unit_pair(b);
    DF squared=refined_closest(p,kind).squared;
    DF xi=row[12],dh=row[13],h=dh*(dh+DF(2)*xi),s=squared-xi*xi;
    float wxf=rounded(wx),wyf=rounded(wy);
    if(s<=DF(0) || !all(isfinite(float4(wxf,wyf,rounded(a.x),rounded(b.x))))) {invalid=1;return;}
    if(s<h) {
        DF delta=s-h,l=pair_log(s/h);
        out[0]=rounded(DF(-4)*corrected_sqrt(squared)*row[14]*delta*l*(l+delta/s));
    }
    out[1]=wxf;out[2]=wyf;
    for(uint axis=0;axis<3;++axis) {
        out[3+axis]=rounded(pair_component(a,axis));out[6+axis]=rounded(pair_component(b,axis));
    }
}
kernel void surface_friction_frame_refined(device const DF* rows,device const uint* kinds,device const uint& count,
                                           device float* frames,device uint* invalid,uint i [[thread_position_in_grid]]){
    if(i<count)friction_frame_refined_at(rows+16*i,kinds[i],frames+10*i,invalid[i]);
}
kernel void friction_frame_refined(device const DF* rows,constant uint& kind,device float* frames,
                                   device uint* invalid,uint i [[thread_position_in_grid]]){
    friction_frame_refined_at(rows+16*i,kind,frames+10*i,invalid[i]);
}

kernel void contact_energy(device const float* rows,device const uint* kinds,device float* energy,uint i [[thread_position_in_grid]]){
    energy[i]=contact_energy_at(rows+24*i,kinds[i]);
}
kernel void surface_contact_energy(device const float* rows,device const uint* kinds,device float* energy,
                                   device const uint& count,uint i [[thread_position_in_grid]]){
    if(i<count)energy[i]=contact_energy_at(rows+24*i,kinds[i]);
}

#include "float_float.h"
// Oracle control path. One lane owns a consistent sum and the E <= E0 decision.
kernel void trial_energy_test(device const float* contributions, constant uint2& counts,
                              device const float2* terms, device float2* sums, device uint* accept,
                              uint i [[thread_position_in_grid]]) {
    DF contacts;
    for(uint j=0;j<counts.x;++j) contacts=contacts+DF(contributions[j]);
    DF total=contacts+DF(terms[0].x,terms[0].y)+DF(terms[1].x,terms[1].y);
    for(uint j=counts.x;j<counts.y;++j) total=total+DF(contributions[j]);
    sums[0]=float2(contacts.h,contacts.l); sums[1]=float2(total.h,total.l);
    accept[0]=total<=DF(terms[2].x,terms[2].y);
}
