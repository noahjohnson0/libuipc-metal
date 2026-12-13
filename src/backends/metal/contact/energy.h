#pragma once
#include <metal_stdlib>
using namespace metal;
// Returns weights such that the closest separation is sum(w[j]*p[j]).
struct Closest {float4 w; float3 delta; float squared;};
inline Closest sample(thread const float3* p,float4 w){
    float3 delta=w.x*p[0]+w.y*p[1]+w.z*p[2]+w.w*p[3];
    return {w,delta,dot(delta,delta)};
}
inline Closest endpoint_edge(thread const float3* p,uint i,uint j,uint k){
    float3 edge=p[k]-p[j];
    float den=dot(edge,edge),t=den>0?clamp(dot(p[i]-p[j],edge)/den,0.f,1.f):0.f;
    float4 w=0;w[i]=1;w[j]=t-1;w[k]=-t;
    return sample(p,w);
}
inline Closest nearer(Closest a,Closest b){return a.squared<b.squared?a:b;}
inline Closest evaluate(thread const float3* p,uint kind){
    if(kind==3)return sample(p,float4(1,-1,0,0));
    if(kind==2)return endpoint_edge(p,0,1,2);
    if(kind==0){
        float3 e=p[2]-p[1],f=p[3]-p[1],v=p[0]-p[1],n=cross(e,f);
        float den=dot(n,n),u=dot(cross(v,f),n),t=dot(cross(e,v),n);
        if(u>0 && t>0 && u+t<den){u/=den;t/=den;return sample(p,float4(1,u+t-1,-u,-t));}
        return nearer(endpoint_edge(p,0,1,2),nearer(endpoint_edge(p,0,2,3),endpoint_edge(p,0,3,1)));
    }
    float3 e=p[1]-p[0],f=p[3]-p[2],v=p[2]-p[0],n=cross(e,f);
    float den=dot(n,n),u=dot(cross(v,f),n),t=dot(cross(v,e),n);
    if(den>1e-12f*dot(e,e)*dot(f,f) && u>0 && u<den && t>0 && t<den){
        u/=den;t/=den;return sample(p,float4(1-u,u,t-1,-t));
    }
    return nearer(nearer(endpoint_edge(p,0,2,3),endpoint_edge(p,1,2,3)),
                  nearer(endpoint_edge(p,2,0,1),endpoint_edge(p,3,0,1)));
}
inline float contact_energy_at(device const float* p,uint kind){
    if(kind<4) {
        float3 x[4];
        for(uint j=0;j<4;++j) x[j]=float3(p[3*j],p[3*j+1],p[3*j+2]);
        float s=evaluate(x,kind).squared-p[12]*p[12], h=p[13]*(p[13]+2*p[12]);
        if(s<=0) return INFINITY;
        if(s>=h) return 0;
        float g=(s-h)*log(s/h), m=1;
        if(kind==1 && p[15]>0) {
            float3 crossAB=cross(x[1]-x[0],x[3]-x[2]);
            float q=dot(crossAB,crossAB)/p[15];
            if(q<1) m=q*(2-q);
        }
        return m*p[14]*g*g;
    }
    if(p[21]!=0) return 0;
    float u=p[13],v=p[14]; float4 w;
    if(kind==4) w=float4(1,u+v-1,-u,-v);
    else if(kind==5) w=float4(1-u,u,v-1,-v);
    else if(kind==6) w=float4(1,u-1,-u,0);
    else w=float4(1,-1,0,0);
    float3 dx=0;
    for(uint j=0;j<4;++j) dx+=w[j]*float3(p[3*j],p[3*j+1],p[3*j+2]);
    float r=length(float2(dot(dx,float3(p[15],p[16],p[17])),dot(dx,float3(p[18],p[19],p[20]))));
    float eps=p[22];
    return p[23]*p[12]*(r>=eps ? r : r*r*(eps-r/3)/(eps*eps)+eps/3);
}
