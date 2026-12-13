#pragma once
#include "../contact/float_float.h"

inline float3 read3(device const float* p) { return float3(p[0],p[1],p[2]); }

// Residual coordinates and captured constitutive coefficients use one row per element.
inline float material_value(device const float* p, uint type) {
    if(type==0) {
        float3 d=read3(p);
        return 0.5f*p[3]*dot(d,d);
    } else if(type==1) {
        float3 e=read3(p), a=read3(p+3), b=read3(p+6);
        float3 n=cross(e,a), m=cross(b,e);
        float angle=atan2(dot(cross(n,m),normalize(e)),dot(n,m));
        return p[9]*(angle-p[10])*(angle-p[10]);
    } else if(type==2) {
        float3 e=read3(p), f=read3(p+3);
        float3 u=e*p[6]+f*p[7], v=e*p[8]+f*p[9];
        float a=length(u)-1,b=length(v)-1,c=dot(u,v);
        return p[14]*(p[10]*a*a*(1+p[13]*max(a,0.f))+
                         p[11]*b*b*(1+p[13]*max(b,0.f))+p[12]*c*c);
    } else if(type==3) {
        // Orthogonality error is small for the prescribed rigid bodies.
        DF sum;
        for(uint a=0;a<3;++a) for(uint b=a;b<3;++b) {
            DF g(a==b ? -1.f : 0.f);
            for(uint j=0;j<3;++j) {
                uint s=2*(a*3+j),t=2*(b*3+j);
                g=g+DF(p[s],p[s+1])*DF(p[t],p[t+1]);
            }
            sum=sum+g*g*DF(a==b ? 1.f : 2.f);
        }
        return (sum.h+sum.l)*p[18];
    } else {
        float m=p[12], st=p[25], sr=p[26];
        if(m==0 || (st==0 && sr==0)) return 0;
        float3 mc=read3(p+13);
        float3 s0=read3(p+16),s1=read3(p+19),s2=read3(p+22);
        float e=0;
        for(uint a=0;a<3;++a) {
            float3 dq=read3(p+3+3*a);
            float d=p[a], first=dot(mc,dq), atCentre=d+first/m;
            float second=dot(dq,float3(dot(s0,dq),dot(s1,dq),dot(s2,dq)));
            e+=sr*(m*d*d+2*d*first+second)+(st-sr)*m*atCentre*atCentre;
        }
        return 0.5f*e;
    }
}
