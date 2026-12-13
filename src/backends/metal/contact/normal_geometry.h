#pragma once
#include "local_vector.h"

// Compute local weights and separation together. Relative geometry arrives
// split before FP32 conversion, including thickness and activation distance.
struct PairClosest { DF weights[4]; Vec<DF> separation; DF squared; };
inline float rounded(DF v) { return v.h+v.l; }

inline PairClosest segment_sample(thread const Vec<DF>* p,uint i,uint j,uint k) {
    auto e=p[k]-p[j],v=p[i]-p[j];
    DF l=inner(e,e),t;
    if(l>DF(0)) t=lower(DF(1),upper(DF(0),inner(v,e)/l));
    PairClosest c;
    c.weights[i]=DF(1);c.weights[j]=t-DF(1);c.weights[k]=DF(0)-t;
    c.separation=v-e*t;c.squared=inner(c.separation,c.separation);
    return c;
}
inline PairClosest near_pair(PairClosest a,PairClosest b){return a.squared<b.squared ? a : b;}

inline PairClosest refined_closest(thread const Vec<DF>* p,uint kind) {
    PairClosest c;
    if(kind==3) {
        c.weights[0]=DF(1);c.weights[1]=DF(-1);c.separation=p[0]-p[1];
    } else if(kind==2)return segment_sample(p,0,1,2);
    else {
        bool ee=kind==1;
        auto a=ee?p[1]-p[0]:p[2]-p[1],b=ee?p[3]-p[2]:p[3]-p[1];
        auto v=ee?p[2]-p[0]:p[0]-p[1],n=normal(a,b);
        DF den=inner(n,n),u=inner(normal(v,b),n),t=inner(ee?normal(v,a):normal(a,v),n);
        if(u>DF(0) && t>DF(0) && (ee ? den>DF(1e-12f)*inner(a,a)*inner(b,b) && u<den && t<den : u+t<den)) {
            u=u/den;t=t/den;
            if(ee) {
                c.weights[0]=DF(1)-u;c.weights[1]=u;c.weights[2]=t-DF(1);c.weights[3]=DF(0)-t;
                c.separation=a*u-v-b*t;
            } else {
                c.weights[0]=DF(1);c.weights[1]=u+t-DF(1);c.weights[2]=DF(0)-u;c.weights[3]=DF(0)-t;
                c.separation=v-a*u-b*t;
            }
        } else if(ee) return near_pair(near_pair(segment_sample(p,0,2,3),segment_sample(p,1,2,3)),
                                      near_pair(segment_sample(p,2,0,1),segment_sample(p,3,0,1)));
        else return near_pair(segment_sample(p,0,1,2),near_pair(segment_sample(p,0,2,3),segment_sample(p,0,3,1)));
    }
    c.squared=inner(c.separation,c.separation);return c;
}

// Normalize to [0.75,1.5) and expand log(m)=2 atanh((m-1)/(m+1)).
// The reduced argument has magnitude <= 0.2, including at activation.
inline DF pair_log(DF value) {
    int exponent;
    float m=frexp(value.h,exponent);
    if(m<0.75f) --exponent;
    DF mantissa(ldexp(value.h,-exponent),ldexp(value.l,-exponent));
    DF t=(mantissa-DF(1))/(mantissa+DF(1)),s=t*t,term=t,total=t;
    for(int k=3;k<=21;k+=2) {term=term*s;total=total+term/DF(float(k));}
    return DF(2)*total+DF(float(exponent))*DF(0.6931471824645996f,-1.904654323148236e-9f);
}
inline void refined_barrier_pair(DF squared,DF xi,DF dh,DF k,thread DF& energy,
                                 thread DF& slope,thread DF& curvature,thread uint& state) {
    DF h=dh*(dh+DF(2)*xi),s=squared-xi*xi;
    state=s<=DF(0)?2:(s<h?1:0);
    energy=slope=curvature=DF();
    if(state!=1)return;
    DF d=s-h,l=pair_log(s/h);
    DF g=d*l,dg=l+d/s;
    energy=k*g*g;slope=DF(2)*k*g*dg;
    curvature=DF(2)*k*(dg*dg+g*(DF(2)-d/s)/s);
}
inline void refined_barrier(DF squared,DF xi,DF dh,DF k,thread float& energy,
                            thread float& slope,thread float& curvature,thread uint& state) {
    DF e,g,c;
    refined_barrier_pair(squared,xi,dh,k,e,g,c,state);
    energy=rounded(e);slope=rounded(g);curvature=rounded(c);
}
