#pragma once
#include "float_float.h"

// Reference geometry follows libuipc's PT/EE additive CCD, including the
// EE endpoint fallback at the thickness wall. Positions are pair-local.
#include "local_vector.h"
inline float corrected_sqrt(float a){return sqrt(a);}
template<class T> T segment2(Vec<T> p,Vec<T> a,Vec<T> b){
    auto edge=b-a,w=p-a; T s=inner(w,edge),den=norm2v(edge);
    if(s<=T(0))return norm2v(w);
    if(s>=den)return norm2v(p-b);
    return norm2v(normal(w,edge))/den;
}
template<class T> T distance2(thread const Vec<T>* p,bool ee){
    if(ee){
        auto a=p[1]-p[0], b=p[3]-p[2], w=p[2]-p[0], n=normal(a,b);
        T den=norm2v(n),u=inner(normal(w,b),n),v=inner(normal(w,a),n);
        if(den>T(1e-12f)*norm2v(a)*norm2v(b) && u>T(0) && u<den && v>T(0) && v<den){
            T d=inner(w,n); return d*d/den;
        }
        return lower(lower(segment2(p[0],p[2],p[3]),segment2(p[1],p[2],p[3])),
                     lower(segment2(p[2],p[0],p[1]),segment2(p[3],p[0],p[1])));
    }
    auto a=p[2]-p[1],b=p[3]-p[1],w=p[0]-p[1],n=normal(a,b);
    T den=norm2v(n),u=inner(normal(w,b),n),v=inner(normal(a,w),n);
    if(u>T(0) && v>T(0) && u+v<den){T d=inner(w,n);return d*d/den;}
    return lower(segment2(p[0],p[1],p[2]),lower(segment2(p[0],p[2],p[3]),segment2(p[0],p[3],p[1])));
}
template<class T> T clearance(thread const Vec<T>*p,bool ee,T xi){
    T d=distance2(p,ee);
    if(ee && d<=xi*xi)
        d=lower(lower(norm2v(p[0]-p[2]),norm2v(p[0]-p[3])),lower(norm2v(p[1]-p[2]),norm2v(p[1]-p[3])));
    return (d-xi*xi)/(corrected_sqrt(d)+xi);
}
template<class T, class Row> T additive(Row row,bool ee,thread uint& status){
    Vec<T> p[4],v[4];
    T xi=row[24], dh=row[25], eta=row[26], miss=T(1.1f);
    uint split=ee?2:1;
    for(uint j=0;j<4;j++){
        p[j]={row[3*j],row[3*j+1],row[3*j+2]};
        v[j]={row[12+3*j],row[13+3*j],row[14+3*j]};
    }
    for(uint axis=0;axis<3;axis++){
        T lo[2]={T(1e20f),T(1e20f)},hi[2]={T(-1e20f),T(-1e20f)};
        for(uint j=0;j<4;j++){
            uint side=j>=split;T a=row[3*j+axis],b=a+row[12+3*j+axis];
            lo[side]=lower(lo[side],lower(a,b));hi[side]=upper(hi[side],upper(a,b));
        }
        if(lo[0]-hi[1]>xi+dh || lo[1]-hi[0]>xi+dh)return miss;
    }
    auto mean=(v[0]+v[1]+v[2]+v[3])*T(.25f);
    T speeds[2]={T(0),T(0)};
    for(uint i=0;i<4;i++){v[i]=v[i]-mean;speeds[i>=split]=upper(speeds[i>=split],norm2v(v[i]));}
    T bound=corrected_sqrt(speeds[0])+corrected_sqrt(speeds[1]);
    if(bound<=T(0))return miss;
    T gap=clearance(p,ee,xi),target=eta*gap,t=T(0);
    for(uint i=0;i<1000;i++){
        T advance=(T(1)-eta)*gap/bound;
        if(!(advance>T(0))){status=2;return t;}
        for(uint j=0;j<4;j++)p[j]=p[j]+v[j]*advance;
        gap=clearance(p,ee,xi);
        if(t>T(0) && gap<target){status=t<T(1)?1:0;return t;}
        t=t+advance;if(t>miss)return miss;
    }
    status=2;return t;
}
