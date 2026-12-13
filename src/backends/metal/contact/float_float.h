#pragma once
#include <metal_stdlib>
using namespace metal;
struct DF {
    float h,l;
    DF():h(0),l(0) {}
    explicit DF(float x):h(x),l(0) {}
    DF(float a,float b):h(a),l(b) {}
};
inline DF norm2(float a,float b) { float s=a+b,t=s-a; return DF(s,(a-(s-t))+(b-t)); }
inline DF operator+(DF a,DF b) { DF s=norm2(a.h,b.h);return norm2(s.h,s.l+(a.l+b.l)); }
inline DF operator-(DF a,DF b) { return a+DF(-b.h,-b.l); }
inline DF operator*(DF a,DF b) {
    float p=a.h*b.h;
    return norm2(p,fma(a.h,b.h,-p)+(a.h*b.l+a.l*b.h));
}
inline DF operator/(DF a,DF b) {
    float q=a.h/b.h;
    DF r=a-b*DF(q);
    return norm2(q,(r.h+r.l)/b.h);
}
inline bool operator>=(DF a,DF b) { return a.h>b.h || (a.h==b.h && a.l>=b.l); }
inline bool operator<(DF a,DF b) {return a.h<b.h || (a.h==b.h && a.l<b.l);}
inline bool operator>(DF a,DF b) {return b<a;}
inline bool operator<=(DF a,DF b) {return b>=a;}
inline DF corrected_sqrt(DF a) {
    if(a.h==0)return DF(0);
    float h=sqrt(a.h);
    DF residual=a-DF(h)*DF(h);
    return norm2(h,(residual.h+residual.l)/(2*h));
}
