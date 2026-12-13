#include "../contact/float_float.h"
using namespace metal;

// Columns of F are the current warp and weft directions. The constitutive
// model projects the two stretch blocks and the shear term separately.
kernel void membrane_derivatives(device const float* rows,device float* outputs,
                                 uint i [[thread_position_in_grid]]) {
    device const float* p=rows+32*i;
    float3 e=float3(p[0],p[1],p[2]),f=float3(p[3],p[4],p[5]);
    float3 u=e*p[6]+f*p[7],v=e*p[8]+f*p[9];
    float ka=p[10],kb=p[11],ks=p[12],rate=p[13],weight=p[14];
    float I6=dot(u,v),I2=dot(u,u)+dot(v,v);
    float lambda=(I2+sqrt(I2*I2+12*I6*I6))*0.5f;
    float3 q0=I6*u+lambda*v,q1=I6*v+lambda*u;
    float norm=rsqrt(dot(q0,q0)+dot(q1,q1));q0*=norm;q1*=norm;
    float sign=I6>=0 ? 1.f : -1.f;
    float3 tq0=(q0+sign*q1)*0.5f,tq1=(q1+sign*q0)*0.5f;
    float den=dot(tq0,tq0)+dot(tq1,tq1);
    float3 axis[2]={u,v}, q[2]={q0,q1},tq[2]={tq0,tq1},g[2];
    float stiffness[2]={ka,kb},diag[2],along[2];
    for(uint k=0;k<2;++k) {
        float z=max(dot(axis[k],axis[k]),1e-12f),length=sqrt(z),d=length-1;
        float slope=2*d/length;
        if(d>0)slope+=3*rate*d*d/length;
        g[k]=stiffness[k]*slope*axis[k]+2*ks*I6*axis[1-k];
        diag[k]=d>0 ? stiffness[k]*d*(3*rate*d+2)/length : 0;
        along[k]=stiffness[k]*(d>0 ? (3*rate*(z-1)+2)/length : 2)/z;
    }
    // Near the rest metric, forming length(F)-1 after rounding F loses
    // most of the small membrane gradient. Only this stress needs a pair.
    if(p[25]!=0) {
        DF frame[2][3], metric[2],shear;
        for(uint k=0;k<2;++k) {
            DF b0(p[6+2*k],p[21+2*k]),b1(p[7+2*k],p[22+2*k]);
            for(uint j=0;j<3;++j) {
                frame[k][j]=DF(p[j],p[15+j])*b0+DF(p[3+j],p[18+j])*b1;
                metric[k]=metric[k]+frame[k][j]*frame[k][j];
            }
        }
        for(uint j=0;j<3;++j)shear=shear+frame[0][j]*frame[1][j];
        for(uint k=0;k<2;++k) {
            DF z=metric[k]>DF(1e-12f) ? metric[k] : DF(1e-12f);
            DF r=corrected_sqrt(z),d=(z-DF(1))/(r+DF(1));
            if(p[25]>1) {
                bool tensile=d>DF(0);
                DF transverse=tensile ? DF(stiffness[k])*d*(DF(3*rate)*d+DF(2))/r : DF(0);
                DF longitudinal=DF(stiffness[k])*(tensile ? (DF(3*rate)*(z-DF(1))+DF(2))/r : DF(2))/z;
                diag[k]=transverse.h+transverse.l;along[k]=longitudinal.h+longitudinal.l;
                for(uint j=0;j<3;++j)axis[k][j]=frame[k][j].h+frame[k][j].l;
            }
            DF slope=DF(2)*d/r;
            if(d>DF(0))slope=slope+DF(3*rate)*d*d/r;
            for(uint j=0;j<3;++j) {
                DF stress=DF(stiffness[k])*slope*frame[k][j]+DF(2*ks)*shear*frame[1-k][j];
                g[k][j]=stress.h+stress.l;
            }
        }
    }
    float2 coeff[3]={-float2(p[6]+p[7],p[8]+p[9]),float2(p[6],p[8]),float2(p[7],p[9])};
    device float* out=outputs+63*i;
    for(uint a=0;a<3;++a) {
        float3 value=weight*(coeff[a].x*g[0]+coeff[a].y*g[1]);
        for(uint j=0;j<3;++j)out[3*a+j]=value[j];
    }
    uint offset=9;
    for(uint a=0;a<3;++a) for(uint b=a;b<3;++b)
        for(uint j=0;j<3;++j) for(uint m=0;m<3;++m) {
            float h=0;
            for(uint k=0;k<2;++k) for(uint l=0;l<2;++l) {
                float T=j==m ? (k==l ? 0.5f : sign*0.5f) : 0;
                float shear=abs(I6)*(T-tq[k][j]*tq[l][m]/den)+lambda*q[k][j]*q[l][m];
                float block=2*ks*shear;
                if(k==l)block+=float(j==m)*diag[k]+along[k]*axis[k][j]*axis[k][m];
                h+=coeff[a][k]*block*coeff[b][l];
            }
            out[offset++]=weight*h;
        }
}

kernel void fem_inertia(device const float* rows,device float4* out,uint i [[thread_position_in_grid]]) {
    device const float* p=rows+4*i;
    out[i]=float4(p[3]*float3(p[0],p[1],p[2]),p[3]);
}
