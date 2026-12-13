#include "../contact/float_float.h"
#include "project_psd.h"

// One shape or mass term per body. Each output is a 12-vector and 12x12 matrix.
kernel void affine_derivatives(device const float* rows,device const uint* kind,
                               device float* values,uint i [[thread_position_in_grid]]) {
    device const float* p=rows+32*i;
    device float* out=values+156*i;
    for(uint j=0;j<156;++j)out[j]=0;
    if(kind[i]==3) {
        DF a[3][3], gram[3][3];
        for(uint r=0;r<3;++r) for(uint j=0;j<3;++j) {
            uint k=2*(3*r+j);a[r][j]=DF(p[k],p[k+1]);
        }
        for(uint r=0;r<3;++r) for(uint s=0;s<3;++s) {
            DF g(r==s ? -1.f : 0.f);
            for(uint j=0;j<3;++j)g=g+a[r][j]*a[s][j];
            gram[r][s]=g;
        }
        float h[12][12]={},q[12][12];
        for(uint r=0;r<3;++r) for(uint j=0;j<3;++j) {
            uint v=3+3*r+j;
            DF derivative;
            for(uint s=0;s<3;++s)derivative=derivative+gram[r][s]*a[s][j];
            out[v]=4*p[18]*(derivative.h+derivative.l);
            for(uint s=0;s<3;++s) for(uint k=0;k<3;++k) {
                DF entry=a[r][k]*a[s][j];
                if(j==k)entry=entry+gram[r][s];
                if(r==s)for(uint t=0;t<3;++t)entry=entry+a[t][k]*a[t][j];
                h[v][3+3*s+k]=4*p[18]*(entry.h+entry.l);
            }
        }
        projectPSD(h,q);
        for(uint v=3;v<12;++v) for(uint w=3;w<12;++w) {
            float sum=0;
            for(uint k=3;k<12;++k)sum+=q[v][k]*max(0.f,h[k][k])*q[w][k];
            out[12+v*12+w]=sum;
        }
        return;
    }
    float m=p[12],st=p[25],sr=p[26];
    if(m<=0 || (st==0 && sr==0)) return;
    for(uint v=0;v<12;++v) {
        uint axis=v<3?v:(v-3)/3, dir=v<3?3:(v-3)%3;
        float g=0;
        for(uint w=0;w<12;++w) {
            uint other=w<3?w:(w-3)/3,k=w<3?3:(w-3)%3;
            if(axis!=other)continue;
            float h;
            if(dir==3 && k==3)h=st*m;
            else if(dir==3 || k==3)h=st*p[13+min(dir,k)];
            else h=sr*p[16+3*dir+k]+(st-sr)*p[13+dir]*p[13+k]/m;
            out[12+v*12+w]=h;
            g+=h*p[w];
        }
        out[v]=g;
    }
}

// Invert a reconstructed diagonal block for the affine local preconditioner.
// Record a failing pivot so the caller can reject a singular linearization.
kernel void affine_inverse(device const float* blocks, device float* inverse,
                           device uint* failed, uint body [[thread_position_in_grid]]) {
    float a[12][24];
    for (uint r=0; r<12; ++r) for (uint c=0; c<12; ++c) {
        a[r][c]=blocks[144*body+12*r+c];
        a[r][12+c]=r==c ? 1.f : 0.f;
    }
    failed[body]=0;
    for (uint k=0; k<12; ++k) {
        uint pivot=k;
        for (uint r=k+1; r<12; ++r)
            if (abs(a[r][k])>abs(a[pivot][k])) pivot=r;
        float divisor=a[pivot][k];
        if (divisor==0 || !isfinite(divisor)) {
            failed[body]=k+1;
            return;
        }
        for (uint c=k; c<24; ++c) {
            float old=a[k][c];
            a[k][c]=a[pivot][c]/divisor;
            if (k!=pivot) a[pivot][c]=old;
        }
        for (uint r=0; r<12; ++r) if (r!=k) {
            float factor=a[r][k];
            for (uint c=k+1; c<24; ++c) a[r][c]=fma(-factor,a[k][c],a[r][c]);
        }
    }
    for (uint r=0; r<12; ++r) for (uint c=0; c<12; ++c)
        inverse[144*body+12*r+c]=a[r][12+c];
}
