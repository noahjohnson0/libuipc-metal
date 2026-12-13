#pragma once
#include "float_float.h"
// Cyclic Jacobi eigen-decomposition in float pairs over the leading m x m block
// of a symmetric 12 x 12 matrix. On return h holds the eigenvalues on its
// diagonal and q the eigenvectors as columns.
inline void project_psd_pair(thread DF (&h)[12][12],thread DF (&q)[12][12],uint m) {
    float scale=0;
    for(uint i=0;i<m;++i) for(uint j=0;j<m;++j) {
        scale=max(scale,abs(h[i][j].h)); q[i][j]=DF(float(i==j));
    }
    for(uint sweep=0;sweep<24;++sweep) {
        bool done=true;
        for(uint i=0;i+1<m;++i) for(uint j=i+1;j<m;++j) {
            DF a=h[i][j];
            if(abs(a.h)<=scale*1e-13f) continue;
            done=false;
            DF tau=(h[j][j]-h[i][i])/(DF(2)*a);
            DF sign(copysign(1.f,tau.h));
            DF t=sign/(sign*tau+corrected_sqrt(DF(1)+tau*tau));
            DF c=DF(1)/corrected_sqrt(DF(1)+t*t),s=c*t;
            for(uint k=0;k<m;++k) {
                if(k!=i && k!=j) {
                    DF u=h[k][i],v=h[k][j];
                    h[k][i]=h[i][k]=c*u-s*v;
                    h[k][j]=h[j][k]=s*u+c*v;
                }
                DF u=q[k][i],v=q[k][j];
                q[k][i]=c*u-s*v; q[k][j]=s*u+c*v;
            }
            h[i][i]=h[i][i]-t*a; h[j][j]=h[j][j]+t*a; h[i][j]=h[j][i]=DF();
        }
        if(done) break;
    }
}
