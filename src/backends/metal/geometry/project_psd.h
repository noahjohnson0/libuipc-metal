#pragma once
inline void projectPSD(thread float (&h)[12][12],thread float (&q)[12][12]) {
    float scaleH=0;
    for(int i=0;i<12;++i) for(int j=0;j<12;++j) {
        scaleH=max(scaleH,abs(h[i][j])); q[i][j]=float(i==j);
    }
    for(int sweep=0;sweep<14;++sweep) {
        bool done=true;
        for(int i=0;i<11;++i) for(int j=i+1;j<12;++j) {
            float a=h[i][j];
            if(abs(a)<=scaleH*2e-7f) continue;
            done=false;
            float tau=(h[j][j]-h[i][i])/(2*a);
            float t=copysign(1.f,tau)/(abs(tau)+sqrt(1+tau*tau));
            float c=rsqrt(1+t*t), s=c*t;
            for(int k=0;k<12;++k) {
                if(k!=i && k!=j) {
                    float u=h[k][i],v=h[k][j];
                    h[k][i]=h[i][k]=c*u-s*v;
                    h[k][j]=h[j][k]=s*u+c*v;
                }
                float u=q[k][i],v=q[k][j];
                q[k][i]=c*u-s*v; q[k][j]=s*u+c*v;
            }
            h[i][i]-=t*a; h[j][j]+=t*a; h[i][j]=h[j][i]=0;
        }
        if(done) break;
    }
}
