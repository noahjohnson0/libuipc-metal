#include <metal_stdlib>
using namespace metal;

// Physical layout of Eigen::AlignedBox<float,3> and InfoStacklessBVH::Node.
struct Box { packed_float3 lo,hi; };
struct Node { int child,escape; Box box; int bid,cid; };
struct BVHConfig { int queries,inner,stride,capacity; };

// Grown-tree EE refresh using recorded body/contact IDs per leaf. Both
// captured scenes enable every subscene pair.
kernel void self_bvh(device const Box* boxes, device const Node* nodes,
    device const int* leaves, device const int* maxRank, device const int* bids,
    device const int* cids, device const int* self, device const int* mask,
    device const int2* edges, constant BVHConfig& cfg,
    device atomic_uint* count, device int2* pairs, uint rank [[thread_position_in_grid]]) {
    int q=leaves[rank], qb=bids[q], qc=cids[q];
    Box box=boxes[q];
    int n=0;
    while(n>=0) {
        Node node=nodes[n];
        if((n<cfg.inner && maxRank[n]<=int(rank)) ||
           any(float3(box.hi)<float3(node.box.lo)) || any(float3(node.box.hi)<float3(box.lo)) ||
           (node.bid>=0 && qb==node.bid && !self[qb]) ||
           (node.cid>=0 && qc>=0 && !mask[qc*cfg.stride+node.cid])) {
            n=node.escape;
            continue;
        }
        if(node.child>=0) { n=node.child; continue; }
        int other=n-cfg.inner;
        if(other>int(rank)) {
            int r=leaves[other];
            int2 a=edges[q], b=edges[r];
            if(all(a!=b.xx) && all(a!=b.yy)) {
                uint slot=atomic_fetch_add_explicit(count,1u,memory_order_relaxed);
                if(slot<uint(cfg.capacity)) pairs[slot]=int2(min(q,r),max(q,r));
            }
        }
        n=node.escape;
    }
}

// Directional derivative of the signed hinge angle gradient. The columns
// give the exact unconstrained Hessian before spectral projection.
struct Jet { float3 v,d; };
inline Jet sub(Jet a,Jet b) { return {a.v-b.v,a.d-b.d}; }
inline Jet cp(Jet a,Jet b) { return {cross(a.v,b.v),cross(a.d,b.v)+cross(a.v,b.d)}; }
inline float2 dp(Jet a,Jet b) { return {dot(a.v,b.v),dot(a.d,b.v)+dot(a.v,b.d)}; }
inline float2 mul(float2 a,float2 b) { return {a.x*b.x,a.x*b.y+a.y*b.x}; }
inline float2 divj(float2 a,float2 b) {
    float q=a.x/b.x;
    return {q,(a.y-q*b.y)/b.x};
}
inline Jet scale(float2 s,Jet a) { return {s.x*a.v,s.x*a.d+s.y*a.v}; }
inline Jet add(Jet a,Jet b) { return {a.v+b.v,a.d+b.d}; }

inline void angleGradient(thread Jet* x,thread Jet* g) {
    Jet e=sub(x[2],x[1]), a=sub(x[0],x[1]), b=sub(x[3],x[1]);
    Jet n=cp(e,a), m=cp(b,e);
    float2 ns=dp(n,n), ms=dp(m,m), ll=dp(e,e);
    float len=sqrt(ll.x);
    float2 l={len,ll.y/(2*len)};
    g[0]=scale(-divj(l,ns),n);
    g[3]=scale(-divj(l,ms),m);
    g[2]=add(scale(divj(dp(e,a),mul(l,ns)),n),scale(divj(dp(e,b),mul(l,ms)),m));
    g[1]=scale(float2(-1,0),add(add(g[0],g[3]),g[2]));
}

// Cyclic Jacobi, one hinge per thread. Scale-relative stopping handles
// the nearly zero eigenvalues of a flat hinge. Q columns are eigenvectors.
#include "project_psd.h"


inline void bending_element(thread Jet (&x)[4],int4 ids,float2 material,device float* out) {
    Jet g[4];
    float3 e=x[2].v-x[1].v;
    float3 n=cross(e,x[0].v-x[1].v),m=cross(x[3].v-x[1].v,e);
    float theta=atan2(dot(cross(n,m),normalize(e)),dot(n,m));
    float f=material.x, delta=theta-material.y;
    float h[12][12], q[12][12];
    for(int j=0;j<12;++j) {
        x[j/3].d[j%3]=1;
        angleGradient(x,g);
        for(int k=0;k<12;++k) {
            h[k][j]=f*(g[k/3].v[k%3]*g[j/3].v[j%3]+delta*g[k/3].d[k%3]);
            if(j==0) out[k]=f*delta*g[k/3].v[k%3];
        }
        x[j/3].d[j%3]=0;
    }
    projectPSD(h,q);
    int index=12;
    for(int a=0;a<4;++a) for(int b=a;b<4;++b) {
        int l=ids[a]<=ids[b]?a:b, r=a+b-l;
        for(int col=0;col<3;++col) for(int row=0;row<3;++row) {
            float sum=0;
            for(int k=0;k<12;++k) sum+=q[3*l+row][k]*max(0.f,h[k][k])*q[3*r+col][k];
            out[index++]=sum;
        }
    }
}

kernel void bending(device const packed_float3* pos,device const int4* stencil,
                    device const float2* material,device float* result,
                    uint i [[thread_position_in_grid]]) {
    int4 ids=stencil[i];
    Jet x[4];
    for(int k=0;k<4;++k) x[k]={float3(pos[ids[k]]),float3(0)};
    bending_element(x,ids,material[i],result+102*i);
}

kernel void bending_local(device const packed_float3* edges,device const int4* stencil,
                          device const float2* material,device float* result,
                          uint i [[thread_position_in_grid]]) {
    Jet x[4];
    x[0]={float3(edges[3*i+1]),float3(0)}; x[1]={float3(0),float3(0)};
    x[2]={float3(edges[3*i]),float3(0)}; x[3]={float3(edges[3*i+2]),float3(0)};
    bending_element(x,stencil[i],material[i],result+102*i);
}

// bending_local with 16 lanes per hinge. Lane j < 12 builds Hessian column j
// from jet j. Each Jacobi rotation is shared out by row: lane k updates
// h[k][i], h[k][j] and their mirrors and q[k][i], q[k][j]. Lanes i and j
// update the diagonals, and lane 12 zeroes h[i][j]. Every element gets the
// same operations in the same order as bending_element, so the result is
// bit-identical. The host pads the width to whole SIMD groups, so every lane
// reaches every barrier. Padding hinges compute nothing and write nothing.
kernel void resident_bending_coop(device const packed_float3* edges,device const int4* stencil,
                                  device const float2* material,device float* result,
                                  constant uint& count,
                                  uint i [[thread_position_in_grid]],
                                  uint t [[thread_position_in_threadgroup]]) {
    threadgroup float hs[8][144], qs[8][144];
    threadgroup float* H=hs[t/16];
    threadgroup float* Q=qs[t/16];
    uint hinge=i/16;
    int k=int(t%16);
    bool live=hinge<count;
    uint e=live?hinge:0;
    Jet x[4];
    x[0]={float3(edges[3*e+1]),float3(0)}; x[1]={float3(0),float3(0)};
    x[2]={float3(edges[3*e]),float3(0)}; x[3]={float3(edges[3*e+2]),float3(0)};
    float3 ev=x[2].v-x[1].v;
    float3 n=cross(ev,x[0].v-x[1].v),m=cross(x[3].v-x[1].v,ev);
    float theta=atan2(dot(cross(n,m),normalize(ev)),dot(n,m));
    float2 mat=material[e];
    float f=mat.x, delta=theta-mat.y;
    device float* out=result+102*e;
    float rowMax=0;
    if(k<12) {
        int j=k;
        Jet g[4];
        x[j/3].d[j%3]=1;
        angleGradient(x,g);
        for(int r=0;r<12;++r) {
            H[12*r+j]=f*(g[r/3].v[r%3]*g[j/3].v[j%3]+delta*g[r/3].d[r%3]);
            if(j==0 && live) out[r]=f*delta*g[r/3].v[r%3];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if(k<12) for(int c=0;c<12;++c) {
        rowMax=max(rowMax,abs(H[12*k+c])); Q[12*k+c]=float(k==c);
    }
    // max is exact, so combining row maxima gives the serial scaleH.
    float scaleH=rowMax;
    for(ushort o=8;o>0;o>>=1) scaleH=max(scaleH,simd_shuffle_xor(scaleH,o));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool finished=!live;
    for(int sweep=0;sweep<14;++sweep) {
        bool done=true;
        for(int ii=0;ii<11;++ii) for(int jj=ii+1;jj<12;++jj) {
            float a=H[12*ii+jj], hii=H[12*ii+ii], hjj=H[12*jj+jj];
            bool act=!finished && !(abs(a)<=scaleH*2e-7f);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(act) {
                done=false;
                float tau=(hjj-hii)/(2*a);
                float tt=copysign(1.f,tau)/(abs(tau)+sqrt(1+tau*tau));
                float c=rsqrt(1+tt*tt), s=c*tt;
                if(k<12) {
                    if(k!=ii && k!=jj) {
                        float u=H[12*k+ii],v=H[12*k+jj];
                        H[12*k+ii]=H[12*ii+k]=c*u-s*v;
                        H[12*k+jj]=H[12*jj+k]=s*u+c*v;
                    }
                    float u=Q[12*k+ii],v=Q[12*k+jj];
                    Q[12*k+ii]=c*u-s*v; Q[12*k+jj]=s*u+c*v;
                }
                if(k==ii) H[12*ii+ii]=hii-tt*a;
                if(k==jj) H[12*jj+jj]=hjj+tt*a;
                if(k==12) { H[12*ii+jj]=0; H[12*jj+ii]=0; }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(done) finished=true;
        if(simd_all(finished)) break;
    }
    if(!live) return;
    const int2 pairs[10]={{0,0},{0,1},{0,2},{0,3},{1,1},{1,2},{1,3},{2,2},{2,3},{3,3}};
    int4 ids=stencil[e];
    for(int o=k;o<90;o+=16) {
        int2 p=pairs[o/9];
        int l=ids[p.x]<=ids[p.y]?p.x:p.y, r=p.x+p.y-l;
        int col=o%9/3,row=o%3;
        float sum=0;
        for(int kk=0;kk<12;++kk) sum+=Q[12*(3*l+row)+kk]*max(0.f,H[12*kk+kk])*Q[12*(3*r+col)+kk];
        out[12+o]=sum;
    }
}
