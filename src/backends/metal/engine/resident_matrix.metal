#include "../linear_system/csr_lanes.h"
#include "../contact/float_float.h"

// Coupled scalar indices follow the backend's FEM/affine layout. The block
// graph is reconstructed at each base from the material pattern and the
// current contact incidences. Each output block has one writer.
struct SparseLayout {uint dofs, vertices, levels, banks, bodies, femOffset, abdOffset;};
struct Incidence {uint4 vertices,next;uint n,kind;};
constant uint absent=0xffffffffu;
inline bool is_fem(uint b,constant SparseLayout& l){return b>=l.femOffset/3 && b<l.femOffset/3+l.vertices;}
inline uint first_vertex(uint b,constant SparseLayout& l){
    return is_fem(b,l)?8*l.bodies+b-l.femOffset/3:8*((b-l.abdOffset/3)/4);
}
inline uint first_block(uint v,constant SparseLayout& l){
    return v>=8*l.bodies?l.femOffset/3+v-8*l.bodies:l.abdOffset/3+4*(v/8);
}
inline uint slot_count(uint v,device const uint* fixed,constant SparseLayout& l){
    return v>=8*l.bodies?1:fixed[v/8]?0:4;
}
kernel void matrix_clear_heads(device atomic_uint* heads,uint i [[thread_position_in_grid]]){
    atomic_store_explicit(heads+i,absent,memory_order_relaxed);
}
kernel void matrix_link(device const uint4* ids,device const uint* kinds,device const uint& count,
                        device const uint& prior,device atomic_uint* heads,device Incidence* incident,
                        uint i [[thread_position_in_grid]]){
    if(i>=count)return;
    uint j=prior+i,k=kinds[i],n=k<2?4:k==2?3:2;
    uint4 v=ids[i],next=uint4(absent);
    for(uint a=0;a<n;a++)next[a]=atomic_exchange_explicit(heads+v[a],4*j+a,memory_order_relaxed);
    incident[j]={v,next,n,k};
}
kernel void matrix_pattern(device const uint* heads,device const Incidence* incident,
                           device const uint* baseRow,device const uint* baseCol,device const uint* fixed,
                           constant SparseLayout& l,device uint* mask,device uint* sizes,uint b [[thread_position_in_grid]]){
    uint words=(l.dofs/3+31)/32;
    device uint* row=mask+b*words;
    for(uint j=0;j<words;j++)row[j]=0;
    for(uint j=baseRow[b];j<baseRow[b+1];j++)row[baseCol[j]/32]|=1u<<(baseCol[j]%32);
    uint first=first_vertex(b,l),count=is_fem(b,l)?1:8;
    if(slot_count(first,fixed,l)){
        for(uint v=first;v<first+count;v++)
            for(uint link=heads[v];link!=absent;){
                auto c=incident[link/4];link=c.next[link%4];
                for(uint a=0;a<c.n;a++){
                    uint u=c.vertices[a],p=first_block(u,l),n=slot_count(u,fixed,l);
                    for(uint k=0;k<n;k++){uint j=p+k;row[j/32]|=1u<<(j%32);}
                }
            }
    }
    uint size=0;
    for(uint j=0;j<words;j++)size+=popcount(row[j]);
    sizes[b]=size;
}
kernel void matrix_scan(device const uint* sizes,constant SparseLayout& l,constant uint& capacity,
                        device uint* row,device uint& fatal){
    uint n=l.dofs/3,p=0;
    for(uint i=0;i<n;i++){row[i]=p;p+=sizes[i];}
    row[n]=p;
    if(p>capacity){fatal=1;for(uint i=0;i<=n;i++)row[i]=0;}
}
kernel void matrix_columns(device const uint* mask,device const uint* row,constant SparseLayout& l,
                           device uint* col,device uint* owner,uint b [[thread_position_in_grid]]){
    uint p=row[b],words=(l.dofs/3+31)/32;
    if(p==row[b+1])return;
    for(uint w=0;w<words;w++){
        uint bits=mask[b*words+w];
        while(bits){uint bit=ctz(bits);bits&=bits-1;owner[p]=b;col[p++]=32*w+bit;}
    }
}
inline uint find_block(device const uint* row,device const uint* col,uint r,uint c){
    uint a=row[r],z=row[r+1],end=z;
    while(a<z){uint m=(a+z)/2;if(col[m]<c)a=m+1;else z=m;}
    return a<end&&col[a]==c?a:absent;
}
inline DF hessian(device const DF* blocks,uint i,uint n,uint a,uint b,uint d,uint e){
    if(a>b){uint t=a;a=b;b=t;t=d;d=e;e=t;}
    return blocks[90*i+9*(a*(2*n+1-a)/2+b-a)+3*d+e];
}
kernel void matrix_values(device const uint* heads,device const Incidence* incident,device const DF* blocks,
                          device const DF* local,device const uint* fixed,constant SparseLayout& l,
                          device const uint* baseRow,device const uint* baseCol,device const uint* routes,device const DF* sums,
                          device const uint* row,device const uint* col,device const uint* owner,device DF* matrix,
                          uint i [[thread_position_in_grid]]){
    uint j=i/9;
    if(j>=row[l.dofs/3])return;
    uint r=owner[j],c=col[j],d=i%9/3,e=i%3,v0=first_vertex(r,l);
    uint b=find_block(baseRow,baseCol,r,c);
    DF material;
    if(b!=absent){uint route=routes[9*b+3*d+e];if(route!=absent)material=sums[route];}
    DF contact;
    if(slot_count(v0,fixed,l)){
        uint slot=r-first_block(v0,l),axis=slot?slot-1:d,end=v0+(is_fem(r,l)?1:8);
        for(uint v=v0;v<end;v++){
            DF left=slot?local[3*v+d]:DF(1);
            for(uint link=heads[v];link!=absent;){
                uint id=link/4,a=link%4;auto p=incident[id];link=p.next[a];
                for(uint k=0;k<p.n;k++){
                    uint u=p.vertices[k],s=c-first_block(u,l);
                    if(s>=slot_count(u,fixed,l))continue;
                    DF right=s?local[3*u+e]:DF(1);
                    contact=contact+left*hessian(blocks,id,p.n,a,k,axis,s?s-1:e)*right;
                }
            }
        }
    }
    matrix[i]=material+contact;
}
kernel void matrix_rhs(device const uint* heads,device const Incidence* incident,device const packed_float3* force,
                       device const DF* local,device const uint* fixed,constant SparseLayout& l,
                       device const uint* route,device const DF* sums,device DF* rhs,uint i [[thread_position_in_grid]]){
    uint r=i/3,d=i%3,first=first_vertex(r,l),slot=r-first_block(first,l),axis=slot?slot-1:d;
    DF result=sums[route[i]];
    if(slot_count(first,fixed,l))for(uint v=first;v<first+(is_fem(r,l)?1:8);v++){
        DF scale=slot?local[3*v+d]:DF(1);
        for(uint link=heads[v];link!=absent;){
            result=result-DF(float3(force[link])[axis])*scale;
            link=incident[link/4].next[link%4];
        }
    }
    rhs[i]=result;
}
kernel void matrix_product(device const uint* row,device const uint* col,device const DF* matrix,
                           device const DF* p,device DF* ap,uint i [[thread_position_in_grid]]){
    DF value;
    for(uint j=row[i/3];j<row[i/3+1];j++)
        for(uint k=0;k<3;k++)value=value+matrix[9*j+3*(i%3)+k]*p[3*col[j]+k];
    ap[i]=value;
}
kernel void matrix_affine(device const uint* row,device const uint* col,device const DF* matrix,
                          constant SparseLayout& l,device float* blocks,uint i [[thread_position_in_grid]]){
    uint b=l.abdOffset/3+4*(i/144),r=i%144/12,c=i%12;
    uint j=find_block(row,col,b+r/3,b+c/3);
    blocks[i]=j==absent?0:matrix[9*j+3*(r%3)+c%3].h;
}
kernel void matrix_galerkin(device const uint* row,device const uint* col,device const DF* matrix,
                            constant SparseLayout& l,device const uint* map,device const uint* offsets,
                            device const uint* vertices,device float2* dense,uint i [[thread_position_in_grid]]){
    uint bank=i/(48*48),r=i/48%48,c=i%48,rn=16*bank+r/3,cn=16*bank+c/3;
    DF value;
    for(uint a=offsets[rn];a<offsets[rn+1];a++){
        uint v=vertices[a],b=l.femOffset/3+v;
        for(uint j=row[b];j<row[b+1];j++){
            uint u=col[j]-l.femOffset/3;
            if(u>=l.vertices)continue;
            for(uint k=0;k<l.levels;k++)
                if(map[k*l.vertices+v]==rn && map[k*l.vertices+u]==cn)
                    value=value+matrix[9*j+3*(r%3)+c%3];
        }
    }
    dense[i]=float2(value.h,value.l);
}

kernel void matrix_counts(device const uint& n,device const uint& f,device uint2& counts){counts=uint2(n,f);}

inline device uint& next_link(device Incidence* p,uint link){
    return reinterpret_cast<device uint*>(p+link/4)[4+link%4];
}
kernel void matrix_order_links(device uint* heads,device Incidence* incident,uint v [[thread_position_in_grid]]){
    uint list=heads[v];
    if(list==absent)return;
    // Linked-list mergesort, independently per physical vertex. Each (stencil,
    // vertex slot) has just one owner, even if several vertices share a stencil.
    for(uint step=1;;step*=2){
        uint p=list,tail=absent,merged=0;list=absent;
        while(p!=absent){
            merged++;uint q=p,na=0,nb=step;
            for(;na<step && q!=absent;na++)q=next_link(incident,q);
            while(na || (nb && q!=absent)){
                uint a;
                if(na && (!nb || q==absent || p<q)){a=p;p=next_link(incident,p);na--;}
                else {a=q;q=next_link(incident,q);nb--;}
                if(tail==absent)list=a;else next_link(incident,tail)=a;
                tail=a;
            }
            p=q;
        }
        next_link(incident,tail)=absent;
        if(merged<=1)break;
    }
    heads[v]=list;
}

// Ordered incidence lists by counting sort. The result equals matrix_order_links:
// each vertex's links in ascending link index (links are distinct, so the order is
// unique). Lists up to 256 links are ranked directly; longer ones are cut into
// 4096-link chunks, each sorted in threadgroup memory, and then merged by rank.
constant uint orderSmall=256, orderChunk=4096;
kernel void matrix_order_clear(device uint* sizes,device uint& chunks,uint v [[thread_position_in_grid]]){
    sizes[v]=0;
    if(v==0)chunks=0;
}
// The entries matrix_link wrote: active i < min(count, capacity) at i, friction at
// active count + i; limits = (active capacity, friction capacity, entries, vertices).
inline bool order_entry(uint i,uint active,uint friction,uint4 limits,thread uint& j){
    uint na=min(active,limits.x);
    if(i<na)j=i;
    else if(i-na<min(friction,limits.y))j=active+(i-na);
    else return false;
    return j<limits.z;
}
kernel void matrix_order_count(device const Incidence* incident,device const uint& active,device const uint& friction,
                               constant uint4& limits,device atomic_uint* sizes,
                               uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(uint n=min(active,limits.x)+min(friction,limits.y);i<n;i+=workers){
        uint j;if(!order_entry(i,active,friction,limits,j))continue;
        uint4 v=incident[j].vertices;uint m=min(incident[j].n,4u);
        for(uint a=0;a<m;a++)if(v[a]<limits.w)atomic_fetch_add_explicit(sizes+v[a],1,memory_order_relaxed);
    }
}
kernel void matrix_order_scan(device atomic_uint* sizes,device uint2* ranges,constant uint4& limits,device uint& total,
                              uint t [[thread_index_in_threadgroup]]){
    threadgroup uint part[128];
    uint vertices=limits.w,per=(vertices+127)/128,lo=min(vertices,t*per),hi=min(vertices,lo+per),sum=0;
    for(uint v=lo;v<hi;v++)sum+=atomic_load_explicit(sizes+v,memory_order_relaxed);
    part[t]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=1;k<128;k*=2){
        uint x=t>=k?part[t-k]:0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[t]+=x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint base=t?part[t-1]:0;
    for(uint v=lo;v<hi;v++){
        uint n=atomic_exchange_explicit(sizes+v,0,memory_order_relaxed);
        ranges[v]=uint2(n,base);base+=n;
    }
    if(t==127)total=part[127];
}
kernel void matrix_order_scatter(device const Incidence* incident,device const uint& active,device const uint& friction,
                                 constant uint4& limits,device const uint2* ranges,device atomic_uint* sizes,
                                 device uint* keys,device uint* owners,
                                 uint i [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(uint n=min(active,limits.x)+min(friction,limits.y);i<n;i+=workers){
        uint j;if(!order_entry(i,active,friction,limits,j))continue;
        uint4 v=incident[j].vertices;uint m=min(incident[j].n,4u);
        for(uint a=0;a<m;a++){
            if(v[a]>=limits.w)continue;
            uint p=ranges[v[a]].y+atomic_fetch_add_explicit(sizes+v[a],1,memory_order_relaxed);
            keys[p]=4*j+a;owners[p]=v[a];
        }
    }
}
kernel void matrix_order_rank(device const uint* keys,device const uint* owners,device const uint2* ranges,
                              device const uint& total,device uint* sorted,device atomic_uint* chunks,device uint2* tasks,
                              uint p [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;p<total;p+=workers){
        uint2 r=ranges[owners[p]];
        if(r.x<=orderSmall){
            uint key=keys[p],rank=0;
            for(uint j=r.y;j<r.y+r.x;j++)rank+=keys[j]<key;
            sorted[r.y+rank]=key;
        }else if((p-r.y)%orderChunk==0){
            uint slot=atomic_fetch_add_explicit(chunks,1,memory_order_relaxed);
            tasks[slot]=uint2(p,min(orderChunk,r.y+r.x-p));
        }
    }
}
kernel void matrix_order_chunks(device const uint* keys,device const uint& chunks,device const uint2* tasks,
                                device uint* partial,uint t [[thread_index_in_threadgroup]],
                                uint g [[threadgroup_position_in_grid]],uint workers [[threads_per_grid]]){
    threadgroup uint s[orderChunk];
    for(uint c=g,groups=workers/128;c<chunks;c+=groups){
        uint2 task=tasks[c];uint size=2;
        while(size<task.y)size*=2;
        for(uint i=t;i<size;i+=128)s[i]=i<task.y?keys[task.x+i]:0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=2;k<=size;k*=2)
            for(uint j=k/2;j;j/=2){
                for(uint i=t;i<size;i+=128){
                    uint l=i^j;
                    if(l>i){
                        uint a=s[i],b=s[l];
                        if((a>b)==((i&k)==0)){s[i]=b;s[l]=a;}
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        for(uint i=t;i<task.y;i+=128)partial[task.x+i]=s[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void matrix_order_merge(device const uint* partial,device const uint* owners,device const uint2* ranges,
                               device const uint& total,device uint* sorted,
                               uint p [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;p<total;p+=workers){
        uint2 r=ranges[owners[p]];
        if(r.x<=orderSmall)continue;
        uint key=partial[p],local=p-r.y,own=local/orderChunk,rank=local%orderChunk;
        for(uint c=0;c*orderChunk<r.x;c++){
            if(c==own)continue;
            uint lo=r.y+c*orderChunk,hi=r.y+min(r.x,(c+1)*orderChunk);
            while(lo<hi){uint mid=(lo+hi)/2;if(partial[mid]<key)lo=mid+1;else hi=mid;}
            rank+=lo-(r.y+c*orderChunk);
        }
        sorted[r.y+rank]=key;
    }
}
kernel void matrix_order_relink(device const uint* sorted,device const uint* owners,device const uint2* ranges,
                                device const uint& total,device uint* heads,device Incidence* incident,
                                uint p [[thread_position_in_grid]],uint workers [[threads_per_grid]]){
    for(;p<total;p+=workers){
        uint v=owners[p],link=sorted[p];uint2 r=ranges[v];
        next_link(incident,link)=p+1<r.y+r.x?sorted[p+1]:absent;
        if(p==r.y)heads[v]=link;
    }
}

// A row's matrix product is consumed by that same thread in p^T A p.
// Preserve the scalar order in the product and the 128-way paired dot tree.
kernel void matrix_product_dot(device const uint* row,device const uint* col,device const DF* matrix,
                               device const DF* p,device DF* ap,device DF* partial,constant SparseLayout& layout,
                               uint i [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]],
                               uint group [[threadgroup_position_in_grid]]){
    threadgroup float2 terms[128];
    DF v;
    if(i<layout.dofs){
        DF sum;
        for(uint j=row[i/3];j<row[i/3+1];j++)
            for(uint k=0;k<3;k++)sum=sum+matrix[9*j+3*(i%3)+k]*p[3*col[j]+k];
        ap[i]=sum;v=p[i]*sum;
    }
    terms[lane]=float2(v.h,v.l);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=64;k;k/=2){
        if(lane<k){float2 a=terms[lane],b=terms[lane+k];DF x=DF(a.x,a.y)+DF(b.x,b.y);terms[lane]=float2(x.h,x.l);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!lane)partial[group]=DF(terms[0].x,terms[0].y);
}

// The resident matrix stores 3x3 blocks. Each team computes one component
// of the output, striding over blocks and reading three contiguous values.
kernel void matrix_product_lanes(device const uint* rows, device const uint* columns,
    device const DF* values, device const DF* x, device DF* out,
    constant uint& teamSize, uint index [[thread_position_in_grid]]) {
    uint component = index / teamSize, lane = index % teamSize, row = component / 3;
    DF partial;
    for(uint j = rows[row] + lane; j < rows[row + 1]; j += teamSize) {
        uint a = 9 * j + 3 * (component % 3), b = 3 * columns[j];
        for(uint k = 0; k < 3; ++k) partial = partial + values[a + k] * x[b + k];
    }
    partial = row_reduce(partial, teamSize);
    if(lane == 0) out[component] = partial;
}

// For each restriction-list entry, remember which block-row positions feed
// each bank column. The consumer visits set bits in increasing CSR order.
kernel void matrix_galerkin_masks(device const uint* rows, device const uint* cols,
    constant SparseLayout& l, device const uint* map, device const uint* offsets,
    device const uint* vertices, device uint* masks, uint a [[thread_position_in_grid]]) {
    uint lo=0, hi=16*l.banks;
    if(a>=offsets[hi]) return;
    while(lo+1<hi) {
        uint mid=(lo+hi)/2;
        if(offsets[mid]<=a) lo=mid;
        else hi=mid;
    }
    uint node=lo,v=vertices[a],b=l.femOffset/3+v,degree=rows[b+1]-rows[b];
    uint chosen=0, levels=0;
    for(uint k=0;k<l.levels;++k) if(map[k*l.vertices+v]==node) {chosen=k; ++levels;}
    bool fallback=degree>32 || levels>1;
    // Stride 18: 16 column masks, the fallback flag, then the row start, so
    // matrix_galerkin_masked reaches the matrix in one dependent load.
    masks[18*a+16]=uint(fallback);
    masks[18*a+17]=rows[b];
    if(fallback) return;
    uint bits[16]={};
    if(levels) for(uint j=0;j<degree;++j) {
        uint u=cols[rows[b]+j]-l.femOffset/3;
        if(u>=l.vertices) continue;
        uint column=map[chosen*l.vertices+u];
        if(column/16==node/16) bits[column%16]|=1u<<j;
    }
    for(uint c=0;c<16;++c) masks[18*a+c]=bits[c];
}

// Up to four leading masked terms of one vertex, loaded ahead of their adds.
struct GalerkinTerms { DF t[4]; uint n, rest; };
inline GalerkinTerms galerkin_terms(device const DF* matrix, uint bits, uint begin, uint cmp) {
    GalerkinTerms g;
    g.n=min(popcount(bits),4u);
    uint j0=bits?ctz(bits):0; bits&=bits-1;
    uint j1=bits?ctz(bits):j0; bits&=bits-1;
    uint j2=bits?ctz(bits):j0; bits&=bits-1;
    uint j3=bits?ctz(bits):j0; bits&=bits-1;
    g.rest=bits;
    g.t[0]=matrix[9*(begin+j0)+cmp]; g.t[1]=matrix[9*(begin+j1)+cmp];
    g.t[2]=matrix[9*(begin+j2)+cmp]; g.t[3]=matrix[9*(begin+j3)+cmp];
    return g;
}

// Each thread sums its masked terms over the node's vertices in list order.
// The loads run ahead: entry metadata two vertices ahead and the first four
// terms one vertex ahead. The DF adds keep the same operands in the same order.
kernel void matrix_galerkin_masked(device const uint* rows, device const uint* cols,
    device const DF* matrix, constant SparseLayout& l, device const uint* map,
    device const uint* offsets, device const uint* vertices, device const uint* masks,
    device float2* dense, uint i [[thread_position_in_grid]]) {
    uint node=i/(48*3), c=i%48, cmp=3*(i/48%3)+c%3;
    DF value;
    uint first=offsets[node], last=offsets[node+1];
    if(first<last) {
        uint a1=min(first+1,last-1);
        uint fall0=masks[18*first+16], bits0=masks[18*first+c/3], begin0=masks[18*first+17];
        uint fall1=masks[18*a1+16], bits1=masks[18*a1+c/3], begin1=masks[18*a1+17];
        GalerkinTerms next=galerkin_terms(matrix,fall0?0:bits0,begin0,cmp);
        for(uint a=first;a<last;++a) {
            uint a2=min(a+2,last-1);
            uint fall2=masks[18*a2+16], bits2=masks[18*a2+c/3], begin2=masks[18*a2+17];
            GalerkinTerms cur=next;
            next=galerkin_terms(matrix,fall1?0:bits1,begin1,cmp);
            if(fall0) {
                uint v=vertices[a], b=l.femOffset/3+v, target=(node/16)*16+c/3;
                for(uint j=rows[b];j<rows[b+1];++j) {
                    uint u=cols[j]-l.femOffset/3;
                    if(u>=l.vertices) continue;
                    for(uint k=0;k<l.levels;++k)
                        if(map[k*l.vertices+v]==node && map[k*l.vertices+u]==target)
                            value=value+matrix[9*j+cmp];
                }
            } else {
                if(cur.n>0) value=value+cur.t[0];
                if(cur.n>1) value=value+cur.t[1];
                if(cur.n>2) value=value+cur.t[2];
                if(cur.n>3) value=value+cur.t[3];
                uint bits=cur.rest;
                while(bits) {
                    uint j0=ctz(bits); bits&=bits-1;
                    bool h1=bits!=0; uint j1=h1?ctz(bits):j0; bits&=bits-1;
                    bool h2=bits!=0; uint j2=h2?ctz(bits):j0; bits&=bits-1;
                    bool h3=bits!=0; uint j3=h3?ctz(bits):j0; bits&=bits-1;
                    DF t0=matrix[9*(begin0+j0)+cmp], t1=matrix[9*(begin0+j1)+cmp];
                    DF t2=matrix[9*(begin0+j2)+cmp], t3=matrix[9*(begin0+j3)+cmp];
                    value=value+t0;
                    if(h1) value=value+t1;
                    if(h2) value=value+t2;
                    if(h3) value=value+t3;
                }
            }
            fall0=fall1; bits0=bits1; begin0=begin1;
            fall1=fall2; bits1=bits2; begin1=begin2;
        }
    }
    dense[i]=float2(value.h,value.l);
}
