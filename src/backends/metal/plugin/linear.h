#pragma once
#include "../linear_system/pcg.h"
#include <pybind11/numpy.h>
#include <span>
#include <stdexcept>

namespace metal_host
{
namespace py = pybind11;
using namespace uipc::backend::metal;
using U32 = py::array_t<uint32_t, py::array::c_style>;
using F64 = py::array_t<double, py::array::c_style>;
struct Pair { float hi, lo; };

inline Pair split_pair(double v)
{
    auto hi=static_cast<float>(v);
    return {hi, static_cast<float>(v-hi)};
}

// Static cloth partition, persistent Metal scratch. The host receives scalar
// CSR from live material/contact assembly; no recorded sparse pattern is used.
class Linear
{
    id<MTLDevice> d;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> invertMas, invertAbd;
    PcgLayout layout;
    PcgBuffers inputs;
    id<MTLBuffer> dense, affine, rawAffine, failures, abdFailures, solution;
    std::vector<double> hostDense;
    template<class T> id<MTLBuffer> copy(const T* p,size_t n)
    {
        auto b=[d newBufferWithBytes:p length:sizeof(T)*n options:MTLResourceStorageModeShared];
        if(!b)throw std::bad_alloc();
        return b;
    }
    id<MTLBuffer> alloc(size_t n)
    {
        auto b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];
        if(!b)throw std::bad_alloc();
        return b;
    }
    id<MTLComputePipelineState> pipeline(NSString* name)
    {
        NSError* error=nil;
        auto ps=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        if(!ps)throw std::runtime_error(error.localizedDescription.UTF8String);
        return ps;
    }
public:
    Linear(id<MTLCommandQueue> queue, id<MTLLibrary> library, U32 info, U32 map,
           U32 offsets, U32 vertices) : d(queue.device), q(queue), lib(library)
    {
        if(info.size()!=7) throw std::invalid_argument("invalid PCG layout");
        std::memcpy(&layout,info.data(),sizeof(layout));
        auto [n,v,levels,banks,bodies,fo,ao]=layout;
        if(ao || fo!=12*bodies || n!=fo+3*v || !v || !bodies || !banks ||
           size_t(map.size())!=size_t(v)*levels || vertices.size()!=map.size() ||
           offsets.size()!=16*banks+1 || offsets.data()[16*banks]!=map.size())
            throw std::invalid_argument("inconsistent MAS layout");
        for(auto index:std::span(map.data(),map.size()))
            if(index>=16*banks) throw std::invalid_argument("out-of-range MAS node");
        inputs.mapping=copy(map.data(),map.size());
        inputs.restriction_offsets=copy(offsets.data(),offsets.size());
        inputs.restriction_vertices=copy(vertices.data(),vertices.size());
        hostDense.resize(size_t(banks)*48*48);
        dense=alloc(hostDense.size()*sizeof(Pair));
        inputs.cluster_inverse=alloc(hostDense.size()*4);
        affine=alloc(bodies*144*4);
        rawAffine=alloc(affine.length);
        inputs.affine_inverse=alloc(bodies*144*sizeof(Pair));
        failures=alloc(banks*4);
        abdFailures=alloc(bodies*4);
        inputs.rhs=alloc(n*sizeof(Pair));
        solution=alloc(inputs.rhs.length);
        invertMas=pipeline(@"mas_inverse");
        invertAbd=pipeline(@"affine_inverse");
    }

    py::tuple solve(U32 row,U32 col,F64 values,F64 rhs,float tolerance,unsigned limit)
    {
        @autoreleasepool {
            auto [n,v,levels,banks,bodies,fo,ao]=layout;
            auto r=row.data(), c=col.data();
            if(row.size()!=n+1 || rhs.size()!=n || col.size()!=values.size() || r[0] || r[n]!=col.size())
                throw std::invalid_argument("inconsistent PCG operands");
            inputs.row=copy(r,n+1);
            inputs.col=copy(c,col.size());
            inputs.values=alloc(values.size()*sizeof(Pair));
            std::fill(hostDense.begin(),hostDense.end(),0.);
            auto a=static_cast<Pair*>(inputs.values.contents);
            auto b=static_cast<Pair*>(inputs.rhs.contents);
            auto abd=static_cast<float*>(affine.contents);
            const auto map=static_cast<const uint32_t*>(inputs.mapping.contents);
            std::fill_n(abd,bodies*144,0.f);
            for(unsigned i=0;i<n;i++){
                if(r[i+1]<r[i] || r[i+1]>r[n])throw std::invalid_argument("invalid CSR offsets");
                b[i]=split_pair(rhs.data()[i]);
                for(unsigned j=r[i];j<r[i+1];j++){
                    unsigned k=c[j];
                    if(k>=n)throw std::invalid_argument("invalid CSR column");
                    double value=values.data()[j];
                    a[j]=split_pair(value);
                    if(i<fo && i/12==k/12)
                        abd[(i/12)*144+(i%12)*12+k%12]=static_cast<float>(value);
                    if(i<fo || k<fo)continue;
                    for(unsigned l=0;l<levels;l++){
                        auto m=map+l*v;
                        unsigned u=3*m[(i-fo)/3]+(i-fo)%3;
                        unsigned w=3*m[(k-fo)/3]+(k-fo)%3;
                        if(u/48==w/48)
                            hostDense[u*48+w%48]+=value;
                    }
                }
            }
            auto packed=static_cast<Pair*>(dense.contents);
            std::transform(hostDense.begin(),hostDense.end(),packed,split_pair);
            auto cmd=[q commandBuffer];
            auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:invertMas];
            [e setBuffer:dense offset:0 atIndex:0]; [e setBytes:&banks length:4 atIndex:1];
            [e setBuffer:inputs.cluster_inverse offset:0 atIndex:2]; [e setBuffer:failures offset:0 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(banks,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e setComputePipelineState:invertAbd];
            [e setBuffer:affine offset:0 atIndex:0]; [e setBuffer:rawAffine offset:0 atIndex:1];
            [e setBuffer:abdFailures offset:0 atIndex:2];
            [e dispatchThreads:MTLSizeMake(bodies,1,1) threadsPerThreadgroup:MTLSizeMake(std::min(bodies,128u),1,1)];
            [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
            for(id<MTLBuffer> buf in @[failures,abdFailures]) {
                auto status=static_cast<const unsigned*>([buf contents]);
                if(std::any_of(status,status+[buf length]/4,[](unsigned i){return i!=0;}))
                    throw std::runtime_error("singular Metal preconditioner block");
            }
            auto inv=static_cast<float*>(rawAffine.contents);
            auto pairInv=static_cast<Pair*>(inputs.affine_inverse.contents);
            for(size_t i=0;i<144*bodies;i++)pairInv[i]={inv[i],0.f};
            auto report=solve_pcg_numerical(q,lib,inputs,layout,tolerance,limit,solution,
                                            PcgArithmetic::FloatPair,MasProduct::BlockTree);
            if(report.state!=1)throw std::runtime_error("Metal PCG did not converge");
            py::array_t<double> result(n);
            auto x=static_cast<const Pair*>(solution.contents);
            for(unsigned i=0;i<n;i++)result.mutable_data()[i]=double(x[i].hi)+x[i].lo;
            return py::make_tuple(result,report.iterations);
        }
    }
};
}
