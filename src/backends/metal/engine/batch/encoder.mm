#include "encoder.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace resident
{
namespace
{
    size_t stride(Buffer b)
    {
        return (b.length + 255) & ~size_t(255);
    }
    NSValue* key(Buffer b)
    {
        return [NSValue valueWithPointer:(__bridge const void*)b];
    }
}  // namespace
Batch::Batch(id<MTLDevice> d, id<MTLLibrary> lib, const Program& p, unsigned lanes, bool fuse)
    : prototype_(p)
    , lanes_(lanes)
{
    if(!lanes || !p.dispatches || !p.pages)
        throw std::invalid_argument("invalid batch");
    auto desc                 = [MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes         = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritBuffers       = NO;
    desc.inheritPipelineState = NO;
    desc.maxKernelBufferBindCount = 3;
    commands_  = [d newIndirectCommandBufferWithDescriptor:desc
                                          maxCommandCount:p.dispatches->size()
                                                  options:0];
    pools_     = [NSMutableDictionary new];
    resources_ = [NSMutableArray new];
    auto alloc = [&](size_t n)
    {
        auto b = [d newBufferWithLength:n options:MTLResourceStorageModeShared];
        if(!b)
            throw std::bad_alloc();
        [resources_ addObject:b];
        return b;
    };
    auto pool = [&](Buffer field)
    {
        auto   k = key(field);
        Buffer b = pools_[k];
        if(!b)
        {
            size_t bytes = stride(field);
            b            = alloc(bytes * lanes);
            pools_[k]    = b;
            for(unsigned i = 0; i < lanes; i++)
                memcpy((char*)b.contents + i * bytes, field.contents, field.length);
        }
        return b;
    };
    states_        = pool(p.state);
    layout_        = alloc(12);
    unsigned cfg[] = {lanes, static_cast<unsigned>(stride(p.state)), p.pages};
    memcpy(layout_.contents, cfg, 12);
    laneCount_ = alloc(4);
    memcpy(laneCount_.contents, &lanes, 4);
    selected_                  = alloc(lanes * 4);
    zeroPages_                 = alloc(lanes * 4);
    range_                     = alloc(sizeof(Range));
    phases_                    = alloc(sizeof(Range) * PhaseCount);
    auto                 orig  = static_cast<const Range*>(p.ranges.contents);
    auto                 table = static_cast<Range*>(phases_.contents);
    NSMutableDictionary* pipelines = [NSMutableDictionary new];
    unsigned             command   = 0;
    auto                 bind      = [&](int phase, Range source)
    {
        unsigned begin = command;
        for(unsigned k = 0; k < source.length; k++)
        {
            auto&     first = (*p.dispatches)[source.location + k];
            NSString* name  = first.pipeline.label;
            if(!name)
                throw std::runtime_error("unlabeled compute pipeline");
            bool fused = fuse && phase == Iterate &&
                         [name isEqual:@"multiply_csr"] && k + 1 < source.length
                         && [(*p.dispatches)[source.location + k + 1].pipeline.label
                             isEqual:@"partial_dot"];
            NSString* target = fused ? @"batch_multiply_dot" :
                                       [@"batch_" stringByAppendingString:name];
            if(!pipelines[target])
                pipelines[target] = make_pipeline(d, lib, target);
            unsigned pages = phase < 0 ? 1 : p.pages;
            unsigned nFields =
                static_cast<unsigned>(first.operands.size()) + (fused ? 2 : 0);
            size_t   record = 8 * (nFields + 1);
            Buffer   args   = alloc(record * lanes * pages);
            unsigned width  = 0;
            for(unsigned page = 0; page < pages; page++)
            {
                Range r = phase < 0 ? source : orig[page * PhaseCount + phase];
                if(r.length != source.length)
                    throw std::invalid_argument("incompatible stage lengths");
                auto& op = (*p.dispatches)[r.location + k];
                if(![op.pipeline.label isEqual:name])
                    throw std::invalid_argument("incompatible stages");
                std::vector<Buffer> operands = op.operands;
                unsigned            count    = op.width;
                if(fused)
                {
                    auto& dot = (*p.dispatches)[r.location + k + 1];
                    operands.push_back(dot.operands[2]);
                    operands.push_back(dot.operands[3]);
                    count = dot.width;
                }
                for(unsigned lane = 0; lane < lanes; lane++)
                {
                    auto dst = (uint64_t*)((char*)args.contents
                                           + (page * lanes + lane) * record);
                    for(unsigned j = 0; j < operands.size(); j++)
                        dst[j] = pool(operands[j]).gpuAddress + stride(operands[j]) * lane;
                    dst[nFields] = count;
                }
                width = std::max(width, count);
            }
            auto cmd = [commands_ indirectComputeCommandAtIndex:command++];
            [cmd setComputePipelineState:pipelines[target]];
            [cmd setKernelBuffer:args offset:0 atIndex:0];
            [cmd setKernelBuffer:phase < 0 ? zeroPages_ : selected_
                          offset:0
                         atIndex:1];
            [cmd setKernelBuffer:laneCount_ offset:0 atIndex:2];
            [cmd concurrentDispatchThreads:MTLSizeMake(width, lanes, 1)
                     threadsPerThreadgroup:MTLSizeMake(std::min(width, 128u), 1, 1)];
            [cmd setBarrier];
            if(fused)
                ++k;
        }
        return Range{begin, command - begin};
    };
    prelude_ = bind(-1, p.prelude);
    for(unsigned phase = 0; phase < PhaseCount; phase++)
    {
        table[phase]            = bind(phase, orig[phase]);
        phaseDispatches_[phase] = table[phase].length;
    }
    scheduler_ = make_pipeline(d, lib, @"batch_schedule");
}
void Batch::set_lane(unsigned lane, const Program& source)
{
    const auto& base = prototype_;
    if(lane >= lanes_ || source.pages != base.pages || !source.dispatches
       || source.dispatches->size() != base.dispatches->size()
       || source.ranges.length != base.ranges.length
       || memcmp(source.ranges.contents, base.ranges.contents, base.ranges.length)
       || memcmp(&source.prelude, &base.prelude, sizeof(Range)))
        throw std::invalid_argument("incompatible stage layout");
    NSMutableDictionary<NSValue*, id<MTLBuffer>>* bindings = [NSMutableDictionary new];
    auto bind = [&](Buffer a, Buffer b)
    {
        if(a.length != b.length || (bindings[key(a)] && bindings[key(a)] != b))
            throw std::invalid_argument("incompatible batch field");
        bindings[key(a)] = b;
    };
    bind(base.state, source.state);
    for(size_t i = 0; i < base.dispatches->size(); i++)
    {
        const auto& a = base.dispatches->at(i);
        const auto& b = source.dispatches->at(i);
        if(a.width != b.width || ![a.pipeline.label isEqual:b.pipeline.label]
           || a.operands.size() != b.operands.size())
            throw std::invalid_argument("incompatible dispatch dimensions");
        for(size_t j = 0; j < a.operands.size(); j++)
            bind(a.operands[j], b.operands[j]);
    }
    // Validate the complete graph before changing the destination lane.
    for(NSValue* name in bindings)
    {
        Buffer b = bindings[name], pool = pools_[name];
        memcpy((char*)pool.contents + stride(b) * lane, b.contents, b.length);
    }
}
void* Batch::contents(Buffer b, unsigned lane) const
{
    Buffer pool = pools_[key(b)];
    if(!pool || lane >= lanes_)
        throw std::out_of_range("unknown field or lane");
    return (char*)pool.contents + stride(b) * lane;
}
void Batch::encode(id<MTLCommandBuffer> cb, unsigned waves)
{
    auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    for(id<MTLResource> r in resources_)
        [e useResource:r usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [e useResource:commands_ usage:MTLResourceUsageRead];
    if(prelude_.length)
    {
        [e executeCommandsInBuffer:commands_
                         withRange:NSMakeRange(prelude_.location, prelude_.length)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    for(unsigned w = 0; w < waves; w++)
    {
        [e setComputePipelineState:scheduler_];
        [e setBuffer:states_ offset:0 atIndex:0];
        [e setBuffer:layout_ offset:0 atIndex:1];
        [e setBuffer:phases_ offset:0 atIndex:2];
        [e setBuffer:range_ offset:0 atIndex:3];
        [e setBuffer:selected_ offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e executeCommandsInBuffer:commands_
                    indirectBuffer:range_
              indirectBufferOffset:0];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e endEncoding];
}
}  // namespace resident
