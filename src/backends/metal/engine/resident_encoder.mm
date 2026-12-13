#include "resident_encoder.h"
#include <algorithm>
#include <stdexcept>
namespace resident
{
static_assert(sizeof(Range) == sizeof(MTLIndirectCommandBufferExecutionRange));
Pipeline make_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name)
{
    auto desc            = [MTLComputePipelineDescriptor new];
    desc.label           = name;
    desc.computeFunction = [library newFunctionWithName:name];
    if(!desc.computeFunction)
        throw std::runtime_error(name.UTF8String);
    desc.supportIndirectCommandBuffers = YES;
    NSError* error                     = nil;
    auto     pipeline = [device newComputePipelineStateWithDescriptor:desc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&error];
    if(!pipeline)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    return pipeline;
}
Builder::Builder(id<MTLDevice> device, NSUInteger capacity)
    : device_(device)
{
    auto desc                 = [MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes         = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritBuffers       = NO;
    desc.inheritPipelineState = NO;
    desc.maxKernelBufferBindCount = 16;
    commands_ = [device newIndirectCommandBufferWithDescriptor:desc
                                               maxCommandCount:capacity
                                                       options:0];
    if(!commands_)
        throw std::bad_alloc();
    resources_      = [NSMutableOrderedSet new];
    active_         = [NSMutableOrderedSet new];
    stageResources_ = [NSMutableArray new];
}
void Builder::dispatch(Pipeline pipeline, NSUInteger threads, std::initializer_list<Buffer> operands)
{
    if(!threads || size_ >= commands_.size)
        throw std::invalid_argument("invalid indirect dispatch");
    dispatches_->push_back({pipeline, threads, operands});
    auto cmd = [commands_ indirectComputeCommandAtIndex:size_++];
    [cmd setComputePipelineState:pipeline];
    unsigned i = 0;
    for(auto b : operands)
    {
        [resources_ addObject:b];
        [active_ addObject:b];
        [cmd setKernelBuffer:b offset:0 atIndex:i++];
    }
    [cmd concurrentDispatchThreads:MTLSizeMake(threads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(128, threads), 1, 1)];
    [cmd setBarrier];
}
void Builder::end_prelude()
{
    if(start_ || !table_.empty())
        throw std::logic_error("prelude must precede the Newton stages");
    prelude_ = {0, size_};
    start_   = size_;
    active_  = [NSMutableOrderedSet new];
}
void Builder::end_stage()
{
    table_.push_back({start_, size_ - start_});
    start_ = size_;
    // The array view follows mutations to its ordered set. Keep each stage immutable.
    [stageResources_ addObject:active_.array];
    active_ = [NSMutableOrderedSet new];
}
Program Builder::finish(Buffer state)
{
    if(table_.empty() || table_.size() % PhaseCount || start_ != size_)
        throw std::invalid_argument("incomplete phase table");
    auto ranges    = [device_ newBufferWithBytes:table_.data()
                                       length:table_.size() * sizeof(Range)
                                      options:MTLResourceStorageModeShared];
    auto selection = [device_ newBufferWithLength:sizeof(Range)
                                          options:MTLResourceStorageModeShared];
    if(!ranges || !selection)
        throw std::bad_alloc();
    return {commands_,
            state,
            ranges,
            selection,
            resources_.array,
            stageResources_,
            static_cast<unsigned>(table_.size() / PhaseCount),
            prelude_,
            dispatches_};
}
void encode_resident(id<MTLCommandBuffer>        buffer,
                     Pipeline                    scheduler,
                     const std::vector<Program>& lanes,
                     unsigned                    waves)
{
    auto e = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    for(const auto& l : lanes)
    {
        for(id<MTLResource> r in l.resources)
            [e useResource:r
                     usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:l.commands usage:MTLResourceUsageRead];
    }

    bool hasPrelude = false;
    for(const auto& l : lanes)
        if(l.prelude.length)
        {
            [e executeCommandsInBuffer:l.commands
                             withRange:NSMakeRange(l.prelude.location, l.prelude.length)];
            hasPrelude = true;
        }
    if(hasPrelude)
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    for(unsigned w = 0; w < waves; ++w)
    {
        [e setComputePipelineState:scheduler];
        for(const auto& l : lanes)
        {
            [e setBuffer:l.state offset:0 atIndex:0];
            [e setBuffer:l.ranges offset:0 atIndex:1];
            [e setBuffer:l.selection offset:0 atIndex:2];
            [e setBytes:&l.pages length:sizeof(l.pages) atIndex:3];
            [e dispatchThreads:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for(const auto& l : lanes)
            [e executeCommandsInBuffer:l.commands
                        indirectBuffer:l.selection
                  indirectBufferOffset:0];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e endEncoding];
}
void encode_host_wave(id<MTLCommandBuffer> buffer, const std::vector<Program>& lanes)
{
    auto e = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    for(const auto& l : lanes)
    {
        const auto* s = static_cast<const State*>(l.state.contents);
        if(s->phase >= PhaseCount)
            continue;
        if(l.pages != 1 && s->solve >= l.pages)
            throw std::out_of_range("invalid Newton index");
        auto index = (l.pages == 1 ? 0 : s->solve) * PhaseCount + s->phase;
        auto r     = static_cast<const Range*>(l.ranges.contents)[index];
        for(id<MTLResource> resource in l.stageResources[index])
            [e useResource:resource
                     usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:l.commands usage:MTLResourceUsageRead];
        [e executeCommandsInBuffer:l.commands
                         withRange:NSMakeRange(r.location, r.length)];
    }
    [e endEncoding];
}
}  // namespace resident
