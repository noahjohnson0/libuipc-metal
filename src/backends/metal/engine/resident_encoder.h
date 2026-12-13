#pragma once
#import <Metal/Metal.h>
#include "resident_control.h"
#include <initializer_list>
#include <memory>
#include <vector>
namespace resident
{
using Buffer   = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
struct DispatchSpec
{
    Pipeline            pipeline;
    NSUInteger          width;
    std::vector<Buffer> operands;
};
struct Program
{
    id<MTLIndirectCommandBuffer>               commands;
    Buffer                                     state, ranges, selection;
    NSArray<id<MTLResource>>*                  resources;
    NSArray<NSArray<id<MTLResource>>*>*        stageResources;
    unsigned                                   pages;
    Range                                      prelude{};
    std::shared_ptr<std::vector<DispatchSpec>> dispatches;
};
// Each stage is a contiguous range of indirect commands. Operands live at
// stable addresses for the lifetime of the batch, including device-written scalars.
class Builder
{
  public:
    Builder(id<MTLDevice> device, NSUInteger capacity);
    void dispatch(Pipeline pipeline, NSUInteger threads, std::initializer_list<Buffer> operands);
    void    end_prelude();
    void    end_stage();
    Program finish(Buffer state);

  private:
    id<MTLDevice>                              device_;
    id<MTLIndirectCommandBuffer>               commands_;
    NSMutableOrderedSet<id<MTLResource>>*      resources_;
    NSMutableArray<NSArray<id<MTLResource>>*>* stageResources_;
    NSMutableOrderedSet<id<MTLResource>>*      active_;
    std::vector<Range>                         table_;
    std::shared_ptr<std::vector<DispatchSpec>> dispatches_ =
        std::make_shared<std::vector<DispatchSpec>>();
    Range    prelude_{};
    unsigned start_ = 0, size_ = 0;
};
Pipeline make_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name);
// Caller commits once and observes state only at the batch boundary. Zero-length
// ranges skip finished lanes. An unfinished state signals insufficient waves.
void encode_resident(id<MTLCommandBuffer>        buffer,
                     Pipeline                    scheduler,
                     const std::vector<Program>& lanes,
                     unsigned                    waves);
void encode_host_wave(id<MTLCommandBuffer> buffer, const std::vector<Program>& lanes);
}  // namespace resident
