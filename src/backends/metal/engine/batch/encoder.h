#pragma once
#include "../resident_encoder.h"
namespace resident
{
// Each logical field owns one buffer with aligned per-scene slices. Argument
// tables address slices on the GPU and select a page independently per scene.
class Batch
{
  public:
    Batch(id<MTLDevice>  device,
          id<MTLLibrary> library,
          const Program& program,
          unsigned       lanes,
          bool           fuse = false);
    void     set_lane(unsigned lane, const Program& compatible);
    void     encode(id<MTLCommandBuffer> cb, unsigned waves);
    void*    contents(Buffer field, unsigned lane) const;
    unsigned dispatches(Phase phase) const { return phaseDispatches_[phase]; }

  private:
    Program                                       prototype_;
    unsigned                                      lanes_;
    id<MTLIndirectCommandBuffer>                  commands_;
    NSMutableDictionary<NSValue*, id<MTLBuffer>>* pools_;
    NSMutableArray<id<MTLResource>>*              resources_;
    Pipeline                                      scheduler_;
    Buffer states_, layout_, phases_, selected_, range_, laneCount_, zeroPages_;
    Range  prelude_{};
    unsigned phaseDispatches_[PhaseCount]{};
};
}  // namespace resident
