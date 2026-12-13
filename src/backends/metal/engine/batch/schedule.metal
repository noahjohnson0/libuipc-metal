#include "../resident_control.h"
#include <metal_stdlib>
using namespace metal;
struct BatchLayout {uint lanes,stateStride,pages;};
kernel void batch_schedule(device const uchar* states,constant BatchLayout& layout,
                           device const resident::Range* phases,device resident::Range& range,device uint* selections){
    uint phase=resident::PhaseCount;
    for(uint j=0;j<layout.lanes;++j){
        device const auto* s=reinterpret_cast<device const resident::State*>(states+j*layout.stateStride);
        phase=min(phase,s->phase);
    }
    range=phase<resident::PhaseCount?phases[phase]:resident::Range{0,0};
    for(uint j=0;j<layout.lanes;++j){
        device const auto* s=reinterpret_cast<device const resident::State*>(states+j*layout.stateStride);
        selections[j]=phase<resident::PhaseCount && s->phase==phase?(layout.pages==1?0:s->solve):0xffffffffu;
    }
}
