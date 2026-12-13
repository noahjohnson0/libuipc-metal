#include "material_value.h"

kernel void material_energy(device const float* data, device const uint* kinds,
                            device float* result, uint i [[thread_position_in_grid]]) {
    result[i] = material_value(data + 32*i, kinds[i]);
}
