#pragma once
#include "../contact/float_float.h"

// A row owns contiguous SIMD lanes. At each stage lane zero retains the
// left subtree, including both words of a paired-float partial.
inline float row_shuffle(float x, uint stride) {
    return simd_shuffle_down(x, ushort(stride));
}
inline DF row_shuffle(DF x, uint stride) {
    return DF(simd_shuffle_down(x.h, ushort(stride)), simd_shuffle_down(x.l, ushort(stride)));
}
template<class T>
inline T row_reduce(T partial, uint width) {
    for(uint stride = width / 2; stride; stride /= 2)
        partial = partial + row_shuffle(partial, stride);
    return partial;
}
template<class T>
inline void csr_lane_product(device const uint* rows, device const uint* columns,
                             device const T* values, device const T* x, device T* out,
                             uint width, uint index) {
    uint row = index / width, lane = index % width;
    T partial = T(0);
    for(uint j = rows[row] + lane; j < rows[row + 1]; j += width)
        partial = partial + values[j] * x[columns[j]];
    partial = row_reduce(partial, width);
    if(lane == 0) out[row] = partial;
}
