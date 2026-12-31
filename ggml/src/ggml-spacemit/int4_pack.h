#pragma once
#include <cstddef>
#include <cstdint>

namespace spacemit_kernels::ime2 {
// K3 A100, VLEN=1024, RNE; T=K/32 > 0, non-overlapping arrays.
// Both panels use adjacent K pairs: byte i contains 2*i and 2*i+1.
bool pack_i4_m32_adj(const float * x, size_t stride, int k, int8_t * a, float * sa);
extern "C" bool pack_i4_n32_adj(const void * q40, int8_t * b, size_t blocks);
extern "C" size_t i4_hp_m32n32(const int8_t * a, const int8_t * b, size_t blocks,
                                 void * out, size_t stride, const float * sa, const _Float16 * sb);
// Store 16 contiguous 8x8 FP16 tiles in M-major tile order, without the per-row A scale.
extern "C" void i4_hp_m32n32_f16_tiles(const int8_t * a, const int8_t * b, size_t blocks,
                                       _Float16 * out, const _Float16 * sb);
}  // namespace spacemit_kernels::ime2
