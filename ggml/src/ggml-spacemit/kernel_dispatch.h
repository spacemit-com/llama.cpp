#pragma once

#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "repack.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>

namespace spacemit_kernels::kernel {

enum class isa { IME2 };

using gemm_activation_view = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<1, 1>>;
using gemm_weight_view = mlir::speir::ConstPackedPtr<uint8_t, mlir::speir::Tile2D<1, 1>>;
using gemm_output_view = mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>;
using gemm_byte_view = mlir::speir::PackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>;

enum class gemm_weight_kind : uint8_t { q4_dynamic, q4_fixed8, q5_1 };

struct gemm_shape {
    size_t m;
    size_t n;
    size_t k;
};

struct gemm_buffer {
    gemm_byte_view data;
    size_t size;
};

struct gemm_context {
    spert::Context & runtime;
    uint32_t ith;
    uint32_t nth;
    gemm_buffer workspace;
    gemm_buffer tcm;
    bool reuse_a;
    bool retain_a = false;
};

// Strides count FP32 elements for A/C and bytes for B.
template <isa Arch>
bool gemm_kernel(gemm_activation_view activation, size_t activation_stride,
                 gemm_weight_view weight, size_t weight_stride, gemm_weight_kind weight_kind,
                 gemm_output_view output, size_t output_stride, gemm_shape shape, gemm_context & context);

template <>
bool gemm_kernel<isa::IME2>(gemm_activation_view activation, size_t activation_stride,
                            gemm_weight_view weight, size_t weight_stride, gemm_weight_kind weight_kind,
                            gemm_output_view output, size_t output_stride, gemm_shape shape, gemm_context & context);

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
