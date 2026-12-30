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

// Q41Block weights are contiguous N32/K32 panels. F16 pack and dense output strides are bytes.
struct gemm_f16_input {
    gemm_activation_view activation;
    size_t               stride_bytes;
    gemm_shape           shape;
    bool                 is_2d;
};

struct gemm_f16_projection {
    gemm_weight_view weight;
    gemm_output_view output;
    size_t           stride_bytes;
};

size_t gemm_f16_workspace(gemm_shape shape, bool is_2d, int n_threads);
size_t gemm_f16_ffn_workspace(gemm_shape shape);

template <isa Arch>
bool gemm_kernel_f16(const gemm_f16_input & input, const gemm_f16_projection & projection,
                     gemm_weight_kind kind, bool try_int8, gemm_context & ctx);

template <>
bool gemm_kernel_f16<isa::IME2>(const gemm_f16_input & input, const gemm_f16_projection & projection,
                                gemm_weight_kind kind, bool try_int8, gemm_context & ctx);

template <isa Arch>
bool gemm_kernel_f16_ffn(const gemm_f16_input & input, const gemm_f16_projection (&projections)[2],
                         gemm_context & ctx, bool trace);

template <>
bool gemm_kernel_f16_ffn<isa::IME2>(const gemm_f16_input & input, const gemm_f16_projection (&projections)[2],
                                    gemm_context & ctx, bool trace);

using gemm_f16_view = mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<1, 1>>;

struct gemm_im2col_3x3 {
    gemm_activation_view image;
    int64_t width, height, channels;
    int64_t out_width, out_height;
    size_t row_bytes, channel_bytes, batch_bytes;
};

size_t dense_f16_workspace(int n_threads, size_t m, size_t k);

// Dense F16 [M,K] and [N,K] are contiguous; im2col replaces the N operand when present.
template <isa Arch>
void gemm_kernel_dense_f16(gemm_f16_view lhs, gemm_f16_view rhs, gemm_output_view output,
                           gemm_shape shape, gemm_context & ctx, const gemm_im2col_3x3 * col);

template <>
void gemm_kernel_dense_f16<isa::IME2>(gemm_f16_view lhs, gemm_f16_view rhs, gemm_output_view output,
                                      gemm_shape shape, gemm_context & ctx, const gemm_im2col_3x3 * col);

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
