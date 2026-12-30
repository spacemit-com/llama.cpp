#pragma once

#if defined(RISCV64_SPACEMIT_IME2)

#include "ime_kernels.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace spacemit_kernels::kernel {

using gemm_activation_view = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<1, 1>>;
using gemm_output_view = mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>;
using gemm_byte_view = mlir::speir::PackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>;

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

struct gemm_input {
    gemm_activation_view activation;
    size_t               stride_bytes;
    gemm_shape           shape;
    bool                 is_2d;
};

struct gemm_output {
    gemm_output_view data;
    size_t           stride_bytes;
};

template <typename Block>
inline constexpr bool is_gemm_weight_v = std::is_same_v<Block, q41_block> || std::is_same_v<Block, q51_block>;

// N32 panels, each containing K/32 consecutive blocks.
template <typename Block> struct gemm_weight {
    static_assert(is_gemm_weight_v<Block>, "Unsupported GEMM weight block type");

    const Block * data;
    bool          standalone;  // Contiguous 2D weight, not a view.
};

template <typename Block> struct gemm_problem {
    gemm_input         input;
    gemm_weight<Block> weight;
    gemm_output        output;
};

size_t gemm_q41_workspace(gemm_shape shape, bool is_2d, int n_threads);
size_t gemm_f16_ffn_workspace(gemm_shape shape);

bool gemm_dispatch(const gemm_problem<q41_block> & problem, q41_zero_point_mode mode, gemm_context & ctx);
// False leaves the output untouched for the caller's generic integer fallback.
bool gemm_dispatch(const gemm_problem<q51_block> & problem, gemm_context & ctx);
bool gemm_dispatch_ffn(const gemm_problem<q41_block> (&problems)[2], q41_zero_point_mode mode,
                       gemm_context & ctx, bool trace);

using gemm_f16_view = mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<1, 1>>;

struct gemm_im2col_3x3 {
    gemm_activation_view image;
    int64_t width, height, channels;
    int64_t out_width, out_height;
    size_t row_bytes, channel_bytes, batch_bytes;
};

// Both F16 matrices and the F32 output are contiguous; im2col replaces rhs when present.
struct dense_f16_problem {
    gemm_f16_view           lhs;
    gemm_f16_view           rhs;
    gemm_output_view        output;
    gemm_shape              shape;
    const gemm_im2col_3x3 * col;
};

size_t dense_f16_workspace(int n_threads, size_t m, size_t k);
void gemm_dispatch(const dense_f16_problem & problem, gemm_context & ctx);

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
