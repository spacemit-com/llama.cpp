#pragma once

#if defined(RISCV64_SPACEMIT_IME2)

#include "../ime_kernels.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace spacemit_kernels::kernel {

template <typename T> using row_major_view = mlir::speir::PackedPtr<T, mlir::speir::Tile2D<1, 1>>;
template <typename T> using tile_8x8_view = mlir::speir::PackedPtr<T, mlir::speir::Tile2D<8, 8>>;
using gemm_byte_view = row_major_view<int8_t>;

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

template <typename View, typename T>
inline constexpr bool is_gemm_view_v = std::is_same_v<View, row_major_view<T>> || std::is_same_v<View, tile_8x8_view<T>>;

// Stride is the byte distance between rows or between 8x8 tile rows. Padding is not read or written.
template <typename View> struct gemm_input {
    static_assert(is_gemm_view_v<View, const float> || is_gemm_view_v<View, const _Float16>, "Unsupported GEMM input view");
    View   data;
    size_t stride_bytes;
    bool   is_2d = true;
};

template <typename View> struct gemm_output {
    static_assert(is_gemm_view_v<View, float> || is_gemm_view_v<View, _Float16>, "Unsupported GEMM output view");
    View   data;
    size_t stride_bytes;
};

template <typename Block> struct gemm_traits {
    static constexpr bool supported = false;
};

template <size_t K, size_t N> struct gemm_block_layout {
    static constexpr bool   supported = true;
    static constexpr size_t block_k   = K;
    static constexpr size_t block_n   = N;
};

template <> struct gemm_traits<q41_block> : gemm_block_layout<32, 32> {};
template <> struct gemm_traits<q51_block> : gemm_block_layout<32, 32> {};

template <typename Block>
inline constexpr bool is_gemm_weight_v = gemm_traits<Block>::supported || std::is_same_v<Block, _Float16>;

// Each N panel contains consecutive blocks along K.
template <typename Block> struct gemm_weight {
    static_assert(is_gemm_weight_v<Block>, "Unsupported GEMM weight block type");

    const Block * data;
    bool          standalone;  // Contiguous 2D weight, not a view.
};

template <> struct gemm_weight<q41_block> {
    const q41_block *   data;
    bool                standalone;
    q41_zero_point_mode mode;

    gemm_weight(const q41_block * data, bool standalone, q41_zero_point_mode mode) :
        data(data), standalone(standalone), mode(mode) {}
};

struct gemm_im2col_3x3 {
    row_major_view<const float> image;
    int64_t width, height, channels;
    int64_t out_width, out_height;
    size_t row_bytes, channel_bytes, batch_bytes;
};

// Im2col, when present, replaces the N x K weight matrix.
template <> struct gemm_weight<_Float16> {
    const _Float16 *        data;
    size_t                  stride_bytes;
    const gemm_im2col_3x3 * col = nullptr;
};

struct epilogue_none {};
struct epilogue_silu {};

struct epilogue_rmsnorm {
    const float * weight;  // Optional vector of N multipliers.
    float         eps;
};

template <typename View> struct epilogue_swiglu {
    static_assert(std::is_same_v<View, row_major_view<const float>>, "GEMM SwiGLU requires row-major F32 up");
    gemm_input<View> up;
};

template <typename E> inline constexpr bool is_swiglu_v = false;
template <typename V> inline constexpr bool is_swiglu_v<epilogue_swiglu<V>> = true;

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
