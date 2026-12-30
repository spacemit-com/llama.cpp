#pragma once

#if defined(RISCV64_SPACEMIT_IME2)

#include "ime_kernels.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace spacemit_kernels::kernel_entry::gemm {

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

namespace detail {

template <typename Block> struct support {
    static constexpr bool available = false;
};

struct quant_support {
    static constexpr bool available = true;
    using input_view = row_major_view<const float>;
    template <typename View> static constexpr bool supports_output =
        is_gemm_view_v<View, float> || is_gemm_view_v<View, _Float16>;
};

template <> struct support<q41_block> : quant_support {};
template <> struct support<q51_block> : quant_support {};

template <> struct support<_Float16> {
    static constexpr bool available = true;
    using input_view = row_major_view<const _Float16>;
    template <typename View> static constexpr bool supports_output = std::is_same_v<View, row_major_view<float>>;
};

template <typename Block, typename Input, typename Output>
constexpr bool check_support() {
    if constexpr (support<Block>::available) {
        static_assert(std::is_same_v<Input, typename support<Block>::input_view>,
                      "No GEMM input pack for this weight, input dtype and layout");
        static_assert(support<Block>::template supports_output<Output>,
                      "This GEMM executor does not support the output view (Dense F16 requires row-major F32)");
    } else if constexpr (is_gemm_weight_v<Block>) {
        static_assert(support<Block>::available, "No GEMM executor for this weight block type");
    }
    return true;
}

}  // namespace detail

template <typename Input, typename Weight, typename Output, typename Epilogue = epilogue_none>
struct gemm_problem {
    static constexpr bool direct = std::is_same_v<Output, row_major_view<float>>;
    static_assert(detail::check_support<Weight, Input, Output>());
    static_assert(!std::is_same_v<Epilogue, epilogue_rmsnorm> || direct,
                  "GEMM RMSNorm requires row-major F32 output for the full-row reduction");
    static_assert(std::is_same_v<Epilogue, epilogue_none> || std::is_same_v<Epilogue, epilogue_silu> ||
                  std::is_same_v<Epilogue, epilogue_rmsnorm> || is_swiglu_v<Epilogue>, "Unsupported GEMM epilogue");

    gemm_shape          shape;
    gemm_input<Input>   input;
    gemm_weight<Weight> weight;
    gemm_output<Output> output;
    Epilogue            epilogue{};
};

size_t gemm_q41_workspace(gemm_shape shape, bool is_2d, int n_threads);
size_t gemm_f16_ffn_workspace(gemm_shape shape);
size_t dense_f16_workspace(int n_threads, size_t m, size_t k);

bool gemm_dispatch_ffn(const gemm_problem<row_major_view<const float>, q41_block, row_major_view<float>> (&problems)[2],
                       gemm_context & ctx, bool trace);

namespace detail {

struct epilogue_params {
    bool                                            silu = false;
    const gemm_input<row_major_view<const float>> * up   = nullptr;
    const epilogue_rmsnorm *                        norm = nullptr;
};

template <typename A, typename B, typename C>
bool dispatch(const gemm_problem<A, B, C> & problem, gemm_context & ctx, epilogue_params params);

}  // namespace detail

// All workers use the same problem and scratch sizes. Per-worker TCM must be disjoint from all operands.
// False means the caller can fall back without restoring the output.
template <typename A, typename B, typename C, typename E>
bool gemm_dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx) {
    if constexpr (std::is_same_v<E, epilogue_none>) {
        return detail::dispatch(problem, ctx, {});
    } else {
        detail::epilogue_params params;
        if constexpr (std::is_same_v<E, epilogue_rmsnorm>) {
            params.norm = &problem.epilogue;
        } else {
            params.silu = true;
            if constexpr (is_swiglu_v<E>) {
                params.up = &problem.epilogue.up;
            }
        }
        return detail::dispatch<A, B, C>({ problem.shape, problem.input, problem.weight, problem.output }, ctx, params);
    }
}

}  // namespace spacemit_kernels::kernel_entry::gemm

namespace spacemit_kernels {
namespace kernel = kernel_entry::gemm;
}
#endif  // RISCV64_SPACEMIT_IME2
