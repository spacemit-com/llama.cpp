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

using f32_rows = row_major_view<const float>;

struct elementwise;

template <typename Block> struct executor {
    static constexpr bool available = false;
};

struct quant_executor {
    static constexpr bool available = true;
    using input_view = f32_rows;
    template <typename View> static constexpr bool supports_output =
        is_gemm_view_v<View, float> || is_gemm_view_v<View, _Float16>;
};

template <> struct executor<q41_block> : quant_executor {
    template <typename View>
    static bool compute(gemm_shape shape, const gemm_input<input_view> & input, const gemm_weight<q41_block> & weight,
                        const gemm_output<View> & output, gemm_context & ctx, elementwise op);
};

template <> struct executor<q51_block> : quant_executor {
    template <typename View>
    static bool compute(gemm_shape shape, const gemm_input<input_view> & input, const gemm_weight<q51_block> & weight,
                        const gemm_output<View> & output, gemm_context & ctx, elementwise op);
};

template <> struct executor<_Float16> {
    static constexpr bool available = true;
    using input_view = row_major_view<const _Float16>;
    template <typename View> static constexpr bool supports_output = std::is_same_v<View, row_major_view<float>>;

    static bool compute(gemm_shape shape, const gemm_input<input_view> & input, const gemm_weight<_Float16> & weight,
                        const gemm_output<row_major_view<float>> & output, gemm_context & ctx, elementwise);
};

template <typename Block, typename Input, typename Output>
constexpr bool check_executor() {
    if constexpr (executor<Block>::available) {
        static_assert(std::is_same_v<Input, typename executor<Block>::input_view>,
                      "No GEMM input pack for this weight, input dtype and layout");
        static_assert(executor<Block>::template supports_output<Output>,
                      "This GEMM executor does not support the output view (Dense F16 requires row-major F32)");
    } else if constexpr (is_gemm_weight_v<Block>) {
        static_assert(executor<Block>::available, "No GEMM executor for this weight block type");
    }
    return true;
}

}  // namespace detail

template <typename Input, typename Weight, typename Output, typename Epilogue = epilogue_none>
struct gemm_problem {
    static constexpr bool direct = std::is_same_v<Output, row_major_view<float>>;
    static_assert(detail::check_executor<Weight, Input, Output>());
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

namespace detail {

template <typename Block, typename Output = row_major_view<float>>
using quant_problem = gemm_problem<f32_rows, Block, Output>;

using dense_problem = gemm_problem<row_major_view<const _Float16>, _Float16, row_major_view<float>>;

template <typename View>
size_t span_bytes(View view, size_t stride, size_t rows, size_t cols) {
    if (!rows || !cols) {
        return 0;
    }
    const size_t tiles = (cols - 1) / View::tile_c + 1;
    if (tiles > SIZE_MAX / View::tile_bytes) {
        return 0;
    }
    const size_t width = tiles * View::tile_bytes;
    const size_t last = (rows - 1) / View::tile_r;
    if (!view.data() || !View::is_aligned(view.data()) || stride < width || stride % View::tile_bytes ||
        last > (SIZE_MAX - width) / stride) {
        return 0;
    }
    return last * stride + width;
}

inline bool overlaps(const void * a, size_t na, const void * b, size_t nb) {
    if (!a || !b || !na || !nb) {
        return false;
    }
    const auto x = uintptr_t(a);
    const auto y = uintptr_t(b);
    return x <= y ? y - x < na : x - y < nb;
}

inline bool valid_shape(gemm_shape shape, const gemm_context & ctx) {
    return ctx.nth && ctx.ith < ctx.nth && shape.k && shape.m <= INT32_MAX && shape.n <= INT32_MAX && shape.k <= INT32_MAX;
}

template <typename Input, typename Output>
size_t checked_output_span(gemm_shape shape, const gemm_input<Input> & input,
                           const gemm_output<Output> & output, const gemm_buffer & workspace) {
    const size_t src_bytes = span_bytes(input.data, input.stride_bytes, shape.m, shape.k);
    const size_t dst_bytes = span_bytes(output.data, output.stride_bytes, shape.m, shape.n);
    if (!src_bytes || !dst_bytes || overlaps(input.data.data(), src_bytes, output.data.data(), dst_bytes) ||
        overlaps(workspace.data.data(), workspace.size, output.data.data(), dst_bytes)) {
        return 0;
    }
    return dst_bytes;
}

struct elementwise {
    bool                         silu = false;
    const gemm_input<f32_rows> * up = nullptr;

    const float * up_at(size_t row, size_t col) const {
        return up ? up->data.tile_ptr_strided(row, col, up->stride_bytes / sizeof(float)) : nullptr;
    }
};

void finish_row(float * dst, size_t n, const float * up);
void finish_row(float * dst, size_t n, epilogue_rmsnorm norm);

template <typename View, typename E>
bool prepare_epilogue(const E & epilogue, gemm_shape shape, const gemm_output<View> & output,
                      size_t dst_bytes, elementwise & op) {
    if constexpr (std::is_same_v<E, epilogue_rmsnorm>) {
        return epilogue.eps > 0 && !overlaps(epilogue.weight, shape.n * sizeof(float), output.data.data(), dst_bytes);
    } else if constexpr (is_swiglu_v<E>) {
        const auto & up = epilogue.up;
        const size_t bytes = span_bytes(up.data, up.stride_bytes, shape.m, shape.n);
        if (!bytes || overlaps(up.data.data(), bytes, output.data.data(), dst_bytes)) {
            return false;
        }
        op = { true, &up };
    } else if constexpr (std::is_same_v<E, epilogue_silu>) {
        op.silu = true;
    }
    return true;
}

template <typename View, typename E>
void finish_output(gemm_shape shape, const gemm_output<View> & output, const E & epilogue,
                   elementwise op, gemm_context & ctx) {
    if constexpr (std::is_same_v<View, row_major_view<float>> && !std::is_same_v<E, epilogue_none>) {
        ctx.runtime.sync();
        for (size_t row = ctx.ith; row < shape.m; row += ctx.nth) {
            float * dst = output.data.tile_ptr_strided(row, 0, output.stride_bytes / sizeof(float));
            if constexpr (std::is_same_v<E, epilogue_rmsnorm>) {
                finish_row(dst, shape.n, epilogue);
            } else {
                finish_row(dst, shape.n, op.up_at(row, 0));
            }
        }
    }
}

}  // namespace detail

bool gemm_dispatch_ffn(const detail::quant_problem<q41_block> (&problems)[2], gemm_context & ctx, bool trace);

// All workers use the same problem and scratch sizes. Per-worker TCM must be disjoint from all operands.
// False means the caller can fall back without restoring the output.
template <typename A, typename B, typename C, typename E>
bool gemm_dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    ctx.retain_a = false;
    if (!detail::valid_shape(shape, ctx)) {
        return false;
    }
    if (!shape.m || !shape.n) {
        return true;
    }
    const size_t dst_bytes = detail::checked_output_span(shape, input, output, ctx.workspace);
    detail::elementwise op;
    if (!dst_bytes || !detail::prepare_epilogue(epilogue, shape, output, dst_bytes, op) ||
        !detail::executor<B>::compute(shape, input, weight, output, ctx, op)) {
        return false;
    }
    detail::finish_output(shape, output, epilogue, op, ctx);
    return true;
}

}  // namespace spacemit_kernels::kernel_entry::gemm

namespace spacemit_kernels {
namespace kernel = kernel_entry::gemm;
}
#endif  // RISCV64_SPACEMIT_IME2
