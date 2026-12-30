#pragma once

#if defined(RISCV64_SPACEMIT_IME1) || defined(RISCV64_SPACEMIT_IME2)

#include "ime_kernels.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace spacemit_kernels::kernel_entry::gemm {

enum class arch { IME1, IME2 };

// Weight and activation widths after packing. W8A8 uses INT8, W16A16 uses FP16.
enum class compute_type { W4A4, W4A8, W8A8, W16A16 };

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

#if defined(RISCV64_SPACEMIT_IME2)
template <> struct gemm_traits<q41_block> : gemm_block_layout<32, 32> {};
template <> struct gemm_traits<q51_block> : gemm_block_layout<32, 32> {};
#endif

template <typename Block>
inline constexpr bool is_gemm_weight_v = gemm_traits<Block>::supported || std::is_same_v<Block, _Float16>;

// Each N panel contains consecutive blocks along K.
template <typename Block> struct gemm_weight {
    static_assert(is_gemm_weight_v<Block>, "Unsupported GEMM weight block type");

    const Block * data;
    bool          standalone;  // Contiguous 2D weight, not a view.
};

#if defined(RISCV64_SPACEMIT_IME2)
template <> struct gemm_weight<q41_block> {
    const q41_block *   data;
    bool                standalone;
    q41_zero_point_mode mode;

    gemm_weight(const q41_block * data, bool standalone, q41_zero_point_mode mode) :
        data(data), standalone(standalone), mode(mode) {}
};
#endif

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

#if defined(RISCV64_SPACEMIT_IME2)
template <> struct support<q41_block> : quant_support {};
template <> struct support<q51_block> : quant_support {};
#endif

template <> struct support<_Float16> {
    static constexpr bool available = true;
    using input_view = row_major_view<const _Float16>;
    template <typename View> static constexpr bool supports_output = std::is_same_v<View, row_major_view<float>>;
};

template <arch Arch, compute_type Compute, typename Block>
inline constexpr bool has_kernel = false;

#if defined(RISCV64_SPACEMIT_IME2)
template <> inline constexpr bool has_kernel<arch::IME2, compute_type::W8A8, q41_block>    = true;
template <> inline constexpr bool has_kernel<arch::IME2, compute_type::W8A8, q51_block>    = true;
template <> inline constexpr bool has_kernel<arch::IME2, compute_type::W16A16, q41_block>  = true;
template <> inline constexpr bool has_kernel<arch::IME2, compute_type::W16A16, _Float16>   = true;
#endif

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

namespace detail {

template <arch Arch, compute_type Compute, typename Problem>
bool execute(const Problem & problem, gemm_context & ctx);

#if defined(RISCV64_SPACEMIT_IME2)
inline bool use_small_m(gemm_shape shape, bool is_2d) {
    return shape.m == 1 || (is_2d && shape.m >= 2 && shape.m <= 4);
}

template <typename View, typename E>
bool execute_small_m(const gemm_problem<row_major_view<const float>, q41_block, View, E> & problem, gemm_context & ctx);
#endif

}  // namespace detail

// An explicit request never changes precision. All workers must use the same problem and scratch sizes.
// On failure the output is untouched, so the caller may retry with a different implementation.
template <arch Arch, compute_type Compute, typename A, typename B, typename C, typename E>
bool gemm_dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx) {
    static_assert(detail::has_kernel<Arch, Compute, B>, "Unsupported GEMM architecture, compute type or weight format");
    return detail::execute<Arch, Compute>(problem, ctx);
}

#if defined(RISCV64_SPACEMIT_IME2)
// Automatic precision and fallback are selected by the IME adapter.
template <typename A, typename B, typename C, typename E>
bool gemm_dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx);

// Q8_0 completes whole row groups in private TCM. The shared path consumes any remaining rows.
struct q8_ime2_result {
    int64_t completed_rows;
    int64_t staged_n_cols;
    bool    direct_decode;
    bool    overlap_first;
    bool    overlap_tail;
};

q8_ime2_result gemm_q8_ime2(gemm_shape shape, const float * input, const uint8_t * weight, float * output,
                            int64_t row_stride_a, int64_t row_stride_b, const gemm_context & ctx);

size_t gemm_q41_workspace(gemm_shape shape, bool is_2d, int n_threads);
size_t gemm_f16_ffn_workspace(gemm_shape shape);
size_t dense_f16_workspace(int n_threads, size_t m, size_t k);

bool gemm_dispatch_ffn(const gemm_problem<row_major_view<const float>, q41_block, row_major_view<float>> (&problems)[2],
                       gemm_context & ctx, bool trace);
#endif

}  // namespace spacemit_kernels::kernel_entry::gemm

namespace spacemit_kernels {
namespace kernel = kernel_entry::gemm;
}
#endif  // RISCV64_SPACEMIT_IME1 || RISCV64_SPACEMIT_IME2
