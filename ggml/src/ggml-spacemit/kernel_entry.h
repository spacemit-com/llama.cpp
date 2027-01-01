#pragma once

#if defined(RISCV64_SPACEMIT_IME1) || defined(RISCV64_SPACEMIT_IME2)

#include "ime_kernels.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

namespace spacemit_kernels::kernel_entry {

enum class tile_scope { block, full_row };

struct tile_region {
    size_t row;
    size_t col;
    size_t rows;
    size_t cols;
    size_t matrix_rows;
    size_t matrix_cols;
};

template <typename T, size_t Rows, size_t Cols, tile_scope Scope = tile_scope::block>
struct row_major_tile {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T>,
                  "Tile elements must be mutable and trivially copyable");
    static_assert(Rows && Cols && Cols <= std::numeric_limits<size_t>::max() / sizeof(T) / Rows,
                  "Invalid tile storage size");

    using value_type = T;
    static constexpr size_t stride_bytes = Cols * sizeof(T);
    static constexpr size_t storage_bytes = Rows * stride_bytes;

    T * data;
    tile_region region;

    static constexpr bool supports(tile_region r) {
        return r.rows && r.cols && r.rows <= Rows && r.cols <= Cols &&
               r.row <= r.matrix_rows && r.rows <= r.matrix_rows - r.row &&
               r.col <= r.matrix_cols && r.cols <= r.matrix_cols - r.col &&
               (Scope != tile_scope::full_row || (r.col == 0 && r.cols == r.matrix_cols));
    }
};

// Specialize for a producer and the exact chain implemented by a fused kernel.
template <typename Producer, typename Chain> struct fused_tile_kernel {
    static constexpr bool supported = false;
};

template <typename Tile, typename... Stages> class kernel_chain {
    static_assert((std::is_same_v<Tile, typename Stages::input_tile> && ...),
                  "Kernel chain stage input must match the producer tile type, layout and scope");
    static_assert((std::is_same_v<Tile, typename Stages::output_tile> && ...),
                  "Kernel chain stage output must preserve its input tile for in-place execution");

    std::tuple<Stages...> stages;

public:
    explicit kernel_chain(Stages... steps) : stages(std::move(steps)...) {}

    template <typename Producer>
    static constexpr bool has_fused_kernel = fused_tile_kernel<Producer, kernel_chain>::supported;

    // Scratch is a private TCM slice reserved by the caller, disjoint from the producer's other buffers.
    template <typename Produce, typename Store>
    bool run_in_tcm(void * scratch, size_t bytes, tile_region region, Produce && produce, Store && store) const {
        using T = typename Tile::value_type;
        static_assert(std::is_same_v<std::invoke_result_t<Produce, const Tile &>, void> &&
                      std::is_same_v<std::invoke_result_t<Store, const Tile &>, void>,
                      "Tile chain producer and store must complete synchronously without a status result");
        static_assert((std::is_same_v<decltype(std::declval<const Stages &>().run(std::declval<const Tile &>())), void> && ...),
                      "Each TCM kernel-chain stage must implement void run(const Tile &) const");
        if (!scratch || bytes < Tile::storage_bytes || reinterpret_cast<uintptr_t>(scratch) % alignof(T) ||
            !Tile::supports(region)) {
            return false;
        }

        const Tile tile{static_cast<T *>(scratch), region};
        std::forward<Produce>(produce)(tile);
        std::apply([&](const Stages &... steps) { (steps.run(tile), ...); }, stages);
        std::forward<Store>(store)(tile);
        return true;
    }

    template <typename Producer>
    bool run_fused(const Producer & producer, tile_region region) const {
        static_assert(has_fused_kernel<Producer>, "No fused kernel registered for this producer and tile chain");
        if constexpr (has_fused_kernel<Producer>) {
            if (Tile::supports(region)) {
                using kernel = fused_tile_kernel<Producer, kernel_chain>;
                return std::apply([&](const Stages &... steps) { return kernel::run(producer, region, steps...); }, stages);
            }
        }
        return false;
    }
};

template <typename Tile, typename... Stages>
auto make_kernel_chain(Stages... stages) {
    return kernel_chain<Tile, Stages...>(std::move(stages)...);
}

}  // namespace spacemit_kernels::kernel_entry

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

using gemm_im2col_3x3 = im2col_3x3_input;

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

// An explicit request never changes precision. Workers share a problem and workspace, and lend disjoint TCM spans
// capped at the smallest available worker capacity. Synchronize the team before reusing shared scratch.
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

// The IME adapter selects this Q8_0 execution plan; the kernel executor only consumes it.
struct q8_ime2_plan {
    static constexpr int64_t gemv_rows    = 1;
    static constexpr int64_t workers      = 8;
    static constexpr int64_t kernel_rows  = 8;
    static constexpr int64_t panel_cols   = 32;
    static constexpr int64_t shared_a     = 0;
    static constexpr int64_t unsplit_n    = 1;

    int64_t n_parts       = unsplit_n;
    int64_t tile_m        = shared_a;  // Use the shared activation workspace until a private tile is selected.
    int64_t tile_n        = panel_cols;
    bool    direct_b      = false;
    bool    overlap_first = false;
    bool    overlap_tail  = false;
};

// Reports private-TCM row groups completed before the caller continues the shared path.
struct q8_ime2_result {
    int64_t completed_rows;
    int64_t staged_n_cols;
    bool    direct_decode;
    bool    overlap_first;
    bool    overlap_tail;
};

q8_ime2_result gemm_q8_ime2(gemm_shape shape, const q8_ime2_plan & plan, const float * input,
                            const uint8_t * weight, float * output, int64_t row_stride_a, int64_t row_stride_b,
                            const gemm_context & ctx);

// Standard RoPE: consecutive 128-channel heads, optionally one broadcast position.
// IMRoPE: 256-channel heads, 64 rotary channels, four planes of position_count positions.
// For a split Q/Gate projection output holds the interleaved Gate slices only;
// query points at a separate contiguous M x (N/2) normalized/rotated result.
struct rmsnorm_rope_params {
    epilogue_rmsnorm norm;
    const int32_t *  positions;
    size_t           position_count;
    const float *    freq_factors;
    size_t           n_dims;
    bool             neox;
    float            freq_base;
    float            freq_scale;
    float            attn_factor;
    bool             imrope = false;
    int32_t          sections[4] = {};
    float *          query = nullptr;
};

bool gemm_w8a8_rmsnorm_rope(const gemm_problem<row_major_view<const float>, q41_block, row_major_view<float>> & problem,
                            const rmsnorm_rope_params & params, gemm_context & ctx);
size_t gemm_rope_workspace(size_t positions);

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
