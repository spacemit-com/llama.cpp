#pragma once

#include "types.h"

namespace spacemit_kernels::kernel {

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

}  // namespace detail

}  // namespace spacemit_kernels::kernel
