#pragma once

#include "types.h"

namespace spacemit_kernels::kernel::detail {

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

template <typename Block>
size_t quant_weight_span(const gemm_weight<Block> & weight, gemm_shape shape) {
    constexpr size_t block_k = gemm_traits<Block>::block_k;
    constexpr size_t block_n = gemm_traits<Block>::block_n;
    if (!weight.data || uintptr_t(weight.data) % alignof(Block) || shape.k % block_k) {
        return 0;
    }
    const size_t row_bytes = shape.k / block_k * sizeof(Block);
    const size_t panels = (shape.n - 1) / block_n + 1;
    return panels <= SIZE_MAX / row_bytes ? panels * row_bytes : 0;
}

template <typename Block, typename View>
bool valid_quant_weight(const gemm_weight<Block> & weight, gemm_shape shape, const gemm_output<View> & output) {
    const size_t bytes = quant_weight_span(weight, shape);
    return bytes && !overlaps(weight.data, bytes, output.data.data(), span_bytes(output.data, output.stride_bytes, shape.m, shape.n));
}

}  // namespace spacemit_kernels::kernel::detail
