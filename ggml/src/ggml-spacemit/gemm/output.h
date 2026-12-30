#pragma once

#include "views.h"

#include <algorithm>

namespace spacemit_kernels::kernel::detail {

using f32_input = gemm_input<row_major_view<const float>>;
using f32_output = gemm_output<row_major_view<float>>;

inline constexpr size_t m_tile = 16;
inline constexpr size_t n_tile = 32;
inline constexpr size_t pack_align = 64;

template <typename View>
inline constexpr bool native_output_v = std::is_same_v<View, row_major_view<float>>;

struct elementwise {
    bool                         silu = false;
    const f32_input * up = nullptr;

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
    if constexpr (native_output_v<View> && !std::is_same_v<E, epilogue_none>) {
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

inline row_major_view<float> output_tile(const f32_output & output, size_t row, size_t nt) {
    auto * base = reinterpret_cast<uint8_t *>(output.data.data()) + row * output.stride_bytes;
    return row_major_view<float>(reinterpret_cast<float *>(base) + nt * n_tile);
}

// A non-native store owns one completed tile, never a partial K slice.
template <typename View, typename Compute>
void write_tile(const gemm_output<View> & output, elementwise op, size_t row, size_t nt,
                size_t rows, size_t cols, Compute compute) {
    if constexpr (native_output_v<View>) {
        compute(f32_output{ output_tile(output, row, nt), output.stride_bytes });
    } else {
        alignas(pack_align) float tile[m_tile * n_tile];
        compute(f32_output{ row_major_view<float>(tile), n_tile * sizeof(float) });
        const size_t col = nt * n_tile;
        const size_t stride = output.stride_bytes / View::tile_bytes;
        for (size_t r = 0; r < rows; ++r) {
            if (op.silu) {
                finish_row(tile + r * n_tile, cols, op.up_at(row + r, col));
            }
            if constexpr (View::tile_c == 1) {
                std::copy_n(tile + r * n_tile, cols, output.data.tile_ptr_strided(row + r, col, stride));
            } else {
                for (size_t j = 0; j < cols; j += View::tile_c) {
                    auto * dst = output.data.tile_ptr_strided((row + r) / View::tile_r, (col + j) / View::tile_c, stride);
                    dst += (row + r) % View::tile_r * View::tile_c;
                    std::copy_n(tile + r * n_tile + j, std::min(View::tile_c, cols - j), dst);
                }
            }
        }
    }
}

}  // namespace spacemit_kernels::kernel::detail
