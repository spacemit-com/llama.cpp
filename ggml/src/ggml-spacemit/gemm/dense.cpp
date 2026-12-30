#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "../kernel_entry.h"

#include "plan.h"
#include <riscv_vector.h>

#include <cstring>

namespace spacemit_kernels::kernel {

namespace {

using namespace detail;

// Row-major F16 rows into one [depth/8][panel][8] panel, two 64-bit words per K8 group.
static void pack_f16_rows_k8(_Float16 * dst, const char * src, size_t row_bytes, int rows, int depth, int panel) {
    const size_t step = (size_t) panel * 2;
    for (int r = 0; r < rows; ++r) {
        const char * in  = src + r * row_bytes;
        uint64_t *   out = (uint64_t *) dst + r * 2;
        for (int k = 0; k < depth; k += 8, in += 16, out += step) {
            memcpy(out, in, 16);
        }
    }
}

// Columns [k0, k0 + kb) of rows [start, start + rows) as one zero-padded [kb/8][panel][8] panel.
static void pack_f16_panel(_Float16 * dst, const _Float16 * src, size_t row_bytes, int64_t depth, int64_t start, int rows, int panel,
                           int64_t k0, int64_t kb) {
    const char * data = reinterpret_cast<const char *>(src) + start * row_bytes;
    if (rows != panel || depth == 9) {
        memset(dst, 0, panel * GGML_PAD(kb, 8) * sizeof(_Float16));
    }
    if (depth == 9) {
        // The first single-channel 3x3 convolution needs one padded K8 block.
        for (int r = 0; r < rows; ++r) {
            const auto * in = (const _Float16 *) (data + r * row_bytes);
            memcpy(dst + r * 8, in, 8 * sizeof(_Float16));
            dst[(panel + r) * 8] = in[8];
        }
        return;
    }
    pack_f16_rows_k8(dst, data + k0 * sizeof(_Float16), row_bytes, rows, (int) kb, panel);
}

// K extent of one block: the packed rows of all M panels, m_pad * kc F16, fit the L2 of a core cluster.
// A multiple of 72 keeps whole groups of eight 3x3 input channels together.
// Columns [j, j + cols) of the im2col matrix (one column per output pixel), input channels
// [c0, c0 + cn), as one zero-padded [9 * cn / 8][32][8] panel packed from the im2col input.
// cn is a multiple of 8, or 1 for a single-channel input, whose nine taps pad to two K8 blocks.
static void pack_im2col_3x3_panel(_Float16 * dst, const gemm_im2col_3x3 & col, int64_t j, int cols, int64_t c0, int64_t cn) {
    const int64_t w  = col.width;
    const int64_t h  = col.height;
    const int64_t ow = col.out_width;
    const int64_t oh = col.out_height;
    // runs of output pixels that share one output row
    struct run {
        const char * plane;
        int64_t      oy;
        int          ox;
        int          len;
        int          at;
    };
    run runs[32];
    int n_runs = 0;
    for (int r = 0; r < cols; ) {
        const int64_t row = (j + r) / ow;
        const int     ox  = (int) ((j + r) % ow);
        const int     len = (int) std::min<int64_t>(cols - r, ow - ox);
        runs[n_runs++] = { (const char *) col.image.data() + (row / oh) * col.batch_bytes, row % oh, ox, len, r };
        r += len;
    }
    // t[9 * channel + 3 * ky + kx][pixel] for eight channels, i.e. nine K8 blocks
    alignas(64) uint16_t t[72 * 32];
    const int group  = cn == 1 ? 1 : 8;
    const int blocks = cn == 1 ? 2 : 9;
    if (cols < 32 || group < 8) {
        memset(t, 0, sizeof(t));
    }
    const vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, 64);
    for (int64_t g = 0; g < cn; g += 8) {
        for (int c = 0; c < group; ++c) {
            // A large channel plane is first read here: fetch the rows of the next one early.
            if (col.channel_bytes >= 8192 && c0 + g + c + 1 < col.channels) {
                for (int i = 0; i < n_runs; ++i) {
                    const run &  s     = runs[i];
                    const char * plane = s.plane + (c0 + g + c + 1) * col.channel_bytes;
                    for (int64_t y = std::max<int64_t>(0, 2 * s.oy - 1); y <= std::min<int64_t>(h - 1, 2 * s.oy + 1); ++y) {
                        const int64_t first = std::max<int64_t>(0, 2 * (int64_t) s.ox - 1);
                        const int64_t count = std::min<int64_t>(w - first, 2 * s.len + 1);
                        const char * row = plane + y * col.row_bytes + first * sizeof(float);
                        for (int64_t o = 0; o < count * (int64_t) sizeof(float); o += 64) {
                            __builtin_prefetch(row + o, 0, 3);
                        }
                    }
                }
            }
            for (int ky = 0; ky < 3; ++ky) {
                uint16_t * taps = t + (c * 9 + ky * 3) * 32;
                for (int i = 0; i < n_runs; ++i) {
                    const run &   s = runs[i];
                    const int64_t y = 2 * s.oy - 1 + ky;
                    if (y < 0 || y >= h) {
                        for (int kx = 0; kx < 3; ++kx) {
                            memset(taps + kx * 32 + s.at, 0, s.len * sizeof(uint16_t));
                        }
                        continue;
                    }
                    // Even and odd input pixels of the run are the centre and right taps; the left tap is
                    // the right tap of the previous output pixel.
                    const float * in    = (const float *) (s.plane + (c0 + g + c) * col.channel_bytes + y * col.row_bytes) + 2 * s.ox;
                    const size_t  avail = (size_t) std::min<int64_t>(2 * s.len, w - 2 * s.ox);
                    const vfloat16m1_t v      = __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2_tu(zero, in, avail), 64);
                    const vuint32m1_t  pairs  = __riscv_vreinterpret_v_u16m1_u32m1(__riscv_vreinterpret_v_f16m1_u16m1(v));
                    const vuint16mf2_t centre = __riscv_vnsrl_wx_u16mf2(pairs, 0, s.len);
                    const vuint16mf2_t right  = __riscv_vnsrl_wx_u16mf2(pairs, 16, s.len);
                    uint16_t first = 0;
                    if (s.ox > 0) {
                        const _Float16 f = (_Float16) in[-1];
                        memcpy(&first, &f, sizeof(first));
                    }
                    __riscv_vse16_v_u16mf2(taps + s.at, __riscv_vslide1up_vx_u16mf2(right, first, s.len), s.len);
                    __riscv_vse16_v_u16mf2(taps + 32 + s.at, centre, s.len);
                    __riscv_vse16_v_u16mf2(taps + 64 + s.at, right, s.len);
                }
            }
        }
        // each [8][32] block becomes [32][8] panel rows
        auto * out = (uint16_t *) (dst + g / 8 * 9 * 256);
        for (int q = 0; q < blocks; ++q) {
            const uint16_t * tq = t + q * 8 * 32;
            const vuint16mf2x8_t block = __riscv_vcreate_v_u16mf2x8(
                __riscv_vle16_v_u16mf2(tq, 32), __riscv_vle16_v_u16mf2(tq + 32, 32),
                __riscv_vle16_v_u16mf2(tq + 64, 32), __riscv_vle16_v_u16mf2(tq + 96, 32),
                __riscv_vle16_v_u16mf2(tq + 128, 32), __riscv_vle16_v_u16mf2(tq + 160, 32),
                __riscv_vle16_v_u16mf2(tq + 192, 32), __riscv_vle16_v_u16mf2(tq + 224, 32));
            __riscv_vsseg8e16_v_u16mf2x8(out + q * 256, block, 32);
        }
    }
}

// Per-worker scratch is [K block of B][N panels of F32 sums], in TCM when possible.
void dense_f16_blocked(const dense_problem & problem, gemm_context & ctx, const dense_plan & plan) {
    const int64_t k = plan.layout.k_pad;
    const int64_t kc = plan.kc;
    auto * a = plan.a;
    const auto & [shape, input, weight, output, epilogue] = problem;
    const auto * col = weight.col;
    const size_t ldc = output.stride_bytes / sizeof(float);
    const int64_t n = shape.n;
    const int64_t m = shape.m;
    const int64_t m_pad = plan.layout.m_pad;
    const size_t panel_bytes = size_t(32) * kc * sizeof(_Float16);
    char * scratch = plan.tcm_panels ? reinterpret_cast<char *>(ctx.tcm.data.data()) :
                      reinterpret_cast<char *>(a + m_pad * k) + ctx.ith * plan.layout.worker_bytes;
    const int64_t nb = plan.tcm_panels ? plan.tcm_panels : 1;
    auto * b     = (_Float16 *) scratch;
    auto * tiles = (float *) (scratch + panel_bytes);
    const int64_t panels = (n + 31) / 32;
    const int64_t p_end  = panels * (ctx.ith + 1) / ctx.nth;
    for (int64_t p = panels * ctx.ith / ctx.nth; p < p_end; p += nb) {
        const int64_t count = std::min(nb, p_end - p);
        for (int64_t k0 = 0; k0 < k; k0 += kc) {
            const int64_t kb = std::min(kc, k - k0);
            for (int64_t q = 0; q < count; ++q) {
                const int64_t j    = (p + q) * 32;
                const int     cols = (int) std::min<int64_t>(32, n - j);
                if (col) {
                    pack_im2col_3x3_panel(b, *col, j, cols, k0 / 9, col->channels == 1 ? 1 : kb / 9);
                } else {
                    pack_f16_panel(b, weight.data, weight.stride_bytes, shape.k, j, cols, 32, k0, kb);
                }
                float * tile = tiles + q * m_pad * 32;
                for (int64_t i = 0; i < m; i += 16) {
                    // packed A is [k/8][16][8] per M panel: 16 F16 per unit of K
                    _Float16 *   ai   = a + i * k + k0 * 16;
                    const size_t rows = (size_t) std::min<int64_t>(16, m - i);
                    if (k0 == 0) {
                        ime2::gemm_kernel_f16f16f32_m16_vfwmadot(
                            kb, b, ai, tile + i * 32, rows, 32, 32);
                    } else {
                        ime2::gemm_kernel_f16f16f32_m16_vfwmadot_add(kb, b, ai, tile + i * 32, rows, 32, 32);
                    }
                }
            }
        }
        for (int64_t q = 0; q < count; ++q) {
            const int64_t j     = (p + q) * 32;
            const size_t  bytes = (size_t) std::min<int64_t>(32, n - j) * sizeof(float);
            const float * tile  = tiles + q * m_pad * 32;
            for (int64_t i = 0; i < m; ++i) {
                memcpy(output.data.data() + i * ldc + j, tile + i * 32, bytes);
            }
        }
    }
}

size_t image_span(const gemm_im2col_3x3 & col, gemm_shape shape) {
    if (!col.image.data() || col.channels <= 0 || size_t(col.channels) != shape.k / 9 || shape.k % 9 ||
        col.width <= 0 || col.height <= 0 || col.width > INT32_MAX || col.height > INT32_MAX ||
        col.out_width <= 0 || col.out_height <= 0 || col.out_width > (col.width + 1) / 2 || col.out_height > (col.height + 1) / 2) {
        return 0;
    }
    const size_t plane = span_bytes(col.image, col.row_bytes, col.height, col.width);
    if (!plane || col.channel_bytes < plane || col.channel_bytes % sizeof(float)) {
        return 0;
    }
    const size_t batch = scratch_bytes(col.channels - 1, col.channel_bytes, plane);
    const size_t last = (shape.n - 1) / (size_t(col.out_width) * col.out_height);
    if (!batch || (last && (col.batch_bytes < batch || col.batch_bytes % sizeof(float)))) {
        return 0;
    }
    return last ? scratch_bytes(last, col.batch_bytes, batch) : batch;
}

}  // namespace

size_t dense_f16_workspace(int n_threads, size_t m, size_t k) {
    return dense_layout(n_threads, m, k).bytes;
}

bool detail::executor<_Float16>::compute(gemm_shape shape, const gemm_input<input_view> & input,
                                         const gemm_weight<_Float16> & weight, const f32_output & output,
                                         gemm_context & ctx, elementwise) {
    if (shape.k != 9 && shape.k % 8) {
        return false;
    }
    const auto * col = weight.col;
    const size_t weight_bytes = col ? image_span(*col, shape) :
        span_bytes(row_major_view<const _Float16>(weight.data), weight.stride_bytes, shape.n, shape.k);
    const auto * data = col ? static_cast<const void *>(col->image.data()) : weight.data;
    const size_t dst_bytes = span_bytes(output.data, output.stride_bytes, shape.m, shape.n);
    if (!weight_bytes || overlaps(data, weight_bytes, output.data.data(), dst_bytes)) {
        return false;
    }
    const auto plan = plan_dense(shape, col, ctx);
    if (!plan.a) {
        return false;
    }
    const int64_t k = plan.layout.k_pad;
    const int64_t m_pad = plan.layout.m_pad;
    const int64_t n = shape.n;
    const int64_t m = shape.m;
    const size_t ldc = output.stride_bytes / sizeof(float);
    auto * a = plan.a;
    for (int64_t i = ctx.ith * 16; i < m; i += ctx.nth * 16) {
        pack_f16_panel(a + i * k, input.data.data(), input.stride_bytes, shape.k, i,
                       int(std::min<int64_t>(16, m - i)), 16, 0, shape.k);
    }
    ctx.runtime.sync();
    if (col || plan.kc < size_t(k)) {
        dense_f16_blocked({ shape, input, weight, output }, ctx, plan);
        return true;
    }
    auto * b = a + (m_pad + 32 * ctx.ith) * k;
    GGML_ASSERT((uintptr_t) (b + 32 * k) <= (uintptr_t) ctx.workspace.data.data() + ctx.workspace.size);
    for (int64_t j = ctx.ith * 32; j < n; j += ctx.nth * 32) {
        const int cols = int(std::min<int64_t>(32, n - j));
        pack_f16_panel(b, weight.data, weight.stride_bytes, shape.k, j, cols, 32, 0, shape.k);
        for (int64_t i = 0; i < m; i += 16) {
            ime2::gemm_kernel_f16f16f32_m16_vfwmadot(
                k, b, a + i * k, output.data.data() + i * ldc + j, size_t(std::min<int64_t>(16, m - i)), cols, ldc);
        }
    }
    return true;
}

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
