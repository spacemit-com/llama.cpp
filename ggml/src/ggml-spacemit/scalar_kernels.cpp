#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP

#include "scalar_kernels.h"
#include "rvv_kernels.h"
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "vec.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
#    include <riscv_vector.h>
#endif

namespace spacemit_kernels::scalar {

static void norm_f16_impl(ggml::spacemit::context & ctx, ggml_tensor * op, bool rms) {
    const ggml_tensor * src = op->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_are_same_shape(src, op) && src->nb[0] == sizeof(ggml_fp16_t));
    const int64_t n0 = src->ne[0], nr = src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t dr = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t r0 = dr * ctx.ith, r1 = std::min(r0 + dr, nr);
    float eps = ggml_get_op_params_f32(op, 0);
    for (int64_t ir = r0; ir < r1; ++ir) {
        const int64_t i3 = ir / (src->ne[2] * src->ne[1]);
        const int64_t i2 = (ir - i3 * src->ne[2] * src->ne[1]) / src->ne[1];
        const int64_t i1 = ir - i3 * src->ne[2] * src->ne[1] - i2 * src->ne[1];
        const auto * x = (const ggml_fp16_t *) ((const char *) src->data + i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
        auto * y = (ggml_fp16_t *) ((char *) op->data + i1 * op->nb[1] + i2 * op->nb[2] + i3 * op->nb[3]);
        // Match ggml-cpu's two-pass normalization: calculate the row
        // statistics once, then apply the scale to every element.  Keeping
        // the mean outside the element loop is important for the relatively
        // wide F16 rows used by Gemma (the previous implementation was O(n0^2)).
        float mean = 0.0f;
        for (int64_t j = 0; j < n0; ++j) {
            const float v = ggml_fp16_to_fp32(x[j]);
            mean += rms ? v * v : v;
        }
        mean /= n0;
        const float row_mean = mean;
        float inv_std;
        if (rms) {
            inv_std = 1.0f / sqrtf(mean + eps);
        } else {
            float var = 0.0f;
            for (int64_t j = 0; j < n0; ++j) {
                const float v = ggml_fp16_to_fp32(x[j]) - row_mean;
                var += v * v;
            }
            inv_std = 1.0f / sqrtf(var / n0 + eps);
        }
        for (int64_t j = 0; j < n0; ++j) {
            float v = ggml_fp16_to_fp32(x[j]);
            if (!rms) v -= row_mean;
            y[j] = ggml_fp32_to_fp16(v * inv_std);
        }
    }
}

void forward_norm_f16(ggml::spacemit::context & ctx, ggml_tensor * op) { norm_f16_impl(ctx, op, false); }
void forward_rms_norm_f16(ggml::spacemit::context & ctx, ggml_tensor * op) { norm_f16_impl(ctx, op, true); }

// ── L2 NORM ──────────────────────────────────────────────────────────────────
void forward_l2_norm_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));
    if (eps < 0.0f) eps = 0.0f;

    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const size_t  nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const size_t  nb0  = op->nb[0],   nb1  = op->nb[1],   nb2  = op->nb[2],   nb3  = op->nb[3];

    const int64_t nr    = ne01 * ne02 * ne03;
    const int64_t dr    = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0   = dr * ctx.ith;
    const int64_t ir1   = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = ir - i03 * ne02 * ne01 - i02 * ne01;

        const float * x = (const float *)((const char *)src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float *       y = (float *)((char *)op->data + i01*nb1 + i02*nb2 + i03*nb3);

        double sum = 0.0;
        for (int64_t i = 0; i < ne00; ++i) sum += (double)(x[i] * x[i]);
        const float scale = 1.0f / fmaxf(sqrtf((float)sum), eps);
        for (int64_t i = 0; i < ne00; ++i) y[i] = x[i] * scale;
    }
}

// ── ARGSORT ──────────────────────────────────────────────────────────────────
// Same as the generic CPU op (std::sort of the indices per row), so MoE top-k selection matches it exactly and
// stays on this backend instead of splitting every MoE layer's graph around a CPU node.
void forward_argsort_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const int64_t       ne0  = src0->ne[0];
    const int64_t       nr   = ggml_nrows(src0);
    const ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(op, 0);

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    if (nr == 1 && ne0 == 256 && ctx.nth == 8 && order == GGML_SORT_ORDER_DESC && __riscv_vlenb() == 128) {
        const auto * x = static_cast<const float *>(src0->data);
        auto * y = static_cast<int32_t *>(op->data);
        const auto scores = __riscv_vle32_v_f32m8(x, 256);
        int32_t ranks[32];
        bool tied = false;
        const int first = ctx.ith * 32;
        for (int i = 0; i < 32; ++i) {
            const auto gt = __riscv_vmfgt_vf_f32m8_b4(scores, x[first + i], 256);
            const auto eq = __riscv_vmfeq_vf_f32m8_b4(scores, x[first + i], 256);
            ranks[i] = __riscv_vcpop_m_b4(gt, 256);
            tied |= __riscv_vcpop_m_b4(eq, 256) != 1;
        }

        // Preserve std::sort's tie ordering when the ranks are not unique.
        y[ctx.ith] = tied;
        ctx.sync();
        bool fallback = false;
        for (int j = 0; j < 8; ++j) {
            fallback |= y[j] != 0;
        }
        ctx.sync();
        if (!fallback) {
            for (int j = 0; j < 32; ++j) {
                y[ranks[j]] = first + j;
            }
            return;
        }
    }
#endif

    for (int64_t i = ctx.ith; i < nr; i += ctx.nth) {
        const int64_t i1 = i % src0->ne[1];
        const int64_t i2 = (i / src0->ne[1]) % src0->ne[2];
        const int64_t i3 = i / (src0->ne[1] * src0->ne[2]);
        const float * x  = (const float *) ((const char *) src0->data + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
        int32_t *     y  = (int32_t *) ((char *) op->data + i1 * op->nb[1] + i2 * op->nb[2] + i3 * op->nb[3]);
        for (int64_t j = 0; j < ne0; j++) {
            y[j] = (int32_t) j;
        }
        if (order == GGML_SORT_ORDER_ASC) {
            std::sort(y, y + ne0, [x](int32_t a, int32_t b) { return x[a] < x[b]; });
        } else {
            std::sort(y, y + ne0, [x](int32_t a, int32_t b) { return x[a] > x[b]; });
        }
    }
}

// ── CLAMP ────────────────────────────────────────────────────────────────────
void forward_clamp_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const float         mn   = ggml_get_op_params_f32(op, 0);
    const float         mx   = ggml_get_op_params_f32(op, 1);
    const int64_t       nc   = src0->ne[0];
    const int64_t       nr   = ggml_nrows(src0);

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 32
    if (nc == 1 && nr >= 512 && ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
        const float * x = static_cast<const float *>(src0->data);
        float *       y = static_cast<float *>(op->data);
        const int64_t end = nr * (ctx.ith + 1) / ctx.nth;
        for (int64_t i = nr * ctx.ith / ctx.nth; i < end;) {
            const size_t vl = __riscv_vsetvl_e32m4(end - i);
            auto v = __riscv_vle32_v_f32m4(x + i, vl);
            v = __riscv_vfmerge_vfm_f32m4(v, mx, __riscv_vmfgt_vf_f32m4_b8(v, mx, vl), vl);
            v = __riscv_vfmerge_vfm_f32m4(v, mn, __riscv_vmflt_vf_f32m4_b8(v, mn, vl), vl);
            __riscv_vse32_v_f32m4(y + i, v, vl);
            i += vl;
        }
        return;
    }
#endif

    for (int64_t i = ctx.ith; i < nr; i += ctx.nth) {
        const int64_t i1 = i % src0->ne[1];
        const int64_t i2 = (i / src0->ne[1]) % src0->ne[2];
        const int64_t i3 = i / (src0->ne[1] * src0->ne[2]);
        const float * x  = (const float *) ((const char *) src0->data + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
        float *       y  = (float *) ((char *) op->data + i1 * op->nb[1] + i2 * op->nb[2] + i3 * op->nb[3]);
        for (int64_t j = 0; j < nc; j++) {
            y[j] = std::max(std::min(x[j], mx), mn);
        }
    }
}

// ── FILL ─────────────────────────────────────────────────────────────────────
void forward_fill(ggml::spacemit::context & ctx, ggml_tensor * op) {
    GGML_ASSERT(op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
    GGML_ASSERT(op->nb[0] == ggml_type_size(op->type));
    const float c = ggml_get_op_params_f32(op, 0);
    const ggml_fp16_t c16 = op->type == GGML_TYPE_F16 ? ggml_fp32_to_fp16(c) : 0;

    const int64_t ne0 = op->ne[0], ne1 = op->ne[1], ne2 = op->ne[2], ne3 = op->ne[3];
    const size_t  nb1 = op->nb[1], nb2 = op->nb[2], nb3 = op->nb[3];

    const int64_t nr  = ne1 * ne2 * ne3;
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith, ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir - i3 * ne2 * ne1) / ne1;
        const int64_t i1 = ir - i3 * ne2 * ne1 - i2 * ne1;
        char * dst_row = (char *) op->data + i3 * nb3 + i2 * nb2 + i1 * nb1;
        if (op->type == GGML_TYPE_F32) {
            std::fill_n((float *) dst_row, ne0, c);
        } else {
            std::fill_n((ggml_fp16_t *) dst_row, ne0, c16);
        }
    }
}

// ── CUMSUM ────────────────────────────────────────────────────────────────────
void forward_cumsum_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    GGML_ASSERT(src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const size_t  nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const size_t  nb1  = op->nb[1],   nb2  = op->nb[2],   nb3  = op->nb[3];

    const int64_t nr  = ne01 * ne02 * ne03;
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith, ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03*ne02*ne01) / ne01;
        const int64_t i01 = ir - i03*ne02*ne01 - i02*ne01;

        const float * src_row = (const float *)((const char *)src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float *       dst_row = (float *)((char *)op->data + i01*nb1 + i02*nb2 + i03*nb3);

        float acc = 0.0f;
        for (int64_t i = 0; i < ne00; ++i) { acc += src_row[i]; dst_row[i] = acc; }
    }
}

// ── PAD ───────────────────────────────────────────────────────────────────────
static inline int64_t pad_wrap(int64_t i, int64_t n) {
    return ((i % n) + n) % n;
}

void forward_pad_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->nb[0] == sizeof(float));

    const int64_t ne0 = op->ne[0], ne1 = op->ne[1], ne2 = op->ne[2], ne3 = op->ne[3];
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const size_t  nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const size_t  nb1  = op->nb[1],   nb2  = op->nb[2],   nb3  = op->nb[3];

    const int32_t lp0 = ggml_get_op_params_i32(op, 0), rp0 = ggml_get_op_params_i32(op, 1);
    const int32_t lp1 = ggml_get_op_params_i32(op, 2), rp1 = ggml_get_op_params_i32(op, 3);
    const int32_t lp2 = ggml_get_op_params_i32(op, 4), rp2 = ggml_get_op_params_i32(op, 5);
    const int32_t lp3 = ggml_get_op_params_i32(op, 6), rp3 = ggml_get_op_params_i32(op, 7);
    const bool circular = ggml_get_op_params_i32(op, 8) != 0;

    const int64_t nr  = ne1 * ne2 * ne3;
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith, ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir - i3*ne2*ne1) / ne1;
        const int64_t i1 = ir - i3*ne2*ne1 - i2*ne1;

        float * dst_row = (float *)((char *)op->data + i3*nb3 + i2*nb2 + i1*nb1);

        if (circular) {
            const char * src_row = (const char *)src0->data + pad_wrap(i1 - lp1, ne01)*nb01
                                 + pad_wrap(i2 - lp2, ne02)*nb02 + pad_wrap(i3 - lp3, ne03)*nb03;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_row[i0] = *(const float *)(src_row + pad_wrap(i0 - lp0, ne00)*nb00);
            }
            continue;
        }

        const bool interior = i1 >= lp1 && i1 < ne1 - rp1 &&
                              i2 >= lp2 && i2 < ne2 - rp2 &&
                              i3 >= lp3 && i3 < ne3 - rp3;
        if (!interior) {
            std::memset(dst_row, 0, ne0 * sizeof(float));
            continue;
        }

        const char * src_row = (const char *)src0->data + (i1 - lp1)*nb01 + (i2 - lp2)*nb02 + (i3 - lp3)*nb03;
        if (nb00 == sizeof(float) && lp0 >= 0 && rp0 >= 0) {
            std::memset(dst_row, 0, lp0 * sizeof(float));
            std::memcpy(dst_row + lp0, src_row, ne00 * sizeof(float));
            std::memset(dst_row + lp0 + ne00, 0, rp0 * sizeof(float));
        } else {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_row[i0] = (i0 >= lp0 && i0 < ne0 - rp0) ? *(const float *)(src_row + (i0 - lp0)*nb00) : 0.0f;
            }
        }
    }
}

// ── TRI ───────────────────────────────────────────────────────────────────────
void forward_tri_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(op, 0);

    const int64_t ne0 = src0->ne[0], ne1 = src0->ne[1], ne2 = src0->ne[2], ne3 = src0->ne[3];
    const int64_t nr  = ne1 * ne2 * ne3;
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith, ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne2 * ne1);
        const int64_t i2 = (ir - i3*ne2*ne1) / ne1;
        const int64_t i1 = ir - i3*ne2*ne1 - i2*ne1;  // row index

        const float * src_row = (const float *)src0->data + (i3*ne2*ne1 + i2*ne1 + i1) * ne0;
        float *       dst_row = (float *)op->data          + (i3*ne2*ne1 + i2*ne1 + i1) * ne0;

        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            bool keep;
            switch (ttype) {
                case GGML_TRI_TYPE_LOWER:      keep = i0 <  i1; break;
                case GGML_TRI_TYPE_LOWER_DIAG: keep = i0 <= i1; break;
                case GGML_TRI_TYPE_UPPER:      keep = i0 >  i1; break;
                case GGML_TRI_TYPE_UPPER_DIAG: keep = i0 >= i1; break;
                default: keep = false;
            }
            dst_row[i0] = keep ? src_row[i0] : 0.0f;
        }
    }
}

// ── DIAG ──────────────────────────────────────────────────────────────────────
void forward_diag_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float));

    // src0 is [n, 1, B1, B2], dst is [n, n, B1, B2]; each dst row is written whole
    const int64_t n   = src0->ne[0];
    const int64_t ne2 = src0->ne[2];
    const int64_t ne3 = src0->ne[3];
    const int64_t nr  = n * ne2 * ne3;

    const int64_t dr = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t j0 = dr * ctx.ith;
    const int64_t j1 = std::min(j0 + dr, nr);

    for (int64_t j = j0; j < j1; ++j) {
        const int64_t i3 = j / (n * ne2);
        const int64_t i2 = (j - i3 * n * ne2) / n;
        const int64_t i1 = j - i3 * n * ne2 - i2 * n;

        const float * s = (const float *)((const char *) src0->data + i2 * src0->nb[2] + i3 * src0->nb[3]);
        float       * d = (float *)       ((char *) op->data   + i2 * op->nb[2]    + i3 * op->nb[3]    + i1 * op->nb[1]);

        for (int64_t i0 = 0; i0 < i1; ++i0) d[i0] = 0.0f;
        d[i1] = s[i1];
        for (int64_t i0 = i1 + 1; i0 < n; ++i0) d[i0] = 0.0f;
    }
}

// ── SET ───────────────────────────────────────────────────────────────────────
void forward_set_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];  // destination tensor data (will be copied to output)
    const ggml_tensor * src1 = op->src[1];  // source of values to set

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);

    // op params: nb1, nb2, nb3, offset
    const size_t  nb1    = ((const int32_t *)op->op_params)[0];
    const size_t  nb2    = ((const int32_t *)op->op_params)[1];
    const size_t  nb3    = ((const int32_t *)op->op_params)[2];
    const size_t  offset = ((const int32_t *)op->op_params)[3];

    // copy src0 to dst (thread 0 only for simplicity)
    if (ctx.ith == 0) {
        if (op->data != src0->data) {
            memcpy(op->data, src0->data, ggml_nbytes(src0));
        }
    }
    ctx.sync();

    // now overlay src1 at the offset
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const size_t  nb10 = src1->nb[0];

    const int64_t nr  = ne11 * ne12 * ne13;
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith, ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (ne12 * ne11);
        const int64_t i2 = (ir - i3*ne12*ne11) / ne11;
        const int64_t i1 = ir - i3*ne12*ne11 - i2*ne11;

        const float * src_row = (const float *)((const char *)src1->data + i1*src1->nb[1] + i2*src1->nb[2] + i3*src1->nb[3]);
        float *       dst_row = (float *)((char *)op->data + offset + i1*nb1 + i2*nb2 + i3*nb3);

        for (int64_t i = 0; i < ne10; ++i) {
            dst_row[i] = src_row[i];
        }
    }
}

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
// Expand BF16 bits without native BF16 instructions; keep the CPU reference unchanged.
// Ordered F64 reduction of F32 products preserves the scalar dot's element order.
static void vec_dot_bf16_rvv_ordered(int n, float * GGML_RESTRICT s, size_t bs,
                                   const void * GGML_RESTRICT vx, size_t bx,
                                   const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_ASSERT(nrc == 1);
    GGML_UNUSED(bs);
    GGML_UNUSED(bx);
    GGML_UNUSED(by);
    const uint16_t * x = static_cast<const uint16_t *>(vx);
    const float * y = static_cast<const float *>(vy);
    vfloat64m1_t sum = __riscv_vfmv_v_f_f64m1(0.0, 1);
    for (int i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m4(n - i);
        const vuint32m4_t xb = __riscv_vsll_vx_u32m4(
            __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x + i, vl), vl), 16, vl);
        const vfloat32m4_t product = __riscv_vfmul_vv_f32m4(
            __riscv_vreinterpret_v_u32m4_f32m4(xb), __riscv_vle32_v_f32m4(y + i, vl), vl);
        sum = __riscv_vfwredosum_vs_f32m4_f64m1(product, sum, vl);
        i += vl;
    }
    *s = (float) __riscv_vfmv_f_s_f64m1_f64(sum);
}

// Two output columns for one RHS column. This private helper deliberately does
// not use the CPU vec_dot nrc/2x2 ABI: s[0] and s[1] are adjacent output columns.
// Each dot keeps the same F32 products, ordered F64 seed, K chunks and final
// F32 conversion as vec_dot_bf16_rvv_ordered; only the read-only RHS is shared.
static void vec_dot_bf16_rvv_ordered_x2(int n, float * GGML_RESTRICT s,
                                      const void * GGML_RESTRICT vx0,
                                      const void * GGML_RESTRICT vx1,
                                      const void * GGML_RESTRICT vy) {
    const uint16_t * x0 = static_cast<const uint16_t *>(vx0);
    const uint16_t * x1 = static_cast<const uint16_t *>(vx1);
    const float *    y  = static_cast<const float *>(vy);
    vfloat64m1_t sum0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t sum1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    for (int i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m4(n - i);
        const vfloat32m4_t yf = __riscv_vle32_v_f32m4(y + i, vl);
        const vuint32m4_t xb0 = __riscv_vsll_vx_u32m4(
            __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x0 + i, vl), vl), 16, vl);
        const vfloat32m4_t product0 = __riscv_vfmul_vv_f32m4(
            __riscv_vreinterpret_v_u32m4_f32m4(xb0), yf, vl);
        sum0 = __riscv_vfwredosum_vs_f32m4_f64m1(product0, sum0, vl);
        const vuint32m4_t xb1 = __riscv_vsll_vx_u32m4(
            __riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(x1 + i, vl), vl), 16, vl);
        const vfloat32m4_t product1 = __riscv_vfmul_vv_f32m4(
            __riscv_vreinterpret_v_u32m4_f32m4(xb1), yf, vl);
        sum1 = __riscv_vfwredosum_vs_f32m4_f64m1(product1, sum1, vl);
        i += vl;
    }
    s[0] = (float) __riscv_vfmv_f_s_f64m1_f64(sum0);
    s[1] = (float) __riscv_vfmv_f_s_f64m1_f64(sum1);
}

// Check the exponent range on the original F32 activations.
// Keep the explicit F32 multiply for extreme exponents.
static bool bf16_widen_safe(const float * data, size_t count) {
    for (size_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - i);
        const auto bits = __riscv_vreinterpret_v_f32m4_u32m4(__riscv_vle32_v_f32m4(data + i, vl));
        const auto mag = __riscv_vand_vx_u32m4(bits, 0x7fffffff, vl);
        const auto range = __riscv_vsub_vx_u32m4(mag, 64u << 23, vl);
        const auto invalid = __riscv_vmand_mm_b8(__riscv_vmsne_vx_u32m4_b8(mag, 0, vl),
                __riscv_vmsgeu_vx_u32m4_b8(range, (190u - 64u) << 23, vl), vl);
        if (__riscv_vfirst_m_b8(invalid, vl) >= 0) {
            return false;
        }
        i += vl;
    }
    return true;
}

template <bool Widen>
static inline vfloat64m2_t bf16_accumulate(vfloat64m2_t sum, vfloat32m1_t weight, float value, size_t vl) {
    if constexpr (Widen) {
        return __riscv_vfwmacc_vf_f64m2(sum, value, weight, vl);
    }
    return __riscv_vfwadd_wv_f64m2(sum, __riscv_vfmul_vf_f32m1(weight, value, vl), vl);
}

template <int NR, bool Widen = false>
__attribute__((noinline)) static void mul_mat_bf16_blocked_dot(
        int64_t k, size_t vl, const float * GGML_RESTRICT packed,
        const float * const rhs[4], float * const out[4]) {
    vfloat64m2_t sum0 = __riscv_vfmv_v_f_f64m2(0.0, vl);
    vfloat64m2_t sum1 = sum0;
    vfloat64m2_t sum2 = sum0;
    vfloat64m2_t sum3 = sum0;
    // Each lane is one output, with additions in the original K order.
    for (int64_t i = 0; i < k; ++i) {
        const vfloat32m1_t weight = __riscv_vle32_v_f32m1(packed + i * 32, vl);
        sum0 = bf16_accumulate<Widen>(sum0, weight, rhs[0][i], vl);
        if constexpr (NR > 1) {
            sum1 = bf16_accumulate<Widen>(sum1, weight, rhs[1][i], vl);
        }
        if constexpr (NR > 2) {
            sum2 = bf16_accumulate<Widen>(sum2, weight, rhs[2][i], vl);
        }
        if constexpr (NR > 3) {
            sum3 = bf16_accumulate<Widen>(sum3, weight, rhs[3][i], vl);
        }
    }
    __riscv_vse32_v_f32m1(out[0], __riscv_vfncvt_f_f_w_f32m1(sum0, vl), vl);
    if constexpr (NR > 1) {
        __riscv_vse32_v_f32m1(out[1], __riscv_vfncvt_f_f_w_f32m1(sum1, vl), vl);
    }
    if constexpr (NR > 2) {
        __riscv_vse32_v_f32m1(out[2], __riscv_vfncvt_f_f_w_f32m1(sum2, vl), vl);
    }
    if constexpr (NR > 3) {
        __riscv_vse32_v_f32m1(out[3], __riscv_vfncvt_f_f_w_f32m1(sum3, vl), vl);
    }
}

static __attribute__((noinline)) void mul_mat_bf16_4x32(
        int64_t k, const float * GGML_RESTRICT packed, const float * rhs, float * const out[4]) {
    constexpr size_t vl = 32;
    auto sum0 = __riscv_vfmv_v_f_f64m2(0.0, vl);
    auto sum1 = sum0;
    auto sum2 = sum0;
    auto sum3 = sum0;
    for (int64_t i = 0; i < k; i += 4) {
        const auto w0 = __riscv_vle32_v_f32m1(packed + (i + 0) * vl, vl);
        const auto w1 = __riscv_vle32_v_f32m1(packed + (i + 1) * vl, vl);
        const auto w2 = __riscv_vle32_v_f32m1(packed + (i + 2) * vl, vl);
        const auto w3 = __riscv_vle32_v_f32m1(packed + (i + 3) * vl, vl);
        auto step = [&](vfloat32m1_t w, int64_t j) {
            sum0 = __riscv_vfwmacc_vf_f64m2(sum0, rhs[j], w, vl);
            sum1 = __riscv_vfwmacc_vf_f64m2(sum1, rhs[k + j], w, vl);
            sum2 = __riscv_vfwmacc_vf_f64m2(sum2, rhs[2 * k + j], w, vl);
            sum3 = __riscv_vfwmacc_vf_f64m2(sum3, rhs[3 * k + j], w, vl);
        };
        step(w0, i);
        step(w1, i + 1);
        step(w2, i + 2);
        step(w3, i + 3);
    }
    __riscv_vse32_v_f32m1(out[0], __riscv_vfncvt_f_f_w_f32m1(sum0, vl), vl);
    __riscv_vse32_v_f32m1(out[1], __riscv_vfncvt_f_f_w_f32m1(sum1, vl), vl);
    __riscv_vse32_v_f32m1(out[2], __riscv_vfncvt_f_f_w_f32m1(sum2, vl), vl);
    __riscv_vse32_v_f32m1(out[3], __riscv_vfncvt_f_f_w_f32m1(sum3, vl), vl);
}

static __attribute__((noinline)) void mul_mat_bf16_8x32(
        size_t k, const float * w, const float * rhs, float * out, size_t stride) {
    const float * a0 = rhs;
    const float * a1 = rhs + 1 * k;
    const float * a2 = rhs + 2 * k;
    const float * a3 = rhs + 3 * k;
    const float * a4 = rhs + 4 * k;
    const float * a5 = rhs + 5 * k;
    const float * a6 = rhs + 6 * k;
    const float * a7 = rhs + 7 * k;
    asm volatile(
            "vsetvli         t0, zero, e32, m8, ta, ma  \n\t"
            "vmv.v.i         v16, 0                     \n\t"
            "vmv.v.i         v24, 0                     \n\t"
            "vsetvli         t0, zero, e32, m1, ta, ma  \n\t"
            ".align          4                          \n\t"
            "1:                                         \n\t"
            "vl4r.v          v0, (%[w])                 \n\t"
            "addi            %[w], %[w], 512            \n\t"
            "flw             ft0, 0(%[a0])              \n\t"
            "flw             ft1, 0(%[a1])              \n\t"
            "flw             ft2, 0(%[a2])              \n\t"
            "vfwmacc.vf      v16, ft0, v0               \n\t"
            "flw             ft3, 0(%[a3])              \n\t"
            "vfwmacc.vf      v18, ft1, v0               \n\t"
            "flw             ft4, 0(%[a4])              \n\t"
            "vfwmacc.vf      v20, ft2, v0               \n\t"
            "flw             ft5, 0(%[a5])              \n\t"
            "vfwmacc.vf      v22, ft3, v0               \n\t"
            "flw             ft6, 0(%[a6])              \n\t"
            "vfwmacc.vf      v24, ft4, v0               \n\t"
            "flw             ft7, 0(%[a7])              \n\t"
            "vfwmacc.vf      v26, ft5, v0               \n\t"
            "flw             ft8, 4(%[a0])              \n\t"
            "vfwmacc.vf      v28, ft6, v0               \n\t"
            "flw             ft9, 4(%[a1])              \n\t"
            "vfwmacc.vf      v30, ft7, v0               \n\t"
            "flw             ft10, 4(%[a2])             \n\t"
            "vfwmacc.vf      v16, ft8, v1               \n\t"
            "flw             ft11, 4(%[a3])             \n\t"
            "vfwmacc.vf      v18, ft9, v1               \n\t"
            "flw             fa0, 4(%[a4])              \n\t"
            "vfwmacc.vf      v20, ft10, v1              \n\t"
            "flw             fa1, 4(%[a5])              \n\t"
            "vfwmacc.vf      v22, ft11, v1              \n\t"
            "flw             fa2, 4(%[a6])              \n\t"
            "vfwmacc.vf      v24, fa0, v1               \n\t"
            "flw             fa3, 4(%[a7])              \n\t"
            "vfwmacc.vf      v26, fa1, v1               \n\t"
            "flw             fa4, 8(%[a0])              \n\t"
            "vfwmacc.vf      v28, fa2, v1               \n\t"
            "flw             fa5, 8(%[a1])              \n\t"
            "vfwmacc.vf      v30, fa3, v1               \n\t"
            "flw             fa6, 8(%[a2])              \n\t"
            "vfwmacc.vf      v16, fa4, v2               \n\t"
            "flw             fa7, 8(%[a3])              \n\t"
            "vfwmacc.vf      v18, fa5, v2               \n\t"
            "flw             fs0, 8(%[a4])              \n\t"
            "vfwmacc.vf      v20, fa6, v2               \n\t"
            "flw             fs1, 8(%[a5])              \n\t"
            "vfwmacc.vf      v22, fa7, v2               \n\t"
            "flw             fs2, 8(%[a6])              \n\t"
            "vfwmacc.vf      v24, fs0, v2               \n\t"
            "flw             fs3, 8(%[a7])              \n\t"
            "vfwmacc.vf      v26, fs1, v2               \n\t"
            "flw             ft0, 12(%[a0])             \n\t"
            "vfwmacc.vf      v28, fs2, v2               \n\t"
            "flw             ft1, 12(%[a1])             \n\t"
            "vfwmacc.vf      v30, fs3, v2               \n\t"
            "flw             ft2, 12(%[a2])             \n\t"
            "vfwmacc.vf      v16, ft0, v3               \n\t"
            "flw             ft3, 12(%[a3])             \n\t"
            "vfwmacc.vf      v18, ft1, v3               \n\t"
            "flw             ft4, 12(%[a4])             \n\t"
            "vfwmacc.vf      v20, ft2, v3               \n\t"
            "flw             ft5, 12(%[a5])             \n\t"
            "vfwmacc.vf      v22, ft3, v3               \n\t"
            "flw             ft6, 12(%[a6])             \n\t"
            "vfwmacc.vf      v24, ft4, v3               \n\t"
            "flw             ft7, 12(%[a7])             \n\t"
            "vfwmacc.vf      v26, ft5, v3               \n\t"
            "vfwmacc.vf      v28, ft6, v3               \n\t"
            "vfwmacc.vf      v30, ft7, v3               \n\t"
            "addi            %[a0], %[a0], 16           \n\t"
            "addi            %[a1], %[a1], 16           \n\t"
            "addi            %[a2], %[a2], 16           \n\t"
            "addi            %[a3], %[a3], 16           \n\t"
            "addi            %[a4], %[a4], 16           \n\t"
            "addi            %[a5], %[a5], 16           \n\t"
            "addi            %[a6], %[a6], 16           \n\t"
            "addi            %[a7], %[a7], 16           \n\t"
            "addi            %[k], %[k], -4             \n\t"
            "bnez            %[k], 1b                   \n\t"
            "vfncvt.f.f.w    v16, v16                   \n\t"
            "vfncvt.f.f.w    v18, v18                   \n\t"
            "vfncvt.f.f.w    v20, v20                   \n\t"
            "vfncvt.f.f.w    v22, v22                   \n\t"
            "vfncvt.f.f.w    v24, v24                   \n\t"
            "vfncvt.f.f.w    v26, v26                   \n\t"
            "vfncvt.f.f.w    v28, v28                   \n\t"
            "vfncvt.f.f.w    v30, v30                   \n\t"
            "vse32.v         v16, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v18, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v20, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v22, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v24, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v26, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v28, (%[out])              \n\t"
            "add             %[out], %[out], %[stride]  \n\t"
            "vse32.v         v30, (%[out])              \n\t"
        : [k] "+&r"(k), [w] "+&r"(w), [out] "+&r"(out),
          [a0] "+&r"(a0), [a1] "+&r"(a1), [a2] "+&r"(a2), [a3] "+&r"(a3),
          [a4] "+&r"(a4), [a5] "+&r"(a5), [a6] "+&r"(a6), [a7] "+&r"(a7)
        : [stride] "r"(stride)
        : "t0", "memory", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10", "ft11",
          "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "fs0", "fs1", "fs2", "fs3",
          "v0", "v1", "v2", "v3", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}


static void forward_mul_mat_bf16_blocked(ggml::spacemit::context & ctx, ggml_tensor * dst,
                                         const uint16_t * repacked, size_t pitch) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    constexpr int64_t channels = 32;
    const int64_t k = src0->ne[0];
    const int64_t n_blocks = (src0->ne[1] + channels - 1) / channels;
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];
    const size_t scratch_stride = GGML_PAD(k * channels * sizeof(float), 64);
    GGML_ASSERT(ctx.workspace_size >= 63 + ctx.nth * scratch_stride);
    const uintptr_t scratch_base = GGML_PAD((uintptr_t) ctx.workspace, 64);
    float * packed = (float *) (scratch_base + ctx.ith * scratch_stride);

    if (ctx.shared.data && ctx.shared.size >= scratch_stride) {
        packed = static_cast<float *>(ctx.shared.data);
    }

    // Split the token groups when the N panels alone leave workers idle.
    const int64_t blocks = n_blocks * src1->ne[2] * src1->ne[3];
    const int64_t groups = (src1->ne[1] + 3) / 4;
    const int64_t splits = std::min(groups, std::max<int64_t>(1, ctx.nth / blocks));
    for (int64_t job = ctx.ith; job < blocks * splits; job += ctx.nth) {
        const int64_t block = job % blocks;
        const int64_t split = job / blocks;
        const int64_t first = 4 * (groups * split / splits);
        const int64_t end = std::min(src1->ne[1], 4 * (groups * (split + 1) / splits));
        const int64_t batch = block / n_blocks;
        const int64_t i12 = batch % src1->ne[2];
        const int64_t i13 = batch / src1->ne[2];
        const int64_t col = (block % n_blocks) * channels;
        const size_t vl = __riscv_vsetvl_e32m1(std::min(channels, src0->ne[1] - col));
        const char * weight = (const char *) src0->data + (i12 / r2) * src0->nb[2] +
                              (i13 / r3) * src0->nb[3] + col * src0->nb[1];
        // A repacked N128 panel contains four adjacent N32 slices per K step.
        const uint16_t * slice = repacked ? repacked + (col / pitch) * pitch * k + col % pitch : nullptr;
        auto bad = __riscv_vmclr_m_b32(vl);
        for (int64_t i = 0; i < k; ++i) {
            const vuint16mf2_t bf16 = slice ? __riscv_vle16_v_u16mf2(slice + i * pitch, vl) :
                __riscv_vlse16_v_u16mf2((const uint16_t *) (weight + i * src0->nb[0]), src0->nb[1], vl);
            const auto mag = __riscv_vand_vx_u16mf2(bf16, 0x7fff, vl);
            const auto range = __riscv_vsub_vx_u16mf2(mag, 64u << 7, vl);
            bad = __riscv_vmor_mm_b32(bad, __riscv_vmand_mm_b32(__riscv_vmsne_vx_u16mf2_b32(mag, 0, vl),
                __riscv_vmsgeu_vx_u16mf2_b32(range, (190u - 64u) << 7, vl), vl), vl);
            const vuint32m1_t bits = __riscv_vsll_vx_u32m1(__riscv_vzext_vf2_u32m1(bf16, vl), 16, vl);
            __riscv_vse32_v_f32m1(packed + i * channels, __riscv_vreinterpret_v_u32m1_f32m1(bits), vl);
        }
        const char * rhs_batch = (const char *) src1->data + i12 * src1->nb[2] + i13 * src1->nb[3];
        char * out_batch = (char *) dst->data + i12 * dst->nb[2] + i13 * dst->nb[3] + col * dst->nb[0];
        bool widen = __riscv_vfirst_m_b32(bad, vl) < 0;
        for (int64_t r = first; widen && r < end; ++r) {
            widen = bf16_widen_safe(reinterpret_cast<const float *>(rhs_batch + r * src1->nb[1]), k);
        }
        // The F32 rows follow the packed weights in worker-local TCM.
        const bool unroll = widen && vl == channels && k % 4 == 0 && src1->nb[1] == (size_t) k * sizeof(float) &&
                            ctx.shared.data && scratch_stride + 4 * src1->nb[1] <= ctx.shared.size;
        int64_t token = first;
        if (unroll && k == 2048 && scratch_stride + 8 * src1->nb[1] <= ctx.shared.size) {
            for (; token + 8 <= end; token += 8) {
                const auto * rows = reinterpret_cast<const float *>(rhs_batch + token * src1->nb[1]);
                auto *       out  = reinterpret_cast<float *>(out_batch + token * dst->nb[1]);
                float * staged = packed + k * channels;
                rvv::memcpy1d(staged, rows, 8 * src1->nb[1]);
                mul_mat_bf16_8x32(k, packed, staged, out, dst->nb[1]);
            }
        }
        for (; token < end; token += 4) {
            const int nr = std::min<int64_t>(4, src1->ne[1] - token);
            const float * rows[4] = {};
            float * out[4] = {};
            for (int i = 0; i < nr; ++i) {
                rows[i] = (const float *) (rhs_batch + (token + i) * src1->nb[1]);
                out[i] = (float *) (out_batch + (token + i) * dst->nb[1]);
            }
            switch (nr) {
                case 4:
                    if (unroll) {
                        float * staged = packed + k * channels;
                        rvv::memcpy1d(staged, rows[0], 4 * src1->nb[1]);
                        mul_mat_bf16_4x32(k, packed, staged, out);
                    } else if (widen) {
                        mul_mat_bf16_blocked_dot<4, true>(k, vl, packed, rows, out);
                    } else {
                        mul_mat_bf16_blocked_dot<4>(k, vl, packed, rows, out);
                    }
                    break;
                case 3: mul_mat_bf16_blocked_dot<3>(k, vl, packed, rows, out); break;
                case 2: mul_mat_bf16_blocked_dot<2>(k, vl, packed, rows, out); break;
                case 1: mul_mat_bf16_blocked_dot<1>(k, vl, packed, rows, out); break;
            }
        }
    }
}
#endif

// Only a complete, lossless F32 repack publishes this tag.
static constexpr uint32_t f32_repack_tag_value = 0x53504531;
static constexpr size_t f32_repack_alignment = 128;

static uint8_t * f32_repack_tag(const ggml_tensor * tensor) {
    return static_cast<uint8_t *>(tensor->data) + ggml_nbytes(tensor);
}

static uint16_t * f32_repacked_data(const ggml_tensor * tensor) {
    const uintptr_t end = reinterpret_cast<uintptr_t>(f32_repack_tag(tensor)) + sizeof(uint32_t);
    return reinterpret_cast<uint16_t *>(GGML_PAD(end, f32_repack_alignment));
}

size_t repack_size_f32(const ggml_tensor * tensor) {
    // The tensor base is 64-byte aligned. The tag and padding take up to 128 bytes.
    const size_t raw = ggml_nbytes(tensor);
    return raw + f32_repack_alignment + raw / sizeof(float) * sizeof(uint16_t);
}

int repack_f32(ggml_tensor * tensor, const void * data, size_t size) {
    GGML_ASSERT(size == ggml_nbytes(tensor));
    std::memmove(tensor->data, data, size);
    auto * tag = f32_repack_tag(tensor);
    std::memset(tag, 0, sizeof(uint32_t));
    const auto * original = static_cast<const uint8_t *>(tensor->data);
    auto * packed = f32_repacked_data(tensor);
    for (size_t i = 0; i < size / sizeof(float); ++i) {
        uint32_t bits;
        std::memcpy(&bits, original + i * sizeof(float), sizeof(bits));
        if ((bits & 0xffffu) != 0 || (bits & 0x7f800000u) == 0x7f800000u) {
            return 0;
        }
        packed[i] = uint16_t(bits >> 16);
    }
    std::memcpy(tag, &f32_repack_tag_value, sizeof(f32_repack_tag_value));
    return 0;
}

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
static const uint16_t * f32_repacked_weights(const ggml_tensor * tensor) {
    uint32_t tag;
    std::memcpy(&tag, f32_repack_tag(tensor), sizeof(tag));
    return tag == f32_repack_tag_value ? f32_repacked_data(tensor) : nullptr;
}
#endif

static constexpr size_t bf16_block_cols = 128;

static uint16_t * bf16_repacked_data(const ggml_tensor * tensor) {
    const uintptr_t end = reinterpret_cast<uintptr_t>(tensor->data) + ggml_nbytes(tensor);
    return reinterpret_cast<uint16_t *>(GGML_PAD(end, 128));
}

size_t repack_size_bf16(const ggml_tensor * tensor) {
    // Keep the original weights and reserve padding for 128-byte alignment.
    return ggml_nbytes(tensor) * 2 + 127;
}

int repack_bf16(ggml_tensor * weight, const void * data, size_t size) {
    GGML_ASSERT(size == ggml_nbytes(weight));
    std::memmove(weight->data, data, size);
    const auto * original = static_cast<const uint16_t *>(weight->data);
    auto * packed = bf16_repacked_data(weight);
    const size_t k = weight->ne[0];
    for (size_t col = 0; col < (size_t) weight->ne[1]; col += bf16_block_cols) {
        for (size_t i = 0; i < k; ++i) {
            for (size_t lane = 0; lane < bf16_block_cols; ++lane) {
                packed[col*k + i*bf16_block_cols + lane] = original[(col + lane)*k + i];
            }
        }
    }
    return 0;
}

// RVV BF16 consumes F32 activations directly. Other dot types use the CPU conversion traits.
void forward_mul_mat(ggml::spacemit::context & ctx, ggml_tensor * dst, bool repacked_weights) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(ne0 == ne01 && ne1 == ne11 && ne2 == ne12 && ne3 == ne13);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type) && nb10 == ggml_type_size(src1->type));
    GGML_ASSERT(nb0 == sizeof(float) && nb0 <= nb1 && nb1 <= nb2 && nb2 <= nb3);

    const auto * traits = ggml_get_type_traits_cpu(src0->type);
    GGML_ASSERT(traits && traits->vec_dot);
    const bool bf16_f32 =
#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
        __riscv_vlenb() == 128 && src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 &&
        traits->vec_dot_type == GGML_TYPE_BF16 && traits->nrows == 1;
#else
        false;
#endif
    const ggml_type vec_dot_type = bf16_f32 ? GGML_TYPE_F32 : traits->vec_dot_type;
    const int64_t vec_dot_num_rows = traits->nrows;
    ggml_vec_dot_t vec_dot = traits->vec_dot;
#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    // These RVV paths read the original F32 rows, including strided batches.
    if (bf16_f32) {
        if (repacked_weights && ne11 == 1) {
            rvv::forward_mul_mat_bf16_rvv(ctx, dst, bf16_repacked_data(src0), bf16_block_cols);
            return;
        }
        if (ne11 >= 8) {
            forward_mul_mat_bf16_blocked(ctx, dst, repacked_weights ? bf16_repacked_data(src0) : nullptr,
                                         bf16_block_cols);
            return;
        }
        vec_dot = vec_dot_bf16_rvv_ordered;
    }
#endif

    const int ith = (int) ctx.ith;
    const int nth = (int) ctx.nth;
    const bool src1_cont = ggml_is_contiguous(src1);
    const size_t nbw0 = ggml_type_size(vec_dot_type);
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);
    const size_t nbw1 = row_size;
    const size_t nbw2 = nbw1 * ne11;
    const size_t nbw3 = nbw2 * ne12;
    const size_t needed = (src1->type == vec_dot_type) ? 0 : ne13 * nbw3;
    GGML_ASSERT(ctx.workspace_size >= needed);

    char * wdata = (char *) ctx.workspace;
    if (src1->type != vec_dot_type) {
        GGML_ASSERT(src1->type == GGML_TYPE_F32);
        const auto * dot_traits = ggml_get_type_traits_cpu(vec_dot_type);
        GGML_ASSERT(dot_traits && dot_traits->from_float);
        const ggml_from_float_t from_float = dot_traits->from_float;
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    const size_t bs = ggml_blck_size(vec_dot_type);
                    const int64_t start = (ith * (ne10 / bs)) / nth;
                    const int64_t end = ((ith + 1) * (ne10 / bs)) / nth;
                    from_float((const float *) ((const char *) src1->data + i13 * nb13 + i12 * nb12 +
                                                i11 * nb11 + start * bs * nb10),
                               (void *) (wdata + i13 * nbw3 + i12 * nbw2 + i11 * nbw1 + start * nbw0),
                               (end - start) * bs);
                }
            }
        }
    }
    if (!bf16_f32) {
        ctx.sync();
    }

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    if (repacked_weights && __riscv_vlenb() == 128 && src0->type == GGML_TYPE_F32 &&
        src1->type == GGML_TYPE_F32 && vec_dot_type == GGML_TYPE_F32 && vec_dot_num_rows == 1 && ne11 == 1) {
        if (const auto * packed = f32_repacked_weights(src0)) {
            rvv::forward_mul_mat_f32_rvv(ctx, dst, packed);
            return;
        }
    }
#endif

    const int64_t nr0 = ne0;
    const int64_t nr1 = ne1 * ne2 * ne3;
    int chunk_size = (nr0 == 1 || nr1 == 1) ? 64 : 16;
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        nchunk0 = nr0 > nr1 ? nth : 1;
        nchunk1 = nr0 > nr1 ? 1 : nth;
    }
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    for (int64_t current = ith; current < nchunk0 * nchunk1; current += nth) {
        const int64_t ith0 = current % nchunk0;
        const int64_t ith1 = current / nchunk0;
        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = std::min(ir0_start + dr0, nr0);
        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = std::min(ir1_start + dr1, nr1);
        if (ir0_start >= ir0_end || ir1_start >= ir1_end) continue;

        int64_t rows_per_dot = vec_dot_num_rows;
        if ((nr0 % 2) || (ne11 % 2) || ((ir0_end - ir0_start) % 2) || ((ir1_end - ir1_start) % 2)) {
            rows_per_dot = 1;
        }
        const int64_t blck0 = 16;
        const int64_t blck1 = 16;
        float tmp[32];
        const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;
        const int64_t r2 = ne12 / ne02;
        const int64_t r3 = ne13 / ne03;

        for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck1) {
            for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck0) {
                for (int64_t row = iir1; row < iir1 + blck1 && row < ir1_end; row += rows_per_dot) {
                    const int64_t i13 = row / (ne12 * ne1);
                    const int64_t i12 = (row - i13 * ne12 * ne1) / ne1;
                    const int64_t i11 = row - i13 * ne12 * ne1 - i12 * ne1;
                    const int64_t i03 = i13 / r3;
                    const int64_t i02 = i12 / r2;
                    const char * src0_row = (const char *) src0->data + i02 * nb02 + i03 * nb03;
                    const void * wbase = src1->type == vec_dot_type ? src1->data : wdata;
                    const char * src1_col = (const char *) wbase +
                        (src1_cont || src1->type != vec_dot_type
                             ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                             : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                    float * dst_col = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);
                    for (int64_t col = iir0; col < iir0 + blck0 && col < ir0_end; /* increment below */) {
#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
                        if (vec_dot == vec_dot_bf16_rvv_ordered && rows_per_dot == 1 &&
                            col + 1 < std::min(iir0 + blck0, ir0_end)) {
                            vec_dot_bf16_rvv_ordered_x2(ne00, &tmp[col - iir0], src0_row + col * nb01,
                                                       src0_row + (col + 1) * nb01, src1_col);
                            col += 2;
                            continue;
                        }
#endif
                        vec_dot(ne00, &tmp[col - iir0], rows_per_dot > 1 ? 16 : 0,
                                       src0_row + col * nb01, rows_per_dot > 1 ? nb01 : 0,
                                       src1_col, rows_per_dot > 1 ? src1_col_stride : 0, (int) rows_per_dot);
                        col += rows_per_dot;
                    }
                    for (int cn = 0; cn < rows_per_dot; ++cn) {
                        memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + cn * 16,
                               (std::min(iir0 + blck0, ir0_end) - iir0) * sizeof(float));
                    }
                }
            }
        }
    }
}

// Reference online-softmax FlashAttention fallback.  This mirrors the CPU
// implementation but uses the spert context and supports F16/F32 Q, K and V.
void forward_flash_attn_ext(ggml::spacemit::context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_ASSERT(dst->op_params[3] == GGML_PREC_UNDEFINED || dst->op_params[3] == GGML_PREC_F32);
    GGML_ASSERT((q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_F16) &&
                (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) &&
                (v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16));
    GGML_ASSERT(q->ne[0] == k->ne[0] && dst->ne[0] == v->ne[0]);

    const int64_t DK = k->ne[0], DV = v->ne[0], N = q->ne[1];
    const int64_t nr = q->ne[1] * q->ne[2] * q->ne[3];
    const int64_t dr = (nr + (int64_t) ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith, ir1 = std::min(ir0 + dr, nr);

    float scale = ggml_get_op_params_f32(dst, 0);
    float max_bias = ggml_get_op_params_f32(dst, 1);
    float logit_softcap = ggml_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) scale /= logit_softcap;

    const uint32_t n_head = (uint32_t) q->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2((double) n_head));
    const float m0 = powf(2.0f, -max_bias / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    const int64_t rk2 = q->ne[2] / k->ne[2], rk3 = q->ne[3] / k->ne[3];
    const int64_t rv2 = q->ne[2] / v->ne[2], rv3 = q->ne[3] / v->ne[3];

    const size_t qsz = ggml_type_size(q->type), ksz = ggml_type_size(k->type), vsz = ggml_type_size(v->type);
    const size_t qnb1 = q->nb[1], qnb2 = q->nb[2], qnb3 = q->nb[3];
    const size_t knb1 = k->nb[1], knb2 = k->nb[2], knb3 = k->nb[3];
    const size_t vnb1 = v->nb[1], vnb2 = v->nb[2], vnb3 = v->nb[3];
    const size_t dnb1 = dst->nb[1], dnb2 = dst->nb[2], dnb3 = dst->nb[3];
    GGML_ASSERT(q->nb[0] == qsz && k->nb[0] == ksz && v->nb[0] == vsz);

    // This is the CPU backend's one-chunk algorithm, using the type-specific
    // vec_dot and conversion routines.  The previous implementation did the
    // K/Q and V accumulation element-by-element, which made DK=256 models
    // (Gemma/Qwen3.5) fall back to a several-orders-slower path.
    const ggml_type k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    const ggml_from_float_t q_to_vec_dot = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    const ggml_vec_dot_t kq_vec_dot = ggml_get_type_traits_cpu(k->type)->vec_dot;
    const ggml_to_float_t v_to_float = ggml_get_type_traits(v->type)->to_float;
    GGML_ASSERT(q_to_vec_dot && kq_vec_dot);
    GGML_ASSERT(v->type == GGML_TYPE_F32 || v_to_float);

    const int64_t stride = DK + 2 * DV + ggml::spacemit::cache_line_size_f32;
    GGML_ASSERT(ctx.workspace_size >= (size_t) ctx.nth * stride * sizeof(float));

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iq3 = ir / (q->ne[2] * q->ne[1]);
        const int64_t iq2 = (ir - iq3 * q->ne[2] * q->ne[1]) / q->ne[1];
        const int64_t iq1 = ir - iq3 * q->ne[2] * q->ne[1] - iq2 * q->ne[1];
        const uint32_t h = (uint32_t) iq2;
        const float slope = max_bias > 0.0f ? (h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1)) : 1.0f;
        const int64_t ik2 = iq2 / rk2, ik3 = iq3 / rk3;
        const int64_t iv2 = iq2 / rv2, iv3 = iq3 / rv3;
        const char * qdata = (const char *) q->data + iq1 * qnb1 + iq2 * qnb2 + iq3 * qnb3;
        const ggml_fp16_t * mp = mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3]) : nullptr;
        // dst shape is [DV, n_heads, n_tokens, batch] (permute 0,2,1,3).
        float * out = (float *) ((char *) dst->data + iq2 * dnb1 + iq1 * dnb2 + iq3 * dnb3);
        float * VKQ32 = (float *) ctx.workspace + ctx.ith * stride;
        float * V32 = VKQ32 + DV;
        ggml_fp16_t * VKQ16 = (ggml_fp16_t *) (VKQ32 + DV);
        ggml_fp16_t * Q_q = (ggml_fp16_t *) (VKQ32 + 2 * DV);
        if (v->type == GGML_TYPE_F16) memset(VKQ16, 0, DV * sizeof(ggml_fp16_t));
        else memset(VKQ32, 0, DV * sizeof(float));
        GGML_ASSERT(q->type == GGML_TYPE_F32);
        q_to_vec_dot((const float *) qdata, Q_q, DK);
        float S = 0.0f, M = -INFINITY;
        for (int64_t ic = 0; ic < k->ne[1]; ++ic) {
            const float mv = mp ? slope * ggml_fp16_to_fp32(mp[ic]) : 0.0f;
            if (mv == -INFINITY) continue;
            const char * kd = (const char *) k->data + ic * knb1 + ik2 * knb2 + ik3 * knb3;
            const char * vd = (const char *) v->data + ic * vnb1 + iv2 * vnb2 + iv3 * vnb3;
            float dot = 0.0f;
            kq_vec_dot((int) DK, &dot, 0, kd, 0, Q_q, 0, 1);
            float s = dot * scale; if (logit_softcap != 0.0f) s = logit_softcap * tanhf(s); s += mv;
            const float Mold = M; float ms = 1.0f, vs = 1.0f;
            if (v->type == GGML_TYPE_F16) {
                if (s > M) { M = s; ms = expf(Mold - M); ggml_vec_scale_f16(DV, VKQ16, ms); }
                else vs = expf(s - M);
                ggml_vec_mad_f16(DV, VKQ16, (const ggml_fp16_t *) vd, vs);
            } else {
                if (s > M) { M = s; ms = expf(Mold - M); ggml_vec_scale_f32(DV, VKQ32, ms); }
                else vs = expf(s - M);
                if (v_to_float) { v_to_float(vd, V32, DV); ggml_vec_mad_f32(DV, VKQ32, V32, vs); }
                else ggml_vec_mad_f32(DV, VKQ32, (const float *) vd, vs);
            }
            S = S * ms + vs;
        }
        if (v->type == GGML_TYPE_F16) for (int64_t d = 0; d < DV; ++d) VKQ32[d] = ggml_fp16_to_fp32(VKQ16[d]);
        if (sinks) { const float ss = ((const float *) sinks->data)[h]; const float ms = ss > M ? expf(M - ss) : 1.0f; const float vs = ss > M ? 1.0f : expf(ss - M); if (ss > M) { M = ss; ggml_vec_scale_f32(DV, VKQ32, ms); } S = S * ms + vs; }
        const float inv = S == 0.0f ? 0.0f : 1.0f / S;
        ggml_vec_scale_f32(DV, VKQ32, inv);
        memcpy(out, VKQ32, DV * sizeof(float));
    }
    (void) N; (void) dnb3;
}

// ── SOLVE_TRI ─────────────────────────────────────────────────────────────────
// Forward substitution for lower-triangular A (the only variant ggml_solve_tri
// supports), batched over ne2/ne3, parallelised over rhs columns like ggml-cpu.
void forward_solve_tri_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];  // A, lower triangular [n, n, B1, B2]
    const ggml_tensor * src1 = op->src[1];  // B, right-hand side [k, n, B1, B2]

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);

    const int64_t k   = src1->ne[0];  // number of RHS columns
    const int64_t n   = src1->ne[1];  // A is n×n
    const int64_t ne2 = src0->ne[2];
    const int64_t nr  = ne2 * src0->ne[3] * k;  // batch2 x batch3 x column work units

    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    const float * A = (const float *) src0->data;
    const float * B = (const float *) src1->data;
    float       * X = (float *) op->data;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3  = ir / (ne2 * k);
        const int64_t i2  = (ir - i3 * ne2 * k) / k;
        const int64_t i01 = ir - i3 * ne2 * k - i2 * k;

        const float * A_batch = (const float *)((const char *) A + i2 * src0->nb[2] + i3 * src0->nb[3]);
        const float * B_batch = (const float *)((const char *) B + i2 * src1->nb[2] + i3 * src1->nb[3]);
        float       * X_batch = (float *)       ((char *) X + i2 * op->nb[2]    + i3 * op->nb[3]);

        for (int64_t i0 = 0; i0 < n; ++i0) {
            float sum = 0.0f;
            for (int64_t t = 0; t < i0; ++t) {
                sum += A_batch[i0 * n + t] * X_batch[t * k + i01];
            }
            const float diag = A_batch[i0 * n + i0];
            X_batch[i0 * k + i01] = (B_batch[i0 * k + i01] - sum) / diag;
        }
    }
}

// ── SSM CONV ──────────────────────────────────────────────────────────────────
// Ported from ggml_compute_forward_ssm_conv_f32, parallelised over d_inner rows.
void forward_ssm_conv_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0]; // conv_x  {d_conv-1+n_t, d_inner, n_seqs}
    const ggml_tensor * src1 = op->src[1]; // weight  {d_conv, d_inner}

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const int nc  = (int)src1->ne[0]; // d_conv
    const int ncs = (int)src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = (int)src0->ne[1]; // d_inner
    const int n_t = (int)op->ne[1];   // tokens per sequence
    const int n_s = (int)op->ne[2];   // number of sequences

    GGML_ASSERT(op->ne[0] == nr);

    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith;
    const int64_t ir1 = std::min((int64_t)nr, ir0 + dr);

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            const float * s = (const float *)((const char *)src0->data
                + ir0 * src0->nb[1] + i2 * src0->nb[0] + i3 * src0->nb[2]);
            const float * c = (const float *)((const char *)src1->data
                + ir0 * src1->nb[1]);
            float * x = (float *)((char *)op->data
                + ir0 * op->nb[0] + i2 * op->nb[1] + i3 * op->nb[2]);

            const int ir = (int)(ir1 - ir0);
            for (int i1 = 0; i1 < ir; ++i1) {
                float sumf = 0.0f;
                for (int i0 = 0; i0 < nc; ++i0) {
                    sumf += s[i0 + i1 * ncs] * c[i0 + i1 * nc];
                }
                x[i1] = sumf;
            }
        }
    }
}


#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
static bool top_k_threshold(const float * values, int32_t n, int32_t top_k, float * work, int32_t * out) {
    const float * src = values;
    int32_t remaining = n;
    int32_t want      = top_k;
    float threshold   = 0.0f;
    for (int step = 0;; ++step) {
        if (remaining <= 32 || step == 12) {
            std::nth_element(work, work + want - 1, work + remaining, [](float x, float y) { return x > y; });
            threshold = work[want - 1];
            break;
        }
        const float a = src[remaining / 4];
        const float b = src[remaining / 2];
        const float c = src[3 * remaining / 4];
        float pivot;
        if (want < remaining / 3) {
            pivot = std::max(std::max(a, b), c);
        } else if (want * 3 > remaining * 2) {
            pivot = std::min(std::min(a, b), c);
        } else {
            pivot = std::max(std::min(a, b), std::min(std::max(a, b), c));
        }
        int32_t greater = 0;
        for (int32_t i = 0; i < remaining;) {
            const size_t vl = __riscv_vsetvl_e32m4(remaining - i);
            const auto data = __riscv_vle32_v_f32m4(src + i, vl);
            if (step == 0 && __riscv_vfirst_m_b8(__riscv_vmfne_vv_f32m4_b8(data, data, vl), vl) >= 0) {
                return false;
            }
            greater += __riscv_vcpop_m_b8(__riscv_vmfgt_vf_f32m4_b8(data, pivot, vl), vl);
            i += vl;
        }
        const bool high = greater >= want;
        int32_t used = 0;
        for (int32_t i = 0; i < remaining;) {
            const size_t vl = __riscv_vsetvl_e32m4(remaining - i);
            const auto data = __riscv_vle32_v_f32m4(src + i, vl);
            const auto keep = high ? __riscv_vmfgt_vf_f32m4_b8(data, pivot, vl) :
                                     __riscv_vmflt_vf_f32m4_b8(data, pivot, vl);
            const auto selected = __riscv_vcompress_vm_f32m4(data, keep, vl);
            const size_t count = __riscv_vcpop_m_b8(keep, vl);
            __riscv_vse32_v_f32m4(work + used, selected, count);
            used += count;
            i += vl;
        }
        if (!high) {
            want -= remaining - used;
            if (want <= 0) {
                if (want < 0) {
                    return false;
                }
                threshold = pivot;
                break;
            }
        }
        remaining = used;
        src = work;
    }
    int32_t found = 0;
    for (int32_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m4(n - i);
        const auto data = __riscv_vle32_v_f32m4(values + i, vl);
        const auto keep = __riscv_vmfge_vf_f32m4_b8(data, threshold, vl);
        const auto ids = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), i, vl);
        const auto selected = __riscv_vcompress_vm_u32m4(ids, keep, vl);
        const size_t count = __riscv_vcpop_m_b8(keep, vl);
        if (count > (size_t) (top_k - found)) {
            return false;
        }
        __riscv_vse32_v_i32m4(out + found, __riscv_vreinterpret_v_u32m4_i32m4(selected), count);
        found += count;
        i += vl;
    }
    return found == top_k;
}
#endif

void forward_top_k_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const int64_t n = src->ne[0];
    const int64_t top_k = op->ne[0];
    const size_t stride = GGML_PAD(n * sizeof(int32_t), 64);
    GGML_ASSERT(ctx.workspace_size >= stride * ctx.nth);
    int32_t * indices = (int32_t *) ((char *) ctx.workspace + stride * ctx.ith);
    for (int64_t row = ctx.ith; row < ggml_nrows(src); row += ctx.nth) {
        const int64_t i1 = row % src->ne[1];
        const int64_t i2 = row / src->ne[1] % src->ne[2];
        const int64_t i3 = row / (src->ne[1] * src->ne[2]);
        const float * values = (const float *) ((const char *) src->data +
                i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
        int32_t * out = (int32_t *) ((char *) op->data +
                i1 * op->nb[1] + i2 * op->nb[2] + i3 * op->nb[3]);
#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
        if (top_k >= 128 && top_k < n && n <= INT32_MAX / 3 && ctx.shared.data &&
            (size_t) n <= ctx.shared.size / sizeof(float) &&
            top_k_threshold(values, n, top_k, static_cast<float *>(ctx.shared.data), out)) {
            continue;
        }
#endif
        for (int64_t j = 0; j < n; ++j) {
            indices[j] = j;
        }
        std::partial_sort(indices, indices + top_k, indices + n,
                [values](int32_t a, int32_t b) { return values[a] > values[b]; });
        std::copy(indices, indices + top_k, out);
        if (top_k > 1) {
            std::swap(out[0], out[1]);
        }
    }
}

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
static inline float indexer_dot_128(vfloat32m4_t q, vfloat32m4_t k, vfloat32m1_t zero) {
    const auto product = __riscv_vfmul_vv_f32m4(q, k, 128);
    const auto sum = __riscv_vfredusum_vs_f32m4_f32m1(product, zero, 128);
    return __riscv_vfmv_f_s_f32m1_f32(sum);
}

#if defined(RISCV64_SPACEMIT_IME2)
static void indexer_single_4x128(const char * q, size_t qs, const char * k, size_t ks,
                                const float * w, const ggml_fp16_t * mask, float * out, size_t steps) {
    asm volatile(
            "vsetvli         t0, zero, e32, m4, ta, ma  \n\t"
            "vmv.s.x         v31, zero                  \n\t"
            "fmv.w.x         ft11, zero                 \n\t"
            "vl4re32.v       v0, (%[q])                 \n\t"
            "add             %[q], %[q], %[qs]          \n\t"
            "flw             ft4, 0(%[w])               \n\t"
            "vl4re32.v       v4, (%[q])                 \n\t"
            "add             %[q], %[q], %[qs]          \n\t"
            "flw             ft5, 4(%[w])               \n\t"
            "vl4re32.v       v8, (%[q])                 \n\t"
            "add             %[q], %[q], %[qs]          \n\t"
            "flw             ft6, 8(%[w])               \n\t"
            "vl4re32.v       v12, (%[q])                \n\t"
            "add             %[q], %[q], %[qs]          \n\t"
            "flw             ft7, 12(%[w])              \n\t"
            "vl4re32.v       v16, (%[k])                \n\t"
            "add             %[k], %[k], %[ks]          \n\t"
            ".align          4                          \n\t"
            "1:                                         \n\t"
            "flh             ft9, 0(%[mask])            \n\t"
            "fcvt.s.h        ft9, ft9                   \n\t"
            "vfmul.vv        v20, v16, v0               \n\t"
            "vfmul.vv        v24, v16, v4               \n\t"
            "vfredusum.vs    v28, v20, v31              \n\t"
            "vfredusum.vs    v29, v24, v31              \n\t"
            "vfmul.vv        v20, v16, v8               \n\t"
            "vfmul.vv        v16, v16, v12              \n\t"
            "vfredusum.vs    v30, v20, v31              \n\t"
            "vfredusum.vs    v16, v16, v31              \n\t"
            "vfmv.f.s        ft0, v28                   \n\t"
            "vfmv.f.s        ft1, v29                   \n\t"
            "vfmv.f.s        ft2, v30                   \n\t"
            "vfmv.f.s        ft3, v16                   \n\t"
            "addi            %[steps], %[steps], -1     \n\t"
            "beqz            %[steps], 2f               \n\t"
            "vl4re32.v       v16, (%[k])                \n\t"
            "add             %[k], %[k], %[ks]          \n\t"
            "2:                                         \n\t"
            "fmax.s          ft0, ft0, ft11             \n\t"
            "fmax.s          ft1, ft1, ft11             \n\t"
            "fmax.s          ft2, ft2, ft11             \n\t"
            "fmax.s          ft3, ft3, ft11             \n\t"
            "fmadd.s         ft8, ft0, ft4, ft11        \n\t"
            "fmadd.s         ft8, ft1, ft5, ft8         \n\t"
            "fmadd.s         ft8, ft2, ft6, ft8         \n\t"
            "fmadd.s         ft8, ft3, ft7, ft8         \n\t"
            "fadd.s          ft8, ft8, ft9              \n\t"
            "fsw             ft8, 0(%[out])             \n\t"
            "addi            %[mask], %[mask], 2        \n\t"
            "addi            %[out], %[out], 4          \n\t"
            "bnez            %[steps], 1b               \n\t"
        : [q] "+&r"(q), [k] "+&r"(k), [out] "+&r"(out), [steps] "+&r"(steps), [mask] "+&r"(mask)
        : [qs] "r"(qs), [ks] "r"(ks), [w] "r"(w)
        : "memory", "t0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft11",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}
#endif

static void indexer_4x128(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * mask = op->src[3];
    const int64_t n_kv = k->ne[2];
    const int64_t n_tokens = q->ne[2];
#if defined(RISCV64_SPACEMIT_IME2)
    constexpr int lanes = 64;
    const bool batched = n_tokens >= 32 && n_kv % lanes == 0 && ctx.shared.data &&
                         ctx.shared.size >= lanes * 128 * sizeof(float);
    const bool single = n_tokens == 1 && q->ne[3] == 1 && n_kv >= ctx.nth;
    const int64_t block = single ? (n_kv + ctx.nth - 1) / ctx.nth : (batched ? lanes : 32);
#else
    constexpr int64_t block = 32;
#endif
    const int64_t blocks = (n_kv + block - 1) / block;
    const int64_t jobs = n_tokens * blocks * q->ne[3];
    const int64_t chunk = (jobs + ctx.nth - 1) / ctx.nth;
    const int64_t end = std::min(jobs, chunk * (ctx.ith + 1));
    for (int64_t job = chunk * ctx.ith; job < end; ++job) {
        const int64_t t = job % n_tokens;
        const int64_t s = job / (blocks * n_tokens);
        const int64_t first = (job / n_tokens % blocks) * block;
        const int64_t last = std::min(first + block, n_kv);
        const char * query = (const char *) q->data + t * q->nb[2] + s * q->nb[3];
        const char * keys = (const char *) k->data + s * k->nb[3];
        const float * weights = (const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]);
        const ggml_fp16_t * masks = (const ggml_fp16_t *) ((const char *) mask->data +
                t * mask->nb[1] + (s % mask->ne[3]) * mask->nb[3]);
        float * out = (float *) ((char *) op->data + t * op->nb[1] + s * op->nb[3]);
#if defined(RISCV64_SPACEMIT_IME2)
        if (single && last > first) {
            indexer_single_4x128(query, q->nb[1], keys + first * k->nb[2], k->nb[2],
                                 weights, masks + first, out + first, last - first);
            continue;
        }
        if (batched) {
            auto * tile = (float *) ctx.shared.data;
            if (t == 0 || job == chunk * ctx.ith) {
                const float * key = (const float *) (keys + first * k->nb[2]);
                for (int i = 0; i < 128; ++i) {
                    const auto col = __riscv_vlse32_v_f32m2(key + i, k->nb[2], lanes);
                    __riscv_vse32_v_f32m2(tile + i * lanes, col, lanes);
                }
            }
            auto score = __riscv_vfmv_v_f_f32m2(0.0f, lanes);
            for (int j = 0; j < 4; ++j) {
                const float * row = (const float *) (query + j * q->nb[1]);
                auto s0 = __riscv_vfmv_v_f_f32m2(0.0f, lanes);
                auto s1 = s0;
                auto s2 = s0;
                auto s3 = s0;
                for (int i = 0; i < 128; i += 4) {
                    const auto k0 = __riscv_vle32_v_f32m2(tile + (i + 0) * lanes, lanes);
                    const auto k1 = __riscv_vle32_v_f32m2(tile + (i + 1) * lanes, lanes);
                    const auto k2 = __riscv_vle32_v_f32m2(tile + (i + 2) * lanes, lanes);
                    const auto k3 = __riscv_vle32_v_f32m2(tile + (i + 3) * lanes, lanes);
                    s0 = __riscv_vfadd_vv_f32m2(s0, __riscv_vfmul_vf_f32m2(k0, row[i + 0], lanes), lanes);
                    s1 = __riscv_vfadd_vv_f32m2(s1, __riscv_vfmul_vf_f32m2(k1, row[i + 1], lanes), lanes);
                    s2 = __riscv_vfadd_vv_f32m2(s2, __riscv_vfmul_vf_f32m2(k2, row[i + 2], lanes), lanes);
                    s3 = __riscv_vfadd_vv_f32m2(s3, __riscv_vfmul_vf_f32m2(k3, row[i + 3], lanes), lanes);
                }
                const auto x = __riscv_vfadd_vv_f32m2(s0, s1, lanes);
                const auto y = __riscv_vfadd_vv_f32m2(s2, s3, lanes);
                const auto dot = __riscv_vfadd_vv_f32m2(x, y, lanes);
                score = __riscv_vfmacc_vf_f32m2(score, weights[j], __riscv_vfmax_vf_f32m2(dot, 0.0f, lanes), lanes);
            }
            const auto m = __riscv_vle16_v_f16m1((const _Float16 *) (masks + first), lanes);
            const auto bias = __riscv_vfwcvt_f_f_v_f32m2(m, lanes);
            __riscv_vse32_v_f32m2(out + first, __riscv_vfadd_vv_f32m2(score, bias, lanes), lanes);
            continue;
        }
#endif
        const auto q0 = __riscv_vle32_v_f32m4((const float *) (query + 0 * q->nb[1]), 128);
        const auto q1 = __riscv_vle32_v_f32m4((const float *) (query + 1 * q->nb[1]), 128);
        const auto q2 = __riscv_vle32_v_f32m4((const float *) (query + 2 * q->nb[1]), 128);
        const auto q3 = __riscv_vle32_v_f32m4((const float *) (query + 3 * q->nb[1]), 128);
        const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        for (int64_t ik = first; ik < last; ++ik) {
            const auto key = __riscv_vle32_v_f32m4((const float *) (keys + ik * k->nb[2]), 128);
            const float d0 = indexer_dot_128(q0, key, zero);
            const float d1 = indexer_dot_128(q1, key, zero);
            const float d2 = indexer_dot_128(q2, key, zero);
            const float d3 = indexer_dot_128(q3, key, zero);
            float score = 0.0f;
            score += std::fmax(d0, 0.0f) * weights[0];
            score += std::fmax(d1, 0.0f) * weights[1];
            score += std::fmax(d2, 0.0f) * weights[2];
            score += std::fmax(d3, 0.0f) * weights[3];
            out[ik] = score + GGML_CPU_FP16_TO_FP32(masks[ik]);
        }
    }
}
#endif

void forward_lightning_indexer_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * mask = op->src[3];
#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    if (q->ne[0] == 128 && q->ne[1] == 4 && __riscv_vlenb() == 128) {
        indexer_4x128(ctx, op);
        return;
    }
#endif
    const int64_t n_kv = k->ne[2];
    const int64_t n_tokens = q->ne[2];
    const int64_t jobs = n_kv * n_tokens * q->ne[3];
    const int64_t chunk = (jobs + ctx.nth - 1) / ctx.nth;
    const int64_t end = std::min(jobs, chunk * (ctx.ith + 1));
    for (int64_t job = chunk * ctx.ith; job < end; ++job) {
        const int64_t ik = job % n_kv;
        const int64_t t = job / n_kv % n_tokens;
        const int64_t s = job / (n_kv * n_tokens);
        const float * key = (const float *) ((const char *) k->data + ik * k->nb[2] + s * k->nb[3]);
        const float * weights = (const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]);
        const ggml_fp16_t * masks = (const ggml_fp16_t *) ((const char *) mask->data +
                t * mask->nb[1] + (s % mask->ne[3]) * mask->nb[3]);
        float score = 0.0f;
        for (int64_t h = 0; h < q->ne[1]; ++h) {
            const float * query = (const float *) ((const char *) q->data +
                    h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
            float qk;
            ggml_vec_dot_f32(q->ne[0], &qk, 0, query, 0, key, 0, 1);
            score += (qk > 0.0f ? qk : 0.0f) * weights[h];
        }
        float * out = (float *) ((char *) op->data + t * op->nb[1] + s * op->nb[3]);
        out[ik] = score + GGML_CPU_FP16_TO_FP32(masks[ik]);
    }
}

} // namespace spacemit_kernels::scalar
