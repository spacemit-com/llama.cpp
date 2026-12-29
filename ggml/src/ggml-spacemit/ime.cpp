#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP

#include "ime.h"

#include "common.h"
#include "ggml-backend-impl.h"
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ime_kernels.h"
#include "repack.h"
#include "rvv_kernels.h"
#include "scalar_kernels.h"
#include "spacemit-context.h"
#include "spacemit-env.h"
#include "spacemit-fused.h"
#include "spacemit-opnode.h"
#include "spine_mem_pool.h"
#include "vec.h"

#include "spe_kernels.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>  // for GGML_ASSERT
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <unordered_map>
#include <vector>
// The transpose kernel uses one shared batch stride and writes dense rows.
// Equal element counts alone do not guarantee either layout property.

static bool spacemit_cpy_is_fa_packed_q(const ggml_tensor * op);
static bool spacemit_cpy_is_fa_packed_k(const ggml_tensor * op);
static bool spacemit_cpy_is_fa_packed_v(const ggml_tensor * op);

static const ggml_tensor * spacemit_find_fa_packed_q(const ggml_tensor * q) {
    for (int depth = 0; q && depth < 8; ++depth) {
        if (spacemit_cpy_is_fa_packed_q(q)) {
            return q;
        }
        // After graph allocation, a view/permute alias may be represented with
        // op == GGML_OP_NONE while retaining the original producer in view_src.
        // Follow that alias before giving up, otherwise the packed-Q CPY is
        // invisible at FA dispatch time.
        // ggml flattens view_src to the backing root.  The producer is
        // therefore retained in src[0] of VIEW/PERMUTE, not necessarily in
        // view_src; follow the graph edge first and use view_src as fallback.
        switch (q->op) {
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_RESHAPE:
            case GGML_OP_TRANSPOSE:
                if (q->src[0] && q->src[0] != q) {
                    q = q->src[0];
                    continue;
                }
                break;
            default:
                break;
        }
        if (q->view_src && q->view_src != q) {
            q = q->view_src;
            continue;
        }
        return nullptr;
    }
    return nullptr;
}

static bool spacemit_cpy_is_fa_packed_q(const ggml_tensor * op) {
    return op && op->op == GGML_OP_CPY &&
           ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_PARAM) == GGML_SPACEMIT_FA_PACKED_Q_MAGIC;
}

static bool spacemit_cpy_is_fa_packed_k(const ggml_tensor * op) {
    return op && op->op == GGML_OP_CPY &&
           ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_PARAM) == GGML_SPACEMIT_FA_PACKED_K_MAGIC;
}

static bool spacemit_cpy_is_fa_packed_v(const ggml_tensor * op) {
    return op && op->op == GGML_OP_CPY &&
           ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_V_PARAM) == GGML_SPACEMIT_FA_PACKED_V_MAGIC;
}

static float spacemit_fa_q_param_f32(const ggml_tensor * op, int index) {
    float value;
    memcpy(&value, op->op_params + index, sizeof(value));
    return value;
}

static float spacemit_fa_k_param_f32(const ggml_tensor * op, int index) {
    float value;
    memcpy(&value, op->op_params + index, sizeof(value));
    return value;
}

static bool spacemit_fa_packed_kv_target(
        const ggml_tensor * op,
        ggml_fp16_t * dense,
        ggml_fp16_t ** packed,
        int64_t * packed_head_stride) {
    const ggml_tensor * src = op->src[0];
    GGML_ASSERT(src && packed && packed_head_stride);
    const int64_t depth = src->ne[0];
    const int64_t heads = src->ne[1];
    const int64_t tokens = src->ne[2];
    const int64_t padded_tokens = (tokens + 63) / 64 * 64;
    const bool has_cache = op->src[5] != nullptr;
    const bool has_view = op->src[6] != nullptr;
    GGML_ASSERT(has_cache == has_view);
    if (has_cache) {
        const ggml_tensor * view = op->src[6];
        GGML_ASSERT(view->type == GGML_TYPE_F16 && view->data);
        GGML_ASSERT(view->ne[0] == depth && view->ne[1] == tokens &&
                    view->ne[2] == heads);
        GGML_ASSERT((tokens & 63) == 0);
        GGML_ASSERT(view->nb[2] % sizeof(ggml_fp16_t) == 0);
        *packed = static_cast<ggml_fp16_t *>(view->data);
        *packed_head_stride = (int64_t) (view->nb[2] / sizeof(ggml_fp16_t));
    } else {
        *packed = dense + depth * heads * tokens;
        *packed_head_stride = padded_tokens * depth;
    }
    return has_cache;
}

#if defined(__riscv)
struct spacemit_fa_q_rot_plan {
    const int32_t * pos;
    const float * factors;
    int64_t tokens;
    int n_dims;
    int mode;
    int sections[4];
    int sect_dims;
    int sec_w;
    int sec_e;
    bool mrope_used;
    bool is_imrope;
    float theta_scale;
    float freq_scale;
    float ext_factor;
    float mscale;
    float corr_dims[2];
};

static spacemit_fa_q_rot_plan spacemit_make_fa_q_rot_plan(
        const int32_t * pos,
        const float * factors,
        int64_t tokens,
        int n_dims,
        int mode,
        int n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        const int sections[4]) {
    spacemit_fa_q_rot_plan p{};
    p.pos = pos;
    p.factors = factors;
    p.tokens = tokens;
    p.n_dims = n_dims;
    p.mode = mode;
    memcpy(p.sections, sections, sizeof(p.sections));
    p.mrope_used = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    p.is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    p.sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    p.sec_w = sections[0] + sections[1];
    p.sec_e = p.sec_w + sections[2];
    p.theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    p.freq_scale = freq_scale;
    p.ext_factor = ext_factor;
    p.mscale = attn_factor;
    p.corr_dims[0] = 0.0f;
    p.corr_dims[1] = 0.0f;
    if (ext_factor != 0.0f && n_dims > 0) {
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast,
                                 beta_slow, true, p.corr_dims);
        p.mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    return p;
}

static void spacemit_prepare_fa_q_rot_token(
        const spacemit_fa_q_rot_plan & p,
        int64_t token,
        float * row_rot) {
    if (p.n_dims <= 0) {
        return;
    }
    const int64_t tokens = p.tokens;
    float theta = p.mrope_used ? 0.0f : (float) p.pos[token];
    float theta_t = p.mrope_used ? (float) p.pos[token] : 0.0f;
    float theta_h = p.mrope_used ? (float) p.pos[token + tokens] : 0.0f;
    float theta_w = p.mrope_used ? (float) p.pos[token + tokens * 2] : 0.0f;
    float theta_e = p.mrope_used ? (float) p.pos[token + tokens * 3] : 0.0f;

    for (int i0 = 0; i0 < p.n_dims; i0 += 2) {
        const float ff = p.factors ? p.factors[i0 / 2] : 1.0f;
        float selected = theta;
        if (p.mrope_used) {
            const int sector = p.sect_dims > 0 ? (i0 / 2) % p.sect_dims : 0;
            if (p.is_imrope) {
                if      (sector % 3 == 0 && sector < 3 * p.sections[0]) selected = theta_t;
                else if (sector % 3 == 1 && sector < 3 * p.sections[1]) selected = theta_h;
                else if (sector % 3 == 2 && sector < 3 * p.sections[2]) selected = theta_w;
                else                                                    selected = theta_e;
            } else {
                if      (sector < p.sections[0]) selected = theta_t;
                else if (sector < p.sec_w)       selected = theta_h;
                else if (sector < p.sec_e)       selected = theta_w;
                else                             selected = theta_e;
            }
        }
        const float theta_extrap = selected / ff;
        const float theta_interp = p.freq_scale * theta_extrap;
        float t = theta_interp;
        if (p.ext_factor != 0.0f) {
            const float y = ((i0 / 2) - p.corr_dims[0]) /
                fmaxf(0.001f, p.corr_dims[1] - p.corr_dims[0]);
            const float ramp_mix =
                (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * p.ext_factor;
            t = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        }
        // Keep cosine and sine halves contiguous for unit-stride RVV loads.
        const int64_t pair = i0 / 2;
        row_rot[pair] = cosf(t) * p.mscale;
        row_rot[p.n_dims / 2 + pair] = sinf(t) * p.mscale;

        if (!p.mrope_used) {
            theta *= p.theta_scale;
        } else {
            theta_t *= p.theta_scale;
            theta_h *= p.theta_scale;
            theta_w *= p.theta_scale;
            theta_e *= p.theta_scale;
        }
    }
}

static void forward_cpy_f32_to_fa_packed_k_rvv(
        const spacemit_fa_q_rot_plan & plan,
        const float * src,
        const float * norm,
        ggml_fp16_t * dense,
        ggml_fp16_t * packed,
        int64_t packed_head_stride,
        int64_t depth,
        int64_t heads,
        int64_t tokens,
        int64_t src_nb1,
        int64_t src_nb2,
        float eps,
        bool produce_packed,
        int64_t ith,
        int64_t nth);

static void forward_cpy_f32_to_fa_packed_v_rvv(
        const float * src,
        ggml_fp16_t * dense,
        ggml_fp16_t * packed,
        int64_t packed_head_stride,
        int64_t depth,
        int64_t heads,
        int64_t tokens,
        int64_t src_nb1,
        int64_t src_nb2,
        bool produce_packed,
        int64_t ith,
        int64_t nth);

static void forward_cpy_f32_to_fa_packed_q_rvv(
        const spacemit_fa_q_rot_plan & plan,
        const float * src,
        const float * norm,
        ggml_fp16_t * dense,
        ggml_fp16_t * packed,
        int64_t depth,
        int64_t heads,
        int64_t tokens,
        int64_t src_nb1,
        int64_t src_nb2,
        float packed_scale,
        float eps,
        int64_t ith,
        int64_t nth);
#endif

static void forward_cpy_f32_to_fa_packed_q_scalar(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * norm = op->src[2];
    const ggml_tensor * pos_tensor = op->src[3];
    const ggml_tensor * factors_tensor = op->src[4];
    GGML_ASSERT(src && pos_tensor && src->type == GGML_TYPE_F32 &&
                (!norm || norm->type == GGML_TYPE_F32) && pos_tensor->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16);
    GGML_ASSERT(src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] &&
                src->ne[2] == op->ne[2] && src->ne[3] == 1);
    GGML_ASSERT(src->nb[0] == sizeof(float) && op->nb[0] == sizeof(ggml_fp16_t));

    const int64_t depth = src->ne[0];
    const int64_t heads = src->ne[1];
    const int64_t tokens = src->ne[2];
    GGML_ASSERT(depth % 8 == 0 && (!norm || norm->ne[0] >= depth));
    const int64_t padded_tokens = (tokens + 15) / 16 * 16;
    ggml_fp16_t * dense = static_cast<ggml_fp16_t *>(op->data);
    ggml_fp16_t * packed = dense + depth * heads * tokens;
    const int64_t rows = heads * tokens;

    const float packed_scale = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_SCALE_PARAM);
    const float eps = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_EPS_PARAM);
    const int n_dims = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_N_DIMS_PARAM);
    const int mode = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_MODE_PARAM);
    const int n_ctx_orig = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_N_CTX_ORIG_PARAM);
    const float freq_base = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_FREQ_BASE_PARAM);
    const float freq_scale = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_FREQ_SCALE_PARAM);
    const float ext_factor = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_EXT_FACTOR_PARAM);
    const float attn_factor = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_ATTN_FACTOR_PARAM);
    const float beta_fast = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_BETA_FAST_PARAM);
    const float beta_slow = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_BETA_SLOW_PARAM);
    int sections[4];
    memcpy(sections, op->op_params + GGML_SPACEMIT_FA_PACKED_Q_SECTIONS_PARAM, sizeof(sections));

    const int32_t * pos = static_cast<const int32_t *>(pos_tensor->data);
    const float * factors = factors_tensor ? static_cast<const float *>(factors_tensor->data) : nullptr;
    const bool mrope_used = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w = sections[0] + sections[1];
    const int sec_e = sec_w + sections[2];
    const float theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    float corr_dims[2] = { 0.0f, 0.0f };
    float mscale = attn_factor;
    if (ext_factor != 0.0f && n_dims > 0) {
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, true, corr_dims);
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    std::vector<float> row((size_t) depth);

    for (int64_t r = ctx.ith; r < rows; r += ctx.nth) {
        const int64_t head = r % heads;
        const int64_t token = r / heads;
        const float * x = reinterpret_cast<const float *>(
            static_cast<const char *>(src->data) + head * src->nb[1] + token * src->nb[2]);
        if (norm) {
            float sum = 0.0f;
            for (int64_t d = 0; d < depth; ++d) {
                sum += x[d] * x[d];
            }
            const float inv_rms = 1.0f / sqrtf(sum / depth + eps);
            const float * w = static_cast<const float *>(norm->data);
            for (int64_t d = 0; d < depth; ++d) {
                row[d] = x[d] * inv_rms * w[d];
            }
        } else {
            for (int64_t d = 0; d < depth; ++d) {
                row[d] = x[d];
            }
        }

        if (n_dims > 0) {
            const int64_t pbase = token;
            float theta = mrope_used ? 0.0f : (float) pos[pbase];
            float theta_t = mrope_used ? (float) pos[pbase] : 0.0f;
            float theta_h = mrope_used ? (float) pos[pbase + tokens] : 0.0f;
            float theta_w = mrope_used ? (float) pos[pbase + tokens * 2] : 0.0f;
            float theta_e = mrope_used ? (float) pos[pbase + tokens * 3] : 0.0f;
            for (int i0 = 0; i0 < n_dims; i0 += 2) {
                const float ff = factors ? factors[i0 / 2] : 1.0f;
                float selected = theta;
                if (mrope_used) {
                    const int sector = sect_dims > 0 ? (i0 / 2) % sect_dims : 0;
                    if (is_imrope) {
                        if      (sector % 3 == 0 && sector < 3 * sections[0]) selected = theta_t;
                        else if (sector % 3 == 1 && sector < 3 * sections[1]) selected = theta_h;
                        else if (sector % 3 == 2 && sector < 3 * sections[2]) selected = theta_w;
                        else                                                    selected = theta_e;
                    } else {
                        if      (sector < sections[0]) selected = theta_t;
                        else if (sector < sec_w)        selected = theta_h;
                        else if (sector < sec_e)        selected = theta_w;
                        else                            selected = theta_e;
                    }
                }
                const float theta_extrap = selected / ff;
                const float theta_interp = freq_scale * theta_extrap;
                float t = theta_interp;
                if (ext_factor != 0.0f) {
                    const float y = ((i0 / 2) - corr_dims[0]) / fmaxf(0.001f, corr_dims[1] - corr_dims[0]);
                    const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
                    t = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                }
                const float c = cosf(t) * mscale;
                const float ss = sinf(t) * mscale;
                // Qwen3 uses NEOX RoPE: pair the first and second
                // halves of the rotated dimensions, not adjacent values.
                const int i0_pair = mode == GGML_ROPE_TYPE_NORMAL ? i0 : i0 / 2;
                const int i1_pair = mode == GGML_ROPE_TYPE_NORMAL ? i0 + 1 : i0_pair + n_dims / 2;
                const float x0 = row[i0_pair];
                const float x1 = row[i1_pair];
                row[i0_pair] = x0 * c - x1 * ss;
                row[i1_pair] = x0 * ss + x1 * c;
                if (!mrope_used) theta *= theta_scale;
                else { theta_t *= theta_scale; theta_h *= theta_scale; theta_w *= theta_scale; theta_e *= theta_scale; }
            }
        }

        _Float16 * dense_row = reinterpret_cast<_Float16 *>(
            static_cast<char *>(op->data) + head * op->nb[1] + token * op->nb[2]);
        _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) + head * padded_tokens * depth +
                                (token / 16) * 16 * depth + (token % 16) * 8;
        for (int64_t d = 0; d < depth; ++d) {
            dense_row[d] = (_Float16) row[d];
            packed_row[(d / 8) * 16 * 8 + d % 8] = (_Float16) (row[d] * packed_scale);
        }
    }
}


static void forward_cpy_f32_to_fa_packed_k_scalar(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * norm = op->src[2];
    const ggml_tensor * pos_tensor = op->src[3];
    const ggml_tensor * factors_tensor = op->src[4];
    GGML_ASSERT(src && pos_tensor && src->type == GGML_TYPE_F32 &&
                (!norm || norm->type == GGML_TYPE_F32) && pos_tensor->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16);
    GGML_ASSERT(src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] &&
                src->ne[2] == op->ne[2] && src->ne[3] == 1);
    GGML_ASSERT(src->nb[0] == sizeof(float) && op->nb[0] == sizeof(ggml_fp16_t));

    const int64_t depth = src->ne[0];
    const int64_t heads = src->ne[1];
    const int64_t tokens = src->ne[2];
    GGML_ASSERT(depth % 8 == 0 && (!norm || norm->ne[0] >= depth));
    const int64_t padded_tokens = (tokens + 63) / 64 * 64;
    const bool produce_packed = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_PACKED_PARAM) != 0;
    ggml_fp16_t * dense = static_cast<ggml_fp16_t *>(op->data);
    ggml_fp16_t * packed = nullptr;
    int64_t packed_head_stride = 0;
    const bool persistent_packed = spacemit_fa_packed_kv_target(
        op, dense, &packed, &packed_head_stride);
    const int64_t rows = heads * tokens;

    const float eps = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_EPS_PARAM);
    const int n_dims = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_N_DIMS_PARAM);
    const int mode = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_MODE_PARAM);
    const int n_ctx_orig = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_N_CTX_ORIG_PARAM);
    const float freq_base = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_FREQ_BASE_PARAM);
    const float freq_scale = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_FREQ_SCALE_PARAM);
    const float ext_factor = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_EXT_FACTOR_PARAM);
    const float attn_factor = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_ATTN_FACTOR_PARAM);
    const float beta_fast = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_BETA_FAST_PARAM);
    const float beta_slow = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_BETA_SLOW_PARAM);
    int sections[4];
    memcpy(sections, op->op_params + GGML_SPACEMIT_FA_PACKED_K_SECTIONS_PARAM, sizeof(sections));

    const int32_t * pos = static_cast<const int32_t *>(pos_tensor->data);
    const float * factors = factors_tensor ? static_cast<const float *>(factors_tensor->data) : nullptr;
    const bool mrope_used = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w = sections[0] + sections[1];
    const int sec_e = sec_w + sections[2];
    const float theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    float corr_dims[2] = { 0.0f, 0.0f };
    float mscale = attn_factor;
    if (ext_factor != 0.0f && n_dims > 0) {
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, true, corr_dims);
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    std::vector<float> row((size_t) depth);

    for (int64_t r = ctx.ith; r < rows; r += ctx.nth) {
        const int64_t head = r % heads;
        const int64_t token = r / heads;
        const float * x = reinterpret_cast<const float *>(
            static_cast<const char *>(src->data) + head * src->nb[1] + token * src->nb[2]);
        if (norm) {
            float sum = 0.0f;
            for (int64_t d = 0; d < depth; ++d) sum += x[d] * x[d];
            const float inv_rms = 1.0f / sqrtf(sum / depth + eps);
            const float * w = static_cast<const float *>(norm->data);
            for (int64_t d = 0; d < depth; ++d) row[d] = x[d] * inv_rms * w[d];
        } else {
            for (int64_t d = 0; d < depth; ++d) row[d] = x[d];
        }

        if (n_dims > 0) {
            const int64_t pbase = token;
            float theta = mrope_used ? 0.0f : (float) pos[pbase];
            float theta_t = mrope_used ? (float) pos[pbase] : 0.0f;
            float theta_h = mrope_used ? (float) pos[pbase + tokens] : 0.0f;
            float theta_w = mrope_used ? (float) pos[pbase + tokens * 2] : 0.0f;
            float theta_e = mrope_used ? (float) pos[pbase + tokens * 3] : 0.0f;
            for (int i0 = 0; i0 < n_dims; i0 += 2) {
                const float ff = factors ? factors[i0 / 2] : 1.0f;
                float selected = theta;
                if (mrope_used) {
                    const int sector = sect_dims > 0 ? (i0 / 2) % sect_dims : 0;
                    if (is_imrope) {
                        if      (sector % 3 == 0 && sector < 3 * sections[0]) selected = theta_t;
                        else if (sector % 3 == 1 && sector < 3 * sections[1]) selected = theta_h;
                        else if (sector % 3 == 2 && sector < 3 * sections[2]) selected = theta_w;
                        else                                                    selected = theta_e;
                    } else {
                        if      (sector < sections[0]) selected = theta_t;
                        else if (sector < sec_w)        selected = theta_h;
                        else if (sector < sec_e)        selected = theta_w;
                        else                            selected = theta_e;
                    }
                }
                const float theta_extrap = selected / ff;
                const float theta_interp = freq_scale * theta_extrap;
                float t = theta_interp;
                if (ext_factor != 0.0f) {
                    const float y = ((i0 / 2) - corr_dims[0]) / fmaxf(0.001f, corr_dims[1] - corr_dims[0]);
                    const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
                    t = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                }
                const float c = cosf(t) * mscale;
                const float ss = sinf(t) * mscale;
                const int i0_pair = mode == GGML_ROPE_TYPE_NORMAL ? i0 : i0 / 2;
                const int i1_pair = mode == GGML_ROPE_TYPE_NORMAL ? i0 + 1 : i0_pair + n_dims / 2;
                const float x0 = row[i0_pair];
                const float x1 = row[i1_pair];
                row[i0_pair] = x0 * c - x1 * ss;
                row[i1_pair] = x0 * ss + x1 * c;
                if (!mrope_used) theta *= theta_scale;
                else { theta_t *= theta_scale; theta_h *= theta_scale; theta_w *= theta_scale; theta_e *= theta_scale; }
            }
        }

        _Float16 * dense_row = reinterpret_cast<_Float16 *>(
            static_cast<char *>(op->data) + head * op->nb[1] + token * op->nb[2]);
        if (produce_packed) {
            const int64_t tile_token = token % 64;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) + head * packed_head_stride +
                                    (token / 64) * 64 * depth +
                                    (tile_token / 32) * 32 * depth +
                                    (tile_token % 32) * 8;
            for (int64_t d = 0; d < depth; ++d) {
                const _Float16 h = (_Float16) row[d];
                dense_row[d] = h;
                packed_row[(d / 8) * 32 * 8 + d % 8] = h;
            }
        } else {
            for (int64_t d = 0; d < depth; ++d) {
                dense_row[d] = (_Float16) row[d];
            }
        }
    }

    const int64_t pad_tokens = padded_tokens - tokens;
    if (produce_packed && pad_tokens > 0 && !persistent_packed) {
        const int64_t pad_rows = heads * pad_tokens;
        for (int64_t pr = ctx.ith; pr < pad_rows; pr += ctx.nth) {
            const int64_t head = pr / pad_tokens;
            const int64_t token = tokens + pr % pad_tokens;
            const int64_t tile_token = token % 64;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) + head * packed_head_stride +
                                    (token / 64) * 64 * depth +
                                    (tile_token / 32) * 32 * depth +
                                    (tile_token % 32) * 8;
            for (int64_t d = 0; d < depth; d += 8) {
                _Float16 * p = packed_row + (d / 8) * 32 * 8;
                for (int i = 0; i < 8; ++i) p[i] = 0;
            }
        }
    }
}

static void forward_cpy_f32_to_fa_packed_v_scalar(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16);
    GGML_ASSERT(src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] &&
                src->ne[2] == op->ne[2] && src->ne[3] == 1);
    GGML_ASSERT(src->nb[0] == sizeof(float) && op->nb[0] == sizeof(ggml_fp16_t));
    const int64_t depth = src->ne[0];
    const int64_t heads = src->ne[1];
    const int64_t tokens = src->ne[2];
    GGML_ASSERT(depth % 32 == 0);
    const int64_t padded_tokens = (tokens + 63) / 64 * 64;
    const bool produce_packed = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_V_PACKED_PARAM) != 0;
    _Float16 * dense = static_cast<_Float16 *>(op->data);
    ggml_fp16_t * packed = nullptr;
    int64_t packed_head_stride = 0;
    const bool persistent_packed = spacemit_fa_packed_kv_target(
        op, reinterpret_cast<ggml_fp16_t *>(dense), &packed, &packed_head_stride);
    const int64_t rows = heads * tokens;
    for (int64_t r = ctx.ith; r < rows; r += ctx.nth) {
        const int64_t head = r % heads;
        const int64_t token = r / heads;
        const float * x = reinterpret_cast<const float *>(
            static_cast<const char *>(src->data) + head * src->nb[1] + token * src->nb[2]);
        _Float16 * dense_row = reinterpret_cast<_Float16 *>(
            static_cast<char *>(op->data) + head * op->nb[1] + token * op->nb[2]);
        if (produce_packed) {
            const int64_t tile_token = token % 64;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) +
                                    head * packed_head_stride +
                                    (token / 64) * 64 * depth;
            for (int64_t d = 0; d < depth; ++d) {
                const _Float16 h = (_Float16) x[d];
                dense_row[d] = h;
                const int64_t block = d / 32;
                const int64_t lane = d % 32;
                packed_row[block * 64 * 32 + (tile_token / 8) * 8 * 32 + lane * 8 + (tile_token % 8)] = h;
            }
        } else {
            for (int64_t d = 0; d < depth; ++d) {
                dense_row[d] = (_Float16) x[d];
            }
        }
    }
    const int64_t pad_tokens = padded_tokens - tokens;
    if (produce_packed && pad_tokens > 0 && !persistent_packed) {
        const int64_t pad_rows = heads * pad_tokens;
        for (int64_t pr = ctx.ith; pr < pad_rows; pr += ctx.nth) {
            const int64_t head = pr / pad_tokens;
            const int64_t token = tokens + pr % pad_tokens;
            const int64_t tile_token = token % 64;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) +
                                    head * packed_head_stride +
                                    (token / 64) * 64 * depth;
            for (int64_t d = 0; d < depth; d += 32) {
                const int64_t block = d / 32;
                for (int64_t lane = 0; lane < 32; ++lane) {
                    packed_row[block * 64 * 32 + (tile_token / 8) * 8 * 32 +
                               lane * 8 + (tile_token % 8)] = 0;
                }
            }
        }
    }
}

static void forward_cpy_f32_to_fa_packed_q(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * norm = op->src[2];
    const ggml_tensor * pos_tensor = op->src[3];
    const ggml_tensor * factors_tensor = op->src[4];
    const int64_t depth = src ? src->ne[0] : 0;
    const int64_t heads = src ? src->ne[1] : 0;
    const int64_t tokens = src ? src->ne[2] : 0;
    const int n_dims = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_N_DIMS_PARAM);
    const int mode = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_MODE_PARAM);

    const bool fast_layout = src && pos_tensor &&
        src->type == GGML_TYPE_F32 && (!norm || norm->type == GGML_TYPE_F32) &&
        pos_tensor->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16 &&
        depth > 0 && depth <= 512 && depth % 8 == 0 && heads > 0 && tokens > 0 &&
        src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] &&
        src->ne[2] == op->ne[2] && src->ne[3] == 1 && op->ne[3] == 1 &&
        (!norm || norm->ne[0] >= depth) &&
        n_dims >= 0 && n_dims <= depth && (n_dims & 1) == 0 &&
        src->nb[0] == sizeof(float) && (!norm || norm->nb[0] == sizeof(float)) &&
        pos_tensor->nb[0] == sizeof(int32_t) &&
        op->nb[0] == sizeof(ggml_fp16_t) &&
        op->nb[1] == (size_t) depth * sizeof(ggml_fp16_t) &&
        op->nb[2] == (size_t) heads * depth * sizeof(ggml_fp16_t) &&
        (!factors_tensor || (factors_tensor->type == GGML_TYPE_F32 && factors_tensor->nb[0] == sizeof(float)));

    if (!fast_layout) {
        forward_cpy_f32_to_fa_packed_q_scalar(ctx, op);
        return;
    }

    const float packed_scale = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_SCALE_PARAM);
    const float eps = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_EPS_PARAM);
    const int n_ctx_orig = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_Q_N_CTX_ORIG_PARAM);
    const float freq_base = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_FREQ_BASE_PARAM);
    const float freq_scale = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_FREQ_SCALE_PARAM);
    const float ext_factor = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_EXT_FACTOR_PARAM);
    const float attn_factor = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_ATTN_FACTOR_PARAM);
    const float beta_fast = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_BETA_FAST_PARAM);
    const float beta_slow = spacemit_fa_q_param_f32(op, GGML_SPACEMIT_FA_PACKED_Q_BETA_SLOW_PARAM);
    int sections[4];
    memcpy(sections, op->op_params + GGML_SPACEMIT_FA_PACKED_Q_SECTIONS_PARAM, sizeof(sections));

#if defined(__riscv)
    const spacemit_fa_q_rot_plan plan = spacemit_make_fa_q_rot_plan(
        static_cast<const int32_t *>(pos_tensor->data),
        factors_tensor ? static_cast<const float *>(factors_tensor->data) : nullptr,
        tokens, n_dims, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, sections);

    const int64_t rows = heads * tokens;
    ggml_fp16_t * dense = static_cast<ggml_fp16_t *>(op->data);
    ggml_fp16_t * packed = dense + depth * rows;
    forward_cpy_f32_to_fa_packed_q_rvv(
        plan,
        static_cast<const float *>(src->data),
        norm ? static_cast<const float *>(norm->data) : nullptr,
        dense, packed, depth, heads, tokens,
        static_cast<int64_t>(src->nb[1]),
        static_cast<int64_t>(src->nb[2]),
        packed_scale, eps,
        static_cast<int64_t>(ctx.ith),
        static_cast<int64_t>(ctx.nth));
#else
    forward_cpy_f32_to_fa_packed_q_scalar(ctx, op);
#endif
}

static void forward_cpy_f32_to_fa_packed_k(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * norm = op->src[2];
    const ggml_tensor * pos_tensor = op->src[3];
    const ggml_tensor * factors_tensor = op->src[4];
    const int64_t depth = src ? src->ne[0] : 0;
    const int64_t heads = src ? src->ne[1] : 0;
    const int64_t tokens = src ? src->ne[2] : 0;
    const bool produce_packed = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_PACKED_PARAM) != 0;
    const int n_dims = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_N_DIMS_PARAM);

    const bool fast_layout = src && pos_tensor &&
        src->type == GGML_TYPE_F32 && (!norm || norm->type == GGML_TYPE_F32) &&
        pos_tensor->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F16 &&
        depth > 0 && depth <= 512 && depth % 8 == 0 && heads > 0 && tokens > 0 &&
        src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] &&
        src->ne[2] == op->ne[2] && src->ne[3] == 1 && op->ne[3] == 1 &&
        (!norm || norm->ne[0] >= depth) &&
        n_dims >= 0 && n_dims <= depth && (n_dims & 1) == 0 &&
        src->nb[0] == sizeof(float) && (!norm || norm->nb[0] == sizeof(float)) &&
        pos_tensor->nb[0] == sizeof(int32_t) &&
        op->nb[0] == sizeof(ggml_fp16_t) &&
        op->nb[1] == (size_t) depth * sizeof(ggml_fp16_t) &&
        op->nb[2] == (size_t) heads * depth * sizeof(ggml_fp16_t) &&
        (!factors_tensor || (factors_tensor->type == GGML_TYPE_F32 && factors_tensor->nb[0] == sizeof(float)));

    if (!fast_layout) {
        forward_cpy_f32_to_fa_packed_k_scalar(ctx, op);
        return;
    }

    const float eps = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_EPS_PARAM);
    const int mode = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_MODE_PARAM);
    const int n_ctx_orig = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_K_N_CTX_ORIG_PARAM);
    const float freq_base = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_FREQ_BASE_PARAM);
    const float freq_scale = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_FREQ_SCALE_PARAM);
    const float ext_factor = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_EXT_FACTOR_PARAM);
    const float attn_factor = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_ATTN_FACTOR_PARAM);
    const float beta_fast = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_BETA_FAST_PARAM);
    const float beta_slow = spacemit_fa_k_param_f32(op, GGML_SPACEMIT_FA_PACKED_K_BETA_SLOW_PARAM);
    int sections[4];
    memcpy(sections, op->op_params + GGML_SPACEMIT_FA_PACKED_K_SECTIONS_PARAM, sizeof(sections));

#if defined(__riscv)
    const spacemit_fa_q_rot_plan plan = spacemit_make_fa_q_rot_plan(
        static_cast<const int32_t *>(pos_tensor->data),
        factors_tensor ? static_cast<const float *>(factors_tensor->data) : nullptr,
        tokens, n_dims, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, sections);

    ggml_fp16_t * dense = static_cast<ggml_fp16_t *>(op->data);
    ggml_fp16_t * packed = nullptr;
    int64_t packed_head_stride = 0;
    spacemit_fa_packed_kv_target(op, dense, &packed, &packed_head_stride);
    forward_cpy_f32_to_fa_packed_k_rvv(
        plan,
        static_cast<const float *>(src->data),
        norm ? static_cast<const float *>(norm->data) : nullptr,
        dense, packed, packed_head_stride, depth, heads, tokens,
        static_cast<int64_t>(src->nb[1]),
        static_cast<int64_t>(src->nb[2]),
        eps,
        produce_packed,
        static_cast<int64_t>(ctx.ith),
        static_cast<int64_t>(ctx.nth));
#else
    forward_cpy_f32_to_fa_packed_k_scalar(ctx, op);
#endif
}

static void forward_cpy_f32_to_fa_packed_v(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const int64_t depth = src ? src->ne[0] : 0;
    const int64_t heads = src ? src->ne[1] : 0;
    const int64_t tokens = src ? src->ne[2] : 0;
    const bool produce_packed = ggml_get_op_params_i32(op, GGML_SPACEMIT_FA_PACKED_V_PACKED_PARAM) != 0;
    const bool fast_layout = src &&
        src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16 &&
        depth > 0 && depth <= 512 && depth % 32 == 0 && heads > 0 && tokens > 0 &&
        src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] &&
        src->ne[2] == op->ne[2] && src->ne[3] == 1 && op->ne[3] == 1 &&
        src->nb[0] == sizeof(float) &&
        op->nb[0] == sizeof(ggml_fp16_t) &&
        op->nb[1] == (size_t) depth * sizeof(ggml_fp16_t) &&
        op->nb[2] == (size_t) heads * depth * sizeof(ggml_fp16_t);

    if (!fast_layout) {
        forward_cpy_f32_to_fa_packed_v_scalar(ctx, op);
        return;
    }

#if defined(__riscv)
    ggml_fp16_t * dense = static_cast<ggml_fp16_t *>(op->data);
    ggml_fp16_t * packed = nullptr;
    int64_t packed_head_stride = 0;
    spacemit_fa_packed_kv_target(op, dense, &packed, &packed_head_stride);
    forward_cpy_f32_to_fa_packed_v_rvv(
        static_cast<const float *>(src->data),
        dense, packed, packed_head_stride, depth, heads, tokens,
        static_cast<int64_t>(src->nb[1]),
        static_cast<int64_t>(src->nb[2]),
        produce_packed,
        static_cast<int64_t>(ctx.ith),
        static_cast<int64_t>(ctx.nth));
#else
    forward_cpy_f32_to_fa_packed_v_scalar(ctx, op);
#endif
}

static bool spacemit_cpy_dense_transpose_supported(const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    if (!src || op->type != src->type || !ggml_are_same_shape(op, src) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 &&
        op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_BF16) {
        return false;
    }
    const size_t element_size = ggml_type_size(op->type);
    if (src->nb[1] != element_size || src->nb[0] == src->nb[1] ||
        src->nb[0] != src->ne[1] * element_size) {
        return false;
    }
    // Singleton destination axes can have arbitrary strides, even when the
    // tensor is contiguous. Compare against the physical dense plane size.
    const size_t plane_size = op->ne[0] * op->ne[1] * element_size;
    if (src->ne[2] * src->ne[3] > 1 && src->nb[2] != plane_size) {
        return false;
    }
    return src->ne[3] <= 1 || src->nb[3] == src->ne[2] * src->nb[2];
}

// clang-format off
#if defined(__riscv)

#if !defined(__riscv_v) || !defined(__riscv_v_intrinsic)
#error "riscv v extension or v_intrinsic not enabled"
#else
#include <riscv_vector.h>
#endif

#if !defined(__riscv_zfh) || !defined(__riscv_zvfh)
#error "riscv zfh extension not enabled, GGML_RV_ZFH and GGML_RV_ZVFH must be defined to 1"
#endif

#if !defined(__riscv_zba)
#error "riscv zba extension not enabled, GGML_RV_ZBA must be defined to 1"
#endif

#if defined(RISCV64_SPACEMIT_IME1) || defined(RISCV64_SPACEMIT_IME2)
#else
#error "RISCV64_SPACEMIT_IME1 or RISCV64_SPACEMIT_IME2 not defined"
#endif

#else

#error "riscv not enabled in this build"

#endif

#if defined(__riscv)
static inline void spacemit_norm_rope_row_rvv(
        const spacemit_fa_q_rot_plan & plan,
        const float * x_row,
        const float * norm,
        float * row,
        const float * token_rot,
        int64_t depth,
        float eps,
        size_t vlmax8) {
    const int64_t pairs = plan.n_dims / 2;

    if (norm) {
        const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);

        // Match forward_rms_norm_mul_f32: accumulate in m8 vectors and reduce
        // once with an m8 ordered reduction.
        vfloat32m8_t sum_sq = __riscv_vfmv_v_f_f32m8(0.0f, vlmax8);
        for (int64_t off = 0; off < depth; off += (int64_t) vlmax8) {
            const size_t vl = __riscv_vsetvl_e32m8(depth - off);
            const vfloat32m8_t x = __riscv_vle32_v_f32m8(x_row + off, vl);
            sum_sq = __riscv_vfmacc_vv_f32m8_tu(sum_sq, x, x, vl);
        }
        const vfloat32m1_t sum_v =
            __riscv_vfredusum_vs_f32m8_f32m1(sum_sq, zero, vlmax8);
        const float inv_rms =
            1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(sum_v) / (float) depth + eps);

        for (int64_t off = 0; off < depth; off += (int64_t) vlmax8) {
            const size_t vl = __riscv_vsetvl_e32m8(depth - off);
            const vfloat32m8_t x = __riscv_vle32_v_f32m8(x_row + off, vl);
            const vfloat32m8_t w = __riscv_vle32_v_f32m8(norm + off, vl);
            const vfloat32m8_t y = __riscv_vfmul_vv_f32m8(
                __riscv_vfmul_vf_f32m8(x, inv_rms, vl), w, vl);
            __riscv_vse32_v_f32m8(row + off, y, vl);
        }
    } else {
        // Models without Q/K RMSNorm rotate the projection output directly.
        for (int64_t off = 0; off < depth; off += (int64_t) vlmax8) {
            const size_t vl = __riscv_vsetvl_e32m8(depth - off);
            const vfloat32m8_t x = __riscv_vle32_v_f32m8(x_row + off, vl);
            __riscv_vse32_v_f32m8(row + off, x, vl);
        }
    }

    if (plan.n_dims > 0) {
        if (plan.mode == GGML_ROPE_TYPE_NORMAL) {
            for (int64_t i = 0; i < plan.n_dims; i += 2) {
                const float c = token_rot[i / 2];
                const float s = token_rot[pairs + i / 2];
                const float x0 = row[i];
                const float x1 = row[i + 1];
                row[i]     = x0 * c - x1 * s;
                row[i + 1] = x0 * s + x1 * c;
            }
        } else {
            for (int64_t j = 0; j < pairs; ) {
                const size_t vl = __riscv_vsetvl_e32m4(pairs - j);
                const vfloat32m4_t x0 = __riscv_vle32_v_f32m4(row + j, vl);
                const vfloat32m4_t x1 = __riscv_vle32_v_f32m4(row + j + pairs, vl);
                const vfloat32m4_t c =
                    __riscv_vle32_v_f32m4(token_rot + j, vl);
                const vfloat32m4_t s =
                    __riscv_vle32_v_f32m4(token_rot + pairs + j, vl);
                // Match the scalar NEOX reference contraction order:
                //   y0 = fma(x0, c, -(x1 * s))
                //   y1 = fma(x0, s, x1 * c)
                const vfloat32m4_t xs1 = __riscv_vfmul_vv_f32m4(x1, s, vl);
                const vfloat32m4_t x1c = __riscv_vfmul_vv_f32m4(x1, c, vl);
                const vfloat32m4_t y0 = __riscv_vfmsub_vv_f32m4(x0, c, xs1, vl);
                const vfloat32m4_t y1 = __riscv_vfmadd_vv_f32m4(x0, s, x1c, vl);
                __riscv_vse32_v_f32m4(row + j, y0, vl);
                __riscv_vse32_v_f32m4(row + j + pairs, y1, vl);
                j += (int64_t) vl;
            }
        }
    }
}

static inline void spacemit_store_f16_rvv(
        _Float16 * dst,
        const float * src,
        int64_t n) {
    for (int64_t off = 0; off < n; ) {
        const size_t vl = __riscv_vsetvl_e32m2(n - off);
        const vfloat32m2_t x = __riscv_vle32_v_f32m2(src + off, vl);
        const vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(x, vl);
        __riscv_vse16_v_f16m1(dst + off, h, vl);
        off += (int64_t) vl;
    }
}

#if defined(RISCV64_SPACEMIT_IME2)
static inline void spacemit_store_f16_vpack8_rvv(
        _Float16 * dense_dst,
        _Float16 * packed_dst,
        const float * src,
        int64_t depth,
        int64_t heads,
        int64_t src_nb2) {
    uintptr_t src_addr    = reinterpret_cast<uintptr_t>(src);
    uintptr_t dense_addr  = reinterpret_cast<uintptr_t>(dense_dst);
    uintptr_t packed_addr = reinterpret_cast<uintptr_t>(packed_dst);
    uintptr_t count       = (uintptr_t) (depth / 64);
    const uintptr_t src_stride   = (uintptr_t) src_nb2;
    const uintptr_t dense_stride = (uintptr_t) heads * (uintptr_t) depth * sizeof(_Float16);
    asm volatile(
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "1:\n\t"
        // Convert eight 64-element token rows and keep each converted row in
        // registers while writing its dense F16 row.
        "mv t1, %[src]\n\t"
        "mv t2, %[dense]\n\t"
        "vle32.v v2, (t1)\n\t"  "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v2, v2\n\t"  "vse16.v v2, (t2)\n\t"  "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v4, (t1)\n\t"  "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v4, v4\n\t"  "vse16.v v4, (t2)\n\t"  "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v6, (t1)\n\t"  "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v6, v6\n\t"  "vse16.v v6, (t2)\n\t"  "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v8, (t1)\n\t"  "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v8, v8\n\t"  "vse16.v v8, (t2)\n\t"  "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v10, (t1)\n\t" "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v10, v10\n\t" "vse16.v v10, (t2)\n\t" "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v12, (t1)\n\t" "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v12, v12\n\t" "vse16.v v12, (t2)\n\t" "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v14, (t1)\n\t" "add t1, t1, %[src_stride]\n\t"
        "vfncvt.f.f.w v14, v14\n\t" "vse16.v v14, (t2)\n\t" "add t2, t2, %[dense_stride]\n\t"
        "vle32.v v16, (t1)\n\t"
        "vfncvt.f.f.w v16, v16\n\t" "vse16.v v16, (t2)\n\t"
        // Transpose 8 token rows x 64 dimensions to [d/8][8 tokens][8].
        // Stage 1: adjacent token pairs (16-bit interleave), low/high halves.
        "vpack.vv v18, v2, v4, 0\n\t"
        "vpack.vv v20, v6, v8, 0\n\t"
        "vpack.vv v22, v10, v12, 0\n\t"
        "vpack.vv v24, v14, v16, 0\n\t"
        // Stage 2: pairs -> four-token groups (32-bit interleave).
        "vsetvli t0, zero, e32, m1, ta, ma\n\t"
        "vpack.vv v26, v18, v20, 0\n\t"
        "vpack.vv v28, v22, v24, 0\n\t"
        "vpack.vv v10, v19, v21, 0\n\t"
        "vpack.vv v12, v23, v25, 0\n\t"
        // Stage 3: four-token groups -> eight-token groups (64-bit interleave).
        "vsetvli t0, zero, e64, m1, ta, ma\n\t"
        "vpack.vv v22, v26, v28, 0\n\t"
        "vpack.vv v24, v27, v29, 0\n\t"
        "vpack.vv v26, v10, v12, 0\n\t"
        "vpack.vv v28, v11, v13, 0\n\t"
        // Store the two completed 8x32 packed blocks contiguously.
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "mv t1, %[packed]\n\t"
        "vse16.v v22, (t1)\n\t"  "addi t1, t1, 128\n\t"
        "vse16.v v23, (t1)\n\t"  "addi t1, t1, 128\n\t"
        "vse16.v v24, (t1)\n\t"  "addi t1, t1, 128\n\t"
        "vse16.v v25, (t1)\n\t"
        "mv t1, %[packed]\n\t"
        "li t2, 4096\n\t"
        "add t1, t1, t2\n\t"
        "vse16.v v26, (t1)\n\t"  "addi t1, t1, 128\n\t"
        "vse16.v v27, (t1)\n\t"  "addi t1, t1, 128\n\t"
        "vse16.v v28, (t1)\n\t"  "addi t1, t1, 128\n\t"
        "vse16.v v29, (t1)\n\t"
        "addi %[src], %[src], 256\n\t"
        "addi %[dense], %[dense], 128\n\t"
        "li t1, 8192\n\t"
        "add %[packed], %[packed], t1\n\t"
        "addi %[count], %[count], -1\n\t"
        "bnez %[count], 1b\n\t"
        : [src] "+&r"(src_addr), [dense] "+&r"(dense_addr),
          [packed] "+&r"(packed_addr), [count] "+&r"(count)
        : [src_stride] "r"(src_stride), [dense_stride] "r"(dense_stride)
        : "t0", "t1", "t2", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "memory");
}
#endif
static inline void spacemit_store_q_f16_rvv(
        _Float16 * dense_dst,
        _Float16 * scaled_dst,
        const float * src,
        int64_t n,
        float packed_scale) {
    for (int64_t off = 0; off < n; ) {
        const size_t vl = __riscv_vsetvl_e32m2(n - off);
        const vfloat32m2_t x = __riscv_vle32_v_f32m2(src + off, vl);
        const vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(x, vl);
        __riscv_vse16_v_f16m1(dense_dst + off, h, vl);
        const vfloat32m2_t scaled = __riscv_vfmul_vf_f32m2(x, packed_scale, vl);
        const vfloat16m1_t hs = __riscv_vfncvt_f_f_w_f16m1(scaled, vl);
        __riscv_vse16_v_f16m1(scaled_dst + off, hs, vl);
        off += (int64_t) vl;
    }
}

static inline void spacemit_pack_f16_rows_to_k8_rvv(
        _Float16 * dst,
        const char * src,
        size_t row_bytes,
        int rows,
        int depth,
        int panel_rows) {
#if defined(RISCV64_SPACEMIT_IME2)
    // A100 only accepts LMUL=1 for vpack. Load 64 F16 values from each of
    // 16 rows, transpose 128-bit K8 blocks in registers, then write the
    // completed panel with contiguous stores. Q uses a full 16-row panel;
    // K fills the active 16 rows of a 32-row panel.
    if (depth >= 128 && (depth % 64) == 0 && rows == 16 &&
        (panel_rows == 16 || panel_rows == 32)) {
        uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
        uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
        uintptr_t count    = (uintptr_t) (depth / 64);
        const uintptr_t stride = row_bytes;
        const uintptr_t panel  = (uintptr_t) panel_rows;
        asm volatile(
            "vsetvli t0, zero, e64, m1, ta, ma\n\t"
            "1:\n\t"
            "mv t1, %[src]\n\t"
            "vle64.v v0, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v1, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v2, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v3, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v4, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v5, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v6, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v7, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v8, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v9, (t1)\n\t"  "add t1, t1, %[stride]\n\t"
            "vle64.v v10, (t1)\n\t" "add t1, t1, %[stride]\n\t"
            "vle64.v v11, (t1)\n\t" "add t1, t1, %[stride]\n\t"
            "vle64.v v12, (t1)\n\t" "add t1, t1, %[stride]\n\t"
            "vle64.v v13, (t1)\n\t" "add t1, t1, %[stride]\n\t"
            "vle64.v v14, (t1)\n\t" "add t1, t1, %[stride]\n\t"
            "vle64.v v15, (t1)\n\t"
            // Stage 1: interleave rows r and r+8 at 128-bit granularity.
            "vpack.vv v16, v0, v8, 1\n\t"
            "vpack.vv v18, v1, v9, 1\n\t"
            "vpack.vv v20, v2, v10, 1\n\t"
            "vpack.vv v22, v3, v11, 1\n\t"
            "vpack.vv v24, v4, v12, 1\n\t"
            "vpack.vv v26, v5, v13, 1\n\t"
            "vpack.vv v28, v6, v14, 1\n\t"
            "vpack.vv v30, v7, v15, 1\n\t"
            // Stage 2: interleave row-pair groups r and r+4.
            "vpack.vv v0, v16, v24, 1\n\t"
            "vpack.vv v2, v18, v26, 1\n\t"
            "vpack.vv v4, v20, v28, 1\n\t"
            "vpack.vv v6, v22, v30, 1\n\t"
            "vpack.vv v8, v17, v25, 1\n\t"
            "vpack.vv v10, v19, v27, 1\n\t"
            "vpack.vv v12, v21, v29, 1\n\t"
            "vpack.vv v14, v23, v31, 1\n\t"
            // Stage 3: interleave groups r and r+2 and split columns.
            "vpack.vv v16, v0, v4, 1\n\t"
            "vpack.vv v18, v2, v6, 1\n\t"
            "vpack.vv v20, v1, v5, 1\n\t"
            "vpack.vv v22, v3, v7, 1\n\t"
            "vpack.vv v24, v8, v12, 1\n\t"
            "vpack.vv v26, v10, v14, 1\n\t"
            "vpack.vv v28, v9, v13, 1\n\t"
            "vpack.vv v30, v11, v15, 1\n\t"
            // Stage 4: finish the eight K8 blocks in v0..v15.
            "vpack.vv v0, v16, v18, 1\n\t"
            "vpack.vv v2, v17, v19, 1\n\t"
            "vpack.vv v4, v20, v22, 1\n\t"
            "vpack.vv v6, v21, v23, 1\n\t"
            "vpack.vv v8, v24, v26, 1\n\t"
            "vpack.vv v10, v25, v27, 1\n\t"
            "vpack.vv v12, v28, v30, 1\n\t"
            "vpack.vv v14, v29, v31, 1\n\t"
            "addi t1, zero, 32\n\t"
            "bne %[panel], t1, 2f\n\t"
            // K panel: each 16-row K8 block is 256 bytes at a 512-byte stride.
            "vsetvli t0, zero, e64, m2, ta, ma\n\t"
            "vse64.v v0, (%[dst])\n\t"  "addi %[dst], %[dst], 512\n\t"
            "vse64.v v2, (%[dst])\n\t"  "addi %[dst], %[dst], 512\n\t"
            "vse64.v v4, (%[dst])\n\t"  "addi %[dst], %[dst], 512\n\t"
            "vse64.v v6, (%[dst])\n\t"  "addi %[dst], %[dst], 512\n\t"
            "vse64.v v8, (%[dst])\n\t"  "addi %[dst], %[dst], 512\n\t"
            "vse64.v v10, (%[dst])\n\t" "addi %[dst], %[dst], 512\n\t"
            "vse64.v v12, (%[dst])\n\t" "addi %[dst], %[dst], 512\n\t"
            "vse64.v v14, (%[dst])\n\t" "addi %[dst], %[dst], 512\n\t"
            "j 3f\n\t"
            "2:\n\t"
            // Q panel: eight 16-row K8 blocks are contiguous.
            "vsetvli t0, zero, e64, m8, ta, ma\n\t"
            "vse64.v v0, (%[dst])\n\t"
            "addi %[dst], %[dst], 1024\n\t"
            "vse64.v v8, (%[dst])\n\t"
            "addi %[dst], %[dst], 1024\n\t"
            "3:\n\t"
            "vsetvli t0, zero, e64, m1, ta, ma\n\t"
            "addi %[src], %[src], 128\n\t"
            "addi %[count], %[count], -1\n\t"
            "bnez %[count], 1b\n\t"
            : [src] "+&r"(src_addr), [dst] "+&r"(dst_addr), [count] "+&r"(count)
            : [stride] "r"(stride), [panel] "r"(panel)
            : "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
              "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31", "memory");
        return;
    }
#endif
    if (depth >= 128) {
        // Load one complete K8 panel with two strided 64-bit fields and store
        // it contiguously in the IME2 [K/8][panel rows][8] layout.
        for (int r = 0; r < rows; r += panel_rows) {
            const int count = std::min(panel_rows, rows - r);
            for (int k = 0; k < depth; k += 8) {
                const auto x = __riscv_vlsseg2e64_v_u64m2x2(
                    reinterpret_cast<const uint64_t *>(
                        src + r * row_bytes + k * sizeof(_Float16)),
                    row_bytes, count);
                __riscv_vsseg2e64_v_u64m2x2(
                    reinterpret_cast<uint64_t *>(
                        dst + r * depth + (k / 8) * panel_rows * 8),
                    x, count);
            }
        }
        return;
    }

    ::spacemit_kernels::rvv::detail::rvv_pack_f16_short_rows_to_k8(dst, src, row_bytes, rows, depth, panel_rows);
}

struct alignas(64) spacemit_fa_panel_scratch {
    float token_rot[16][512];
    _Float16 scaled_rows[16 * 512];
    float row[512];
};

// Spert workers use small stacks. Keep the reusable 16-token panel buffers
// per worker instead of placing them in the kernel stack frame.
static thread_local spacemit_fa_panel_scratch spacemit_fa_panel_scratch_buf;
static_assert(sizeof(spacemit_fa_panel_scratch_buf) < 64 * 1024, "panel scratch is unexpectedly large");

static void forward_cpy_f32_to_fa_packed_q_rvv(
        const spacemit_fa_q_rot_plan & plan,
        const float * src,
        const float * norm,
        ggml_fp16_t * dense,
        ggml_fp16_t * packed,
        int64_t depth,
        int64_t heads,
        int64_t tokens,
        int64_t src_nb1,
        int64_t src_nb2,
        float packed_scale,
        float eps,
        int64_t ith,
        int64_t nth) {
    const int64_t rows = heads * tokens;
    const int64_t per_thread = (rows + nth - 1) / nth;
    const int64_t row_begin = std::min(rows, per_thread * ith);
    const int64_t row_end = std::min(rows, row_begin + per_thread);
    const int64_t padded_tokens = (tokens + 15) / 16 * 16;
    const size_t vlmax8 = __riscv_vsetvlmax_e32m8();
    const size_t vl8 = __riscv_vsetvl_e32m2(8);
    float * const row = spacemit_fa_panel_scratch_buf.row;
    GGML_ASSERT(depth <= (int64_t) (sizeof(spacemit_fa_panel_scratch_buf.row) / sizeof(row[0])));

    const int64_t token_groups = (tokens + 15) / 16;
    if (token_groups >= nth) {
        float (* const token_rot)[512] = spacemit_fa_panel_scratch_buf.token_rot;
        _Float16 * const scaled_rows = spacemit_fa_panel_scratch_buf.scaled_rows;
        GGML_ASSERT(plan.n_dims <= (int) (sizeof(token_rot[0]) / sizeof(token_rot[0][0])));

        for (int64_t group = ith; group < token_groups; group += nth) {
            const int64_t token0 = group * 16;
            const int64_t valid = std::min<int64_t>(16, tokens - token0);
            if (plan.n_dims > 0) {
                for (int64_t t = 0; t < valid; ++t) {
                    spacemit_prepare_fa_q_rot_token(plan, token0 + t, token_rot[t]);
                }
            }

            for (int64_t head = 0; head < heads; ++head) {
                for (int64_t t = 0; t < valid; ++t) {
                    const int64_t token = token0 + t;
                    const int64_t r = token * heads + head;
                    const float * x_row = reinterpret_cast<const float *>(
                        reinterpret_cast<const char *>(src) +
                        head * src_nb1 + token * src_nb2);
                    spacemit_norm_rope_row_rvv(
                        plan, x_row, norm, row, token_rot[t], depth, eps, vlmax8);
                    spacemit_store_q_f16_rvv(
                        reinterpret_cast<_Float16 *>(dense) + r * depth,
                        scaled_rows + t * depth, row, depth, packed_scale);
                }
                _Float16 * packed_panel = reinterpret_cast<_Float16 *>(packed) +
                    head * padded_tokens * depth +
                    (token0 / 16) * 16 * depth;
                spacemit_pack_f16_rows_to_k8_rvv(
                    packed_panel,
                    reinterpret_cast<const char *>(scaled_rows),
                    depth * sizeof(_Float16),
                    (int) valid, (int) depth, 16);
            }
        }
    } else {
        if (row_begin >= row_end) {
            return;
        }
        float * const token_rot = spacemit_fa_panel_scratch_buf.token_rot[0];
        GGML_ASSERT(plan.n_dims <= (int) (sizeof(spacemit_fa_panel_scratch_buf.token_rot[0]) / sizeof(token_rot[0])));
        int64_t last_token = -1;
        for (int64_t r = row_begin; r < row_end; ++r) {
            const int64_t head = r % heads;
            const int64_t token = r / heads;
            if (token != last_token) {
                spacemit_prepare_fa_q_rot_token(plan, token, token_rot);
                last_token = token;
            }
            const float * x_row = reinterpret_cast<const float *>(
                reinterpret_cast<const char *>(src) +
                head * src_nb1 + token * src_nb2);
            spacemit_norm_rope_row_rvv(
                plan, x_row, norm, row, token_rot, depth, eps, vlmax8);

            _Float16 * dense_row = reinterpret_cast<_Float16 *>(dense) + r * depth;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) +
                head * padded_tokens * depth +
                (token / 16) * 16 * depth +
                (token % 16) * 8;
            for (int64_t d = 0; d < depth; d += 8) {
                const vfloat32m2_t v = __riscv_vle32_v_f32m2(row + d, vl8);
                const vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(v, vl8);
                __riscv_vse16_v_f16m1(dense_row + d, h, vl8);
                const vfloat32m2_t scaled =
                    __riscv_vfmul_vf_f32m2(v, packed_scale, vl8);
                const vfloat16m1_t hs =
                    __riscv_vfncvt_f_f_w_f16m1(scaled, vl8);
                __riscv_vse16_v_f16m1(packed_row + (d / 8) * 16 * 8, hs, vl8);
            }
        }
    }
}

static void forward_cpy_f32_to_fa_packed_k_rvv(
        const spacemit_fa_q_rot_plan & plan,
        const float * src,
        const float * norm,
        ggml_fp16_t * dense,
        ggml_fp16_t * packed,
        int64_t packed_head_stride,
        int64_t depth,
        int64_t heads,
        int64_t tokens,
        int64_t src_nb1,
        int64_t src_nb2,
        float eps,
        bool produce_packed,
        int64_t ith,
        int64_t nth) {
    const int64_t rows = heads * tokens;
    const int64_t per_thread = (rows + nth - 1) / nth;
    const int64_t row_begin = std::min(rows, per_thread * ith);
    const int64_t row_end = std::min(rows, row_begin + per_thread);
    const int64_t padded_tokens = (tokens + 63) / 64 * 64;
    const size_t vlmax8 = __riscv_vsetvlmax_e32m8();
    const size_t vl8 = __riscv_vsetvl_e32m2(8);
    float * const row = spacemit_fa_panel_scratch_buf.row;
    GGML_ASSERT(depth <= (int64_t) (sizeof(spacemit_fa_panel_scratch_buf.row) / sizeof(row[0])));

    const int64_t token_groups = (tokens + 15) / 16;
    if (produce_packed && token_groups >= nth) {
        float (* const token_rot)[512] = spacemit_fa_panel_scratch_buf.token_rot;
        GGML_ASSERT(plan.n_dims <= (int) (sizeof(token_rot[0]) / sizeof(token_rot[0][0])));

        for (int64_t group = ith; group < token_groups; group += nth) {
            const int64_t token0 = group * 16;
            const int64_t valid = std::min<int64_t>(16, tokens - token0);
            if (plan.n_dims > 0) {
                for (int64_t t = 0; t < valid; ++t) {
                    spacemit_prepare_fa_q_rot_token(plan, token0 + t, token_rot[t]);
                }
            }

            for (int64_t head = 0; head < heads; ++head) {
                for (int64_t t = 0; t < valid; ++t) {
                    const int64_t token = token0 + t;
                    const int64_t r = token * heads + head;
                    const float * x_row = reinterpret_cast<const float *>(
                        reinterpret_cast<const char *>(src) +
                        head * src_nb1 + token * src_nb2);
                    spacemit_norm_rope_row_rvv(
                        plan, x_row, norm, row, token_rot[t], depth, eps, vlmax8);
                    spacemit_store_f16_rvv(
                        reinterpret_cast<_Float16 *>(dense) + r * depth,
                        row, depth);
                }
                _Float16 * packed_panel = reinterpret_cast<_Float16 *>(packed) +
                    head * packed_head_stride +
                    (token0 / 32) * 32 * depth +
                    (token0 % 32) * 8;
                const _Float16 * dense_rows = reinterpret_cast<const _Float16 *>(dense) +
                    (token0 * heads + head) * depth;
                spacemit_pack_f16_rows_to_k8_rvv(
                    packed_panel,
                    reinterpret_cast<const char *>(dense_rows),
                    (size_t) heads * depth * sizeof(_Float16),
                    (int) valid, (int) depth, 32);
            }
        }
    } else {
        if (row_begin >= row_end) {
            return;
        }
        float * const token_rot = spacemit_fa_panel_scratch_buf.token_rot[0];
        GGML_ASSERT(plan.n_dims <= (int) (sizeof(spacemit_fa_panel_scratch_buf.token_rot[0]) / sizeof(token_rot[0])));
        int64_t last_token = -1;
        for (int64_t r = row_begin; r < row_end; ++r) {
            const int64_t head = r % heads;
            const int64_t token = r / heads;
            if (token != last_token) {
                spacemit_prepare_fa_q_rot_token(plan, token, token_rot);
                last_token = token;
            }
            const float * x_row = reinterpret_cast<const float *>(
                reinterpret_cast<const char *>(src) +
                head * src_nb1 + token * src_nb2);
            spacemit_norm_rope_row_rvv(
                plan, x_row, norm, row, token_rot, depth, eps, vlmax8);

            _Float16 * dense_row = reinterpret_cast<_Float16 *>(dense) + r * depth;
            if (produce_packed) {
                const int64_t tile_token = token % 64;
                _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) +
                    head * packed_head_stride +
                    (token / 64) * 64 * depth +
                    (tile_token / 32) * 32 * depth +
                    (tile_token % 32) * 8;
                for (int64_t d = 0; d < depth; d += 8) {
                    const vfloat32m2_t v = __riscv_vle32_v_f32m2(row + d, vl8);
                    const vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(v, vl8);
                    __riscv_vse16_v_f16m1(dense_row + d, h, vl8);
                    __riscv_vse16_v_f16m1(packed_row + (d / 8) * 32 * 8, h, vl8);
                }
            } else {
                spacemit_store_f16_rvv(dense_row, row, depth);
            }
        }
    }

    const int64_t pad_tokens = padded_tokens - tokens;
    if (produce_packed && pad_tokens > 0) {
        const size_t vl16 = __riscv_vsetvl_e16m1(8);
        const vfloat16m1_t zero16 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, vl16);
        const int64_t pad_rows = heads * pad_tokens;
        for (int64_t pr = ith; pr < pad_rows; pr += nth) {
            const int64_t head = pr / pad_tokens;
            const int64_t token = tokens + pr % pad_tokens;
            const int64_t tile_token = token % 64;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) +
                head * packed_head_stride +
                (token / 64) * 64 * depth +
                (tile_token / 32) * 32 * depth +
                (tile_token % 32) * 8;
            for (int64_t d = 0; d < depth; d += 8) {
                __riscv_vse16_v_f16m1(packed_row + (d / 8) * 32 * 8, zero16, vl16);
            }
        }
    }
}

static void forward_cpy_f32_to_fa_packed_v_rvv(
        const float * src,
        ggml_fp16_t * dense,
        ggml_fp16_t * packed,
        int64_t packed_head_stride,
        int64_t depth,
        int64_t heads,
        int64_t tokens,
        int64_t src_nb1,
        int64_t src_nb2,
        bool produce_packed,
        int64_t ith,
        int64_t nth) {
    const int64_t padded_tokens = (tokens + 63) / 64 * 64;
    const int64_t token_groups = (tokens + 7) / 8;
    const int64_t tasks = heads * token_groups;

    for (int64_t task = ith; task < tasks; task += nth) {
        const int64_t head = task / token_groups;
        const int64_t group = task % token_groups;
        const int64_t token0 = group * 8;
        const int64_t valid = std::min<int64_t>(8, tokens - token0);
#if defined(RISCV64_SPACEMIT_IME2)
        if (produce_packed && valid == 8 && depth >= 64 && (depth % 64) == 0) {
            const float * const src0 = reinterpret_cast<const float *>(
                reinterpret_cast<const char *>(src) +
                head * src_nb1 + token0 * src_nb2);
            _Float16 * const dense0 = reinterpret_cast<_Float16 *>(dense) +
                (token0 * heads + head) * depth;
            _Float16 * const packed0 = reinterpret_cast<_Float16 *>(packed) +
                head * packed_head_stride +
                (token0 / 64) * 64 * depth +
                ((token0 % 64) / 8) * 8 * 32;
            spacemit_store_f16_vpack8_rvv(
                dense0, packed0, src0, depth, heads, src_nb2);
            continue;
        }
#endif
        for (int64_t t = 0; t < valid; ++t) {
            const int64_t token = token0 + t;
            const int64_t r = token * heads + head;
            const float * x_row = reinterpret_cast<const float *>(
                reinterpret_cast<const char *>(src) +
                head * src_nb1 + token * src_nb2);
            spacemit_store_f16_rvv(
                reinterpret_cast<_Float16 *>(dense) + r * depth, x_row, depth);
        }

        if (produce_packed) {
            _Float16 * const packed_head = reinterpret_cast<_Float16 *>(packed) +
                head * packed_head_stride + (token0 / 64) * 64 * depth;
            const size_t vl_zero = __riscv_vsetvl_e16m1(32);
            const vfloat16m1_t zero16 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, vl_zero);
            const _Float16 * const dense_head =
                reinterpret_cast<const _Float16 *>(dense) +
                (token0 * heads + head) * depth;
            for (int64_t d = 0; d < depth; d += 32) {
                const size_t vl = __riscv_vsetvl_e16m1(std::min<int64_t>(32, depth - d));
                const vfloat16m1_t r0 = __riscv_vle16_v_f16m1(
                    dense_head + (0 * heads) * depth + d, vl);
                const vfloat16m1_t r1 = 1 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (1 * heads) * depth + d, vl) : zero16;
                const vfloat16m1_t r2 = 2 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (2 * heads) * depth + d, vl) : zero16;
                const vfloat16m1_t r3 = 3 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (3 * heads) * depth + d, vl) : zero16;
                const vfloat16m1_t r4 = 4 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (4 * heads) * depth + d, vl) : zero16;
                const vfloat16m1_t r5 = 5 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (5 * heads) * depth + d, vl) : zero16;
                const vfloat16m1_t r6 = 6 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (6 * heads) * depth + d, vl) : zero16;
                const vfloat16m1_t r7 = 7 < valid ? __riscv_vle16_v_f16m1(
                    dense_head + (7 * heads) * depth + d, vl) : zero16;
                vfloat16m1x8_t rows;
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 0, r0);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 1, r1);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 2, r2);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 3, r3);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 4, r4);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 5, r5);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 6, r6);
                rows = __riscv_vset_v_f16m1_f16m1x8(rows, 7, r7);
                _Float16 * const dst = packed_head + (d / 32) * 64 * 32 +
                    ((token0 % 64) / 8) * 8 * 32;
                __riscv_vsseg8e16_v_f16m1x8(dst, rows, vl);
            }
        }
    }

    const int64_t pad_tokens = padded_tokens - tokens;
    if (produce_packed && pad_tokens > 0) {
        const int64_t pad_rows = heads * pad_tokens;
        for (int64_t pr = ith; pr < pad_rows; pr += nth) {
            const int64_t head = pr / pad_tokens;
            const int64_t token = tokens + pr % pad_tokens;
            const int64_t tile_token = token % 64;
            _Float16 * packed_row = reinterpret_cast<_Float16 *>(packed) +
                head * packed_head_stride +
                (token / 64) * 64 * depth;
            for (int64_t d = 0; d < depth; d += 32) {
                const int64_t block = d / 32;
                for (int64_t lane = 0; lane < 32; ++lane) {
                    packed_row[block * 64 * 32 + (tile_token / 8) * 8 * 32 +
                               lane * 8 + (tile_token % 8)] = 0;
                }
            }
        }
    }
}
#endif

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

// clang-format on

namespace ggml::cpu::riscv64_spacemit {

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS> constexpr size_t get_repacked_block_type_size() {
    if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K> || std::is_same_v<BLOC_TYPE, block_q8_0>) {
        return sizeof(block_q8_0);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0>) {
        return sizeof(block_q4_0) * INTER_SIZE / QK4_0;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_1> || std::is_same_v<BLOC_TYPE, block_q4_K>) {
        return (sizeof(block_q4_0) + sizeof(uint8_t)) * INTER_SIZE / QK4_1;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K>) {
        return sizeof(spacemit_kernels::nrow_block_q2_k<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q3_K>) {
        return sizeof(spacemit_kernels::nrow_block_q3_k<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_1> || std::is_same_v<BLOC_TYPE, block_q5_K>) {
        return sizeof(spacemit_kernels::nrow_block_q5_1<1>);
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_0>) {
        return sizeof(spacemit_kernels::nrow_block_q5_0<1>);
    } else {
        assert(false);
        return 0;
    }
}

template <typename BLOC_TYPE> constexpr bool block_type_has_zp() {
    if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K> || std::is_same_v<BLOC_TYPE, block_q8_0> ||
                  std::is_same_v<BLOC_TYPE, block_q3_K> || std::is_same_v<BLOC_TYPE, block_q4_0> ||
                  std::is_same_v<BLOC_TYPE, block_q5_0>) {
        return false;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_1> || std::is_same_v<BLOC_TYPE, block_q4_K> ||
                         std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q5_1> ||
                         std::is_same_v<BLOC_TYPE, block_q5_K>) {
        return true;
    } else {
        assert(false);
        return false;
    }
}

static size_t mmid_m4_work_size(int n_threads, const ggml_tensor * op, size_t nbw1) {
    const int64_t n_rows = op->src[2]->ne[0] * op->src[2]->ne[1];
    const int64_t n_as   = op->src[0]->ne[2];
    size_t        size   = 64;
    size += GGML_PAD(n_rows * nbw1, 64) + n_as * (spacemit_kernels::q8_hp_al_align + 8 * nbw1);
    size += GGML_PAD(n_as * sizeof(int64_t), 64);
    size += GGML_PAD((n_rows / 4 + 1 + n_as) * 3 * sizeof(int32_t) + sizeof(int64_t), 64);
    size += (size_t) n_threads * GGML_PAD((8 * op->src[1]->ne[0] + 8 * op->src[0]->ne[1]) * sizeof(float), 64);
    return size;
}

struct gemm_path_i8 {
    spacemit_kernels::gemm_kernel_quantize_def kernel;        // nullptr: no impl
    spacemit_kernels::quantize_a_row_def      quantize_a_r1;
    spacemit_kernels::quantize_a_row_def      quantize_a_r4;  // nullptr: no 4-row group packing
    spacemit_kernels::a_pack                  ap_r4;
    size_t                                    row_stride{};     // per-row stride of r1 rows in the quant buffer
    size_t                                    row_stride_r4{};  // per-row stride inside r4 groups (>= row_stride)
    spacemit_kernels::gemm_rows_def           gemm_rows;

    gemm_path_i8() = default;

    gemm_path_i8(spacemit_kernels::gemm_kernel_quantize_def k, spacemit_kernels::quantize_a_row_def r1,
                 spacemit_kernels::quantize_a_row_def r4, spacemit_kernels::a_pack ap, size_t rs, size_t rs4,
                 spacemit_kernels::gemm_rows_def rows = nullptr) :
        kernel(std::move(k)), quantize_a_r1(std::move(r1)), quantize_a_r4(std::move(r4)), ap_r4(ap),
        row_stride(rs), row_stride_r4(rs4), gemm_rows(std::move(rows)) {}
};

// IME2 dense Q4 uses F16; IME1 dense Q4 and MoE use integer kernels.
template <typename BLOC_TYPE, int64_t INTER_SIZE, bool MOE>
static gemm_path_i8 resolve_gemm_i8() {
    constexpr size_t blk_len = INTER_SIZE;

#if defined(RISCV64_SPACEMIT_IME2)
    if (global_spine_env_info.use_ime2) {
        using spacemit_kernels::a_pack;
        const auto std_r1  = spacemit_kernels::rvv::quantize_a_i8_r1;
        const auto std_r4  = spacemit_kernels::rvv::quantize_a_i8_r4;
        const size_t std_row = spacemit_kernels::q8_blk_size(blk_len, true);

        if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
            const size_t al_row = spacemit_kernels::q8_m4al_row_blk_size;
            return { spacemit_kernels::ime2::gemm_i8i8_k32, std_r1,
                     spacemit_kernels::rvv::quantize_a_i8_r4_al, a_pack::r4_al, std_row, al_row };
        } else if constexpr (std::is_same_v<BLOC_TYPE, block_q6_K>) {
            // Q6_K uses the Q8_0 N32xK32 layout.
            return { spacemit_kernels::ime2::gemm_i8i8_k32, std_r1,
                     spacemit_kernels::rvv::quantize_a_i8_r4_al, a_pack::r4_al, std_row,
                     spacemit_kernels::q8_m4al_row_blk_size };
        } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                             std::is_same_v<BLOC_TYPE, block_q4_K>) {
            if constexpr (MOE && INTER_SIZE == 256) {
                const auto hp_r1   = spacemit_kernels::rvv::quantize_a_i8_r1_hp;
                const size_t hp_row = spacemit_kernels::q8_hp_blk_size(blk_len, true, true);
                if constexpr (std::is_same_v<BLOC_TYPE, block_q4_K>) {
                    return { spacemit_kernels::ime2::gemm_q4k_k256, hp_r1,
                             spacemit_kernels::rvv::quantize_a_i8_r4_hp_al, a_pack::r4_al, hp_row,
                             spacemit_kernels::q8_hp_al_row_blk_size, spacemit_kernels::ime2::gemm_i8i4_k256_rows };
                }
                // A null zero-point pointer selects Q4_0's folded-nibble encoding.
                return { spacemit_kernels::ime2::gemm_i8i4_k256, hp_r1,
                         spacemit_kernels::rvv::quantize_a_i8_r4_hp_al, a_pack::r4_al, hp_row,
                         spacemit_kernels::q8_hp_al_row_blk_size };
            } else if constexpr (MOE) {
                return { spacemit_kernels::ime2::gemm_i8i4_k32, std_r1, nullptr, a_pack::r1, std_row, std_row,
                         spacemit_kernels::ime2::gemm_i8i4_k32_rows };
            }
        } else if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q3_K>) {
            const auto k_r1 = spacemit_kernels::rvv::quantize_a_i8_r1_k;
            const auto k_r4 = spacemit_kernels::rvv::quantize_a_i8_r4_k;
            const size_t k_row = spacemit_kernels::q8k_blk_size(blk_len);
            const auto kernel = std::is_same_v<BLOC_TYPE, block_q2_K> ?
                                    spacemit_kernels::ime2::gemm_i8i2k_k256 :
                                    spacemit_kernels::ime2::gemm_i8i3k_k256;
            if constexpr (MOE) {
                return { kernel, k_r1, nullptr, a_pack::r1, k_row, k_row };
            } else {
                return { kernel, k_r1, k_r4, a_pack::r4, k_row, k_row };
            }
        } else if constexpr (std::is_same_v<BLOC_TYPE, block_q5_1> || std::is_same_v<BLOC_TYPE, block_q5_K> ||
                             std::is_same_v<BLOC_TYPE, block_q5_0>) {
            if constexpr (MOE) {
                return { spacemit_kernels::ime2::gemm_i8i5_k32, std_r1, nullptr, a_pack::r1, std_row, std_row,
                         spacemit_kernels::ime2::gemm_i8i5_k32_rows };
            } else {
                return { spacemit_kernels::ime2::gemm_i8i5_k32, std_r1, std_r4, a_pack::r4, std_row, std_row };
            }
        }
    }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
    if (global_spine_env_info.use_ime1) {
        using spacemit_kernels::a_pack;
        const auto i1_r1 = spacemit_kernels::ime1::quantize_a_i8_r1;
        if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                      std::is_same_v<BLOC_TYPE, block_q4_K>) {
            const size_t i1_row = spacemit_kernels::q8_blk_size(blk_len);
            if constexpr (MOE) {
                return { spacemit_kernels::ime1::gemm_i8i4_k32, i1_r1, nullptr, a_pack::r1, i1_row, i1_row };
            } else {
                return { spacemit_kernels::ime1::gemm_i8i4_k32, i1_r1,
                         spacemit_kernels::ime1::quantize_a_i8_r4, a_pack::r4, i1_row, i1_row };
            }
        }
    }
#endif

    return {};
}

struct gemm_path_f16 {
    mlir::speir::spekernel::spe_pack_cast_function_def castpack_a;     // f32 -> f16 [K/8][16][8]
    mlir::speir::spekernel::spe_pack_cast_function_def dequantpack_b;  // Q41Block -> f16 [K/8][32][8]
    decltype(&spacemit_kernels::ime2::reduce_kernel<
             mlir::speir::ConstAlignedPackedPtr<
                 _Float16,
                 mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>,
                 64,
                 mlir::speir::RowMajor>,
             mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>>) reducesum;  // split-K -> F32

    // Decode uses INT32 GEMV directly over Q41Block.
    spacemit_kernels::quantize_a_row_def quantize_a_gemv;
    using dot_gemv_def   = decltype(&spacemit_kernels::ime2::gemm_kernel_i8i4_m1_q41);
    dot_gemv_def dot_gemv;
};

using q41_zero_point_mode = mlir::speir::spekernel::ime2::q41_zero_point_mode;

template <typename BLOC_TYPE, size_t NB, size_t KB, q41_zero_point_mode Mode>
static gemm_path_f16 resolve_gemm_f16() {
    static_assert(std::is_same_v<BLOC_TYPE, Q41Block<32, 32, 2>>, "the f16 link has a single B layout");
    // A100 dispatch requires IME2, 128-byte vectors and RVV.
    SpineArchInfoDef march{};
    march.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
    march.fields.matrix_info  = 128;
    march.fields.vector_info  = 128;
    march.fields.core_ext_info.fields.rvv = (1 << 0);
    march.fields.core_ext_info.fields.ime = (1 << 1);

    gemm_path_f16 o;
    o.castpack_a = mlir::speir::spekernel::ime2::get_spe_pack_cast_function(
        march.value, typeid(float), typeid(_spe_fp16_), 1, 1, 16, 8);
    o.dequantpack_b = mlir::speir::spekernel::ime2::get_spe_pack_cast_function(
        march.value, typeid(BLOC_TYPE), typeid(_spe_fp16_), NB, KB, NB, 8, Mode);
    o.reducesum      = &spacemit_kernels::ime2::reduce_kernel;
    o.quantize_a_gemv = &spacemit_kernels::rvv::quantize_a_i8_r1;
    if constexpr (Mode == q41_zero_point_mode::fixed_8) {
        o.dot_gemv = &spacemit_kernels::ime2::gemm_kernel_i8i4_m1_q40;
    } else {
        o.dot_gemv = &spacemit_kernels::ime2::gemm_kernel_i8i4_m1_q41;
    }
    if (!o.castpack_a || !o.dequantpack_b || !o.reducesum) {
        GGML_ABORT("f16 link: spe dispatch getter returned null (pack=%d q41=%d reduce=%d)",
                   o.castpack_a ? 1 : 0, o.dequantpack_b ? 1 : 0, o.reducesum ? 1 : 0);
    }
    return o;
}

#ifdef GGML_SPACEMIT_REPACK_PARALLEL
// spert backend for the load-time repack: the X100 cores on K3, the AI cores on K1; nullptr elsewhere (serial repack)
static const char * repack_parallel_backend() {
    switch ((spine_core_arch_id) (uint16_t) spert::backend_info().core_arch_id) {
        case spine_core_arch_id::core_arch_a100:
            return "spacemit-k3-x100";
        case spine_core_arch_id::core_arch_a60:
            return "spacemit-k1";
        default:
            return nullptr;
    }
}

// Repack a 3-D (MoE) weight with one spert tile per expert. With ne[1] % 32 == 0 no 32-row block straddles two experts, so the bytes equal one serial call.
// dst_slab must be the expert stride of the kernels (forward_mul_mat_id), not allocation / ne[2]: Q4_1/Q4_K allocate more than the layout uses.
// Returns false and writes nothing if the tensor does not fit or no backend is available; the caller then repacks serially.
template <typename Fn>
static bool repack_experts_parallel(ggml_tensor * t, const void * data, size_t data_size, size_t dst_slab, const Fn & fn,
                                    int & ret) {
    const int64_t n_expert = t->ne[2] * t->ne[3];
    if (n_expert < 2 || t->ne[1] % 32 != 0 || t->nb[3] != t->ne[2] * t->nb[2] ||
        data_size != (size_t) n_expert * t->nb[2] || (size_t) n_expert * dst_slab > ggml_spacemit_nbytes(nullptr, t)) {
        return false;
    }

    static const char * const backend_name = repack_parallel_backend();
    if (backend_name == nullptr) {
        return false;
    }
    spert::Stream stream(spert::backend(backend_name));
    if (!stream.valid()) {
        return false;
    }

    const size_t     src_slab = t->nb[2];
    std::vector<int> rets((size_t) n_expert, 0);
    int *            rets_ptr = rets.data();
    const Fn *       fn_ptr   = &fn;

    spert::Future fut = stream.launch(spert::Grid((uint32_t) n_expert), [=](spert::Context * ctx) {
        const int64_t e    = ctx->program_id(0);
        ggml_tensor   view = *t;
        view.ne[2]         = 1;
        view.ne[3]         = 1;
        view.data          = (char *) t->data + e * dst_slab;
        rets_ptr[e]        = (*fn_ptr)(&view, (const char *) data + e * src_slab, src_slab);
    });
    if (!fut.valid() || fut.sync() != spert::Status::Ok) {
        return false;  // the serial path rewrites the whole tensor from the source
    }

    ret = 0;
    for (int r : rets) {
        if (r != 0) {
            ret = r;
            break;
        }
    }
    return true;
}
#endif

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS> class tensor_traits : public ggml::spacemit::tensor_traits_base {
    const gemm_path_i8 dense_ops_;
    const gemm_path_i8 moe_ops_;

public:
    tensor_traits() : dense_ops_(resolve_gemm_i8<BLOC_TYPE, INTER_SIZE, false>()),
                      moe_ops_(resolve_gemm_i8<BLOC_TYPE, INTER_SIZE, true>()) {}

private:
    static bool hp_aligned() {
        if constexpr ((std::is_same_v<BLOC_TYPE, block_q4_0> || std::is_same_v<BLOC_TYPE, block_q4_1> ||
                       std::is_same_v<BLOC_TYPE, block_q4_K>) &&
                      INTER_SIZE == 256) {
            return true;
        } else {
            return false;
        }
    }

    // Full r4_al groups use 48 B/row; r1 tails use 38 B/row.
    static bool q8_al_layout() {
        if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0> || std::is_same_v<BLOC_TYPE, block_q6_K>) {
            return true;
        } else {
            return false;
        }
    }

    static bool a_aligned() { return q8_al_layout(); }

    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) const override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                {
                    int64_t src1_nelements = ggml_nelements(op->src[1]);

                    if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q3_K>) {
                        size =
                            spacemit_kernels::div_round_up(src1_nelements, QK_K) * spacemit_kernels::q8k_blk_size(QK_K);
                    } else if constexpr (INTER_SIZE == QK4_0) {
                        size = spacemit_kernels::div_round_up(src1_nelements, QK4_0) *
                               (q8_al_layout() ? spacemit_kernels::q8_m4al_row_blk_size :
                                           spacemit_kernels::q8_blk_size(QK4_0, true));
                    } else if constexpr (INTER_SIZE == 256) {
                        size = spacemit_kernels::div_round_up(src1_nelements, 256) *
                               spacemit_kernels::q8_hp_blk_size(256, true, true);
                    } else {
                        GGML_ABORT("unsupported block type");
                    }

                    size = GGML_PAD(size, sizeof(int64_t));
                    if (a_aligned()) {
                        size = GGML_PAD(size, spacemit_kernels::q8_hp_al_align) + spacemit_kernels::q8_hp_al_align;
                    }

                    return true;
                }
            case GGML_OP_MUL_MAT_ID:
                {
                    int64_t src1_nelements = ggml_nelements(op->src[1]);

                    if constexpr (std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q3_K>) {
                        size =
                            spacemit_kernels::div_round_up(src1_nelements, QK_K) * spacemit_kernels::q8k_blk_size(QK_K);
                    } else if constexpr (INTER_SIZE == QK4_0) {
                        size = spacemit_kernels::div_round_up(src1_nelements, QK4_0) *
                               spacemit_kernels::q8_blk_size(QK4_0, true);
                    } else if constexpr (INTER_SIZE == 256) {
                        size = spacemit_kernels::div_round_up(src1_nelements, 256) *
                               spacemit_kernels::q8_hp_blk_size(256, true, true);
                    } else {
                        GGML_ABORT("unsupported block type");
                    }

                    size = GGML_PAD(size, sizeof(int64_t));

                    const int64_t ne02 = op->src[0]->ne[2];  // n_as, n_expert
                    // An expert may appear more than once in a token's IDs.
                    const int64_t row_capacity = ggml_nelements(op->src[2]);

                    const size_t sizeof_mmid_row_mapping = sizeof(int64_t);
                    size += sizeof_mmid_row_mapping * ne02 * (row_capacity + 1) + (ne02 + 1) * sizeof(int64_t);

                    size = GGML_PAD(size, sizeof(int64_t));

                    if constexpr (INTER_SIZE == 256 && !std::is_same_v<BLOC_TYPE, block_q2_K> &&
                                  !std::is_same_v<BLOC_TYPE, block_q3_K>) {
                        const size_t nbw1 = spacemit_kernels::div_round_up(op->src[1]->ne[0], 256) *
                                            (hp_aligned() ? spacemit_kernels::q8_hp_al_row_blk_size :
                                                            spacemit_kernels::q8_hp_blk_size(256, true, true));
                        size += mmid_m4_work_size(n_threads, op, nbw1);
                        if (hp_aligned()) {
                            size += spacemit_kernels::q8_hp_al_align;
                        }
                    }
                    if constexpr (INTER_SIZE == QK8_0 && (std::is_same_v<BLOC_TYPE, block_q8_0> ||
                                                          std::is_same_v<BLOC_TYPE, block_q6_K>)) {
                        const size_t nbw1 = spacemit_kernels::div_round_up(op->src[1]->ne[0], QK8_0) *
                                            spacemit_kernels::q8_m4al_row_blk_size;
                        size += mmid_m4_work_size(n_threads, op, nbw1) + spacemit_kernels::q8_hp_al_align;
                    }

                    return true;
                }
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        switch (op->op) {
            case GGML_OP_MUL_MAT:
                switch (op->src[0]->type) {
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                        forward_mul_mat(ctx, op);
                        return true;
                    case GGML_TYPE_F32:
                        if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
                            forward_mul_mat(ctx, op);
                            return true;
                        }
                        return false;
                    default:
                        // GGML_ABORT("fatal error: unsupported type for src0 in MUL_MAT");
                        return false;
                }
                break;
            case GGML_OP_MUL_MAT_ID:
                switch (op->src[0]->type) {
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                        forward_mul_mat_id(ctx, op);
                        return true;
                    default:
                        // GGML_ABORT("fatal error: unsupported type for src0 in MUL_MAT_ID");
                        return false;
                }
                break;
            default:
                // GGML_ABORT("fatal error");
                break;
        }
        return false;
    }

#if defined(RISCV64_SPACEMIT_IME2)
    // K3 estimates for the critical worker. Time is in ns unless marked ps.
    struct q8_ime2_cost_model {
        static constexpr int64_t bytes_per_kib                = 1024;
        static constexpr int64_t half_ns_per_ns               = 2;
        static constexpr int64_t ps_per_ns                    = 1000;
        static constexpr int64_t excess_bytes_per_ns          = 32;
        static constexpr int64_t pair_barrier_ns              = 109;

        static constexpr int64_t tg_quant_ns_per_k32          = 64;
        static constexpr int64_t tg_copy_ns_per_k32           = 283;
        static constexpr int64_t tg_dot_ns_per_k32            = 52;
        static constexpr int64_t tg_dot_fixed_ns              = 30;
        static constexpr int64_t tg_direct_ns_per_k32         = 314;
        static constexpr int64_t tg_direct_fixed_ns           = 90;
        static constexpr int64_t tg_launch_ns                 = 190;
        static constexpr int64_t tg_startup_fixed_ns          = 1600;
        static constexpr int64_t tg_startup_ns_per_k32        = 35;
        static constexpr int64_t tg_overlap_ns_per_k32        = 1;
        static constexpr int64_t tg_burst_bytes               = 32 * bytes_per_kib;

        static constexpr int64_t pp_quant_ns_per_k32          = 36;
        static constexpr int64_t pp_tcm_ns_per_k32            = 86;
        static constexpr int64_t pp_direct_half_ns_per_k32    = 197;
        static constexpr int64_t pp_dot_fixed_ns              = 120;
        static constexpr int64_t pp_scan_ns_per_k32           = 26;
        static constexpr int64_t pp_copy_fixed_ns             = 610;
        static constexpr int64_t pp_copy_ps_per_byte          = 90;
        static constexpr int64_t pp_extra_stream_ps_per_byte  = 12;
        static constexpr int64_t pp_startup_ns_per_stream     = 12000;
        static constexpr int64_t pp_burst_bytes               = 256 * bytes_per_kib;
    };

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

    static __attribute__((noinline)) q8_ime2_plan plan_q8_ime2(
            int64_t m, int64_t n, int64_t k_blocks, int64_t nth,
            int64_t a_stride, int64_t b_stride, int64_t workspace, int64_t tcm) {
        using model = q8_ime2_cost_model;
        constexpr int64_t panel        = q8_ime2_plan::panel_cols;
        constexpr int64_t growth       = 2;
        constexpr int     single_panel = 1;
        const int64_t wave        = nth * panel;
        const int64_t panel_bytes = panel * b_stride;
        q8_ime2_plan plan;
        if (nth != q8_ime2_plan::workers || tcm <= 0 || n <= 0 || k_blocks <= 0) {
            return plan;
        }

        if (m == q8_ime2_plan::gemv_rows) {
            if (workspace > tcm) {
                return plan;
            }
            const int64_t available = tcm - workspace;
            if (n % wave != 0) {
                plan.overlap_tail  = n > wave && n < wave + panel && panel_bytes <= available;
                plan.overlap_first = plan.overlap_tail;
                return plan;
            }

            const int64_t panels  = n / wave;
            const int64_t quant   = model::tg_quant_ns_per_k32 * spacemit_kernels::div_round_up(k_blocks, nth);
            const int64_t copy    = model::tg_copy_ns_per_k32 * k_blocks;
            const int64_t dot     = model::tg_dot_ns_per_k32 * k_blocks + model::tg_dot_fixed_ns;
            const int64_t stream  = panels * std::max(copy, dot);
            const int64_t startup = model::tg_startup_fixed_ns + dot + model::tg_startup_ns_per_k32 * k_blocks;
            int64_t best = quant + panels * (model::tg_direct_ns_per_k32 * k_blocks + model::tg_direct_fixed_ns);
            plan.direct_b = true;
            if (panel_bytes > available) {
                return plan;
            }

            // One worker per pair quantizes while its partner stages the first panel.
            constexpr int64_t workers_per_pair = 2;
            constexpr int64_t panels_per_sync  = 2;
            const int64_t waits   = spacemit_kernels::div_round_up(panels, panels_per_sync);
            const int64_t overlap = std::max(workers_per_pair * quant, copy) + stream - copy + startup +
                                    panels * (model::tg_launch_ns + model::tg_overlap_ns_per_k32 * k_blocks) +
                                    waits * model::pair_barrier_ns;
            if (overlap < best) {
                best = overlap;
                plan = { q8_ime2_plan::unsplit_n, q8_ime2_plan::shared_a, panel, false, true };
            }

            const int64_t burst = std::max<int64_t>(model::tg_burst_bytes, panel_bytes);
            constexpr int64_t round_ns = model::tg_launch_ns + model::pair_barrier_ns;
            int64_t rounds = panels;
            for (int64_t width = single_panel; ; width *= growth) {
                const int64_t extra = std::max<int64_t>(0, width * panel_bytes - burst);
                const int64_t cost  = quant + stream + startup + (width - single_panel) * copy +
                                      rounds * (round_ns + extra / model::excess_bytes_per_ns);
                if (cost < best) {
                    best = cost;
                    plan = { q8_ime2_plan::unsplit_n, q8_ime2_plan::shared_a, width * panel };
                }
                if (rounds % growth != 0 || growth * width * panel_bytes > available ||
                    width * copy >= (rounds / growth) * round_ns) {
                    break;
                }
                rounds /= growth;
            }
            return plan;
        }

        constexpr int64_t mr               = q8_ime2_plan::kernel_rows;
        constexpr int64_t max_tile_m       = 64;
        constexpr int64_t direct_a_divisor = 2;
        constexpr int     direct_width     = 0;
        constexpr int     double_panel     = 2;
        constexpr int     quad_panel       = 4;
        if (m % (nth * mr) != 0 || m <= 0) {
            return plan;
        }

        const int64_t rows   = m / nth;
        const int64_t panels = spacemit_kernels::div_round_up(n, panel);
        const int64_t calls  = (rows / mr) * panels;
        int64_t best = INT64_MAX;
        for (int64_t n_parts = q8_ime2_plan::unsplit_n; n_parts <= nth; n_parts *= growth) {
            const int64_t local_m = rows * n_parts;
            for (int64_t width : { direct_width, single_panel, double_panel, quad_panel }) {
                const bool    direct = width == direct_width;
                const int64_t tile_n = direct ? panel : width * panel;
                if (direct ? n_parts != q8_ime2_plan::unsplit_n : n % (tile_n * n_parts) != 0) {
                    continue;
                }
                const int64_t b_bytes = width * panel_bytes;
                if (mr * a_stride + b_bytes > tcm) {
                    continue;
                }
                const int64_t budget = direct ? tcm / direct_a_divisor : tcm - b_bytes;
                int64_t tile_m = mr;
                while (tile_m < max_tile_m && local_m % (growth * tile_m) == 0 && growth * tile_m * a_stride <= budget) {
                    tile_m *= growth;
                }
                const int64_t quant  = local_m * k_blocks * model::pp_quant_ns_per_k32;
                const int64_t sweeps = (local_m / tile_m) * (panels / n_parts);
                int64_t cost;
                if (direct) {
                    const int64_t dot = model::pp_direct_half_ns_per_k32 * k_blocks / model::half_ns_per_ns;
                    cost = quant + calls * (dot + model::pp_dot_fixed_ns) + sweeps * model::pp_scan_ns_per_k32 * k_blocks;
                } else {
                    const int64_t burst  = std::max(panel_bytes, model::pp_burst_bytes / n_parts);
                    const int64_t excess = std::max<int64_t>(0, b_bytes - burst);
                    const int64_t extra_streams = n_parts - q8_ime2_plan::unsplit_n;
                    const int64_t ps_per_byte = model::pp_copy_ps_per_byte + model::pp_extra_stream_ps_per_byte * extra_streams;
                    const int64_t copy = model::pp_copy_fixed_ns + b_bytes * ps_per_byte / model::ps_per_ns +
                                         excess / model::excess_bytes_per_ns;
                    const int64_t startup = model::pp_startup_ns_per_stream * n_parts;
                    const int64_t dot     = model::pp_tcm_ns_per_k32 * k_blocks + model::pp_dot_fixed_ns;
                    cost = quant + calls * dot + startup + sweeps / width * copy;
                }
                if (cost < best) {
                    best = cost;
                    plan = { n_parts, tile_m, tile_n, direct };
                }
            }
        }
        return plan;
    }
#endif

    // Other layouts and incomplete row groups retain the generic tiling paths.
    void forward_mul_mat(ggml::spacemit::context & ctx, ggml_tensor * op) const {
        constexpr size_t a_blk_len = INTER_SIZE;
        constexpr size_t b_blk_len = INTER_SIZE;

        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        int ith = ctx.ith;
        int nth = ctx.nth;

        [[maybe_unused]] const enum ggml_type type = src0->type;

        void *        w_data  = (void *) src0->data;
        const float * feature = (const float *) src1->data;
        float *       output  = (float *) dst->data;

        const int64_t gemm_m = ne11 * ne12 * ne13;
        const int64_t gemm_k = ne10;
        const int64_t gemm_n = ne01;

        const gemm_path_i8 & path = dense_ops_;
        if (!path.kernel) {
            GGML_ABORT("no kernel implementation found for the block type");
        }
        const auto & gemm_kernel      = path.kernel;
        const auto & quantize_a_i8_r1 = path.quantize_a_r1;
        const auto & quantize_a_i8_r4 = path.quantize_a_r4;
        const auto   a_pack_r4         = path.ap_r4;

        // Reserve the larger row stride for mixed r4_al groups and r1 tails.
        const int64_t block_stride_a = path.quantize_a_r4 ? path.row_stride_r4 : path.row_stride;

        const int64_t a_k_blks = spacemit_kernels::div_round_up(gemm_k, a_blk_len);
        const int64_t b_k_blks = spacemit_kernels::div_round_up(gemm_k, b_blk_len);

        const int64_t row_stride_a        = a_k_blks * block_stride_a;
        const int64_t gemm_workspace_size = GGML_PAD(gemm_m * row_stride_a, alignof(int64_t));

        if (ith == 0 && ctx.workspace_size < gemm_workspace_size) {
            GGML_ABORT("wsize less than gemm_workspace_size");
        }

        uintptr_t ws_ptr = reinterpret_cast<uintptr_t>(ctx.workspace);
        if (a_aligned()) {
            const int64_t ws_align = spacemit_kernels::q8_hp_al_align;
            ws_ptr                = (ws_ptr + ws_align - 1) & ~(uintptr_t) (ws_align - 1);
        }

        void *        tcm_buffer      = ctx.shared.data;
        const int64_t tcm_buffer_size = (int64_t) ctx.shared.size;

        auto * quant_a_buffer = reinterpret_cast<uint8_t *>(ws_ptr);

        constexpr int64_t row_align = 4;
        const int64_t     row_blks  = spacemit_kernels::div_round_up(gemm_m, row_align);

        const int64_t row_stride_b      = b_k_blks * get_repacked_block_type_size<BLOC_TYPE, INTER_SIZE, NB_COLS>();
        const int64_t per_mb_rows_wsize = row_align * row_stride_a;
        const int64_t per_nb_cols_wsize = NB_COLS * row_stride_b;

        const int64_t barrier_idx = static_cast<int64_t>(ith / 2);

        GGML_ASSERT(global_spine_env_info.init_barrier != nullptr);
        GGML_ASSERT(barrier_idx < static_cast<int64_t>(spine_init_barrier_count));
        spine_barrier_t * cur_barrier = &global_spine_env_info.init_barrier[barrier_idx];

        bool    direct_decode = false;
        bool    overlap_first = false;
        bool    overlap_tail  = false;
        int64_t staged_n_cols = NB_COLS;
#if defined(RISCV64_SPACEMIT_IME2)
        if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0> &&
                      NB_COLS == q8_ime2_plan::panel_cols && INTER_SIZE == QK8_0) {
            if (global_spine_env_info.use_ime2 && src0->type == GGML_TYPE_Q8_0 && nth == q8_ime2_plan::workers &&
                quantize_a_i8_r4 && tcm_buffer != nullptr) {
                const auto plan = plan_q8_ime2(gemm_m, gemm_n, b_k_blks, nth, row_stride_a, row_stride_b,
                                               gemm_workspace_size, tcm_buffer_size);
                if (plan.tile_m != q8_ime2_plan::shared_a) {
                    const bool direct_b   = plan.direct_b;
                    const int64_t n_parts = plan.n_parts;
                    const int64_t rows    = gemm_m / (nth / n_parts);
                    const int64_t tile_m  = plan.tile_m;
                    const int64_t tile_n  = plan.tile_n;
                    const int64_t a_bytes = tile_m * row_stride_a;
                    const int64_t b_bytes = direct_b ? 0 : tile_n * row_stride_b;
                    // Direct tiles share the same N32 panel across workers. Only packed activations occupy TCM.
                    auto * a = static_cast<uint8_t *>(tcm_buffer);
                    auto * b = a + a_bytes;
                    const int64_t n0 = ith % n_parts * tile_n;
                    const int64_t m0 = ith / n_parts * (direct_b ? tile_m : rows);
                    const int64_t step = direct_b ? nth : 1;
                    for (int64_t offset = 0; offset < rows; offset += tile_m) {
                        const int64_t m = m0 + offset * step;
                        for (int64_t i = 0; i < tile_m; i += row_align) {
                            const float * x = feature + (m + i) * gemm_k;
                            spacemit_kernels::rvv::quantize_q8_0_m4(x, gemm_k, a + i * row_stride_a);
                        }
                        for (int64_t n = n0; n < gemm_n; n += n_parts * tile_n) {
                            const int64_t count = std::min(tile_n, gemm_n - n);
                            const uint8_t * panel = static_cast<const uint8_t *>(w_data) + n * row_stride_b;
                            if (!direct_b) {
                                spacemit_kernels::rvv::memcpy1d(b, panel, b_bytes);
                                panel = b;
                            }
                            for (int64_t i = 0; i < tile_m; i += q8_ime2_plan::kernel_rows) {
                                spacemit_kernels::ime2::gemm_i8i8_m8_k32(a + i * row_stride_a, panel,
                                                                        output + (m + i) * gemm_n + n, count, b_k_blks, gemm_n);
                            }
                        }
                    }
                    return;
                }
                direct_decode = plan.direct_b;
                overlap_first = plan.overlap_first;
                overlap_tail  = plan.overlap_tail;
                staged_n_cols = plan.tile_n;
            }
        }
#endif

        if (gemm_m == 1) {
            const int64_t blk_stride_1row =
                q8_al_layout() ? (int64_t) spacemit_kernels::q8_blk_size(a_blk_len, true) : block_stride_a;
            // Even workers stage the first weight panels while the odd workers quantize disjoint K blocks.
            const int nquant          = overlap_first ? nth / 2 : nth;
            const int iquant          = overlap_first ? ith / 2 : ith;
            const int task_per_thread = spacemit_kernels::div_round_up(a_k_blks, nquant);
            const int a_blk_start     = iquant * task_per_thread;
            const int a_blk_end       = std::min(a_blk_start + task_per_thread, (int) a_k_blks);
            if (overlap_first && ith % 2 == 0) {
                const int64_t bytes = per_nb_cols_wsize;
                const int64_t panel = overlap_tail && ith == 0 ? nth : ith;
                auto *       dst = static_cast<uint8_t *>(tcm_buffer) + gemm_workspace_size;
                const auto * src = static_cast<const uint8_t *>(w_data) + panel * bytes;
                // q8_0x32_lane_arrange stores each group of eight columns as
                // two K16 halves. Include the entire first half and the valid
                // lanes of the second. Preserve the full K32 pitch for GEMV.
                constexpr size_t lanes = 8;
                constexpr size_t half_k = QK8_0 / 2;
                const size_t tail = overlap_tail && ith == 0 ? gemm_n - nth * NB_COLS : 0;
                const size_t used = NB_COLS * sizeof(ggml_fp16_t) + (lanes + tail) * half_k;
                if (tail && tail <= lanes && used <= __riscv_vsetvlmax_e8m2()) {
                    const int64_t pitch = bytes / b_k_blks;
                    for (int64_t i = 0; i < b_k_blks; ++i) {
                        const auto data = __riscv_vle8_v_u8m2(src + i * pitch, used);
                        __riscv_vse8_v_u8m2(dst + i * pitch, data, used);
                    }
                } else {
                    spacemit_kernels::rvv::memcpy1d(dst, src, bytes);
                }
            } else if (a_blk_start < a_blk_end) {
                quantize_a_i8_r1(a_blk_len, feature + a_blk_start * a_blk_len, (a_blk_end - a_blk_start) * a_blk_len,
                                  quant_a_buffer + a_blk_start * blk_stride_1row);
            }
        } else {
            int task_per_thread = spacemit_kernels::div_round_up(row_blks, nth);
            int m_row_blk_start = ith * task_per_thread;
            int m_row_blk_end   = std::min(m_row_blk_start + task_per_thread, (int) row_blks);
            for (int m_row_blk = m_row_blk_start; m_row_blk < m_row_blk_end; m_row_blk++) {
                int m_idx             = m_row_blk * row_align;
                int rows_tobe_handled = (gemm_m - m_idx) > row_align ? row_align : (gemm_m - m_idx);

                if (rows_tobe_handled == row_align && quantize_a_i8_r4 != nullptr) {
                    const float * a_row_ptr       = feature + m_idx * gemm_k;
                    auto *        quant_a_row_ptr = quant_a_buffer + m_idx * row_stride_a;
                    quantize_a_i8_r4(a_blk_len, a_row_ptr, gemm_k, quant_a_row_ptr);
                } else {
                    while (rows_tobe_handled) {
                        const float * a_row_ptr       = feature + m_idx * gemm_k;
                        auto *        quant_a_row_ptr = quant_a_buffer + m_idx * row_stride_a;
                        quantize_a_i8_r1(a_blk_len, a_row_ptr, gemm_k, quant_a_row_ptr);
                        rows_tobe_handled -= 1;
                        m_idx += 1;
                    }
                }
            }
        }

        ctx.sync();

        if (overlap_first || direct_decode) {
            auto * a = static_cast<uint8_t *>(tcm_buffer);
            auto * b = a + gemm_workspace_size;
            spacemit_kernels::rvv::memcpy1d(a, quant_a_buffer, gemm_workspace_size);
            const bool odd = ith % 2 != 0;
            const int64_t panel_bytes = NB_COLS * row_stride_b;
            if (overlap_tail) {
                // Worker 0 stages the padded ninth panel and writes only the valid tail columns.
                if (ith == 0) {
                    const int64_t tail = nth * NB_COLS;
                    gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, a, b, nullptr, output + tail, 1, gemm_n - tail, b_k_blks, gemm_n);
                }
                const auto * panel = odd || ith == 0 ? static_cast<const uint8_t *>(w_data) + ith * panel_bytes : b;
                gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, a, panel, nullptr, output + ith * NB_COLS, 1, NB_COLS, b_k_blks, gemm_n);
                return;
            }
            const int64_t panels = gemm_n / (nth * NB_COLS);
            for (int64_t i = 0; i < panels; ++i) {
                const int64_t n = (i * nth + ith) * NB_COLS;
                const auto * panel = static_cast<const uint8_t *>(w_data) + n * row_stride_b;
                if (overlap_first) {
                    if (i != 0 || odd) {
                        spacemit_kernels::rvv::memcpy1d(b, panel, panel_bytes);
                    }
                    panel = b;
                }
                const bool sync_pair = overlap_first && i % 2 == 0;
                if (sync_pair && odd) {
                    spine_barrier_wait(cur_barrier);
                }
                gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, a, panel, nullptr, output + n, 1, NB_COLS, b_k_blks, gemm_n);
                if (sync_pair && !odd) {
                    spine_barrier_wait(cur_barrier);
                }
            }
            return;
        }

        const int64_t gemm_m_stride     = gemm_n / gemm_m > 64 ? gemm_m : 16;
        const int64_t gemm_m_blocked    = spacemit_kernels::div_round_up(gemm_m, gemm_m_stride);
        const int64_t max_gemm_n_stride = spacemit_kernels::div_round_up(gemm_n * gemm_m_blocked, nth);

        int64_t gemm_n_stride = gemm_n;
        if (max_gemm_n_stride < gemm_n) {
            gemm_n_stride =
                std::min(gemm_n_stride, spacemit_kernels::div_round_up(max_gemm_n_stride, NB_COLS) * NB_COLS);
        }

        if (gemm_n_stride == gemm_n && tcm_buffer != nullptr && per_mb_rows_wsize <= tcm_buffer_size) {
            for (int64_t m_start = ith * row_align; m_start < gemm_m; m_start += row_align * nth) {
                uint8_t * b_col    = reinterpret_cast<uint8_t *>(w_data);
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

                int64_t m_row_real = std::min(gemm_m - m_start, row_align);

                spacemit_kernels::rvv::memcpy1d(tcm_buffer, quant_a_buffer + m_start * row_stride_a,
                                                m_row_real * row_stride_a);

                int64_t n_blk_real = 0;
                for (int64_t ni = 0; ni < gemm_n; ni += n_blk_real, b_col += n_blk_real * row_stride_b) {
                    n_blk_real = std::min(gemm_n - ni, (int64_t) NB_COLS);

                    uint8_t * a_row_ptr = (uint8_t *) tcm_buffer;
                    float *   c_blk     = output + m_start * gemm_n + ni;

                    int32_t rows_remaining = m_row_real;

                    while (rows_remaining > 0) {
                        auto rows_handled = gemm_kernel(rows_remaining >= 4 ? a_pack_r4 : spacemit_kernels::a_pack::r1,
                                                        b_blk_len, a_row_ptr, b_col, b_col_zp, c_blk, rows_remaining,
                                                        n_blk_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row_ptr += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }
            }
        } else if (tcm_buffer != nullptr && per_nb_cols_wsize <= tcm_buffer_size) {
            const int64_t staged_b_bytes = staged_n_cols * row_stride_b;
            uint8_t * a_row = quant_a_buffer;
            uint8_t * b_col = reinterpret_cast<uint8_t *>(tcm_buffer);
            if ((gemm_workspace_size + staged_b_bytes) <= tcm_buffer_size) {
                a_row = (uint8_t *) tcm_buffer;
                b_col = reinterpret_cast<uint8_t *>(tcm_buffer) + gemm_workspace_size;
            }
            uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

            // Direct IME-from-DRAM GEMV for Q4_0.
            if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> && INTER_SIZE == 256 && NB_COLS == 32) {
                if (gemm_m == 1 && a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                    constexpr int64_t tile_cols = 4 * NB_COLS;
                    for (int64_t ni = (int64_t) ith * tile_cols; ni < gemm_n; ni += tile_cols * nth) {
                        const int64_t nb_real  = std::min(gemm_n - ni, tile_cols);
                        uint8_t *     b_row    = reinterpret_cast<uint8_t *>(w_data) + ni * row_stride_b;
                        uint8_t *     b_row_zp = block_type_has_zp<BLOC_TYPE>() ? b_row : nullptr;
                        gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, a_row, b_row, b_row_zp, output + ni, 1,
                                    nb_real, b_k_blks, gemm_n);
                    }
                    return;
                }
            }

            const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);

            const auto staged_columns = [](int64_t count) {
                if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0> || std::is_same_v<BLOC_TYPE, block_q6_K>) {
                    // K blocks interleave all N32 rows. A partial output tile
                    // still needs every packed K block, including padded rows.
                    return (int64_t) GGML_PAD(count, NB_COLS);
                } else {
                    return count;
                }
            };
            const int64_t ni0     = (int64_t) ith * staged_n_cols;
            const bool    active0 = ni0 < gemm_n;
            const int64_t nb0     = active0 ? std::min(gemm_n - ni0, staged_n_cols) : 0;

            if (ith % 2 == 0 && active0) {
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                staged_columns(nb0) * row_stride_b);
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
            }

            if (has_pair) {
                spine_barrier_wait(cur_barrier);
            }

            if (ith % 2 != 0 && active0) {
                if (a_row != quant_a_buffer) {
                    spacemit_kernels::rvv::memcpy1d(a_row, quant_a_buffer, gemm_workspace_size);
                }
                spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + ni0 * row_stride_b,
                                                staged_columns(nb0) * row_stride_b);
            }

            const int64_t base_start = (int64_t) (ith & ~1) * staged_n_cols;
            const int64_t lane_off   = (int64_t) (ith & 1) * staged_n_cols;
            for (int64_t base = base_start; base < gemm_n; base += staged_n_cols * nth) {
                const int64_t ni      = base + lane_off;
                const bool    active  = ni < gemm_n;
                const int64_t nb_real = active ? std::min(gemm_n - ni, staged_n_cols) : 0;

                if (has_pair && ith % 2 != 0) {
                    spine_barrier_wait(cur_barrier);
                }

                if (active) {
                    int64_t rows_remaining = gemm_m;
                    float * c_blk          = output + ni;
                    auto *  a_row_cur      = a_row;

                    while (rows_remaining > 0) {
                        auto rows_handled = gemm_kernel(rows_remaining >= 4 ? a_pack_r4 : spacemit_kernels::a_pack::r1,
                                                        b_blk_len, a_row_cur, b_col, b_col_zp, c_blk, rows_remaining,
                                                        nb_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row_cur += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }

                }

                if (has_pair && ith % 2 == 0) {
                    spine_barrier_wait(cur_barrier);
                }

                const int64_t next_ni = ni + staged_n_cols * nth;
                if (next_ni < gemm_n) {
                    const int64_t next_nb = std::min(gemm_n - next_ni, staged_n_cols);
                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(w_data) + next_ni * row_stride_b,
                                                    staged_columns(next_nb) * row_stride_b);
                }
            }

        } else {
            const int64_t task_count_m = spacemit_kernels::div_round_up(gemm_m, gemm_m_stride);
            const int64_t task_count_n = spacemit_kernels::div_round_up(gemm_n, gemm_n_stride);

            int64_t task_count      = task_count_m * task_count_n;
            int64_t task_per_thread = (task_count + nth - 1) / nth;
            int64_t start           = ith * task_per_thread;
            int64_t end             = std::min((ith + 1) * task_per_thread, task_count);
            for (int64_t compute_idx = start; compute_idx < end; compute_idx++) {
                const auto tid_n = compute_idx / task_count_m;
                const auto tid_m = compute_idx % task_count_m;

                const int64_t m_start = tid_m * gemm_m_stride;
                const int64_t m_count = std::min(gemm_m - m_start, (int64_t) gemm_m_stride);

                const int64_t n_start = tid_n * gemm_n_stride;
                const int64_t n_count = std::min(gemm_n - n_start, (int64_t) gemm_n_stride);

                const int64_t n_blk = m_count == 1 ? n_count : NB_COLS;

                uint8_t * b_col    = reinterpret_cast<uint8_t *>(w_data) + n_start * row_stride_b;
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

                int64_t n_blk_real = 0;
                for (int64_t ni = 0; ni < n_count; ni += n_blk_real, b_col += n_blk_real * row_stride_b) {
                    n_blk_real = std::min(n_count - ni, n_blk);

                    uint8_t * a_row = quant_a_buffer + m_start * row_stride_a;

                    float * c_blk = output + m_start * gemm_n + n_start + ni;

                    int64_t rows_remaining = m_count;

                    uint8_t * b_col_cur    = b_col;
                    uint8_t * b_col_zp_cur = b_col_zp;

                    while (rows_remaining > 0) {
                        auto rows_handled = gemm_kernel(rows_remaining >= 4 ? a_pack_r4 : spacemit_kernels::a_pack::r1,
                                                        b_blk_len, a_row, b_col_cur, b_col_zp_cur, c_blk,
                                                        rows_remaining, n_blk_real, b_k_blks, gemm_n);

                        c_blk += rows_handled * gemm_n;
                        a_row += rows_handled * row_stride_a;

                        rows_remaining -= rows_handled;
                    }
                }
            }
        }
    }

    void forward_mul_mat_id(ggml::spacemit::context & ctx, ggml_tensor * op) const {
        constexpr size_t a_blk_len = INTER_SIZE;
        constexpr size_t b_blk_len = INTER_SIZE;

        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        ggml_tensor *       dst  = op;

        GGML_TENSOR_BINARY_OP_LOCALS

        int ith = ctx.ith;
        int nth = ctx.nth;

        // row groups
        const int n_ids = ids->ne[0];  // n_expert_used
        const int n_as  = ne02;        // n_expert

        struct mmid_row_mapping {
            int32_t i1;
            int32_t i2;
        };

        const gemm_path_i8 & path = moe_ops_;
        if (!path.kernel) {
            GGML_ABORT("no kernel implementation found for the block type");
        }
        // A single token can still form an M4 group through repeated expert IDs.
        const bool use_q4k_prepack = ne12 != 1;
        auto gemm_kernel         = path.kernel;
        auto gemm_rows_kernel_m2 = path.gemm_rows;
        if constexpr (std::is_same_v<BLOC_TYPE, block_q4_K> && INTER_SIZE == 256) {
            if (!use_q4k_prepack) {
                gemm_kernel         = spacemit_kernels::ime2::gemm_i8i4_k256;
                gemm_rows_kernel_m2 = nullptr;
            }
        }
        const auto & quantize_a_i8_r1   = path.quantize_a_r1;
        const auto & quantize_a_i8_r4   = path.quantize_a_r4;
        const auto   a_pack_r4          = path.ap_r4;
        const auto   a_pack_r8          = spacemit_kernels::a_pack::r8;

        const size_t block_stride_a = path.row_stride;

        const size_t a_k_blks = spacemit_kernels::div_round_up(ne10, a_blk_len);
        const size_t b_k_blks = spacemit_kernels::div_round_up(ne10, b_blk_len);

        const size_t nbw1                = a_k_blks * block_stride_a;
        const size_t nbw2                = ne11 * nbw1;
        const size_t nbw3                = nbw2 * ne12;
        const size_t gemm_workspace_size = GGML_PAD(nbw3, alignof(int64_t));

        const uintptr_t ws_ptr         = reinterpret_cast<uintptr_t>(ctx.workspace);
        auto *          quant_a_buffer = reinterpret_cast<uint8_t *>(ws_ptr);

        bool pad8_all = false;
        if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> && INTER_SIZE == 256) {
            // Skip M8 tail padding for the validated K=2048, N=512 projection
            // with broadcast activations and 2-4 tokens. Full M8 groups remain
            // eligible. Wider projections retain their existing padding policy.
            const bool small_token_batch = ids->ne[1] >= 2 && ids->ne[1] <= 4;
            const bool narrow_broadcast_shape = ne00 == 2048 && ne01 == 512 && ne11 == 1;
            const bool skip_m8_tail_padding = small_token_batch && narrow_broadcast_shape;
            pad8_all = ids->ne[1] > 1 && quantize_a_i8_r4 != nullptr && ne01 % 32 == 0 && hp_aligned() &&
                       !skip_m8_tail_padding;
        }

        // Down projection has one input row per route. Full groups are packed
        // directly from FP32. Only the ungrouped rows need the r1 format.
        const bool tails_only = std::is_same_v<BLOC_TYPE, block_q4_K> && INTER_SIZE == 256 &&
                                quantize_a_i8_r4 && ne01 % 32 == 0 && ne11 == n_ids && ne11 > 1 && ne12 > 1;
        if (!pad8_all && ne11 == 1) {
            for (int64_t ii = ith; ii < ne12 * a_k_blks; ii += nth) {
                int64_t i12       = ii / a_k_blks;
                int64_t ak_blk_id = ii % a_k_blks;
                quantize_a_i8_r1(a_blk_len, (float *) ((char *) src1->data + i12 * nb12) + ak_blk_id * a_blk_len,
                                  a_blk_len, quant_a_buffer + i12 * nbw2 + ak_blk_id * block_stride_a);
            }
        } else if (!pad8_all && !tails_only) {
            for (int64_t ii = ith; ii < ne12 * ne11; ii += nth) {
                int64_t i12 = ii / ne11;
                int64_t i11 = ii % ne11;
                quantize_a_i8_r1(a_blk_len, (float *) ((char *) src1->data + i12 * nb12 + i11 * nb11), ne10,
                                  quant_a_buffer + i12 * nbw2 + i11 * nbw1);
            }
        }

        const int64_t row_capacity = (int64_t) n_ids * ids->ne[1];
#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * row_capacity + (i1)]

        int64_t *          matrix_row_counts       = (int64_t *) (ws_ptr + gemm_workspace_size);
        int32_t *          valid_ep_count          = (int32_t *) (matrix_row_counts + n_as);
        int32_t *          valid_act_count         = (int32_t *) (valid_ep_count + 1);
        int64_t *          valid_matrix_row_counts = (int64_t *) (valid_act_count + 1);
        mmid_row_mapping * matrix_rows             = (mmid_row_mapping *) (valid_matrix_row_counts + n_as);

        const bool use_m4  = quantize_a_i8_r4 != nullptr && ne01 % 32 == 0;
        bool use_m8 = false;
        if constexpr (std::is_same_v<BLOC_TYPE, block_q4_0> && INTER_SIZE == 256) {
            use_m8 = use_m4 && hp_aligned();
        }
        const size_t m8_grp_bytes = a_k_blks * spacemit_kernels::q8_hp_m8_blk_size;
        const int64_t n_rows_all = (int64_t) n_ids * ids->ne[1];
        auto align64 = [](uintptr_t p) { return (p + 63) & ~(uintptr_t) 63; };
        const size_t nbw1_m4 = hp_aligned()   ? a_k_blks * spacemit_kernels::q8_hp_al_row_blk_size :
                               q8_al_layout() ? a_k_blks * path.row_stride_r4 :
                                                nbw1;
        uintptr_t m4_ptr     = align64(reinterpret_cast<uintptr_t>(matrix_rows + n_as * row_capacity));
        if (hp_aligned() || q8_al_layout()) {
            m4_ptr = (m4_ptr + spacemit_kernels::q8_hp_al_align - 1) & ~(uintptr_t) (spacemit_kernels::q8_hp_al_align - 1);
        }
        uint8_t * m4_quant         = reinterpret_cast<uint8_t *>(m4_ptr);
        m4_ptr = align64(m4_ptr + n_rows_all * nbw1_m4 + n_as * (spacemit_kernels::q8_hp_al_align + 8 * nbw1_m4));
        int64_t * m4_expert_offset = reinterpret_cast<int64_t *>(m4_ptr);
        m4_ptr                     = align64(m4_ptr + n_as * sizeof(int64_t));
        int64_t * m4_n_groups      = reinterpret_cast<int64_t *>(m4_ptr);
        int32_t * m4_groups        = reinterpret_cast<int32_t *>(m4_n_groups + 1);
        m4_ptr = align64(m4_ptr + sizeof(int64_t) + (n_rows_all / 4 + 1 + n_as) * 3 * sizeof(int32_t));
        const size_t m4_scratch_sz = GGML_PAD((8 * ne10 + 8 * ne01) * sizeof(float), 64);
        float *      m4_a_f32      = reinterpret_cast<float *>(m4_ptr + ith * m4_scratch_sz);
        float *      m4_c_tmp      = m4_a_f32 + 8 * ne10;
        if (use_m4 && ith == 0) {
            GGML_ASSERT(m4_ptr + nth * m4_scratch_sz <= reinterpret_cast<uintptr_t>(ctx.workspace) + ctx.workspace_size);
        }

        if (ith == 0) {
            // initialize matrix_row_counts
            memset(matrix_row_counts, 0, n_as * sizeof(int64_t));

            // group rows by src0 matrix
            for (int32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                for (int32_t id = 0; id < n_ids; ++id) {
                    const int32_t i02 =
                        *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);

                    GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                    if (i02 == -1) {
                        memset((char *) dst->data + id * nb1 + iid1 * nb2, 0, ne0 * sizeof(float));
                        continue;
                    }

                    MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = { id, iid1 };
                    matrix_row_counts[i02] += 1;
                }
            }

            int32_t valid_ep_count_t  = 0;
            int32_t valid_act_count_t = 0;
            for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                const int64_t cne1 = matrix_row_counts[cur_a];
                if (cne1 == 0) {
                    continue;
                }
                valid_matrix_row_counts[valid_ep_count_t] = cur_a;
                valid_act_count_t += cne1;
                valid_ep_count_t += 1;
            }
            valid_ep_count[0]  = valid_ep_count_t;
            valid_act_count[0] = valid_act_count_t;

            if (use_m4) {
                int64_t n_groups = 0;
                int64_t offset   = 0;
                for (int cur_a = 0; cur_a < n_as; ++cur_a) {
                    const int64_t cne1 = matrix_row_counts[cur_a];
                    offset = (offset + spacemit_kernels::q8_hp_al_align - 1) & ~(int64_t) (spacemit_kernels::q8_hp_al_align - 1);
                    m4_expert_offset[cur_a] = offset;
                    int64_t r = 0;
                    for (; use_m8 && r + 8 <= cne1; r += 8) {
                        m4_groups[3 * n_groups + 0] = cur_a;
                        m4_groups[3 * n_groups + 1] = (int32_t) r;
                        m4_groups[3 * n_groups + 2] = 8;
                        n_groups++;
                        offset += m8_grp_bytes;
                    }
                    if (pad8_all && r < cne1) {
                        m4_groups[3 * n_groups + 0] = cur_a;
                        m4_groups[3 * n_groups + 1] = (int32_t) r;
                        m4_groups[3 * n_groups + 2] = (int32_t) (cne1 - r);
                        n_groups++;
                        offset += m8_grp_bytes;
                        r = cne1;
                    }
                    for (; r + 4 <= cne1; r += 4) {
                        m4_groups[3 * n_groups + 0] = cur_a;
                        m4_groups[3 * n_groups + 1] = (int32_t) r;
                        m4_groups[3 * n_groups + 2] = 4;
                        n_groups++;
                        offset += 4 * nbw1_m4;
                    }
                }
                m4_n_groups[0] = n_groups;
            }

        }

        const int64_t barrier_idx = static_cast<int64_t>(ith / 2);

        GGML_ASSERT(global_spine_env_info.init_barrier != nullptr);
        GGML_ASSERT(barrier_idx < static_cast<int64_t>(spine_init_barrier_count));
        spine_barrier_t * cur_barrier = &global_spine_env_info.init_barrier[barrier_idx];

        ctx.sync();

        if (tails_only) {
            for (int64_t vi = ith; vi < valid_ep_count[0]; vi += nth) {
                const int64_t expert = valid_matrix_row_counts[vi];
                const int64_t rows   = matrix_row_counts[expert];
                for (int64_t r = rows - rows % 4; r < rows; ++r) {
                    const mmid_row_mapping rm = MMID_MATRIX_ROW(expert, r);
                    const auto * src = (const float *) ((const char *) src1->data + rm.i1 * nb11 + rm.i2 * nb12);
                    quantize_a_i8_r1(a_blk_len, src, ne10, quant_a_buffer + rm.i1 * nbw1 + rm.i2 * nbw2);
                }
            }
        }
        if (use_m4 && (m4_n_groups[0] > 0 || tails_only)) {
            const int64_t n_groups = m4_n_groups[0];
            for (int64_t gi = ith; gi < n_groups; gi += nth) {
                const int     cur_a = m4_groups[3 * gi + 0];
                const int64_t r0    = m4_groups[3 * gi + 1];
                const int     nr    = m4_groups[3 * gi + 2];
                if constexpr (std::is_same_v<BLOC_TYPE, block_q4_K> && INTER_SIZE == 256) {
                    const float * rows[4];
                    for (int r = 0; r < 4; ++r) {
                        const mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, r0 + r);
                        rows[r] = (const float *) ((const char *) src1->data + (rm.i1 % ne11) * nb11 + rm.i2 * nb12);
                    }
                    auto * out = m4_quant + m4_expert_offset[cur_a] + r0 * nbw1_m4;
                    spacemit_kernels::rvv::quantize_a_i8_r4_hp_rows(a_blk_len, rows, ne10, out);
                    if (use_q4k_prepack) {
                        spacemit_kernels::ime2::pack_q4k_m4(out, a_k_blks);
                    }
                    continue;
                }
                for (int r = 0; r < nr; ++r) {
                    const mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, r0 + r);
                    const float * src = (const float *) ((const char *) src1->data + (rm.i1 % ne11) * nb11 + rm.i2 * nb12);
                    memcpy(m4_a_f32 + r * ne10, src, ne10 * sizeof(float));
                }
                const int64_t n8  = use_m8 ? std::min<int64_t>(r0, (matrix_row_counts[cur_a] / 8) * 8) / 8 : 0;
                uint8_t *     out = m4_quant + m4_expert_offset[cur_a] + n8 * m8_grp_bytes + (r0 - n8 * 8) * nbw1_m4;
                if (nr < 8 && pad8_all) {
                    memset(m4_a_f32 + nr * ne10, 0, (8 - nr) * ne10 * sizeof(float));
                    spacemit_kernels::rvv::quantize_a_i8_r8_hp(a_blk_len, m4_a_f32, ne10, out);
                } else if (nr == 8) {
                    spacemit_kernels::rvv::quantize_a_i8_r8_hp(a_blk_len, m4_a_f32, ne10, out);
                } else {
                    quantize_a_i8_r4(a_blk_len, m4_a_f32, ne10, out);
                }
            }
            ctx.sync();
        }

        const size_t row_stride_b      = b_k_blks * get_repacked_block_type_size<BLOC_TYPE, INTER_SIZE, NB_COLS>();
        const size_t expert_b_stride   = ne01 * row_stride_b;
        const size_t per_nb_cols_wsize = NB_COLS * row_stride_b;

        std::array<const uint8_t *, 2> src_workspaces;
        std::array<float *, 2>         dst_workspaces;

        const int64_t tcm_buffer_size = (int64_t) ctx.shared.size;
        void *        tcm_buffer      = ctx.shared.data;

        const auto valid_ep_count_t  = valid_ep_count[0];
        const auto valid_act_count_t = valid_act_count[0];

        int nth_es = 1;
        int nth_n  = nth;

        int ith_es = ith % nth_es;
        int ith_n  = (ith / nth_es) % nth_n;

        if (!pad8_all && valid_ep_count_t % nth == 0 && tcm_buffer != nullptr && valid_ep_count_t == n_as &&
            valid_act_count_t == n_as && per_nb_cols_wsize <= tcm_buffer_size) {
            const bool has_pair = ((ith & 1) != 0) || (ith + 1 < nth);

            for (int64_t valid_id = ith; valid_id < valid_ep_count_t; valid_id += nth) {
                const int64_t cur_a = valid_matrix_row_counts[valid_id];

                auto * src0_cur = (uint8_t *) src0->data + cur_a * expert_b_stride;

                mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, 0);
                const int        id          = row_mapping.i1;
                const int64_t    i11         = id % ne11;
                const int64_t    i12         = row_mapping.i2;
                const int64_t    i1          = id;
                const int64_t    i2          = i12;

                auto *  src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);
                float * c_blk    = (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2));

                uint8_t * a_row = src1_col;
                uint8_t * b_col = reinterpret_cast<uint8_t *>(tcm_buffer);
                if ((nbw1 + per_nb_cols_wsize) <= tcm_buffer_size) {
                    a_row = (uint8_t *) tcm_buffer;
                    b_col = reinterpret_cast<uint8_t *>(tcm_buffer) + nbw1;
                }
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? b_col : nullptr;

                if (ith % 2 == 0) {
                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(src0_cur), per_nb_cols_wsize);

                    if (a_row != src1_col) {
                        spacemit_kernels::rvv::memcpy1d(a_row, src1_col, nbw1);
                    }
                }

                if (has_pair) {
                    spine_barrier_wait(cur_barrier);
                }

                if (ith % 2 != 0) {
                    if (a_row != src1_col) {
                        spacemit_kernels::rvv::memcpy1d(a_row, src1_col, nbw1);
                    }

                    spacemit_kernels::rvv::memcpy1d(b_col, reinterpret_cast<uint8_t *>(src0_cur), per_nb_cols_wsize);
                }

                int64_t nb_real = std::min(ne01, NB_COLS);
                for (int64_t ni = 0; ni < ne01; ni += NB_COLS) {
                    if (has_pair && ith % 2 != 0) {
                        spine_barrier_wait(cur_barrier);
                    }

                    gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, a_row, b_col, b_col_zp, c_blk + ni, 1,
                                nb_real, b_k_blks, ne01);

                    if (has_pair && ith % 2 == 0) {
                        spine_barrier_wait(cur_barrier);
                    }

                    const int64_t next_ni = ni + NB_COLS;
                    if (next_ni < ne01) {
                        nb_real = std::min(ne01 - next_ni, NB_COLS);
                        spacemit_kernels::rvv::memcpy1d(
                            b_col, reinterpret_cast<uint8_t *>(src0_cur) + next_ni * row_stride_b, per_nb_cols_wsize);
                    }
                }
            }
        } else {
            const bool q4k = std::is_same_v<BLOC_TYPE, block_q4_K> && INTER_SIZE == 256 && use_m4;
            const bool split_experts = q4k && nth == 8 && ne01 % (nth * NB_COLS) == 0 &&
                                       ne12 >= 16 && valid_ep_count_t >= 16 && n_as >= 16;
            int64_t load[2] = {};
            for (int64_t valid_id = ith_es; valid_id < valid_ep_count_t; valid_id += nth_es) {
                const int64_t cur_a = valid_matrix_row_counts[valid_id];
                const int64_t cne1  = matrix_row_counts[cur_a];

                if (split_experts) {
                    // Two interleaved teams split N independently. Charge each panel load and the M4/M2/M1 calls.
                    const int team = load[0] <= load[1] ? 0 : 1;
                    load[team] += 3 + 4 * (cne1 / 4) + 3 * (cne1 % 4 / 2) + 2 * (cne1 % 2);
                    if (ith % 2 != team) {
                        continue;
                    }
                    nth_n = nth / 2;
                    ith_n = ith / 2;
                }

                int64_t src1_cur_start = 0;
                int64_t src1_cur_end   = cne1;

                int64_t src0_cur_start = (ith_n * ne01) / nth_n;
                int64_t src0_cur_end   = MIN(((ith_n + 1) * ne01) / nth_n, ne01);

                if (src1_cur_start >= src1_cur_end || src0_cur_start >= src0_cur_end) {
                    continue;
                }

                src0_cur_start =
                    (src0_cur_start % NB_COLS) ? src0_cur_start + NB_COLS - (src0_cur_start % NB_COLS) : src0_cur_start;
                src0_cur_end =
                    (src0_cur_end % NB_COLS) ? src0_cur_end + NB_COLS - (src0_cur_end % NB_COLS) : src0_cur_end;

                auto *    src0_cur = (uint8_t *) src0->data + cur_a * expert_b_stride + src0_cur_start * row_stride_b;
                uint8_t * b_col_zp = block_type_has_zp<BLOC_TYPE>() ? src0_cur : nullptr;

                size_t extra_tcm_buffer_size = tcm_buffer_size;
                void * extra_tcm_buffer      = tcm_buffer;

                if (tcm_buffer != nullptr && (src1_cur_end - src1_cur_start) >= 4 &&
                    (src0_cur_end - src0_cur_start) * row_stride_b <= tcm_buffer_size) {
                    spacemit_kernels::rvv::memcpy1d(tcm_buffer, src0_cur,
                                                    (src0_cur_end - src0_cur_start) * row_stride_b);
                    src0_cur = reinterpret_cast<uint8_t *>(tcm_buffer);
                    b_col_zp = block_type_has_zp<BLOC_TYPE>() ? src0_cur : nullptr;
                    extra_tcm_buffer_size -= (src0_cur_end - src0_cur_start) * row_stride_b;
                    extra_tcm_buffer = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(tcm_buffer) +
                                                                (src0_cur_end - src0_cur_start) * row_stride_b);
                }

                int ir1 = src1_cur_start;

                const int64_t n_cols = src0_cur_end - src0_cur_start;
                if (pad8_all) {
                    GGML_ASSERT(use_m8 && n_cols % 32 == 0);
                }
                if (use_m4 && n_cols % 32 == 0 && (cne1 >= 4 || pad8_all)) {
                    const uint8_t * a_grp = m4_quant + m4_expert_offset[cur_a];
                    for (; use_m8 && ir1 + 8 <= src1_cur_end; ir1 += 8, a_grp += m8_grp_bytes) {
                        gemm_kernel(a_pack_r8, b_blk_len, a_grp, src0_cur, nullptr, m4_c_tmp, 8, n_cols, b_k_blks,
                                    n_cols);
                        for (int r = 0; r < 8; ++r) {
                            const mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, ir1 + r);
                            float * dst_row = (float *) ((char *) dst->data + (rm.i1 * nb1 + rm.i2 * nb2)) + src0_cur_start;
                            memcpy(dst_row, m4_c_tmp + r * n_cols, n_cols * sizeof(float));
                        }
                    }
                    if (pad8_all && ir1 < src1_cur_end) {
                        const int nr = (int) (src1_cur_end - ir1);
                        gemm_kernel(a_pack_r8, b_blk_len, a_grp, src0_cur, nullptr, m4_c_tmp, 8, n_cols, b_k_blks,
                                    n_cols);
                        for (int r = 0; r < nr; ++r) {
                            const mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, ir1 + r);
                            float * dst_row = (float *) ((char *) dst->data + (rm.i1 * nb1 + rm.i2 * nb2)) + src0_cur_start;
                            memcpy(dst_row, m4_c_tmp + r * n_cols, n_cols * sizeof(float));
                        }
                        ir1 = src1_cur_end;
                    }
                    for (; ir1 + 4 <= src1_cur_end; ir1 += 4, a_grp += 4 * nbw1_m4) {
                        gemm_kernel(a_pack_r4, b_blk_len, a_grp, src0_cur, b_col_zp, m4_c_tmp, 4, n_cols, b_k_blks,
                                    n_cols);
                        for (int r = 0; r < 4; ++r) {
                            const mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, ir1 + r);
                            float * dst_row = (float *) ((char *) dst->data + (rm.i1 * nb1 + rm.i2 * nb2)) + src0_cur_start;
                            memcpy(dst_row, m4_c_tmp + r * n_cols, n_cols * sizeof(float));
                        }
                    }
                }

                if (extra_tcm_buffer_size >= nbw1 && extra_tcm_buffer != nullptr) {
                    int64_t quant_a_tile_size = extra_tcm_buffer_size / nbw1;
                    do {
                        quant_a_tile_size = MIN(quant_a_tile_size, src1_cur_end - ir1);

                        uint8_t * quant_a_tile_buffer = reinterpret_cast<uint8_t *>(extra_tcm_buffer);

                        int iir1 = ir1;
                        for (; iir1 < (ir1 + quant_a_tile_size); ++iir1) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, iir1);

                            const int id = row_mapping.i1;  // selected expert index

                            const int64_t i11 = id % ne11;
                            const int64_t i12 = row_mapping.i2;  // row index in src1

                            auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);
                            spacemit_kernels::rvv::memcpy1d(quant_a_tile_buffer, src1_col, nbw1);
                            quant_a_tile_buffer = quant_a_tile_buffer + nbw1;
                        }

                        quant_a_tile_buffer = reinterpret_cast<uint8_t *>(extra_tcm_buffer);
                        iir1                = ir1;

                        if (gemm_rows_kernel_m2 != nullptr) {
                            for (; iir1 < (ir1 + quant_a_tile_size - 1); iir1 += 2, quant_a_tile_buffer += 2 * nbw1) {
                                mmid_row_mapping row_mapping_0 = MMID_MATRIX_ROW(cur_a, iir1);
                                mmid_row_mapping row_mapping_1 = MMID_MATRIX_ROW(cur_a, iir1 + 1);

                                src_workspaces[0] = quant_a_tile_buffer;
                                src_workspaces[1] = quant_a_tile_buffer + nbw1;

                                dst_workspaces[0] =
                                    (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2)) +
                                    src0_cur_start;
                                dst_workspaces[1] = (float *) ((char *) dst->data +
                                                               ((row_mapping_1.i1) * nb1 + (row_mapping_1.i2) * nb2)) +
                                                    src0_cur_start;
                                gemm_rows_kernel_m2(spacemit_kernels::a_pack::r1, b_blk_len, src_workspaces.data(),
                                                   src0_cur, b_col_zp, dst_workspaces.data(), 1,
                                                   src0_cur_end - src0_cur_start, b_k_blks, ne01);
                            }
                        }

                        for (; iir1 < (ir1 + quant_a_tile_size); iir1++, quant_a_tile_buffer += nbw1) {
                            mmid_row_mapping row_mapping_0 = MMID_MATRIX_ROW(cur_a, iir1);

                            float * y = (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2)) +
                                        src0_cur_start;
                            gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, quant_a_tile_buffer, src0_cur,
                                        b_col_zp, y, 1, src0_cur_end - src0_cur_start, b_k_blks, ne01);
                        }

                        ir1 += quant_a_tile_size;
                    } while (ir1 < src1_cur_end);
                } else {
                    if (gemm_rows_kernel_m2 != nullptr) {
                        for (; ir1 < src1_cur_end - 1; ir1 += 2) {
                            for (int iir1 = 0; iir1 < 2; ++iir1) {
                                mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + iir1);

                                const int id = row_mapping.i1;  // selected expert index

                                const int64_t i11 = id % ne11;
                                const int64_t i12 = row_mapping.i2;  // row index in src1

                                const int64_t i1 = id;               // selected expert index
                                const int64_t i2 = i12;              // row

                                src_workspaces[iir1] = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                                dst_workspaces[iir1] =
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start;
                            }

                            gemm_rows_kernel_m2(spacemit_kernels::a_pack::r1, b_blk_len, src_workspaces.data(),
                                               src0_cur, b_col_zp, dst_workspaces.data(), 1,
                                               src0_cur_end - src0_cur_start, b_k_blks, ne01);
                        }
                    }

                    for (; ir1 < src1_cur_end; ir1++) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                        const int id = row_mapping.i1;  // selected expert index

                        const int64_t i11 = id % ne11;
                        const int64_t i12 = row_mapping.i2;  // row index in src1

                        const int64_t i1 = id;               // selected expert index
                        const int64_t i2 = i12;              // row

                        auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                        float * y = (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start;
                        gemm_kernel(spacemit_kernels::a_pack::r1, b_blk_len, src1_col, src0_cur, b_col_zp, y, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                    }
                }
            }
        }

#undef MMID_MATRIX_ROW
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) const override {
        GGML_LOG_DEBUG("%s: repack tensor %s with %s_%dx%d\n", __func__, t->name, ggml_type_name(t->type),
                       (int) NB_COLS, (int) INTER_SIZE);
#ifdef GGML_SPACEMIT_REPACK_PARALLEL
        // the expert stride the kernels use: ne01 * b_k_blks * repacked block size (forward_mul_mat_id)
        const size_t dst_slab = (size_t) t->ne[1] * (size_t) ((t->ne[0] + INTER_SIZE - 1) / INTER_SIZE) *
                                get_repacked_block_type_size<BLOC_TYPE, INTER_SIZE, NB_COLS>();
        int ret = 0;
        if (repack_experts_parallel(
                t, data, data_size, dst_slab,
                [](ggml_tensor * v, const void * d, size_t n) {
                    return ggml::cpu::riscv64_spacemit::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(v, d, n);
                },
                ret)) {
            return ret;
        }
#endif
        return ggml::cpu::riscv64_spacemit::repack<BLOC_TYPE, INTER_SIZE, NB_COLS>(t, data, data_size);
    }
};

#if defined(RISCV64_SPACEMIT_IME2)
static bool flash_attn_ext_f16_tiled_use_ime2(int64_t dk, int64_t dv) {
    return global_spine_env_info.use_ime2 && dk % 8 == 0 && dv % 32 == 0;
}
#endif

static bool repeat_matrix_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    return x && x->type == GGML_TYPE_F32 && op->type == x->type && ggml_is_matrix(x) && ggml_is_matrix(op) &&
           x->ne[0] == op->ne[0] && x->ne[1] > 1 && op->ne[1] > x->ne[1] && op->ne[1] % x->ne[1] == 0 &&
           ggml_is_contiguous(x) && ggml_is_contiguous(op);
}

static bool strided_f16_cast_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    return x && op->src[1] == op && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16 &&
           x->nb[0] == sizeof(float) && !ggml_is_contiguous(x) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(op, x);
}

static void forward_strided_f16_cast(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const int64_t rows = ggml_nrows(x);
    for (int64_t i = rows * ctx.ith / ctx.nth; i < rows * (ctx.ith + 1) / ctx.nth; ++i) {
        const int64_t plane = i / x->ne[1];
        const size_t offset = (i % x->ne[1]) * x->nb[1] + (plane % x->ne[2]) * x->nb[2] +
                              (plane / x->ne[2]) * x->nb[3];
        const float * src = (const float *) ((const char *) x->data + offset);
        auto * dst = (_Float16 *) op->data + i * x->ne[0];
        for (int64_t j = 0; j < x->ne[0]; ) {
            const size_t vl = __riscv_vsetvl_e32m4(x->ne[0] - j);
            const auto v = __riscv_vle32_v_f32m4(src + j, vl);
            __riscv_vse16_v_f16m2(dst + j, __riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
            j += vl;
        }
    }
}

// A worker owns whole output rows so different cores never interleave channel writes.
static void forward_im2col_3x3(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * x = op->src[1];
    const int64_t ow = op->ne[1];
    const int64_t oh = op->ne[2];
    const int64_t rows = oh * op->ne[3];
    const int64_t begin = rows * ctx.ith / ctx.nth;
    const int64_t end = rows * (ctx.ith + 1) / ctx.nth;
    for (int64_t row = begin; row < end; ++row) {
        const int64_t y = 2 * (row % oh) - 1;
        const char * batch = (const char *) x->data + (row / oh) * x->nb[3];
        auto * dst = (_Float16 *) op->data + row * ow * op->ne[0];
        for (int64_t c = 0; c < x->ne[2]; ++c) {
            for (int ky = 0; ky < 3; ++ky) {
                auto * tap = dst + c * 9 + ky * 3;
                if (y + ky < 0 || y + ky >= x->ne[1]) {
                    for (int64_t i = 0; i < ow; ++i) {
                        auto * out = tap + i * op->ne[0];
                        out[0] = out[1] = out[2] = 0;
                    }
                    continue;
                }
                const float * in = (const float *) (batch + c * x->nb[2] + (y + ky) * x->nb[1]);
                for (int64_t i = 0; i < ow; ++i) {
                    auto * out = tap + i * op->ne[0];
                    out[0] = i > 0 ? (_Float16) in[2*i - 1] : 0;
                    out[1] = (_Float16) in[2*i];
                    out[2] = 2*i + 1 < x->ne[0] ? (_Float16) in[2*i + 1] : 0;
                }
            }
        }
    }
}

static bool im2col_3x3_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const int32_t *     p = op->op_params;
    return w && x && w->ne[0] == 3 && w->ne[1] == 3 && w->ne[2] == x->ne[2] &&
           !ggml_is_empty(x) && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
           !ggml_spacemit_is_f32_as_q8_0(x) &&
           op->type == GGML_TYPE_F16 && ggml_is_contiguous(op) &&
           p[0] == 2 && p[1] == 2 && p[2] == 1 && p[3] == 1 && p[4] == 1 && p[5] == 1 && p[6] == 1;
}

#if defined(RISCV64_SPACEMIT_IME2)
static bool dense_f16_pair_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * w = op->src[1];
    if (!global_spine_env_info.use_ime2 || global_spine_env_info.vlen != 128 ||
        !x || !w || x->type != GGML_TYPE_F16 || w->type != GGML_TYPE_F16 ||
        op->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(x) || !ggml_is_matrix(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(op) || x->ne[0] != w->ne[0]) {
        return false;
    }
    // Bound scratch space for the shared M panels and one N panel per worker.
    const int64_t k = x->ne[0];
    return k > 0 && k <= 8192 && (k == 9 || k % 8 == 0) &&
           w->ne[1] > 0 && w->ne[1] <= 1024 && w->ne[1] % 16 == 0 && x->ne[1] >= 32;
}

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
static void pack_f16_panel(_Float16 * dst, const ggml_tensor * src, int64_t start, int rows, int panel,
                           int64_t k0, int64_t kb) {
    const char * data = (const char *) src->data + start * src->nb[1];
    if (rows != panel || src->ne[0] == 9) {
        memset(dst, 0, panel * GGML_PAD(kb, 8) * sizeof(_Float16));
    }
    if (src->ne[0] == 9) {
        // The first single-channel 3x3 convolution needs one padded K8 block.
        for (int r = 0; r < rows; ++r) {
            const auto * in = (const _Float16 *) (data + r * src->nb[1]);
            memcpy(dst + r * 8, in, 8 * sizeof(_Float16));
            dst[(panel + r) * 8] = in[8];
        }
        return;
    }
    pack_f16_rows_k8(dst, data + k0 * sizeof(_Float16), src->nb[1], rows, (int) kb, panel);
}

// K extent of one block: the packed rows of all M panels, m_pad * kc F16, fit the L2 of a core cluster.
// A multiple of 72 keeps whole groups of eight 3x3 input channels together.
static int64_t dense_f16_k_block(int64_t k, int64_t m_pad) {
    if (k % 8 != 0) {
        return k;
    }
    int64_t kc = 416 * 1024 / (int64_t) (m_pad * sizeof(_Float16));
    kc = kc >= 72 ? kc / 72 * 72 : std::max<int64_t>(8, kc / 8 * 8);
    return kc * 3 / 2 >= k ? k : kc;
}

// Packed M panels, then one N panel and one [m][32] result tile per worker.
static size_t dense_f16_work_size(int n_threads, int64_t m, int64_t k) {
    const int64_t m_pad = GGML_PAD(m, 16);
    return 127 + (size_t) m_pad * k * sizeof(_Float16) +
           (size_t) n_threads * (32 * k * sizeof(_Float16) + m_pad * 32 * sizeof(float));
}

// Columns [j, j + cols) of the im2col matrix (one column per output pixel), input channels
// [c0, c0 + cn), as one zero-padded [9 * cn / 8][32][8] panel packed from the im2col input.
// cn is a multiple of 8, or 1 for a single-channel input, whose nine taps pad to two K8 blocks.
static void pack_im2col_3x3_panel(_Float16 * dst, const ggml_tensor * col, int64_t j, int cols, int64_t c0, int64_t cn) {
    const ggml_tensor * x  = col->src[1];
    const int64_t       w  = x->ne[0];
    const int64_t       h  = x->ne[1];
    const int64_t       ow = col->ne[1];
    const int64_t       oh = col->ne[2];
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
        runs[n_runs++] = { (const char *) x->data + (row / oh) * x->nb[3], row % oh, ox, len, r };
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
            if (x->nb[2] >= 8192 && c0 + g + c + 1 < x->ne[2]) {
                for (int i = 0; i < n_runs; ++i) {
                    const run &  s     = runs[i];
                    const char * plane = s.plane + (c0 + g + c + 1) * x->nb[2];
                    for (int64_t y = std::max<int64_t>(0, 2 * s.oy - 1); y <= std::min<int64_t>(h - 1, 2 * s.oy + 1); ++y) {
                        const int64_t first = std::max<int64_t>(0, 2 * (int64_t) s.ox - 1);
                        const int64_t count = std::min<int64_t>(w - first, 2 * s.len + 1);
                        const char * row = plane + y * x->nb[1] + first * sizeof(float);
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
                    const float * in    = (const float *) (s.plane + (c0 + g + c) * x->nb[2] + y * x->nb[1]) + 2 * s.ox;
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

// One K block at a time. A worker owns a range of N32 panels and keeps the F32 sums of a few of them
// in [panel][m][32] tiles of its TCM, so each strided output row is written once.
// With col set, the N panels are packed from the input of that im2col node instead of op->src[0].
static void dense_f16_blocked(ggml::spacemit::context & ctx, ggml_tensor * op, const _Float16 * a, int64_t k, int64_t kc,
                              const ggml_tensor * col) {
    const ggml_tensor * x     = op->src[0];
    const int64_t       n     = op->ne[0];
    const int64_t       m     = op->ne[1];
    const int64_t       m_pad = GGML_PAD(m, 16);
    const size_t b_bytes    = (size_t) 32 * kc * sizeof(_Float16);
    const size_t tile_bytes = (size_t) m_pad * 32 * sizeof(float);
    char *  scratch = (char *) (a + m_pad * k) + ctx.ith * (32 * k * sizeof(_Float16) + tile_bytes);
    int64_t nb      = 1;
    if (ctx.shared.data && ctx.shared.size >= b_bytes + tile_bytes) {
        scratch = (char *) ctx.shared.data;
        nb      = (ctx.shared.size - b_bytes) / tile_bytes;
    } else {
        GGML_ASSERT((uintptr_t) (scratch + b_bytes + tile_bytes) <= (uintptr_t) ctx.workspace + ctx.workspace_size);
    }
    auto * b     = (_Float16 *) scratch;
    auto * tiles = (float *) (scratch + b_bytes);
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
                    pack_im2col_3x3_panel(b, col, j, cols, k0 / 9, col->src[1]->ne[2] == 1 ? 1 : kb / 9);
                } else {
                    pack_f16_panel(b, x, j, cols, 32, k0, kb);
                }
                float * tile = tiles + q * m_pad * 32;
                for (int64_t i = 0; i < m; i += 16) {
                    // packed A is [k/8][16][8] per M panel: 16 F16 per unit of K
                    const _Float16 * ai   = a + i * k + k0 * 16;
                    const size_t     rows = (size_t) std::min<int64_t>(16, m - i);
                    if (k0 == 0) {
                        spacemit_kernels::ime2::gemm_kernel_f16f16f32_m16_vfwmadot(
                            kb, b, const_cast<_Float16 *>(ai), tile + i * 32, rows, 32, 32);
                    } else {
                        spacemit_kernels::ime2::gemm_kernel_f16f16f32_m16_vfwmadot_add(kb, b, ai, tile + i * 32, rows, 32, 32);
                    }
                }
            }
        }
        for (int64_t q = 0; q < count; ++q) {
            const int64_t j     = (p + q) * 32;
            const size_t  bytes = (size_t) std::min<int64_t>(32, n - j) * sizeof(float);
            const float * tile  = tiles + q * m_pad * 32;
            for (int64_t i = 0; i < m; ++i) {
                memcpy((float *) op->data + i * n + j, tile + i * 32, bytes);
            }
        }
    }
}

static _Float16 * dense_f16_pack_a(ggml::spacemit::context & ctx, const ggml_tensor * op, int64_t k) {
    const int64_t m = op->ne[1];
    auto * a = (_Float16 *) GGML_PAD((uintptr_t) ctx.workspace, 128);
    for (int64_t i = ctx.ith * 16; i < m; i += ctx.nth * 16) {
        pack_f16_panel(a + i * k, op->src[1], i, (int) std::min<int64_t>(16, m - i), 16, 0, op->src[1]->ne[0]);
    }
    ctx.sync();
    return a;
}

static void forward_dense_f16_pair(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * x     = op->src[0];
    const int64_t       k     = GGML_PAD(x->ne[0], 8);
    const int64_t       n     = op->ne[0];
    const int64_t       m     = op->ne[1];
    const int64_t       m_pad = GGML_PAD(m, 16);
    auto * a = dense_f16_pack_a(ctx, op, k);
    const int64_t kc = dense_f16_k_block(k, m_pad);
    if (kc < k) {
        dense_f16_blocked(ctx, op, a, k, kc, nullptr);
        return;
    }
    auto * b = a + (m_pad + 32 * ctx.ith) * k;
    GGML_ASSERT((uintptr_t) (b + 32 * k) <= (uintptr_t) ctx.workspace + ctx.workspace_size);
    for (int64_t j = ctx.ith * 32; j < n; j += ctx.nth * 32) {
        const int cols = (int) std::min<int64_t>(32, n - j);
        pack_f16_panel(b, x, j, cols, 32, 0, x->ne[0]);
        for (int64_t i = 0; i < m; i += 16) {
            spacemit_kernels::ime2::gemm_kernel_f16f16f32_m16_vfwmadot(
                k, b, a + i * k, (float *) op->data + i * n + j, (size_t) std::min<int64_t>(16, m - i), cols, n);
        }
    }
}

// ggml_conv_2d is mul_mat(reshape(im2col(x)), kernel). The product packs its N panels from x and the
// im2col node is skipped, so the K x N F16 matrix is never materialized.
static const ggml_tensor * conv2d_im2col_of(const ggml_tensor * mm) {
    const ggml_tensor * r = mm->src[0];
    return r && r->op == GGML_OP_RESHAPE && r->view_src && r->view_src == r->src[0] && r->view_offs == 0 &&
           r->view_src->op == GGML_OP_IM2COL ? r->view_src : nullptr;
}

static bool conv2d_im2col_fused_supported(const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] || mm->src[2]) {
        return false;
    }
    const ggml_tensor * col = conv2d_im2col_of(mm);
    return col && im2col_3x3_supported(col) && dense_f16_pair_supported(mm) &&
           mm->src[1]->type == GGML_TYPE_F16 && (col->src[1]->ne[2] % 8 == 0 || col->src[1]->ne[2] == 1) &&
           mm->src[0]->ne[0] == col->ne[0];
}

static void forward_conv2d_im2col_f16(ggml::spacemit::context & ctx, ggml_tensor * mm) {
    const ggml_tensor * col      = conv2d_im2col_of(mm);
    const int64_t       channels = col->src[1]->ne[2];
    const int64_t       k        = GGML_PAD(col->ne[0], 8);
    // K blocks of whole groups of eight channels; a single channel is one padded block.
    const int64_t kc = channels == 1 ? k : std::max<int64_t>(72, dense_f16_k_block(k, GGML_PAD(mm->ne[1], 16)) / 72 * 72);
    dense_f16_blocked(ctx, mm, dense_f16_pack_a(ctx, mm, k), k, kc, col);
}
#endif

class tensor_traits_common : public ggml::spacemit::tensor_traits_base {
    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) const override {
        switch (op->op) {
            case GGML_OP_TOP_K:
                size = n_threads * GGML_PAD(op->src[0]->ne[0] * sizeof(int32_t), 64);
                return true;
            case GGML_OP_MUL_MAT:
#if defined(RISCV64_SPACEMIT_IME2)
                if (dense_f16_pair_supported(op)) {
                    size = dense_f16_work_size(n_threads, op->ne[1], GGML_PAD(op->src[0]->ne[0], 8));
                    return true;
                }
#endif
                if (op->src[0] && op->src[1] && op->src[1]->type == GGML_TYPE_F32) {
                    const auto * traits = ggml_get_type_traits_cpu(op->src[0]->type);
                    if (traits && traits->vec_dot) {
                    const size_t row_size = ggml_row_size(traits->vec_dot_type, op->src[1]->ne[0]);
                    const size_t bytes = row_size * op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3];
                        if (op->src[1]->type != traits->vec_dot_type) {
                            size = bytes;
#if defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
                            if (op->src[0]->type == GGML_TYPE_BF16 &&
                                traits->vec_dot_type == GGML_TYPE_BF16 && traits->nrows == 1 && op->src[1]->ne[1] >= 8) {
                                const size_t panel_bytes = GGML_PAD(op->src[0]->ne[0] * 32 * sizeof(float), 64);
                                size = GGML_PAD(bytes, 64) + 63 + n_threads * panel_bytes;
                            }
#endif
                            return true;
                        }
                    }
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                {
                    const int     n_tasks = n_threads;
                    const int64_t neq2    = op->src[0]->ne[2];  // number of query heads
                    const int64_t DK      = op->src[1]->ne[0];
                    const int64_t DV      = op->src[2]->ne[0];  // DV

                    // Tiled flash attention scratch (tile sizes defined in common.h)
                    // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                    size_t prefill = spacemit_kernels::rvv::flash_attn_ext_f16_tiled_workspace_size(op, n_tasks);
#if defined(RISCV64_SPACEMIT_IME2)
                    if (flash_attn_ext_f16_tiled_use_ime2(DK, DV)) {
                        prefill = spacemit_kernels::ime2::flash_attn_ext_f16_tiled_workspace_size(op, n_tasks);
                    }
#endif

                    // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                    // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                    size_t n_chunks = n_tasks;
                    size_t decode   = sizeof(float) * n_tasks * (DK + 2 * DV + 64);
                    // split-KV decode partials (up to 4 query tokens, FA_SPLIT_KV_MAX_Q)
                    const size_t n_q = (size_t) std::min<int64_t>(op->src[0]->ne[1], 4);
                    decode = MAX(decode, sizeof(float) * (n_q * neq2 * n_chunks * (2 + DV) + n_tasks * (DK + 2 * DV)));
                    if (op->src[0]->type == GGML_TYPE_F16 &&
                        op->src[0]->ne[1] < ggml_fa_tile_config::Q &&
                        spacemit_find_fa_packed_q(op->src[0]) != nullptr) {
                        const size_t q_f32_bytes = (size_t) op->src[0]->ne[0] * op->src[0]->ne[1] *
                            op->src[0]->ne[2] * op->src[0]->ne[3] * sizeof(float);
                        decode = GGML_PAD(decode, 64) + GGML_PAD(q_f32_bytes, 64);
                    }

                    size = MAX(prefill, decode);
                }
                return true;
            case GGML_OP_ROPE:
                {
                    // forward_rope_impl caches sin/cos per thread unless the
                    // small-F32-NEOX legacy path (stack cache) is taken
                    const int  mode    = ggml_get_op_params_i32(op, 2);
                    const bool legacy  = op->src[0]->type == GGML_TYPE_F32 &&
                                        mode == GGML_ROPE_TYPE_NEOX && op->ne[0] <= 128 &&
                                        op->src[0]->nb[0] == sizeof(float);
                    size = legacy ? 0
                                  : (size_t) n_threads *
                                        (op->ne[0] + ggml::spacemit::cache_line_size_f32) * sizeof(float);
                }
                return true;
            default:
                break;
        }
        return false;
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        switch (op->op) {
            case GGML_OP_TOP_K:
                spacemit_kernels::scalar::forward_top_k_f32(ctx, op);
                return true;
            case GGML_OP_LIGHTNING_INDEXER:
                spacemit_kernels::scalar::forward_lightning_indexer_f32(ctx, op);
                return true;
            case GGML_OP_IM2COL:
                forward_im2col_3x3(ctx, op);
                return true;
            case GGML_OP_MUL_MAT:
#if defined(RISCV64_SPACEMIT_IME2)
                if (dense_f16_pair_supported(op)) {
                    forward_dense_f16_pair(ctx, op);
                    return true;
                }
#endif
                if (op->src[0]->type == GGML_TYPE_F16 &&
                    op->src[1]->type == GGML_TYPE_F32 &&
                    op->src[0]->nb[0] == sizeof(_Float16) &&
                    op->src[1]->nb[0] == sizeof(float)) {
                    spacemit_kernels::rvv::forward_mul_mat_f16_f32(ctx, op);
                    return true;
                }
                if (op->src[1]->type == GGML_TYPE_F32 &&
                    ggml_get_type_traits_cpu(op->src[0]->type)->vec_dot != nullptr) {
                    spacemit_kernels::scalar::forward_mul_mat(ctx, op, op->src[0]->extra == this);
                    return true;
                }
                return false;
            case GGML_OP_NORM:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_norm_f32(ctx, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::scalar::forward_norm_f16(ctx, op);
                        return true;
                    default:
                        GGML_ABORT("fatal error");
                }
            case GGML_OP_RMS_NORM:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_rms_norm_f32(ctx, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::scalar::forward_rms_norm_f16(ctx, op);
                        return true;
                    default:
                        GGML_ABORT("fatal error");
                }
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
                spacemit_kernels::rvv::forward_hc_f32(ctx, op);
                return true;
            case GGML_OP_ADD:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_ADD, float>(ctx, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_ADD, _Float16>(ctx, op);
                        return true;
                    default:
                        return false;
                }
            case GGML_OP_SUB:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_SUB, float>(ctx, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_SUB, _Float16>(ctx, op);
                        return true;
                    default:
                        return false;
                }
            case GGML_OP_MUL:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_MUL, float>(ctx, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_MUL, _Float16>(ctx, op);
                        return true;
                    default:
                        return false;
                }
            case GGML_OP_DIV:
                switch (op->src[0]->type) {
                    case GGML_TYPE_F32:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_DIV, float>(ctx, op);
                        return true;
                    case GGML_TYPE_F16:
                        spacemit_kernels::rvv::forward_binary<GGML_OP_DIV, _Float16>(ctx, op);
                        return true;
                    default:
                        return false;
                }
            case GGML_OP_ARANGE:
                spacemit_kernels::rvv::forward_arange_f32(ctx, op);
                return true;
            case GGML_OP_SCALE:
                if (op->src[0]->type == GGML_TYPE_F32) {
                    spacemit_kernels::rvv::forward_scale_f32(ctx, op);
                    return true;
                }
                return false;
            case GGML_OP_UNARY:
                if (!ggml_is_contiguous(op->src[0])) {
                    spacemit_kernels::rvv::forward_unary_strided_f32(ctx, op);
                    return true;
                }
                switch (ggml_get_unary_op(op)) {
                    case GGML_UNARY_OP_TANH:
                        spacemit_kernels::rvv::forward_unary_tanh_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_GELU:
                        spacemit_kernels::rvv::forward_unary_gelu_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_GELU_ERF:
                        spacemit_kernels::rvv::forward_unary_gelu_erf_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_SILU:
                        spacemit_kernels::rvv::forward_unary_silu_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_EXP:
                        spacemit_kernels::rvv::forward_unary_exp_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_SIGMOID:
                        spacemit_kernels::rvv::forward_unary_sigmoid_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_NEG:
                        spacemit_kernels::rvv::forward_unary_neg_f32(ctx, op);
                        return true;
                    case GGML_UNARY_OP_SOFTPLUS:
                        spacemit_kernels::rvv::forward_unary_softplus_f32(ctx, op);
                        return true;
                    default:
                        return false;
                }
            case GGML_OP_SOFT_MAX:
                if (op->src[0]->type == GGML_TYPE_F32) {
                    spacemit_kernels::rvv::forward_soft_max_f32(ctx, op);
                    return true;
                }
                return false;
            case GGML_OP_GLU:
                if (op->src[0]->type == GGML_TYPE_F32) {
                    switch (ggml_get_glu_op(op)) {
                        case GGML_GLU_OP_GEGLU:
                            spacemit_kernels::rvv::forward_glu_geglu_f32(ctx, op);
                            return true;
                        case GGML_GLU_OP_SWIGLU:
                            spacemit_kernels::rvv::forward_glu_swiglu_f32(ctx, op);
                            return true;
                        default:
                            break;
                    }
                }
                return false;
            case GGML_OP_FLASH_ATTN_EXT:
                // Use the RVV implementation for its supported F32-Q/F16-KV
                // shapes; retain the CPU-equivalent implementation for all
                // other layouts and dtypes.
                if (forward_flash_attn_ext_f16(ctx, op)) {
                    return true;
                }
                spacemit_kernels::scalar::forward_flash_attn_ext(ctx, op);
                return true;
            case GGML_OP_ROPE:
                spacemit_kernels::rvv::forward_rope(ctx, op);
                return true;
            case GGML_OP_CONT:
                {
                    const ggml_tensor * src0 = op->src[0];
                    if (op->type == src0->type && op->nb[0] != src0->nb[0] && op->nb[0] == src0->nb[1] &&
                        op->ne[3] * op->ne[2] * op->nb[2] == src0->ne[3] * src0->ne[2] * src0->nb[2]) {
                        spacemit_kernels::rvv::forward_cont_with_permute(ctx, op);
                        return true;
                    }
                    if (op->type == src0->type && ggml_is_contiguous(op) &&
                        ggml_nelements(op) == ggml_nelements(src0) &&
                        (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16)) {
                        if (op->type == GGML_TYPE_F32) {
                            spacemit_kernels::rvv::forward_cont_general<float>(ctx, op);
                        } else {
                            spacemit_kernels::rvv::forward_cont_general<_Float16>(ctx, op);
                        }
                        return true;
                    }
                    return false;
                }
            case GGML_OP_CPY:
                {
                    const ggml_tensor * src0 = op->src[0];
                    if (spacemit_cpy_is_fa_packed_q(op)) {
                        forward_cpy_f32_to_fa_packed_q(ctx, op);
                        return true;
                    }
                    if (spacemit_cpy_is_fa_packed_k(op)) {
                        forward_cpy_f32_to_fa_packed_k(ctx, op);
                        return true;
                    }
                    if (spacemit_cpy_is_fa_packed_v(op)) {
                        forward_cpy_f32_to_fa_packed_v(ctx, op);
                        return true;
                    }
                    if (ggml_nelements(op) == 0) {
                        return true;
                    }
                    if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_I32 &&
                        ggml_is_contiguous(op) && ggml_is_contiguous(src0) &&
                        ggml_nelements(src0) == ggml_nelements(op)) {
                        spacemit_kernels::rvv::forward_cpy_i32_to_f32(ctx, op);
                        return true;
                    }
                    if (spacemit_cpy_dense_transpose_supported(op)) {
                        spacemit_kernels::rvv::forward_cpy_with_permute(ctx, op);
                        return true;
                    }
                    if (strided_f16_cast_supported(op)) {
                        forward_strided_f16_cast(ctx, op);
                        return true;
                    }
                    if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(op) && ggml_nelements(src0) == ggml_nelements(op)) {
                        spacemit_kernels::rvv::forward_cpy_strided_f32(ctx, op);
                        return true;
                    }
                    // Row-contiguous F32 copy with arbitrary outer strides.
                    if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                        op->nb[0] == sizeof(float) && src0->nb[0] == sizeof(float) &&
                        op->ne[0] == src0->ne[0] && op->ne[1] == src0->ne[1] &&
                        op->ne[2] == src0->ne[2] && op->ne[3] == src0->ne[3]) {
                        spacemit_kernels::rvv::forward_cpy_f32_row_strided(ctx, op);
                        return true;
                    }
                    if (ggml_is_contiguous(op) && ggml_is_contiguous(src0) &&
                        ggml_nelements(src0) == ggml_nelements(op)) {
                        if (op->type == GGML_TYPE_I32 && src0->type == GGML_TYPE_F32) {
                            spacemit_kernels::rvv::forward_cpy_f32_to_i32(ctx, op);
                            return true;
                        }
                        if (op->type == GGML_TYPE_F16 && src0->type == GGML_TYPE_F32) {
                            spacemit_kernels::rvv::forward_cpy_f32_to_f16(ctx, op);
                            return true;
                        }
                        if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F16) {
                            spacemit_kernels::rvv::forward_cpy_f16_to_f32(ctx, op);
                            return true;
                        }
                    }
                    return false;
                }
            case GGML_OP_SET_ROWS:
                spacemit_kernels::rvv::forward_set_rows(ctx, op);
                return true;
            case GGML_OP_REPEAT:
                {
                    if (repeat_matrix_rows_supported(op)) {
                        const ggml_tensor * src = op->src[0];
                        const int64_t rows = op->ne[1];
                        for (int64_t i = rows * ctx.ith / ctx.nth; i < rows * (ctx.ith + 1) / ctx.nth; ++i) {
                            memcpy((char *) op->data + i * op->nb[1],
                                   (const char *) src->data + (i % src->ne[1]) * src->nb[1], src->nb[1]);
                        }
                        return true;
                    }
                    const bool rows_equal         = ggml_nrows(op->src[0]) == ggml_nrows(op);
                    const bool broadcast_or_equal = op->src[0]->ne[0] == 1 || op->src[0]->ne[0] == op->ne[0];

                    if (rows_equal && broadcast_or_equal) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_repeat_nrows<int32_t>(ctx, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_repeat_nrows<int16_t>(ctx, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    if (op->src[0]->ne[1] == 1 && op->src[0]->ne[0] == op->ne[0]) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_repeat_dim1<int32_t>(ctx, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_repeat_dim1<int16_t>(ctx, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    return false;
                }
                return true;
            case GGML_OP_SUM_ROWS:
                {
                    if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) {
                        spacemit_kernels::rvv::forward_sum_rows<float>(ctx, op);
                    } else {
                        return false;
                    }
                }
                return true;
            case GGML_OP_GET_ROWS:
                {
                    if (op->src[0]->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32) {
                        spacemit_kernels::rvv::forward_get_rows<int16_t>(ctx, op);
                        return true;
                    }
                    if (op->src[0]->type == op->type) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_I32:
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_get_rows<int32_t>(ctx, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_get_rows<int16_t>(ctx, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    return false;
                }
                return true;
            case GGML_OP_CONCAT:
                {
                    if (spacemit_kernels::rvv::forward_concat_dim0_transposed_f32(ctx, op, 0)) {
                        return true;
                    }
                    const int32_t dim = ggml_get_op_params_i32(op, 0);
                    if (dim == 0 && op->type == op->src[0]->type) {
                        switch (op->src[0]->type) {
                            case GGML_TYPE_I32:
                            case GGML_TYPE_F32:
                                spacemit_kernels::rvv::forward_concat<int32_t>(ctx, op);
                                return true;
                            case GGML_TYPE_F16:
                                spacemit_kernels::rvv::forward_concat<int16_t>(ctx, op);
                                return true;
                            default:
                                break;
                        }
                    }

                    return false;
                }
                return true;
            // Scalar ops dispatched to scalar_kernels
            case GGML_OP_L2_NORM:
                spacemit_kernels::scalar::forward_l2_norm_f32(ctx, op);
                return true;
            case GGML_OP_FILL:
                spacemit_kernels::scalar::forward_fill(ctx, op);
                return true;
            case GGML_OP_CUMSUM:
                spacemit_kernels::scalar::forward_cumsum_f32(ctx, op);
                return true;
            case GGML_OP_PAD:
                spacemit_kernels::scalar::forward_pad_f32(ctx, op);
                return true;
            case GGML_OP_TRI:
                spacemit_kernels::scalar::forward_tri_f32(ctx, op);
                return true;
            case GGML_OP_DIAG:
                spacemit_kernels::scalar::forward_diag_f32(ctx, op);
                return true;
            case GGML_OP_SET:
                spacemit_kernels::scalar::forward_set_f32(ctx, op);
                return true;
            case GGML_OP_SOLVE_TRI:
                spacemit_kernels::scalar::forward_solve_tri_f32(ctx, op);
                return true;
            case GGML_OP_GATED_DELTA_NET:
                spacemit_kernels::rvv::forward_gated_delta_net(ctx, op);
                return true;
            case GGML_OP_ARGSORT:
                spacemit_kernels::scalar::forward_argsort_f32(ctx, op);
                return true;
            case GGML_OP_CLAMP:
                spacemit_kernels::scalar::forward_clamp_f32(ctx, op);
                return true;
            case GGML_OP_SSM_CONV:
                if (!spacemit_kernels::rvv::forward_ssm_conv_f32(ctx, op)) {
                    spacemit_kernels::scalar::forward_ssm_conv_f32(ctx, op);
                }
                return true;
            default:
                break;
        }
        return false;
    }

    bool compute_forward_fused(ggml::spacemit::context & ctx, const spacemit_opnode & node) const override {
        switch (node.opcode) {
            case SPACEMIT_OP_GATED_RMS:
                spacemit_kernels::rvv::forward_gated_rms_f32(ctx, node.node, node.fused[0], node.fused[1], node.fused[2]);
                return true;
            case SPACEMIT_OP_RMS_NORM_MUL:
                // out = rms_norm(x) * w in one pass; node.node = RMS_NORM, node.fused[0] = MUL
                spacemit_kernels::rvv::forward_rms_norm_mul_f32(ctx, node.node, node.fused[0]);
                return true;
            default:
                return false;
        }
    }

    bool forward_flash_attn_ext_f16(ggml::spacemit::context & ctx, ggml_tensor * dst) const {
        const ggml_tensor * q = dst->src[0];
        const ggml_tensor * k = dst->src[1];
        const ggml_tensor * v = dst->src[2];

        GGML_TENSOR_LOCALS(int64_t, neq, q, ne)
        GGML_TENSOR_LOCALS(size_t, nbq, q, nb)
        GGML_TENSOR_LOCALS(int64_t, nek, k, ne)
        GGML_TENSOR_LOCALS(size_t, nbk, k, nb)
        GGML_TENSOR_LOCALS(int64_t, nev, v, ne)
        GGML_TENSOR_LOCALS(size_t, nbv, v, nb)
        GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
        GGML_TENSOR_LOCALS(size_t, nb, dst, nb)

        const int64_t DK = nek0;
        const int64_t DV = nev0;

        const bool supported_prec  = (dst->op_params[3] == GGML_PREC_F32 || dst->op_params[3] == GGML_PREC_UNDEFINED);
        const bool supported_shape = (DK > 0 && DK <= 512 && DV > 0 && DV <= 512);
        const size_t vlenb = __riscv_vlenb();
        const bool use_tiled = neq1 >= ggml_fa_tile_config::Q;
        const bool packed_q = spacemit_find_fa_packed_q(q) != nullptr;
        bool packed_q_supported = false;
#if defined(RISCV64_SPACEMIT_IME2)
        packed_q_supported = packed_q && q->type == GGML_TYPE_F16 && q->ne[3] == 1 &&
                             DK % 8 == 0 &&
                             k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                             vlenb == 128 &&
                             (!use_tiled || flash_attn_ext_f16_tiled_use_ime2(DK, DV));
#endif
        const bool supported_types =
            (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) ||
            packed_q_supported;
        const bool supported_vlen = vlenb == 128 || (vlenb == 32 && use_tiled);
        if (!(supported_prec && supported_types && supported_shape && supported_vlen)) {
            return false;
        }

        // Narrow decode paths consume dense F32 Q rows. Packed Q keeps an F16
        // dense prefix, so widen that prefix into workspace once per thread
        // group before running the existing RVV decode kernels.
        ggml_tensor q_f32_tensor{};
        const ggml_tensor * q_exec = q;
        size_t fa_workspace_offset = 0;
        const bool packed_q_f16_decode = packed_q && q->type == GGML_TYPE_F16 && !use_tiled;
        if (packed_q_f16_decode) {
            const size_t q_f32_bytes = GGML_PAD(
                (size_t) neq0 * neq1 * neq2 * neq3 * sizeof(float), 64);
            float * q_f32 = (float *) ctx.workspace;
            const int64_t q_rows = neq1 * neq2 * neq3;
            for (int64_t row = ctx.ith; row < q_rows; row += ctx.nth) {
                const int64_t i2 = row % neq2;
                const int64_t i1 = (row / neq2) % neq1;
                const int64_t i3 = row / (neq2 * neq1);
                const _Float16 * src = (const _Float16 *) (
                    (const char *) q->data + i1 * nbq1 + i2 * nbq2 + i3 * nbq3);
                float * dst = q_f32 + ((size_t) i3 * neq2 * neq1 +
                                       (size_t) i2 * neq1 + (size_t) i1) * (size_t) neq0;
                for (int64_t d = 0; d < neq0; ++d) {
                    dst[d] = (float) src[d];
                }
            }
            ctx.sync();
            q_f32_tensor = *q;
            q_f32_tensor.type = GGML_TYPE_F32;
            q_f32_tensor.data = q_f32;
            q_f32_tensor.nb[0] = sizeof(float);
            q_f32_tensor.nb[1] = (size_t) neq0 * sizeof(float);
            q_f32_tensor.nb[2] = (size_t) neq0 * neq1 * sizeof(float);
            q_f32_tensor.nb[3] = (size_t) neq0 * neq1 * neq2 * sizeof(float);
            q_exec = &q_f32_tensor;
            fa_workspace_offset = q_f32_bytes;
        }
        ggml_tensor dst_exec_storage{};
        ggml_tensor * dst_exec = dst;
        if (q_exec != q) {
            dst_exec_storage = *dst;
            dst_exec_storage.src[0] = const_cast<ggml_tensor *>(q_exec);
            dst_exec = &dst_exec_storage;
        }

        // total rows in q
        const int64_t nr = neq1 * neq2 * neq3;

        // rows per thread
        const int ith = ctx.ith;
        const int nth = ctx.nth;

        // 4x chunks per thread
        // int     nth_scaled = nth * 4;
        // int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        // int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        // if (nth == 1 || nchunk < nth) {
        //     nchunk = nth;
        // }

        // decode / MTP verification (1-4 query tokens): split the KV range across threads so each K/V row is
        // read once, then merge the partials (ported from ggml-cpu/spacemit)
        const int n_split = (!use_tiled && ctx.shared.data != nullptr) ?
                                spacemit_kernels::rvv::flash_attn_ext_f16_split_kv_chunks_vlen1024_vf16(dst_exec, nth) :
                                0;
        if (n_split > 0) {
            float * partials = (float *) ((char *) ctx.workspace + fa_workspace_offset);
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_split_kv_partial_vlen1024_vf16(
                ctx, dst_exec, n_split, partials, ctx.shared.data, ctx.shared.size);
            ctx.sync();
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_split_kv_reduce_vlen1024_vf16(ctx, dst_exec, n_split, partials);
            return true;
        }

        const int64_t dr = (nr + nth - 1) / nth;
        const int64_t ir0 = dr * ith;
        const int64_t ir1 = std::min(ir0 + dr, nr);

        if (use_tiled) {
#if defined(RISCV64_SPACEMIT_IME2)
            if (vlenb == 128 && flash_attn_ext_f16_tiled_use_ime2(DK, DV)) {
                spacemit_kernels::ime2::forward_flash_attn_ext_f16_tiled_ime2(ctx, dst, ir0, ir1);
                return true;
            }
#endif
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_tiled_rvv(ctx, dst, ir0, ir1);
        } else {
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_one_chunk_vlen1024_vf16(ctx, dst_exec, ir0, ir1);
        }

        return true;
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) const override {
        memcpy(t->data, data, data_size);
        return 0;
    }
};

class tensor_traits_bf16 : public tensor_traits_common {
    int repack(ggml_tensor * weight, const void * data, size_t size) const override {
        return spacemit_kernels::scalar::repack_bf16(weight, data, size);
    }
};

static const tensor_traits_bf16 bf16_impl;

// Dense 2-D Q4 uses Q41Block/F16; MoE experts retain the integer path.
static bool use_f16_link(const ggml_tensor * cur) {
#if defined(RISCV64_SPACEMIT_IME2)
    if (!global_spine_env_info.use_ime2 || cur->ne[2] != 1 || cur->ne[3] != 1 || cur->ne[1] % 32 != 0 ||
        cur->ne[0] % 32 != 0) {
        return false;
    }
    return cur->type == GGML_TYPE_Q4_0 || cur->type == GGML_TYPE_Q4_1 || cur->type == GGML_TYPE_Q4_K;
#else
    GGML_UNUSED(cur);
    return false;
#endif
}

constexpr size_t Q4_0_F16_SPLIT_K_MIN     = 2048;
constexpr size_t Q4_0_F16_SPLIT_N_M_MAX   = 256;

static bool q4_0_f16_split_n(const size_t K, const size_t M) {
    return K < Q4_0_F16_SPLIT_K_MIN && M <= Q4_0_F16_SPLIT_N_M_MAX;
}

// Q4_1/Q4_K retain nibbles but round offsets to uint8 zero points; the 608B mapping is lossy.
template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS, q41_zero_point_mode Mode>
class tensor_traits_f16 : public ggml::spacemit::tensor_traits_base {
    static_assert(std::is_same_v<BLOC_TYPE, Q41Block<32, 32, 2>>, "f16 traits expect a Q41Block weight layout");
    const gemm_path_f16 ops_;

public:
    tensor_traits_f16() : ops_(resolve_gemm_f16<BLOC_TYPE, NB_COLS, INTER_SIZE, Mode>()) {}

private:
    static constexpr size_t F16_M_TILE =
        mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>::tile_r;
    static constexpr size_t F16_N_TILE =
        mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>::tile_c;

    static constexpr size_t KB = (size_t) INTER_SIZE;   // K elements per block
    static constexpr size_t NB = (size_t) NB_COLS;      // rows per block
    static constexpr size_t KB_BYTES   = sizeof(BLOC_TYPE);
    static constexpr size_t ROW_PITCH  = KB_BYTES / NB;  // bytes per row per block

    static size_t partial_workspace_size(size_t M, size_t N, int n_threads) {
        GGML_ASSERT(n_threads > 0);
        const size_t m_pad = GGML_PAD(M, F16_M_TILE);
        const size_t n_pad = GGML_PAD(N, F16_N_TILE);
        if (m_pad == 0 || n_pad == 0) {
            return 0;
        }
        // Include alignment and the largest cluster base-pointer table.
        constexpr size_t metadata_size = 64 + 16 * sizeof(uint64_t);
        const size_t slices = static_cast<size_t>(n_threads);
        GGML_ASSERT(m_pad <= (SIZE_MAX - metadata_size) / n_pad / sizeof(_Float16) / slices);
        return slices * m_pad * n_pad * sizeof(_Float16) + metadata_size;
    }

    // Dense Q41Block weights use the same activation quantization as M1 for
    // short verifier batches, without M16 padding or split-K F16 partials.
    static bool small_m_fused_supported(const size_t M, const size_t K) {
        return M >= 2 && M <= 4 && K > 0 && K % KB == 0;
    }

    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) const override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }
        const size_t N         = static_cast<size_t>(op->src[0]->ne[1]);
        const size_t M         = static_cast<size_t>(op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3]);
        const size_t K         = static_cast<size_t>(op->src[1]->ne[0]);
        const size_t gemv_rows = small_m_fused_supported(M, K) && op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1 ? M : 1;
        size_t gemv_size = gemv_rows * ((K + KB - 1) / KB) * 38;
        if (gemv_rows > 1) {
            // Keep the interleaved four-row tile separate from the original
            // quantized rows and align its FP32 scale fields.
            gemv_size = GGML_PAD(gemv_size, 64) + 4 * (K / KB) * 38;
        }
        size = std::max(partial_workspace_size(M, N, n_threads), GGML_PAD(gemv_size, sizeof(int64_t)));
        return true;
    }

    // Pattern 3: the sibling FFN projections (gate/up) of one split SwiGLU share their activation.
    // Cast it once into a graph-scoped M16 pack and drive both GEMMs from it, so the F32 -> F16
    // conversion is paid once instead of twice. Emitted at the second projection's position (see
    // try_fuse_node); SwiGLU stays a separate node.
    bool compute_forward_fused(ggml::spacemit::context & ctx, const spacemit_opnode & node) const override {
        if (node.opcode != SPACEMIT_OP_MUL_MAT_FFN || node.fused.size() != 1) {
            return false;
        }
        ggml_tensor * first  = node.fused[0];
        ggml_tensor * second = node.node;

        static const bool trace = getenv("GGML_SPACEMIT_FFN_TRACE") != nullptr;
        const auto run_separately = [&](const char * why) {
            if (trace && ctx.ith == 0) {
                GGML_LOG_INFO("ffn_trace: fused op fell back to separate (%s)\n", why);
            }
            if (!compute_forward(ctx, first)) {
                return false;
            }
            ctx.sync();
            return compute_forward(ctx, second);
        };

        // Recheck the actual buffers and traits on a cached graph before any worker writes.
        if (!ggml_spacemit_ffn_f16_eligible(first, second)) {
            return run_separately("ineligible");
        }
        const size_t pack_bytes = ggml_spacemit_ffn_f16_workspace(first, second);
        if (!ctx.shared.data || ctx.workspace_size < pack_bytes) {
            return run_separately("no tcm or workspace");
        }

        const ggml_tensor * input = first->src[1];
        const size_t        M     = static_cast<size_t>(input->ne[1]);
        const size_t        K     = static_cast<size_t>(input->ne[0]);
        const size_t        N     = static_cast<size_t>(first->ne[0]);

        const size_t m_pad    = GGML_PAD(M, F16_M_TILE);
        const size_t mt_count = m_pad / F16_M_TILE;
        const size_t nt_count = N / F16_N_TILE;
        const size_t ith      = ctx.ith;
        const size_t nth      = ctx.nth;
        constexpr int64_t in_tile_bytes =
            mlir::speir::ConstAlignedPackedPtr<
                _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                mlir::speir::RowMajor>::tile_elems * sizeof(_Float16);
        constexpr int64_t weight_tile_bytes =
            mlir::speir::ConstAlignedPackedPtr<
                _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                mlir::speir::RowMajor>::tile_elems * sizeof(_Float16);

        // A stays resident in TCM for every M16 tile, so kb covers all of them plus one B tile.
        const size_t tcm_size = static_cast<size_t>(ctx.shared.size);
        const size_t kb       = std::min(K, (tcm_size / ((m_pad + F16_N_TILE) * sizeof(_Float16))) & ~size_t{ KB - 1 });
        if (kb < KB) {
            return run_separately("tcm too small");
        }
        if (trace && ctx.ith == 0) {
            GGML_LOG_INFO("ffn_trace: fused M=%zu K=%zu N=%zu kb=%zu\n", M, K, N, kb);
        }

        // All workers cast disjoint M16 tiles exactly once for both projections.
        auto * packed = reinterpret_cast<_Float16 *>((reinterpret_cast<uintptr_t>(ctx.workspace) + 63) & ~uintptr_t{ 63 });
        for (size_t mt = ith; mt < mt_count; mt += nth) {
            const size_t m0 = mt * F16_M_TILE;
            ops_.castpack_a((void *) input->data,
                            static_cast<int64_t>(m0 * input->nb[1]),
                            static_cast<int64_t>(input->nb[1]),
                            (void *) (packed + m0 * K), 0,
                            static_cast<int64_t>(K * F16_M_TILE * sizeof(_Float16)),
                            static_cast<int64_t>(std::min(F16_M_TILE, M - m0)),
                            static_cast<int64_t>(K), 1, static_cast<int64_t>(K / 8));
        }
        ctx.sync();  // publish the shared pack before any projection reads it

        auto *        a_tile       = reinterpret_cast<_Float16 *>(ctx.shared.data);
        auto *        b_tile       = a_tile + m_pad * kb;
        const size_t  b_row_stride = (K / KB) * KB_BYTES;  // bytes per N32 tile row
        ggml_tensor * projections[2] = { first, second };

        for (size_t k0 = 0; k0 < K; k0 += kb) {
            const size_t kk = std::min(kb, K - k0);
            // The pack is chunk-major ([K/8][M16][8], 128 halfs per chunk), so one K chunk is a
            // contiguous run of whole 16x8 chunks. Both projections read this staged copy.
            for (size_t mt = 0; mt < mt_count; ++mt) {
                const _Float16 * src = packed + mt * F16_M_TILE * K + (k0 / 8) * F16_M_TILE * 8;
                _Float16 *       tmp = a_tile + mt * F16_M_TILE * kb;
                memcpy(tmp, src, (kk / 8) * F16_M_TILE * 8 * sizeof(_Float16));
            }
            // Each worker owns independent (projection, N32) columns; K chunks keep the existing
            // F32 accumulation order. Neither vfwmadot kernel is changed.
            for (size_t task = ith; task < 2 * nt_count; task += nth) {
                const size_t  nt      = task % nt_count;
                ggml_tensor * dst     = projections[task / nt_count];
                auto *        weights = static_cast<uint8_t *>(dst->src[0]->data);
                ops_.dequantpack_b((void *) (weights + nt * b_row_stride + (k0 / KB) * KB_BYTES),
                                   0, static_cast<int64_t>(b_row_stride),
                                   (void *) b_tile, 0,
                                   static_cast<int64_t>((kk / 8) * 512),
                                   1, static_cast<int64_t>(kk / KB),
                                   1, static_cast<int64_t>(kk / 8));
                for (size_t mt = 0; mt < mt_count; ++mt) {
                    const size_t m0  = mt * F16_M_TILE;
                    float *      out = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + m0 * dst->nb[1]) +
                                       nt * F16_N_TILE;
                    spacemit_kernels::ime2::gemm_kernel(
                        mlir::speir::ConstAlignedPackedPtr<
                            _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                            mlir::speir::RowMajor>(a_tile + mt * F16_M_TILE * kb),
                        { int64_t(kk * F16_M_TILE * sizeof(_Float16)), in_tile_bytes },
                        mlir::speir::ConstAlignedPackedPtr<
                            _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                            mlir::speir::RowMajor>(b_tile),
                        { int64_t(kk * F16_N_TILE * sizeof(_Float16)), weight_tile_bytes },
                        mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(out),
                        { int64_t(F16_M_TILE * dst->nb[1]), int64_t(dst->nb[1]) },
                        std::min(F16_M_TILE, M - m0), F16_N_TILE, kk, k0 != 0);
                }
            }
        }
        // The enclosing graph executor synchronizes before SwiGLU or a workspace reuse.
        return true;
    }

    size_t fused_workspace_bytes(const spacemit_opnode & node) const override {
        if (node.opcode == SPACEMIT_OP_MUL_MAT_FFN && node.fused.size() == 1) {
            return ggml_spacemit_ffn_f16_workspace(node.fused[0], node.node);
        }
        return 0;
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }

        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        ggml_tensor *       dst  = op;

        const size_t K             = static_cast<size_t>(src1->ne[0]);
        const size_t M             = static_cast<size_t>(src1->ne[1] * src1->ne[2] * src1->ne[3]);

        const size_t N             = static_cast<size_t>(src0->ne[1]);
        const size_t a_src_stride  = src1->nb[1];  // bytes
        const size_t a_src_stride0 = src1->nb[0];  // bytes
        GGML_ASSERT(a_src_stride0 == sizeof(float));
        GGML_ASSERT(dst->nb[0] == sizeof(float));

        const int ith = ctx.ith;
        const int nth = ctx.nth;

        const size_t out_row_stride = dst->nb[1];  // bytes

        constexpr size_t m_tile = F16_M_TILE;
        constexpr size_t n_tile = F16_N_TILE;
        constexpr int64_t in_tile_bytes =
            mlir::speir::ConstAlignedPackedPtr<_Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>,
                                               64, mlir::speir::RowMajor>::tile_elems *
            sizeof(_Float16);
        constexpr int64_t weight_tile_bytes =
            mlir::speir::ConstAlignedPackedPtr<_Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>,
                                               64, mlir::speir::RowMajor>::tile_elems *
            sizeof(_Float16);
        constexpr int64_t out_tile_bytes =
            mlir::speir::AlignedPackedPtr<
                _Float16,
                mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>, 64,
                mlir::speir::RowMajor>::tile_elems *
            sizeof(_Float16);
        const std::array<int64_t, 2> out_stride = {
            int64_t(m_tile * out_row_stride), int64_t(out_row_stride)};
        const size_t     mt_count = (M + m_tile - 1) / m_tile;
        const size_t     nt_count = (N + n_tile - 1) / n_tile;
        const size_t partial_workspace = ctx.workspace_size;

        void *      tcm_buffer      = ctx.shared.data;
        const int64_t tcm_buffer_size = ctx.shared.size;
        if (tcm_buffer == nullptr || tcm_buffer_size <= 0) {
            GGML_ABORT("q4_0_f16: no shared TCM buffer");
        }
        const size_t tcm_size = static_cast<size_t>(tcm_buffer_size);

        const gemm_path_f16 & ops = ops_;
        const auto & pack_func   = ops.castpack_a;
        const auto & q41_func    = ops.dequantpack_b;
        const auto   gemv_func   = ops.dot_gemv;
        const auto & reduce_func = ops.reducesum;

        const auto * a_src = reinterpret_cast<const uint8_t *>(src1->data);
        const auto * b_src = reinterpret_cast<const uint8_t *>(src0->data);
        auto *       out   = reinterpret_cast<uint8_t *>(dst->data);

        if (small_m_fused_supported(M, K) && src1->ne[2] == 1 && src1->ne[3] == 1) {
            constexpr size_t a_blk_len = 32;
            const size_t a_blk_stride = spacemit_kernels::q8_blk_size(a_blk_len, true);
            const size_t k_blks = K / KB;
            const size_t quant_row_stride = k_blks * a_blk_stride;
            GGML_ASSERT(ctx.workspace_size >= M * quant_row_stride);
            auto * quant_a = reinterpret_cast<uint8_t *>(ctx.workspace);

            // Distribute all (row, K-block) pairs, but end each quantizer call at
            // its source row boundary so non-contiguous row strides are honored.
            const size_t tasks = M * k_blks;
            const size_t tasks_per_thread = (tasks + static_cast<size_t>(nth) - 1) / nth;
            const size_t task_end = std::min((static_cast<size_t>(ith) + 1) * tasks_per_thread, tasks);
            for (size_t task = static_cast<size_t>(ith) * tasks_per_thread; task < task_end;) {
                const size_t row = task / k_blks;
                const size_t kb0 = task % k_blks;
                const size_t count = std::min(task_end - task, k_blks - kb0);
                ops.quantize_a_gemv(
                    a_blk_len, reinterpret_cast<const float *>(a_src + row * a_src_stride) + kb0 * a_blk_len,
                    count * a_blk_len, quant_a + row * quant_row_stride + kb0 * a_blk_stride);
                task += count;
            }
            ctx.sync();

            const size_t packed_offset = GGML_PAD(M * quant_row_stride, 64);
            GGML_ASSERT(ctx.workspace_size >= packed_offset + 4 * quant_row_stride);
            uint8_t * quant_a_m4 = quant_a + packed_offset;
            const size_t kb0 = k_blks * static_cast<size_t>(ith) / nth;
            const size_t kb1 = k_blks * static_cast<size_t>(ith + 1) / nth;
            if (kb1 > kb0) {
                spacemit_kernels::ime2::pack_q8_rows_m4(quant_a + kb0 * a_blk_stride, quant_row_stride, M,
                                                       kb1 - kb0, quant_a_m4 + kb0 * 4 * a_blk_stride);
            }
            ctx.sync();

            const size_t b_row_stride = k_blks * ROW_PITCH;
            constexpr size_t tile_cols = 32;
            for (int64_t ni = static_cast<int64_t>(ith) * tile_cols; ni < static_cast<int64_t>(N);
                 ni += static_cast<int64_t>(tile_cols) * nth) {
                const size_t nb_real = std::min(N - static_cast<size_t>(ni), tile_cols);
                const uint8_t * b_row = b_src + ni * b_row_stride;
                GGML_ASSERT(out_row_stride % sizeof(float) == 0);
                const auto fused = Mode == q41_zero_point_mode::fixed_8
                    ? spacemit_kernels::ime2::gemm_kernel_i8i4_m4_q40
                    : spacemit_kernels::ime2::gemm_kernel_i8i4_m4_q41;
                fused(quant_a_m4, b_row, reinterpret_cast<float *>(out) + ni,
                      M, nb_real, k_blks, out_row_stride / sizeof(float));
            }
            return true;
        }

        // Decode quantizes A once; workers compute separate N32 weight tiles.
        if (M == 1 && K % KB == 0) {
            constexpr size_t a_blk_len      = 32;
            const size_t     a_blk_stride   = spacemit_kernels::q8_blk_size(a_blk_len, true);
            const size_t     a_k_blks       = K / KB;
            const size_t     k_blks         = K / KB;
            const size_t     gemv_ws_needed = a_k_blks * a_blk_stride;
            if (ctx.workspace_size >= gemv_ws_needed) {
                auto * quant_a = reinterpret_cast<uint8_t *>(ctx.workspace);

                int task_per_thread = spacemit_kernels::div_round_up((int) a_k_blks, nth);
                int a_blk_start     = ith * task_per_thread;
                int a_blk_end       = std::min(a_blk_start + task_per_thread, (int) a_k_blks);
                if (a_blk_start < a_blk_end) {
                    ops.quantize_a_gemv(
                        a_blk_len, reinterpret_cast<const float *>(a_src) + a_blk_start * a_blk_len,
                        (a_blk_end - a_blk_start) * a_blk_len, quant_a + a_blk_start * a_blk_stride);
                }

                ctx.sync();

                uint8_t * expanded = nullptr;
                if (K <= 2048 && N >= 1024 && k_blks <= tcm_size / 512) {
                    expanded = reinterpret_cast<uint8_t *>(tcm_buffer);
                    spacemit_kernels::ime2::expand_q8_gemv_a(quant_a, expanded, k_blks);
                }
                const auto expanded_gemv = Mode == q41_zero_point_mode::fixed_8
                    ? spacemit_kernels::ime2::gemm_kernel_i8i4_m1_q40_expanded
                    : spacemit_kernels::ime2::gemm_kernel_i8i4_m1_q41_expanded;

                const uint8_t * gemv_a = quant_a;
                const size_t stage_offset = expanded ? GGML_PAD(k_blks * 512, 128) : 0;
                if ((!expanded || Mode != q41_zero_point_mode::fixed_8) &&
                    K >= 256 && N >= 256 && stage_offset <= tcm_size &&
                    gemv_ws_needed <= tcm_size - stage_offset) {
                    auto * local_a = reinterpret_cast<uint8_t *>(tcm_buffer) + stage_offset;
                    // Retain the compact 38-byte layout and all scale/sum bits.
                    // The optional expanded operand occupies a disjoint prefix.
                    memcpy(local_a, quant_a, gemv_ws_needed);
                    gemv_a = local_a;
                }

                const size_t b_row_stride = k_blks * ROW_PITCH;
                constexpr size_t tile_cols = 32;
                for (int64_t ni = (int64_t) ith * tile_cols; ni < (int64_t) N;
                     ni += (int64_t) tile_cols * nth) {
                    const int64_t nb_real = std::min((int64_t) N - ni, (int64_t) tile_cols);
                    const uint8_t * b_row = b_src + ni * b_row_stride;
                    auto *          c_row = reinterpret_cast<float *>(out) + ni;
                    if (expanded) {
                        expanded_gemv(gemv_a, b_row, c_row, (size_t) nb_real, k_blks, expanded);
                    } else {
                        gemv_func(gemv_a, b_row, c_row, (size_t) nb_real, k_blks);
                    }
                }
                return true;
            }
        }

        if (q4_0_f16_split_n(K, M) && K % KB == 0) {
            // Keep all padded A rows in TCM and reuse them across this worker's N tiles.
            const size_t m_pad  = (M + m_tile - 1) & ~size_t{ m_tile - 1 };
            const size_t kb_res = (tcm_size / ((m_pad + n_tile) * sizeof(_Float16))) & ~size_t{ 31 };
            const size_t kb_a   = std::min(K, kb_res);
            if (kb_a >= 32 && (m_pad + n_tile) * kb_a * sizeof(_Float16) <= tcm_size) {
                auto * a_tile = reinterpret_cast<_Float16 *>(tcm_buffer);
                auto * b_tile = a_tile + m_pad * kb_a;
                const size_t b_row_stride = (K / KB) * KB_BYTES;  // bytes per N32 tile row
                const size_t m_tiles = (M + m_tile - 1) / m_tile;
                for (size_t k0 = 0; k0 < K; k0 += kb_a) {
                    const size_t kk = std::min(kb_a, K - k0);
                    for (size_t mt = 0; mt < m_tiles; ++mt) {
                        const size_t tm0 = mt * m_tile;
                        pack_func((void *) (a_src + tm0 * a_src_stride),
                                  static_cast<int64_t>(k0 * sizeof(float)),
                                  static_cast<int64_t>(a_src_stride),
                                  (void *) (a_tile + mt * m_tile * kb_a), 0,
                                  static_cast<int64_t>(kb_a * m_tile * sizeof(_Float16)),
                                  static_cast<int64_t>(std::min(m_tile, M - tm0)),
                                  static_cast<int64_t>(kk),
                                  1, static_cast<int64_t>(kk / 8));
                    }
                    for (size_t nt_i = (size_t) ith; nt_i < nt_count; nt_i += (size_t) nth) {
                        const size_t n0 = nt_i * n_tile;
                        const size_t nc = std::min(n_tile, N - n0);
                        q41_func((void *) (b_src + nt_i * b_row_stride + (k0 / KB) * KB_BYTES),
                                 0,
                                 static_cast<int64_t>(b_row_stride),
                                 (void *) b_tile, 0,
                                 static_cast<int64_t>(kk / 8) * 512,
                                 1, static_cast<int64_t>(kk / KB),
                                 1, static_cast<int64_t>(kk / 8));
                        for (size_t mt = 0; mt < m_tiles; ++mt) {
                            const size_t tm0    = mt * m_tile;
                            float *     c_tile = reinterpret_cast<float *>(out + tm0 * out_row_stride) + n0;
                            spacemit_kernels::ime2::gemm_kernel(
                                mlir::speir::ConstAlignedPackedPtr<
                                    _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                                    mlir::speir::RowMajor>(a_tile + mt * m_tile * kb_a),
                                { int64_t(kk * m_tile * sizeof(_Float16)), in_tile_bytes },
                                mlir::speir::ConstAlignedPackedPtr<
                                    _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                                    mlir::speir::RowMajor>(b_tile),
                                { int64_t(kk * n_tile * sizeof(_Float16)), weight_tile_bytes },
                                mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(c_tile), out_stride,
                                std::min(m_tile, M - tm0), nc, kk, k0 != 0);
                        }
                    }
                }
                return true;
            }
            // If A cannot fit, keep one B tile resident and stream M groups through the A slot.
            const size_t bytes_per_k  = (m_tile + n_tile) * sizeof(_Float16);
            const size_t kb           = std::min(K, (tcm_size / bytes_per_k) & ~size_t{ 31 });
            const size_t b_tile_bytes = n_tile * kb * sizeof(_Float16);
            const size_t a_budget     = tcm_size > b_tile_bytes ? tcm_size - b_tile_bytes : 0;
            const size_t m_fit        = kb >= 32 ? (a_budget / (kb * sizeof(_Float16))) & ~size_t{ 15 } : 0;
            if (m_fit >= m_tile) {
                auto * a_tile = reinterpret_cast<_Float16 *>(tcm_buffer);
                auto * b_tile = a_tile + m_fit * kb;
                const size_t b_row_stride = (K / KB) * KB_BYTES;  // bytes per N32 tile row
                for (size_t nt_i = (size_t) ith; nt_i < nt_count; nt_i += (size_t) nth) {
                    const size_t n0 = nt_i * n_tile;
                    const size_t nc = std::min(n_tile, N - n0);
                    for (size_t k0 = 0; k0 < K; k0 += kb) {
                        const size_t kk = std::min(kb, K - k0);
                        q41_func((void *) (b_src + nt_i * b_row_stride + (k0 / KB) * KB_BYTES),
                                 0,
                                 static_cast<int64_t>(b_row_stride),
                                 (void *) b_tile, 0,
                                 static_cast<int64_t>(kk / 8) * 512,
                                 1, static_cast<int64_t>(kk / KB),
                                 1, static_cast<int64_t>(kk / 8));
                        for (size_t m0 = 0; m0 < M; m0 += m_fit) {
                            const size_t m_count = std::min(m_fit, M - m0);
                            const size_t m_tiles = (m_count + m_tile - 1) / m_tile;
                            for (size_t mt = 0; mt < m_tiles; ++mt) {
                                const size_t tm0 = m0 + mt * m_tile;
                                pack_func((void *) (a_src + tm0 * a_src_stride),
                                          static_cast<int64_t>(k0 * sizeof(float)),
                                          static_cast<int64_t>(a_src_stride),
                                          (void *) (a_tile + mt * m_tile * kb), 0,
                                          static_cast<int64_t>(kb * m_tile * sizeof(_Float16)),
                                          static_cast<int64_t>(std::min(m_tile, M - tm0)),
                                          static_cast<int64_t>(kk),
                                          1, static_cast<int64_t>(kk / 8));
                                float * c_tile = reinterpret_cast<float *>(out + tm0 * out_row_stride) + n0;
                                spacemit_kernels::ime2::gemm_kernel(
                                    mlir::speir::ConstAlignedPackedPtr<
                                        _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                                        mlir::speir::RowMajor>(a_tile + mt * m_tile * kb),
                                    { int64_t(kk * m_tile * sizeof(_Float16)), in_tile_bytes },
                                    mlir::speir::ConstAlignedPackedPtr<
                                        _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                                        mlir::speir::RowMajor>(b_tile),
                                    { int64_t(kk * n_tile * sizeof(_Float16)), weight_tile_bytes },
                                    mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(c_tile), out_stride,
                                    std::min(m_tile, M - tm0), nc, kk, k0 != 0);
                            }
                        }
                    }
                }
                return true;
            }
        }

        // Split M/N across workers; accumulate K chunks directly into F32 output.
        if (K < Q4_0_F16_SPLIT_K_MIN && M > Q4_0_F16_SPLIT_N_M_MAX && K % KB == 0) {
            const size_t bytes_per_k  = (m_tile + n_tile) * sizeof(_Float16);
            const size_t kb           = std::min(K, (tcm_size / bytes_per_k) & ~size_t{ 31 });
            const size_t b_tile_bytes = n_tile * kb * sizeof(_Float16);
            const size_t a_budget     = tcm_size > b_tile_bytes ? tcm_size - b_tile_bytes : 0;
            const size_t m_fit        = kb >= 32 ? (a_budget / (kb * sizeof(_Float16))) & ~size_t{ 15 } : 0;
            if (m_fit >= m_tile) {
                // Split N only when each M group fits one block, avoiding extra M passes.
                const size_t n_parts = nth >= 4 && nth % 2 == 0 && nt_count >= 2 &&
                                               GGML_PAD((M + nth / 2 - 1) / (nth / 2), m_tile) <= m_fit
                                           ? 2 : 1;
                const size_t m_parts = (size_t) nth / n_parts;
                const size_t m_group = (size_t) ith / n_parts;
                const size_t n_group = (size_t) ith % n_parts;
                const size_t nt_begin = nt_count * n_group / n_parts;
                const size_t nt_end   = nt_count * (n_group + 1) / n_parts;
                size_t mb_count = (M + m_fit - 1) / m_fit;
                if (mb_count < m_parts) {
                    mb_count = m_parts;
                }
                size_t m_block = 0;
                do {
                    // M16 padding must not create an empty final block.
                    m_block = (((M + mb_count - 1) / mb_count) + 15) & ~size_t{ 15 };
                    if ((mb_count - 1) * m_block < M) {
                        break;
                    }
                    --mb_count;
                } while (mb_count > 1);
                if (m_block <= m_fit && m_block >= m_tile) {
                    auto * a_tile = reinterpret_cast<_Float16 *>(tcm_buffer);
                    auto * b_tile = a_tile + m_block * kb;
                    const size_t b_row_stride = (K / KB) * KB_BYTES;  // bytes per N32 tile row
                    for (size_t mb_i = m_group; mb_i < mb_count; mb_i += m_parts) {
                        const size_t mb      = mb_i * m_block;
                        const size_t m_count = std::min(m_block, M - mb);
                        const size_t m_tiles = (m_count + m_tile - 1) / m_tile;
                        for (size_t k0 = 0; k0 < K; k0 += kb) {
                            const size_t kk = std::min(kb, K - k0);
                            for (size_t mt = 0; mt < m_tiles; ++mt) {
                                const size_t tm0 = mb + mt * m_tile;
                                pack_func((void *) (a_src + tm0 * a_src_stride),
                                          static_cast<int64_t>(k0 * sizeof(float)),
                                          static_cast<int64_t>(a_src_stride),
                                          (void *) (a_tile + mt * m_tile * kb), 0,
                                          static_cast<int64_t>(kb * m_tile * sizeof(_Float16)),
                                          static_cast<int64_t>(std::min(m_tile, M - tm0)),
                                          static_cast<int64_t>(kk),
                                          1, static_cast<int64_t>(kk / 8));
                            }
                            for (size_t nt = nt_begin; nt < nt_end; ++nt) {
                                const size_t n0 = nt * n_tile;
                                const size_t nc = std::min(n_tile, N - n0);
                                q41_func((void *) (b_src + nt * b_row_stride + (k0 / KB) * KB_BYTES),
                                         0,
                                         static_cast<int64_t>(b_row_stride),
                                         (void *) b_tile, 0,
                                         static_cast<int64_t>(kk / 8) * 512,
                                         1, static_cast<int64_t>(kk / KB),
                                         1, static_cast<int64_t>(kk / 8));
                                for (size_t mt = 0; mt < m_tiles; ++mt) {
                                    const size_t tm0   = mb + mt * m_tile;
                                    float *       c_tile = reinterpret_cast<float *>(out + tm0 * out_row_stride) + n0;
                                    spacemit_kernels::ime2::gemm_kernel(
                                        mlir::speir::ConstAlignedPackedPtr<
                                            _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>,
                                            64, mlir::speir::RowMajor>(a_tile + mt * m_tile * kb),
                                        { int64_t(kk * m_tile * sizeof(_Float16)), in_tile_bytes },
                                        mlir::speir::ConstAlignedPackedPtr<
                                            _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>,
                                            64, mlir::speir::RowMajor>(b_tile),
                                        { int64_t(kk * n_tile * sizeof(_Float16)), weight_tile_bytes },
                                        mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(c_tile), out_stride,
                                        std::min(m_tile, M - tm0), nc, kk, k0 != 0);
                                }
                            }
                        }
                    }
                    return true;
                }
            }
        }

        // Each two-core cluster shares a K slice and reads both B tiles from the paired TCM blocks.
        if ((nth % 2) == 0 && nth <= 16 && K % KB == 0) {
            const size_t g  = (size_t) nth / 2;
            const size_t ks = K / g;
            const size_t b_slot = n_tile * ks;                    // f16 per B slot
            const size_t n_chunk = n_tile * 2;                    // 64 columns per cluster chunk
            const size_t chunks  = (N + n_chunk - 1) / n_chunk;
            const auto m_fit_for = [&](size_t slots) {
                const size_t b_bytes  = slots * b_slot * sizeof(_Float16);
                const size_t a_budget = tcm_size > b_bytes + 64 ? tcm_size - b_bytes - 64 : 0;
                return (a_budget / (ks * sizeof(_Float16))) & ~size_t{ 15 };
            };
            const auto n_passes = [&](size_t m_fit) {
                const size_t m_cap = m_fit * 2;
                return (M + m_cap - 1) / m_cap;
            };
            const size_t m_fit1 = m_fit_for(1);
            const size_t m_fit2 = m_fit_for(2);
            const size_t slots =
                chunks > 1 && m_fit2 >= m_tile && n_passes(m_fit2) == n_passes(m_fit1) ? 2 : 1;
            const size_t m_fit = slots == 2 ? m_fit2 : m_fit1;
            // Prefer split-K only when the cluster A budget is small and split-K needs fewer M passes.
            bool route_split_k = false;
            if (m_fit >= m_tile && m_fit1 < 128 && K % (KB * (size_t) nth) == 0) {
                const size_t ksg  = (size_t) K / (size_t) nth;
                const size_t bg   = n_tile * ksg * sizeof(_Float16);
                const size_t mfg  = tcm_size > bg
                                        ? ((tcm_size - bg) / (ksg * sizeof(_Float16))) & ~size_t{ 15 }
                                        : 0;
                if (mfg >= m_tile) {
                    const size_t mbg = std::min(std::max(M, m_tile), mfg);
                    route_split_k    = (M + mbg - 1) / mbg < n_passes(m_fit);
                }
            }
            // Per-thread TCM: [m_fit x ks A][slots x 32 x ks B][64B flags].
            const size_t slice_stride = mt_count * nt_count * m_tile * n_tile;
            const size_t metadata_size = 64 + static_cast<size_t>(nth) * sizeof(uint64_t);
            if (!route_split_k && K % (KB * g) == 0 && m_fit >= m_tile &&
                partial_workspace >= metadata_size &&
                g <= (partial_workspace - metadata_size) / sizeof(_Float16) / slice_stride) {
                GGML_ASSERT(
                    (mlir::speir::ConstAlignedPackedPtr<_Float16,
                                                        mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>,
                                                        64, mlir::speir::RowMajor>::is_aligned(tcm_buffer)));
                const size_t group    = (size_t) ith / 2;
                const size_t intra    = (size_t) ith % 2;
                const size_t sib      = (size_t) ith ^ 1;
                const size_t slice_k0 = group * ks;
                const std::array<int64_t, 2> in_stride = {
                    int64_t(ks * m_tile * sizeof(_Float16)), in_tile_bytes};
                const std::array<int64_t, 2> weight_stride = {
                    int64_t(ks * n_tile * sizeof(_Float16)), weight_tile_bytes};
                const std::array<int64_t, 2> partial_stride = {
                    int64_t(nt_count * g) * out_tile_bytes, int64_t(g) * out_tile_bytes};
                auto * partials_h = reinterpret_cast<_Float16 *>(
                    (reinterpret_cast<uintptr_t>(ctx.workspace) + 63) & ~uintptr_t{ 63 });
                const mlir::speir::AlignedPackedPtr<
                    _Float16,
                    mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>,
                    64, mlir::speir::RowMajor>
                    partial_tiles(partials_h);
                uint64_t * bases = reinterpret_cast<uint64_t *>(partials_h + g * slice_stride);
                auto * a_blk = reinterpret_cast<_Float16 *>(tcm_buffer);
                auto * b_blk = a_blk + m_fit * ks;             // slot 0; slot 1 at +b_slot
                volatile uint64_t * f_ready =
                    reinterpret_cast<volatile uint64_t *>(reinterpret_cast<uint8_t *>(tcm_buffer) + tcm_size - 64);
                volatile uint64_t * f_done = f_ready + 1;

                bases[ith] = (uint64_t) tcm_buffer;
                *f_ready   = 0;
                *f_done    = 0;
                ctx.sync();
                const auto * sib_base = reinterpret_cast<const uint8_t *>(bases[sib]);
                const auto * sib_b_blk =
                    reinterpret_cast<const _Float16 *>(sib_base + m_fit * ks * sizeof(_Float16));
                volatile uint64_t * sib_ready =
                    reinterpret_cast<volatile uint64_t *>(const_cast<uint8_t *>(sib_base) + tcm_size - 64);
                volatile uint64_t * sib_done = sib_ready + 1;

                const size_t b_row_stride = (K / KB) * KB_BYTES;  // bytes per N32 tile row
                const size_t m_cap   = m_fit * 2;

                // Both threads use the same rotated visit order and B-slot index.
                auto dequant_chunk = [&](size_t pos) {
                    const size_t chunk = (pos + group) % chunks;
                    const size_t nt    = (chunk * n_chunk) / n_tile + intra;
                    if (nt >= nt_count) {
                        return;
                    }
                    q41_func((void *) (b_src + nt * b_row_stride +
                                           (slice_k0 / KB) * KB_BYTES),
                             0,
                             static_cast<int64_t>(b_row_stride),
                             (void *) (b_blk + (pos % slots) * b_slot), 0,
                             static_cast<int64_t>((ks / 8) * 512),
                             1, static_cast<int64_t>(ks / KB),
                             1, static_cast<int64_t>(ks / 8));
                };

                uint64_t seq = 0;   // Monotonic across passes.
                for (size_t mb = 0; mb < M; mb += m_cap) {
                    const size_t rows   = std::min(m_cap, M - mb);
                    size_t       r0     = std::min(std::min(((rows + 31) / 32) * 16, rows), m_fit);
                    const size_t row0   = mb + (intra == 0 ? 0 : r0);
                    const size_t rows_t = intra == 0 ? r0 : rows - r0;
                    const size_t m_tiles = (rows_t + m_tile - 1) / m_tile;
                    // Publish B before packing A; the previous pass must have released this slot.
                    dequant_chunk(0);
                    __sync_synchronize();
                    *f_ready = seq + 1;
                    for (size_t mt = 0; mt < m_tiles; ++mt) {
                        const size_t tm0 = row0 + mt * m_tile;
                        pack_func((void *) (a_src + tm0 * a_src_stride),
                                  static_cast<int64_t>(slice_k0 * sizeof(float)),
                                  static_cast<int64_t>(a_src_stride),
                                  (void *) (a_blk + mt * m_tile * ks), 0,
                                  static_cast<int64_t>(ks * m_tile * sizeof(_Float16)),
                                  static_cast<int64_t>(std::min(m_tile, rows_t - mt * m_tile)),
                                  static_cast<int64_t>(ks),
                                  1, static_cast<int64_t>(ks / 8));
                    }
                    for (size_t j = 0; j < chunks; ++j) {
                        const size_t chunk = (j + group) % chunks;
                        const size_t n0    = chunk * n_chunk;
                        const size_t nt    = n0 / n_tile + intra;
                        const size_t nt_s  = n0 / n_tile + (1 - intra); // sibling's tile
                        ++seq;
                        if (nt < nt_count) {
                            const size_t nc = std::min(n_tile, N - nt * n_tile);
                            for (size_t mt = 0; mt < m_tiles; ++mt) {
                                const size_t tm0 = row0 + mt * m_tile;
                                const mlir::speir::AlignedPackedPtr<
                                    _Float16,
                                    mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>,
                                                            mlir::speir::C<8>>,
                                    64, mlir::speir::RowMajor>
                                    c_blk(partial_tiles.tile_ptr(((tm0 / m_tile) * nt_count + nt) * g + group));
                                spacemit_kernels::ime2::gemm_kernel(
                                    mlir::speir::ConstAlignedPackedPtr<
                                        _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                                        mlir::speir::RowMajor>(a_blk + mt * m_tile * ks),
                                    in_stride,
                                    mlir::speir::ConstAlignedPackedPtr<
                                        _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                                        mlir::speir::RowMajor>(b_blk + (j % slots) * b_slot),
                                    weight_stride, c_blk, partial_stride, std::min(m_tile, rows_t - mt * m_tile), nc,
                                    ks);
                            }
                        }
                        while (*sib_ready < seq) ;
                        __sync_synchronize();
                        if (nt_s < nt_count) {
                            const size_t nc = std::min(n_tile, N - nt_s * n_tile);
                            for (size_t mt = 0; mt < m_tiles; ++mt) {
                                const size_t tm0 = row0 + mt * m_tile;
                                const mlir::speir::AlignedPackedPtr<
                                    _Float16,
                                    mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>,
                                                            mlir::speir::C<8>>,
                                    64, mlir::speir::RowMajor>
                                    c_blk(partial_tiles.tile_ptr(((tm0 / m_tile) * nt_count + nt_s) * g + group));
                                spacemit_kernels::ime2::gemm_kernel(
                                    mlir::speir::ConstAlignedPackedPtr<
                                        _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                                        mlir::speir::RowMajor>(a_blk + mt * m_tile * ks),
                                    in_stride,
                                    mlir::speir::ConstAlignedPackedPtr<
                                        _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                                        mlir::speir::RowMajor>(sib_b_blk + (j % slots) * b_slot),
                                    weight_stride, c_blk, partial_stride, std::min(m_tile, rows_t - mt * m_tile), nc,
                                    ks);
                            }
                        }
                        __sync_synchronize();
                        *f_done = seq;
                        // Refill only after the sibling releases the slot: seq for one slot, seq-1 for two.
                        if (j + 1 < chunks) {
                            while (*sib_done < seq - (slots - 1)) ;
                            dequant_chunk(j + 1);
                            __sync_synchronize();
                            *f_ready = seq + 1;
                        }
                    }
                    // The next pass overwrites slot 0; wait for its final reader.
                    while (*sib_done < seq) ;
                }

                ctx.sync();
                constexpr size_t reduce_chunk = 4;  // tiles per chunk
                const size_t     tile_count   = mt_count * nt_count;
                const size_t     n_rchunks    = (tile_count + reduce_chunk - 1) / reduce_chunk;
                for (size_t c = (size_t) ith; c < n_rchunks; c += (size_t) nth) {
                    const size_t t0 = c * reduce_chunk;
                    const size_t t1 = std::min(tile_count, t0 + reduce_chunk);
                    for (size_t ti = t0; ti < t1; ++ti) {
                        const size_t     mt      = ti / nt_count;
                        const size_t     nt      = ti % nt_count;
                        const mlir::speir::ConstAlignedPackedPtr<
                            _Float16,
                            mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>,
                                                    mlir::speir::C<8>>,
                            64, mlir::speir::RowMajor>
                            tile(partial_tiles.tile_ptr(ti * g));
                        const size_t     count_m = std::min(m_tile, M - mt * m_tile);
                        const size_t     count_n = std::min(n_tile, N - nt * n_tile);
                        auto *           out_tile =
                            reinterpret_cast<float *>(out + (mt * m_tile) * out_row_stride) + nt * n_tile;
                        reduce_func(tile, partial_stride,
                                    mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(out_tile), out_stride,
                                    static_cast<int64_t>(g),
                                    static_cast<int64_t>(count_m), static_cast<int64_t>(count_n));
                    }
                }
                return true;
            }
        }

        // K slices must align to K32, fit padded M16/N32 tiles in TCM and fit partials in workspace.
        size_t s_count = 0;
        size_t ks      = 0;
        for (size_t s = static_cast<size_t>(nth); s >= 1; --s) {
            if (K % (KB * s) != 0) {
                continue;
            }
            const size_t cand_ks  = K / s;
            const size_t b_bytes  = n_tile * cand_ks * sizeof(_Float16);
            const size_t a_budget = tcm_size > b_bytes ? tcm_size - b_bytes : 0;
            const size_t m_fit    = (a_budget / (cand_ks * sizeof(_Float16))) & ~size_t{ 15 };
            if (m_fit < m_tile) {
                continue;
            }
            const size_t slice_stride = mt_count * nt_count * m_tile * n_tile;
            if (partial_workspace < 64 ||
                s > (partial_workspace - 64) / sizeof(_Float16) / slice_stride) {
                continue;
            }
            s_count = s;
            ks      = cand_ks;
            break;
        }
        if (s_count == 0) {
            // Stream K32 chunks into disjoint output tiles without a partials buffer.
            const size_t bytes_per_k = (m_tile + n_tile) * sizeof(_Float16);
            const size_t kb = std::min(K, (tcm_size / bytes_per_k) & ~(KB - 1));
            GGML_ASSERT(kb >= KB && K % KB == 0);
            auto * a_tile = reinterpret_cast<_Float16 *>(tcm_buffer);
            auto * b_tile = a_tile + m_tile * kb;
            const size_t b_row_stride = (K / KB) * KB_BYTES;
            const size_t tile_count = mt_count * nt_count;
            for (size_t ti = static_cast<size_t>(ith); ti < tile_count; ti += static_cast<size_t>(nth)) {
                const size_t m0 = (ti / nt_count) * m_tile;
                const size_t nt = ti % nt_count;
                const size_t n0 = nt * n_tile;
                const size_t mc = std::min(m_tile, M - m0);
                const size_t nc = std::min(n_tile, N - n0);
                auto * c_tile = reinterpret_cast<float *>(out + m0 * out_row_stride) + n0;
                for (size_t k0 = 0; k0 < K; k0 += kb) {
                    const size_t kk = std::min(kb, K - k0);
                    pack_func((void *) (a_src + m0 * a_src_stride),
                              static_cast<int64_t>(k0 * sizeof(float)),
                              static_cast<int64_t>(a_src_stride),
                              (void *) a_tile, 0,
                              static_cast<int64_t>(kb * m_tile * sizeof(_Float16)),
                              static_cast<int64_t>(mc), static_cast<int64_t>(kk),
                              1, static_cast<int64_t>(kk / 8));
                    q41_func((void *) (b_src + nt * b_row_stride + (k0 / KB) * KB_BYTES),
                             0, static_cast<int64_t>(b_row_stride),
                             (void *) b_tile, 0,
                             static_cast<int64_t>(kk / 8) * 512,
                             1, static_cast<int64_t>(kk / KB),
                             1, static_cast<int64_t>(kk / 8));
                    spacemit_kernels::ime2::gemm_kernel(
                        mlir::speir::ConstAlignedPackedPtr<
                            _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                            mlir::speir::RowMajor>(a_tile),
                        { int64_t(kk * m_tile * sizeof(_Float16)), in_tile_bytes },
                        mlir::speir::ConstAlignedPackedPtr<
                            _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                            mlir::speir::RowMajor>(b_tile),
                        { int64_t(kk * n_tile * sizeof(_Float16)), weight_tile_bytes },
                        mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(c_tile), out_stride, mc, nc, kk,
                        k0 != 0);
                }
            }
            return true;
        }

        const std::array<int64_t, 2> in_stride = {
            int64_t(ks * m_tile * sizeof(_Float16)), in_tile_bytes};
        const std::array<int64_t, 2> weight_stride = {
            int64_t(ks * n_tile * sizeof(_Float16)), weight_tile_bytes};
        const std::array<int64_t, 2> partial_stride = {
            int64_t(nt_count * s_count) * out_tile_bytes, int64_t(s_count) * out_tile_bytes};
        GGML_ASSERT((
            mlir::speir::ConstAlignedPackedPtr<_Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>,
                                               64, mlir::speir::RowMajor>::is_aligned(tcm_buffer)));
        const size_t a_budget = tcm_size - n_tile * ks * sizeof(_Float16);
        const size_t m_fit    = (a_budget / (ks * sizeof(_Float16))) & ~size_t{ 15 };
        // Reserve all padded M16 rows before B to prevent A/B overlap in TCM.
        const size_t m_block  = std::min(mt_count * m_tile, m_fit);
        const size_t nc_count = nt_count;

        // Align partials to 64B so each F16 row store stays within one DDR bank.
        auto * partials =
            reinterpret_cast<_Float16 *>((reinterpret_cast<uintptr_t>(ctx.workspace) + 63) & ~uintptr_t{ 63 });
        const mlir::speir::AlignedPackedPtr<
            _Float16,
            mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>, 64,
            mlir::speir::RowMajor>
            partial_tiles(partials);
        auto * a_blk    = reinterpret_cast<_Float16 *>(tcm_buffer);
        auto * b_blk    = a_blk + m_block * ks;
        const size_t slice_k0 = static_cast<size_t>(ith) * ks;

        if (static_cast<size_t>(ith) < s_count) {
            const size_t b_row_stride = (K / KB) * KB_BYTES;  // bytes per N32 tile row
            for (size_t m0 = 0; m0 < M; m0 += m_block) {
                const size_t m_count = std::min(m_block, M - m0);
                const size_t m_tiles = (m_count + m_tile - 1) / m_tile;
                for (size_t mt = 0; mt < m_tiles; ++mt) {
                    const size_t tm0 = m0 + mt * m_tile;
                    pack_func((void *) (a_src + tm0 * a_src_stride),
                              static_cast<int64_t>(slice_k0 * sizeof(float)),
                              static_cast<int64_t>(a_src_stride),
                              (void *) (a_blk + mt * m_tile * ks), 0,
                              static_cast<int64_t>(ks * m_tile * sizeof(_Float16)),
                              static_cast<int64_t>(std::min(m_tile, M - tm0)),
                              static_cast<int64_t>(ks),
                              1, static_cast<int64_t>(ks / 8));
                }
                // Rotate N traversal by worker to spread simultaneous stores across tile blocks.
                const size_t skew = static_cast<size_t>(ith);
                for (size_t j = 0; j < nc_count; ++j) {
                    const size_t nt = (j + skew) % nc_count;
                    const size_t n0 = nt * n_tile;
                    const size_t nc = std::min(n_tile, N - n0);
                    q41_func((void *) (b_src + nt * b_row_stride + (slice_k0 / KB) * KB_BYTES),
                             0,
                             static_cast<int64_t>(b_row_stride),
                             (void *) b_blk, 0,
                             static_cast<int64_t>(ks / 8) * 512,
                             1, static_cast<int64_t>(ks / KB),
                             1, static_cast<int64_t>(ks / 8));
                    for (size_t i = 0; i < m_tiles; ++i) {
                        const size_t mt  = (i + skew) % m_tiles;
                        const size_t tm0 = m0 + mt * m_tile;
                        // Partials use [M/16][nc][s_count][2][4][8][8].
                        const mlir::speir::AlignedPackedPtr<
                            _Float16,
                            mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>,
                                                    mlir::speir::C<8>>,
                            64, mlir::speir::RowMajor>
                            c_blk(partial_tiles.tile_ptr(((tm0 / m_tile) * nc_count + nt) * s_count +
                                                         static_cast<size_t>(ith)));
                        spacemit_kernels::ime2::gemm_kernel(
                            mlir::speir::ConstAlignedPackedPtr<
                                _Float16, mlir::speir::TileLayout<mlir::speir::R<16>, mlir::speir::C<8>>, 64,
                                mlir::speir::RowMajor>(a_blk + mt * m_tile * ks),
                            in_stride,
                            mlir::speir::ConstAlignedPackedPtr<
                                _Float16, mlir::speir::TileLayout<mlir::speir::R<32>, mlir::speir::C<8>>, 64,
                                mlir::speir::RowMajor>(b_blk),
                            weight_stride, c_blk, partial_stride, std::min(m_tile, M - tm0), nc, ks);
                    }
                }
            }
        }

        ctx.sync();

        // Assign adjacent reduction tiles to workers to avoid strided DDR-bank aliasing.
        constexpr size_t reduce_chunk = 4;  // tiles per chunk
        const size_t     tile_count   = mt_count * nt_count;
        const size_t     n_chunks     = (tile_count + reduce_chunk - 1) / reduce_chunk;
        if (static_cast<size_t>(ith) < s_count) {
            for (size_t c = static_cast<size_t>(ith); c < n_chunks; c += s_count) {
                const size_t t0 = c * reduce_chunk;
                const size_t t1 = std::min(tile_count, t0 + reduce_chunk);
                for (size_t t = t0; t < t1; ++t) {
                    const size_t      mt      = t / nt_count;
                    const size_t      nt      = t % nt_count;
                    const mlir::speir::ConstAlignedPackedPtr<
                        _Float16,
                        mlir::speir::TileLayout<mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>,
                                                mlir::speir::C<8>>,
                        64, mlir::speir::RowMajor>
                        tile(partial_tiles.tile_ptr(t * s_count));
                    const size_t      count_m = std::min(m_tile, M - mt * m_tile);
                    const size_t      count_n = std::min(n_tile, N - nt * n_tile);
                    auto *            out_tile = reinterpret_cast<float *>(out + (mt * m_tile) * out_row_stride) +
                                                nt * n_tile;
                    reduce_func(tile, partial_stride,
                                mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>(out_tile), out_stride,
                                static_cast<int64_t>(s_count),
                                static_cast<int64_t>(count_m), static_cast<int64_t>(count_n));
                }
            }
        }

        return true;
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) const override {
        GGML_LOG_DEBUG("%s: repack tensor %s (type %s) with q4_0_q41block_f16\n", __func__, t->name, ggml_type_name(t->type));
        switch (t->type) {
            case GGML_TYPE_Q4_0:
                return ggml::cpu::riscv64_spacemit::repack_q4_0_to_q41(t, data, data_size);
            case GGML_TYPE_Q4_1:
                return ggml::cpu::riscv64_spacemit::repack_q4_1_to_q41(t, data, data_size);
            case GGML_TYPE_Q4_K:
                return ggml::cpu::riscv64_spacemit::repack_q4_k_to_q41(t, data, data_size);
            default:
                GGML_ABORT("q41_f16: unsupported weight type %s", ggml_type_name(t->type));
        }
    }

    void unpack(const ggml_tensor * t, void * data, size_t data_size) const override {
        GGML_LOG_DEBUG("%s: unpack tensor %s from q4_0_q41block_f16\n", __func__, t->name);
        auto ok = ggml::cpu::riscv64_spacemit::unpack_q41_to_q4_0_common(t, data, data_size);
        GGML_ASSERT(ok == 0);
    }
};

#if defined(RISCV64_SPACEMIT_IME2)
class tensor_traits_q6_compact : public ggml::spacemit::tensor_traits_base {
    static constexpr int64_t k = 2048;
    static constexpr int64_t n = 248320;
    static constexpr size_t row_bytes = (k / 32) * 38;
    static constexpr size_t tile_bytes = (k / QK_K) * q6_compact_layout::tile_bytes;

    bool work_size(int, const ggml_tensor * op, size_t & size) const override {
        if (op->op != GGML_OP_MUL_MAT || !op->src[1] || op->src[1]->ne[0] != k ||
            op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
            return false;
        }
        size = ggml_nrows(op->src[1]) * row_bytes;
        return true;
    }

    static size_t row_offset(const ggml_tensor * t, size_t row) {
        const size_t i1 = row % t->ne[1];
        row /= t->ne[1];
        return i1 * t->nb[1] + row % t->ne[2] * t->nb[2] + row / t->ne[2] * t->nb[3];
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * out) const override {
        size_t workspace_size;
        if (!work_size(ctx.nth, out, workspace_size)) {
            return false;
        }
        GGML_ASSERT(ctx.workspace_size >= workspace_size && out->nb[0] == sizeof(float));
        const auto * input = out->src[1];
        const auto * source = static_cast<const uint8_t *>(input->data);
        const auto * weights = static_cast<const uint8_t *>(out->src[0]->data);
        const size_t rows = ggml_nrows(input);
        auto * a = static_cast<uint8_t *>(ctx.workspace);
        const size_t blocks = k / 32;
        const size_t begin = rows * blocks * ctx.ith / ctx.nth;
        const size_t end = rows * blocks * (ctx.ith + 1) / ctx.nth;
        for (size_t i = begin; i < end;) {
            const size_t row = i / blocks;
            const size_t block = i % blocks;
            const size_t count = std::min(blocks - block, end - i);
            const auto * src = source + row_offset(input, row) + block * 32 * input->nb[0];
            if (input->nb[0] == sizeof(float)) {
                spacemit_kernels::rvv::quantize_a_i8_r1(32, reinterpret_cast<const float *>(src), count * 32, a + i * 38);
            } else {
                for (size_t b = 0; b < count; ++b) {
                    float values[32];
                    for (size_t d = 0; d < 32; ++d) {
                        memcpy(values + d, src + (b * 32 + d) * input->nb[0], sizeof(float));
                    }
                    spacemit_kernels::rvv::quantize_a_i8_r1(32, values, 32, a + (i + b) * 38);
                }
            }
            i += count;
        }
        ctx.sync();
        auto * stage = static_cast<uint8_t *>(ctx.shared.data);
        size_t stage_size = ctx.shared.size;
        static_assert(row_bytes % 128 == 0 && tile_bytes % 128 == 0);
        if (stage) {
            const size_t padding = (128 - (reinterpret_cast<uintptr_t>(stage) % 128)) % 128;
            if (padding <= stage_size) {
                stage += padding;
                stage_size -= padding;
            } else {
                stage_size = 0;
            }
        }
        const bool staged = stage && tile_bytes <= stage_size;
        if (staged && workspace_size <= stage_size - tile_bytes) {
            spacemit_kernels::rvv::memcpy1d(stage, a, workspace_size);
            a = stage;
            stage += workspace_size;
        }
        const size_t tiles = n / 32;
        const size_t lane = ctx.ith % 2;
        const bool paired = lane != 0 || ctx.ith + 1 < ctx.nth;
        GGML_ASSERT(!paired || (global_spine_env_info.init_barrier && ctx.ith / 2 < spine_init_barrier_count));
        auto * barrier = paired ? &global_spine_env_info.init_barrier[ctx.ith / 2] : nullptr;
        auto copy = [&](size_t tile) {
            if (staged && tile < tiles) {
                spacemit_kernels::rvv::memcpy1d(stage, weights + tile * tile_bytes, tile_bytes);
            }
        };
        if (!lane) {
            copy(ctx.ith);
        }
        if (paired) {
            spine_barrier_wait(barrier);
        }
        if (lane) {
            copy(ctx.ith);
        }
        for (size_t base = ctx.ith - lane; base < tiles; base += ctx.nth) {
            const size_t tile = base + lane;
            if (paired && lane) {
                spine_barrier_wait(barrier);
            }
            if (tile < tiles) {
                const uint8_t * b = staged ? stage : weights + tile * tile_bytes;
                for (size_t row = 0; row < rows; ++row) {
                    auto * dst = reinterpret_cast<float *>(static_cast<uint8_t *>(out->data) + row_offset(out, row));
                    spacemit_kernels::ime2::q6_compact_dot_tile(a + row * row_bytes, b, dst + tile * 32, k / QK_K);
                }
            }
            if (paired && !lane) {
                spine_barrier_wait(barrier);
            }
            copy(tile + ctx.nth);
        }
        return true;
    }

    int repack(ggml_tensor * t, const void * data, size_t size) const override {
        return repack_q6_head_compact(t, data, size);
    }

    void unpack(const ggml_tensor * t, void * data, size_t size) const override {
        unpack_q6_head_compact(t, data, size);
    }
};
#endif
// Apply the exact inverse only to canonical Q8_0. Converted F32 and Q5_0
// weights keep their own logical readback behavior.
class tensor_traits_q8_0_ime2 : public tensor_traits<block_q8_0, 32, 32> {
    void unpack(const ggml_tensor * t, void * data, size_t data_size) const override {
        GGML_ASSERT(unpack_q8_0_32_to_q8_0(t, data, data_size) == 0);
    }
};

// Q5_0 weights converted exactly to Q8_0 at load time and run on the Q8_0 IME path
class tensor_traits_q5_0_as_q8_0 : public tensor_traits<block_q8_0, 32, 32> {
    int repack(ggml_tensor * t, const void * data, size_t data_size) const override {
        return repack_q5_0_to_q8_0_32(t, data, data_size);
    }
};

class tensor_traits_f32_as_q8_0 : public tensor_traits<block_q8_0, 32, 32> {
    int repack(ggml_tensor * t, const void * data, size_t data_size) const override {
        return repack_f32_to_q8_0_32(t, data, data_size);
    }

    void unpack(const ggml_tensor * t, void * data, size_t data_size) const override {
        const int ok = unpack_q8_0_32_to_f32(t, data, data_size);
        GGML_ASSERT(ok == 0);
    }
};

template <typename T> static const T & traits_instance() {
    static const T traits;
    return traits;
}

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS>
static const auto & i8_traits() {
    return traits_instance<tensor_traits<BLOC_TYPE, INTER_SIZE, NB_COLS>>();
}

template <q41_zero_point_mode Mode>
static const auto & f16_traits() {
    return traits_instance<tensor_traits_f16<Q41Block<32, 32, 2>, 32, 32, Mode>>();
}

// Impl By RVV
static const tensor_traits_common               rvv_impl;

class tensor_traits_f32 : public tensor_traits_common {
    int repack(ggml_tensor * t, const void * data, size_t size) const override {
        return spacemit_kernels::scalar::repack_f32(t, data, size);
    }
};

static const tensor_traits_f32 f32_impl;

}  // namespace ggml::cpu::riscv64_spacemit

#if defined(RISCV64_SPACEMIT_IME2)
static const ggml_tensor * q6_compact_view_root(const ggml_tensor * tensor) {
    const ggml_tensor * root = tensor->view_src;
    if (root == nullptr) {
        return nullptr;
    }
    while (root->view_src != nullptr) {
        root = root->view_src;
    }
    return root->extra == &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q6_compact>()
        ? root : nullptr;
}
#endif

bool ggml_spacemit_q6_compact_view_supported(const ggml_tensor * tensor) {
#if defined(RISCV64_SPACEMIT_IME2)
    const ggml_tensor * root = q6_compact_view_root(tensor);
    if (root != nullptr) {
        if (tensor->type != root->type || !ggml_are_same_shape(tensor, root)) {
            return false;
        }
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (tensor->nb[i] != root->nb[i]) {
                return false;
            }
        }
        for (const ggml_tensor * view = tensor; view->view_src != nullptr; view = view->view_src) {
            if (view->view_offs != 0) {
                return false;
            }
        }
    }
#else
    GGML_UNUSED(tensor);
#endif
    return true;
}

// F32 metadata and strides survive Q8_0 packing. Consult the actual trait
// after allocation and the same selection rule before buffer initialization.
bool ggml_spacemit_is_f32_as_q8_0(const ggml_tensor * tensor) {
#if defined(RISCV64_SPACEMIT_IME2)
    using namespace ggml::cpu::riscv64_spacemit;
    const auto * packed = &traits_instance<tensor_traits_f32_as_q8_0>();
    for (auto * t = tensor; t; t = t->view_src) {
        if (t->type == GGML_TYPE_F32 &&
            (t->extra ? t->extra == packed : ggml_spacemit_get_optimal_repack_type(t) == packed)) {
            return true;
        }
    }
#else
    GGML_UNUSED(tensor);
#endif
    return false;
}

const ggml::spacemit::tensor_traits_base * ggml_spacemit_get_optimal_repack_type(const ggml_tensor * cur) {
#if defined(RISCV64_SPACEMIT_IME2)
    const ggml_tensor * root = q6_compact_view_root(cur);
    if (root != nullptr) {
        return ggml_spacemit_q6_compact_view_supported(cur)
            ? static_cast<const ggml::spacemit::tensor_traits_base *>(root->extra) : nullptr;
    }
#endif
    using ggml::cpu::riscv64_spacemit::f16_traits;
    using ggml::cpu::riscv64_spacemit::i8_traits;
    using ggml::cpu::riscv64_spacemit::q41_zero_point_mode;
    using ggml::cpu::riscv64_spacemit::traits_instance;

    switch (cur->type) {
        case GGML_TYPE_BF16:
#if defined(RISCV64_SPACEMIT_IME2)
            if (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 && !cur->view_src &&
                cur->op == GGML_OP_NONE &&
                (cur->buffer == nullptr || ggml_backend_buffer_get_usage(cur->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                 (cur->data == nullptr && ggml_backend_buffer_get_usage(cur->buffer) == GGML_BACKEND_BUFFER_USAGE_ANY)) &&
                cur->ne[0] > 0 && cur->ne[1] > 0 && cur->ne[1] % 128 == 0 &&
                cur->ne[2] == 1 && cur->ne[3] == 1 && ggml_is_contiguous(cur)) {
                return &ggml::cpu::riscv64_spacemit::bf16_impl;
            }
#endif
            break;
        case GGML_TYPE_Q2_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q2_K, 256, 32>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q3_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q3_K, 256, 32>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q4_0:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (ggml::cpu::riscv64_spacemit::use_f16_link(cur)) {
                    return &f16_traits<q41_zero_point_mode::fixed_8>();
                }

                if (cur->ne[2] > 1 && cur->ne[1] % 32 == 0 && cur->ne[0] % 256 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q4_0, 256, 32>();
                }

                if (cur->ne[2] > 1 && cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q4_0, 32, 32>();
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &i8_traits<block_q4_0, 32, 16>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q4_1:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (ggml::cpu::riscv64_spacemit::use_f16_link(cur)) {
                    return &f16_traits<q41_zero_point_mode::per_row>();
                }

                if (cur->ne[2] > 1 && cur->ne[1] % 32 == 0 && cur->ne[0] % 256 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q4_1, 256, 32>();
                }

                if (cur->ne[2] > 1 && cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q4_1, 32, 32>();
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &i8_traits<block_q4_1, 32, 16>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q4_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (ggml::cpu::riscv64_spacemit::use_f16_link(cur)) {
                    return &f16_traits<q41_zero_point_mode::per_row>();
                }

                if (cur->ne[2] > 1 && cur->ne[1] % 32 == 0 && cur->ne[0] % 256 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q4_K, 256, 32>();
                }

                if (cur->ne[2] > 1 && cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q4_K, 32, 32>();
                }
#endif

#if defined(RISCV64_SPACEMIT_IME1)
                if (cur->ne[1] % 16 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                    return &i8_traits<block_q4_K, 32, 16>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q6_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if ((ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    if (!cur->view_src && cur->op == GGML_OP_NONE && ggml_is_contiguous(cur) &&
                        cur->ne[0] == 2048 && cur->ne[1] == 248320 && cur->ne[2] == 1 && cur->ne[3] == 1) {
                        return &traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q6_compact>();
                    }
                    return &i8_traits<block_q6_K, 32, 32>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q8_0:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if ((ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    const int rank = ggml_n_dims(cur);
                    // Packed MoE kernels index experts separately; each expert must
                    // start on a complete N32 tile. Keep partial tiles canonical.
                    const bool packed_experts = rank == 3 && cur->ne[1] % 32 == 0;
                    if (!cur->view_src && ggml_is_contiguous(cur) && (rank == 2 || packed_experts)) {
                        return &traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q8_0_ime2>();
                    }
                }
#endif
            }
            break;
        case GGML_TYPE_Q5_K:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q5_K, 32, 32>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q5_1:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                if (cur->ne[1] % 32 == 0 && (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &i8_traits<block_q5_1, 32, 32>();
                }
#endif
            }
            break;
        case GGML_TYPE_Q5_0:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                // exact conversion to Q8_0 at load time, run on the Q8_0 IME path
                if (cur->ne[1] % 32 == 0 && cur->ne[0] % QK8_0 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q5_0_as_q8_0>();
                }
#endif
            }
            break;
        case GGML_TYPE_F32:
            {
#if defined(RISCV64_SPACEMIT_IME2)
                const size_t nl = strlen(cur->name);
                if (strstr(cur->name, "ffn_gate_inp") != nullptr && strstr(cur->name, "shexp") == nullptr &&
                    nl > 7 && strcmp(cur->name + nl - 7, ".weight") == 0 && ggml_n_dims(cur) == 2 &&
                    cur->ne[1] % 32 == 0 && cur->ne[0] % QK8_0 == 0 &&
                    (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2)) {
                    return &traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_f32_as_q8_0>();
                }
                if (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 &&
                    !cur->view_src && cur->op == GGML_OP_NONE &&
                    (cur->buffer == nullptr || ggml_backend_buffer_get_usage(cur->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                     (cur->data == nullptr && ggml_backend_buffer_get_usage(cur->buffer) == GGML_BACKEND_BUFFER_USAGE_ANY)) &&
                    cur->ne[0] > 0 && cur->ne[1] > 0 && ggml_is_matrix(cur) && ggml_is_contiguous(cur)) {
                    return &ggml::cpu::riscv64_spacemit::f32_impl;
                }
#endif
            }
            break;
        default:
            break;
    }

    return nullptr;
}

size_t ggml_spacemit_nbytes(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }

    GGML_UNUSED(buft);

    const auto plain_nbytes = [&]() {
        size_t total = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            total += (tensor->ne[i] - 1) * tensor->nb[i];
        }
        return total;
    };

    const size_t blck_size = ggml_blck_size(tensor->type);
    if (blck_size == 1) {
        if (tensor->type == GGML_TYPE_BF16 && ggml_spacemit_get_optimal_repack_type(tensor)) {
            return spacemit_kernels::scalar::repack_size_bf16(tensor);
        }
        if (tensor->type == GGML_TYPE_F32 && ggml_spacemit_get_optimal_repack_type(tensor) ==
                &ggml::cpu::riscv64_spacemit::f32_impl) {
            return spacemit_kernels::scalar::repack_size_f32(tensor);
        }
        return plain_nbytes();
    }

    const size_t row_nbytes = tensor->ne[0] * tensor->nb[0] / blck_size;

    const auto add_strided_nbytes = [&](size_t total, size_t src_block_size, size_t dst_block_size) {
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            total += (tensor->ne[i] - 1) * (tensor->nb[i] / src_block_size) * dst_block_size;
        }
        return total;
    };

    const auto remap_block_nbytes = [&](size_t src_block_size, size_t dst_block_size, int64_t padded_rows = 0) {
        GGML_ASSERT(row_nbytes % src_block_size == 0);

        size_t total =
            add_strided_nbytes((row_nbytes / src_block_size) * dst_block_size, src_block_size, dst_block_size);

        if (padded_rows > 0 && tensor->ne[1] % padded_rows != 0) {
            total += (padded_rows - tensor->ne[1] % padded_rows) * (tensor->nb[1] / src_block_size) * dst_block_size;
        }

        return total;
    };

    size_t nbytes = row_nbytes;
    switch (tensor->type) {
        case GGML_TYPE_Q4_K:
            // Q41Block needs 19 B per row/K32; each Q4_K block contains eight K32 windows.
            if (ggml::cpu::riscv64_spacemit::use_f16_link(tensor)) {
                nbytes = remap_block_nbytes(sizeof(block_q4_K),
                                           8 * sizeof(ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>) / 32, 32);
            } else if (tensor->ne[2] > 1 || ggml_spacemit_get_optimal_repack_type(tensor)) {
                nbytes = remap_block_nbytes(sizeof(block_q4_K), sizeof(block_q4_1) * 8);
            } else {
                nbytes = add_strided_nbytes(row_nbytes, 1, 1);
            }
            break;
        case GGML_TYPE_Q6_K:
#if defined(RISCV64_SPACEMIT_IME2)
            if (ggml_spacemit_get_optimal_repack_type(tensor) ==
                &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q6_compact>()) {
                return (ggml_nbytes(tensor) / sizeof(block_q6_K)) *
                    (ggml::cpu::riscv64_spacemit::q6_compact_layout::tile_bytes / 32);
            }
#endif
            nbytes = remap_block_nbytes(sizeof(block_q6_K), sizeof(block_q8_0) * 8, 32);
            break;
        case GGML_TYPE_Q8_0:
            if (!ggml_spacemit_get_optimal_repack_type(tensor)) {
                return ggml_nbytes(tensor);
            }
            nbytes = remap_block_nbytes(sizeof(block_q8_0), sizeof(block_q8_0), 32);
            break;
        case GGML_TYPE_Q2_K:
            nbytes = remap_block_nbytes(sizeof(block_q2_K), sizeof(spacemit_kernels::nrow_block_q2_k<1>));
            break;
        case GGML_TYPE_Q3_K:
            nbytes = remap_block_nbytes(sizeof(block_q3_K), sizeof(spacemit_kernels::nrow_block_q3_k<1>));
            break;
        case GGML_TYPE_Q5_K:
            nbytes = remap_block_nbytes(sizeof(block_q5_K), sizeof(spacemit_kernels::nrow_block_q5_1<1>) * 8);
            break;
        case GGML_TYPE_Q5_1:
            nbytes = remap_block_nbytes(sizeof(block_q5_1), sizeof(spacemit_kernels::nrow_block_q5_1<1>));
            break;
        case GGML_TYPE_Q5_0:
            if (const auto * repack = ggml_spacemit_get_optimal_repack_type(tensor);
                repack && repack ==
                    &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q5_0_as_q8_0>()) {
                nbytes = remap_block_nbytes(sizeof(block_q5_0), sizeof(block_q8_0), 32);
            } else {
                nbytes = remap_block_nbytes(sizeof(block_q5_0), sizeof(spacemit_kernels::nrow_block_q5_0<1>));
            }
            break;
        case GGML_TYPE_Q4_0:
            // Q41Block needs 19 B per row/K32, padded to 32 rows.
            nbytes = ggml::cpu::riscv64_spacemit::use_f16_link(tensor)
                         ? remap_block_nbytes(sizeof(block_q4_0), sizeof(ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>) / 32, 32)
                         : add_strided_nbytes(row_nbytes, 1, 1);
            break;
        case GGML_TYPE_Q4_1:
            nbytes = ggml::cpu::riscv64_spacemit::use_f16_link(tensor)
                         ? remap_block_nbytes(sizeof(block_q4_1), sizeof(ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>) / 32, 32)
                         : add_strided_nbytes(row_nbytes, 1, 1);
            break;
        default:
            nbytes = add_strided_nbytes(row_nbytes, 1, 1);
            break;
    }

    return std::max(nbytes, ggml_nbytes(tensor));
}

bool ggml_spacemit_conv2d_im2col_fusable(const ggml_tensor * mm) {
#if defined(RISCV64_SPACEMIT_IME2)
    return ggml::cpu::riscv64_spacemit::conv2d_im2col_fused_supported(mm);
#else
    GGML_UNUSED(mm);
    return false;
#endif
}

bool ggml_spacemit_compute_opnode(ggml::spacemit::context & ctx, const spacemit_opnode & node) {
    // Single-op opnodes with a special opcode: the two halves of the concat -> ssm_conv fusion.
    // They run at their original graph positions (see try_fuse_node); the allocator plans buffer
    // reuse on that order, so they must not be merged into one opnode at the concat position.
    switch (node.opcode) {
        case SPACEMIT_OP_ADD_STREAMS:
            spacemit_kernels::rvv::forward_add_streams_f32(ctx, node.node, node.fused[0]);
            return true;
        case SPACEMIT_OP_HC_POST_RMS:
            spacemit_kernels::rvv::forward_hc_post_rms_f32(ctx, node.node, node.fused[0], node.fused[1]);
            return true;
        case SPACEMIT_OP_SSM_CONV_PERSISTENT:
            spacemit_kernels::rvv::forward_ssm_conv_persistent(ctx, node.node, node.extra_dsts[0]);
            return true;
        case SPACEMIT_OP_GDN_STATE_STORE:
            spacemit_kernels::rvv::forward_gdn_state_store(ctx, node.node, node.extra_dsts[0]);
            return true;
#if defined(RISCV64_SPACEMIT_IME2)
        case SPACEMIT_OP_MUL_MAT_IM2COL:
            ggml::cpu::riscv64_spacemit::forward_conv2d_im2col_f16(ctx, node.node);
            return true;
#endif
        case SPACEMIT_OP_CONCAT_STATE:
            // only the trailing columns read back through views (the conv state update)
            if (!spacemit_kernels::rvv::forward_concat_dim0_transposed_f32(ctx, node.node,
                                                                           (int64_t) node.kernel_params[0])) {
                GGML_ABORT("fused concat state update: unsupported shape");
            }
            return true;
        case SPACEMIT_OP_SSM_CONV_CONCAT:
            // the concat only materialized its trailing columns; read its inputs directly
            if (!spacemit_kernels::rvv::forward_ssm_conv_concat_f32(ctx, node.node)) {
                GGML_ABORT("fused ssm_conv: unsupported shape");
            }
            return true;
        default:
            break;
    }
    // Fused opnodes dispatch through the fused-op table; single-op opnodes keep
    // the existing traits path.
    if (!node.fused.empty()) {
        return ggml_spacemit_compute_fused(ctx, node);
    }
    return ggml_spacemit_compute_forward(ctx, node.node, node.traits);
}

const ggml::spacemit::tensor_traits_base * ggml_spacemit_get_tensor_traits(const ggml_tensor * op) {
    if (op == nullptr) {
        return nullptr;
    }

    // Views use logical byte offsets. An alias of a packed weight cannot
    // directly feed either the dense IME or canonical scalar dot path.
    if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) &&
        op->src[0] && op->src[0]->type == GGML_TYPE_Q8_0 && op->src[0]->view_src) {
        const ggml_tensor * base = op->src[0]->view_src;
        while (base->view_src) {
            base = base->view_src;
        }
        if (base->extra || ggml_spacemit_get_optimal_repack_type(base)) {
            return nullptr;
        }
    }

    const auto * common = &ggml::cpu::riscv64_spacemit::rvv_impl;
    switch (op->op) {
        case GGML_OP_TOP_K:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(int32_t) &&
                op->src[0]->ne[0] > 0 && op->src[0]->ne[0] <= INT32_MAX &&
                op->ne[0] >= 0 && op->ne[0] <= op->src[0]->ne[0]) {
                return common;
            }
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            if (op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->type == GGML_TYPE_F32 &&
                op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F16 &&
                op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float) &&
                op->src[2]->nb[0] == sizeof(float) && op->src[3]->nb[0] == sizeof(ggml_fp16_t) &&
                op->nb[0] == sizeof(float) && op->src[0]->ne[0] <= INT32_MAX) {
                return common;
            }
            break;
        case GGML_OP_IM2COL:
            if (ggml::cpu::riscv64_spacemit::im2col_3x3_supported(op)) {
                return common;
            }
            break;
        case GGML_OP_MUL_MAT:
#if defined(RISCV64_SPACEMIT_IME2)
            if (ggml::cpu::riscv64_spacemit::dense_f16_pair_supported(op)) {
                return common;
            }
#endif
            if (op->src[0] && op->src[1] &&
                (ggml_n_dims(op->src[0]) == 2 || (op->src[0]->type == GGML_TYPE_F32 && ggml_is_matrix(op->src[0]))) &&
                op->src[1]->type == GGML_TYPE_F32) {
                const auto * traits = static_cast<const ggml::spacemit::tensor_traits_base *>(op->src[0]->extra);
                if (traits) return traits;
                const auto * repack = ggml_spacemit_get_optimal_repack_type(op->src[0]);
                if (repack) return repack;
                // F16 dense weight: same condition as compute_forward
                if (op->src[0]->type == GGML_TYPE_F16 &&
                    op->src[0]->nb[0] == sizeof(_Float16) &&
                    op->src[1]->nb[0] == sizeof(float)) {
                    return common;
                }
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            if (op->src[0] && op->src[1] && ggml_n_dims(op->src[0]) == 3 &&
                op->src[1]->type == GGML_TYPE_F32) {
                const auto * traits = static_cast<const ggml::spacemit::tensor_traits_base *>(op->src[0]->extra);
                return traits ? traits : ggml_spacemit_get_optimal_repack_type(op->src[0]);
            }
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            if (op->src[0] && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16)) {
                return common;
            }
            break;
        case GGML_OP_ARANGE:
            if (op->type == GGML_TYPE_F32 && ggml_is_vector(op) && ggml_is_contiguous(op)) {
                return common;
            }
            break;
        case GGML_OP_SCALE:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32) {
                return common;
            }
            break;
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST: {
            const bool pre = op->op == GGML_OP_DSV4_HC_PRE;
            const auto * x = op->src[0];
            const auto * y = op->src[1];
            if (!x || !y || op->type != GGML_TYPE_F32 || x->type != op->type || y->type != op->type ||
                !ggml_is_contiguous(x) || !ggml_is_contiguous(y) || !ggml_is_contiguous(op) ||
                x->ne[0] != 2048 || y->ne[0] != x->ne[0] || y->ne[1] != 4 || y->ne[3] != 1) {
                break;
            }
            if (pre) {
                if (ggml_get_op_params_i32(op, 1) && ggml_are_same_shape(x, y) &&
                    ggml_is_matrix(op) && op->ne[0] == x->ne[0] && op->ne[1] == x->ne[2]) {
                    return common;
                }
            } else {
                const auto * w = op->src[2];
                if (!op->src[3] && w && w->type == op->type && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
                    w->ne[0] == 4 && w->ne[1] == y->ne[2] && ggml_is_matrix(x) &&
                    x->ne[1] == y->ne[2] && ggml_are_same_shape(op, y)) {
                    return common;
                }
            }
            break;
        }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0] && op->src[1] &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                op->src[1]->type == op->src[0]->type && op->type == op->src[0]->type &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                op->src[1]->nb[0] == ggml_type_size(op->src[1]->type) &&
                op->nb[0] == ggml_type_size(op->type) && ggml_can_repeat(op->src[1], op->src[0]) &&
                ggml_are_same_shape(op->src[0], op)) {
                return common;
            }
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            if (op->src[0] && op->src[1] && op->src[2] && !op->src[5] &&
                (op->op_params[3] == GGML_PREC_F32 || op->op_params[3] == GGML_PREC_UNDEFINED) &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                (op->src[2]->type == GGML_TYPE_F32 || op->src[2]->type == GGML_TYPE_F16) &&
                op->src[1]->ne[0] > 0 && op->src[2]->ne[0] > 0) {
                return common;
            }
            break;
        case GGML_OP_ROPE:
            if (op->src[0] && op->src[1] && ggml_get_op_params_i32(op, 15) == 0) {
                float freq_base;
                memcpy(&freq_base,  op->op_params + 5, sizeof(float));
                const int n_dims = ggml_get_op_params_i32(op, 1);
                const int mode   = ggml_get_op_params_i32(op, 2);
                const bool src2_ok = op->src[2] == nullptr ||
                    (op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2]));
                const bool mode_ok = (mode == GGML_ROPE_TYPE_NORMAL ||
                                      mode == GGML_ROPE_TYPE_NEOX   ||
                                      mode == GGML_ROPE_TYPE_MROPE  ||
                                      mode == GGML_ROPE_TYPE_IMROPE);
                const bool c1 = (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
                const bool c2 = op->type == op->src[0]->type;
                const bool c3 = op->src[1]->type == GGML_TYPE_I32;
                const bool c4 = src2_ok;
                const bool c5 = op->src[0]->nb[0] == ggml_type_size(op->src[0]->type);
                const bool c6 = op->nb[0] == ggml_type_size(op->type);
                const bool c7 = freq_base > 0.0f;
                const bool c8 = n_dims > 0 && n_dims <= op->ne[0] && n_dims <= 512 && n_dims % 2 == 0;
                const bool c9 = mode_ok;
                if (c1 && c2 && c3 && c4 && c5 && c6 && c7 && c8 && c9) {
                    return common;
                }
            }
            break;
        case GGML_OP_CONT:
            if (op->src[0] && op->type == op->src[0]->type) {
                // permute case
                if (op->nb[0] != op->src[0]->nb[0] && op->nb[0] == op->src[0]->nb[1] &&
                    op->ne[3] * op->ne[2] * op->nb[2] == op->src[0]->ne[3] * op->src[0]->ne[2] * op->src[0]->nb[2]) {
                    return common;
                }
                // general stride-aware copy for F32/F16
                if ((op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                    ggml_is_contiguous(op) &&
                    ggml_nelements(op) == ggml_nelements(op->src[0])) {
                    return common;
                }
            }
            break;
        case GGML_OP_CPY:
            if (spacemit_cpy_is_fa_packed_q(op) || spacemit_cpy_is_fa_packed_k(op) ||
                spacemit_cpy_is_fa_packed_v(op)) {
                return common;
            }
            if (ggml::cpu::riscv64_spacemit::strided_f16_cast_supported(op)) {
                return common;
            }
            if (op->src[0] && ggml_nelements(op) == 0) {
                return common;
            }
            if (op->src[0] && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_I32 &&
                ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
                ggml_nelements(op->src[0]) == ggml_nelements(op)) {
                return common;
            }
            if (spacemit_cpy_dense_transpose_supported(op)) {
                return common;
            }
            if (op->src[0] && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(op) && ggml_nelements(op->src[0]) == ggml_nelements(op)) {
                return common;
            }
            // Row-contiguous F32 copy with arbitrary outer strides.
            if (op->src[0] && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                op->nb[0] == sizeof(float) && op->src[0]->nb[0] == sizeof(float) &&
                op->ne[0] == op->src[0]->ne[0] && op->ne[1] == op->src[0]->ne[1] &&
                op->ne[2] == op->src[0]->ne[2] && op->ne[3] == op->src[0]->ne[3]) {
                return common;
            }
            if (op->src[0] &&
                (((op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_I32) && op->src[0]->type == GGML_TYPE_F32) ||
                 (op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F16)) &&
                ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
                ggml_nelements(op->src[0]) == ggml_nelements(op)) {
                return common;
            }
            break;
        case GGML_OP_SET_ROWS:
            if (op->src[0] && op->src[1] && op->src[2] &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                (op->src[1]->type == GGML_TYPE_I32 || op->src[1]->type == GGML_TYPE_I64) &&
                (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[2]->type == op->type &&
                ggml_are_same_shape(op, op->src[2]) && op->src[0]->ne[1] == op->src[1]->ne[0] &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                op->src[2]->nb[0] == ggml_type_size(op->src[2]->type) && op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->nb[0] == ggml_type_size(op->src[1]->type) && op->ne[0] == op->src[0]->ne[0] &&
                op->ne[2] == op->src[0]->ne[2] && op->ne[3] == op->src[0]->ne[3] &&
                op->src[0]->ne[2] % op->src[1]->ne[1] == 0 && op->src[0]->ne[3] % op->src[1]->ne[2] == 0) {
                return common;
            }
            break;
        case GGML_OP_REPEAT:
            if (ggml::cpu::riscv64_spacemit::repeat_matrix_rows_supported(op)) {
                return common;
            }
            if (op->src[0] && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16)) {
                const bool rows_equal = ggml_nrows(op->src[0]) == ggml_nrows(op);
                const bool n0_matches = op->src[0]->ne[0] == 1 || op->src[0]->ne[0] == op->ne[0];
                if ((rows_equal && n0_matches) ||
                    (op->src[0]->ne[1] == 1 && op->src[0]->ne[0] == op->ne[0])) {
                    return common;
                }
            }
            break;
        case GGML_OP_SUM_ROWS:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) {
                return common;
            }
            break;
        case GGML_OP_GET_ROWS:
            if (op->src[0] && op->src[1] &&
                ((op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                 (op->src[0]->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32) ||
                 (op->src[0]->type == GGML_TYPE_F16 && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32))) &&
                op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->type == GGML_TYPE_I32 && op->ne[0] == op->src[0]->ne[0] &&
                op->src[0]->ne[2] == op->src[1]->ne[1] &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                ggml_nrows(op) == ggml_nelements(op->src[1])) {
                return common;
            }
            break;
        case GGML_OP_CONCAT:
            if (op->src[0] && op->src[1] && ggml_get_op_params_i32(op, 0) == 0 &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_I32) &&
                op->src[1]->type == op->src[0]->type && op->type == op->src[0]->type &&
                op->nb[0] == ggml_type_size(op->type) &&
                op->nb[1] == ggml_type_size(op->type) * (op->src[0]->ne[0] + op->src[1]->ne[0])) {
                return common;
            }
            break;
        case GGML_OP_UNARY:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
                ggml_are_same_shape(op, op->src[0]) &&
                (ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(op) == GGML_UNARY_OP_SILU)) {
                return common;
            }
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                (ggml_get_unary_op(op) == GGML_UNARY_OP_TANH    ||
                 ggml_get_unary_op(op) == GGML_UNARY_OP_GELU    ||
                 (ggml_get_unary_op(op) == GGML_UNARY_OP_GELU_ERF && op->type == GGML_TYPE_F32 &&
                  ggml_is_contiguous(op) && ggml_are_same_shape(op->src[0], op)) ||
                 ggml_get_unary_op(op) == GGML_UNARY_OP_SILU    ||
                 ggml_get_unary_op(op) == GGML_UNARY_OP_EXP     ||
                 ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID ||
                 ggml_get_unary_op(op) == GGML_UNARY_OP_NEG     ||
                 ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS)) {
                return common;
            }
            break;
        case GGML_OP_SOFT_MAX:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float)) {
                return common;
            }
            break;
        case GGML_OP_GLU:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32) {
                if (ggml_get_glu_op(op) == GGML_GLU_OP_GEGLU) {
                    return common;
                }
                if (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && ggml_is_contiguous_1(op->src[0]) &&
                    op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float)) {
                    const int32_t swapped = ggml_get_op_params_i32(op, 1);
                    if (op->src[1]) {
                        if (swapped == 0 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous_1(op->src[1]) &&
                            ggml_are_same_shape(op->src[0], op->src[1]) && ggml_are_same_shape(op, op->src[0])) {
                            return common;
                        }
                    } else if (op->ne[0] == op->src[0]->ne[0] / 2 && ggml_nrows(op) == ggml_nrows(op->src[0])) {
                        return common;
                    }
                }
            }
            break;
        default:
            break;
    }

    // Scalar ops: route to common so compute_forward dispatches to scalar_kernels
    switch (op->op) {
        case GGML_OP_L2_NORM:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_FILL:
            if (op->src[0] && op->type == op->src[0]->type &&
                (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                op->nb[0] == ggml_type_size(op->type)) {
                return common;
            }
            break;
        case GGML_OP_CUMSUM:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_PAD:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_TRI:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(op->src[0]))
                return common;
            break;
        case GGML_OP_DIAG:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_SET:
            if (op->src[0] && op->src[1] &&
                op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_SOLVE_TRI:
            if (op->src[0] && op->src[1] &&
                op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_GATED_DELTA_NET:
            if (ggml_get_op_params_i32(op, 0) == 1 &&
                (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 ||
                 ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime1)) {
                return common;
            }
            break;
        case GGML_OP_SSM_CONV:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32)
                return common;
            break;
        case GGML_OP_ARGSORT:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(int32_t))
                return common;
            break;
        case GGML_OP_CLAMP:
            if (op->src[0] && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) && ggml_are_same_shape(op, op->src[0]))
                return common;
            break;
        case GGML_OP_MUL_MAT:
            // Generic CPU dot fallback for dense or unsupported quantized
            // layouts which do not have a repacked Spacemit trait.
            if (op->src[0] && op->src[0]->type == GGML_TYPE_Q8_0 &&
                (op->src[0]->extra || ggml_spacemit_get_optimal_repack_type(op->src[0]))) {
                break;
            }
            if (op->src[0] && op->src[1] && op->src[1]->type == GGML_TYPE_F32 &&
                ggml_get_type_traits_cpu(op->src[0]->type)->vec_dot != nullptr) {
                return common;
            }
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            if (op->src[0] && op->src[1] && op->src[2] && !op->src[5] &&
                (op->op_params[3] == GGML_PREC_F32 || op->op_params[3] == GGML_PREC_UNDEFINED) &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                (op->src[2]->type == GGML_TYPE_F32 || op->src[2]->type == GGML_TYPE_F16) &&
                op->src[1]->ne[0] > 0 && op->src[2]->ne[0] > 0) {
                return common;
            }
            break;
        default:
            break;
    }

    return nullptr;
}

int ggml_riscv64_spacemit_repack_tensor(ggml_tensor * tensor, const void * data, size_t size) {
    auto traits = (ggml::spacemit::tensor_traits_base *) tensor->extra;
    if (traits) {
        return traits->repack(tensor, data, size);
    }
    memcpy(tensor->data, data, size);
    return 0;
}

void ggml_riscv64_spacemit_unpack_tensor(const ggml_tensor * tensor, void * data, size_t size) {
    auto traits = (const ggml::spacemit::tensor_traits_base *) tensor->extra;
    if (traits) {
        traits->unpack(tensor, data, size);
        return;
    }
    memcpy(data, tensor->data, size);
}

bool ggml_spacemit_get_work_size(int n_threads, const ggml_tensor * op, size_t * size) {
    const auto * traits = ggml_spacemit_get_tensor_traits(op);
    return traits != nullptr && traits->work_size(n_threads, op, *size);
}

static void mul_mat_apply_scale(ggml::spacemit::context & ctx, ggml_tensor * op, const ggml_tensor * scale) {
    const ggml_tensor * ids = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : nullptr;
    const bool per_channel = scale->ne[0] == op->ne[0] && (!ids || scale->ne[1] == op->src[0]->ne[2]);
    const int64_t nr = ggml_nrows(op);
    ctx.sync();
    for (int64_t r = ctx.ith; r < nr; r += ctx.nth) {
        const int64_t i1 = r % op->ne[1];
        const int64_t i2 = r / op->ne[1] % op->ne[2];
        const int64_t i3 = r / (op->ne[1] * op->ne[2]);
        const char * s = (const char *) scale->data;
        if (ids) {
            const int32_t id = *(const int32_t *) ((const char *) ids->data + i1 * ids->nb[0] + i2 * ids->nb[1]);
            if (id < 0) {
                continue;
            }
            if (!ggml_is_scalar(scale)) {
                s += id * (per_channel ? scale->nb[1] : scale->nb[0]);
            }
        }
        float * dst = (float *) ((char *) op->data + i1 * op->nb[1] + i2 * op->nb[2] + i3 * op->nb[3]);
        const size_t step = per_channel ? scale->nb[0] : 0;
        for (int64_t i = 0; i < op->ne[0]; ++i) {
            dst[i] *= *(const float *) (s + i * step);
        }
    }
}

bool ggml_spacemit_compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op,
                                   const ggml::spacemit::tensor_traits_base * traits) {
    if (!traits) {
        traits = ggml_spacemit_get_tensor_traits(op);
    }
    if (!traits || !traits->compute_forward(ctx, op)) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT && op->src[2]) {
        mul_mat_apply_scale(ctx, op, op->src[2]);
    } else if (op->op == GGML_OP_MUL_MAT_ID && op->src[3]) {
        mul_mat_apply_scale(ctx, op, op->src[3]);
    }
    return true;
}

// Validate exact Q41/FP16 format identity, 2D layouts, bounded shapes and allocated byte ranges.
// Called after graph allocation; reject every input/output overlap.
bool ggml_spacemit_ffn_f16_eligible(const ggml_tensor * first, const ggml_tensor * second) {
    using namespace ggml::cpu::riscv64_spacemit;
    static const bool trace = getenv("GGML_SPACEMIT_FFN_TRACE") != nullptr;
#define FFN_REJECT(why)                                                                                    \
    do {                                                                                                   \
        if (trace) {                                                                                       \
            GGML_LOG_INFO("ffn_trace: reject %s\n", why);                                                  \
        }                                                                                                  \
        return false;                                                                                      \
    } while (0)
    if (!first || !second) {
        FFN_REJECT("null");
    }
    if (first->op != GGML_OP_MUL_MAT || second->op != GGML_OP_MUL_MAT) {
        FFN_REJECT("op not mul_mat");
    }
    if (first->src[2] || second->src[2]) {
        FFN_REJECT("scaled projection");
    }
    if (!first->src[0] || !second->src[0] || !first->src[1]) {
        FFN_REJECT("null src");
    }
    if (first->src[1] != second->src[1]) {
        FFN_REJECT("different activation");
    }
    if (first->view_src || second->view_src) {
        FFN_REJECT("output is a view");
    }
    if ((first->flags | second->flags) & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT)) {
        FFN_REJECT("output flagged input/output");
    }
    if (first->type != GGML_TYPE_F32 || second->type != GGML_TYPE_F32) {
        FFN_REJECT("output not f32");
    }
    if (!ggml_are_same_shape(first, second)) {
        FFN_REJECT("output shape mismatch");
    }
    if (!ggml_is_contiguous(first) || !ggml_is_contiguous(second)) {
        FFN_REJECT("output not contiguous");
    }
    const ggml_tensor * x  = first->src[1];
    const ggml_tensor * w0 = first->src[0];
    const ggml_tensor * w1 = second->src[0];
    if (trace) {
        GGML_LOG_INFO("ffn_trace: K=%lld M=%lld N=%lld w0=%s w1=%s x_type=%s\n",
                      (long long) x->ne[0], (long long) x->ne[1], (long long) first->ne[0],
                      ggml_type_name(w0->type), ggml_type_name(w1->type), ggml_type_name(x->type));
    }
    if (x->type != GGML_TYPE_F32) {
        FFN_REJECT("activation not f32");
    }
    if (!ggml_is_contiguous(x)) {
        FFN_REJECT("activation not contiguous");
    }
    if (x->ne[2] != 1 || x->ne[3] != 1) {
        FFN_REJECT("activation not 2d");
    }
    if (x->ne[0] < 32 || x->ne[0] > 1024 || x->ne[0] % 32) {
        FFN_REJECT("K out of range");
    }
    if (x->ne[1] < 5 || x->ne[1] > 128) {
        FFN_REJECT("M out of range for fused F16 path");
    }
    if (first->ne[2] != 1 || first->ne[3] != 1 || first->ne[0] <= 0 || first->ne[0] % 32) {
        FFN_REJECT("N out of range");
    }
    if (w0->type != GGML_TYPE_Q4_0 || w1->type != GGML_TYPE_Q4_0) {
        FFN_REJECT("weight not q4_0");
    }
    if (w0->view_src || w1->view_src) {
        FFN_REJECT("weight is a view");
    }
    if (w0->op != GGML_OP_NONE || w1->op != GGML_OP_NONE) {
        FFN_REJECT("weight not a leaf");
    }
    if (!ggml_is_contiguous(w0) || !ggml_is_contiguous(w1)) {
        FFN_REJECT("weight not contiguous");
    }
    if (ggml_n_dims(w0) != 2) {
        FFN_REJECT("weight not 2d");
    }
    if (!ggml_are_same_shape(w0, w1)) {
        FFN_REJECT("weight shape mismatch");
    }
    if (w0->ne[0] != x->ne[0] || w0->ne[1] != first->ne[0] || first->ne[1] != x->ne[1]) {
        FFN_REJECT("shape chain mismatch");
    }
    if (!use_f16_link(w0) || !use_f16_link(w1)) {
        FFN_REJECT("use_f16_link");
    }
    const auto * expected = &f16_traits<q41_zero_point_mode::fixed_8>();
    if (w0->extra != static_cast<const void *>(expected) || w1->extra != static_cast<const void *>(expected)) {
        FFN_REJECT("weight traits not f16 fixed_8");
    }
    if (ggml_spacemit_get_tensor_traits(first) != expected || ggml_spacemit_get_tensor_traits(second) != expected) {
        FFN_REJECT("mul_mat traits not f16 fixed_8");
    }
    const ggml_tensor * tensors[] = { first, second, x, w0, w1 };
    uintptr_t            begin[5];
    uintptr_t            end[5];
    for (size_t i = 0; i < 5; ++i) {
        if (!tensors[i]->data) {
            FFN_REJECT("tensor without data");
        }
        begin[i]           = reinterpret_cast<uintptr_t>(tensors[i]->data);
        const size_t bytes = i < 3 ? ggml_nbytes(tensors[i])
                                   : (size_t(tensors[i]->ne[0]) / 32) * size_t(tensors[i]->ne[1]) *
                                         sizeof(Q41Block<32, 32, 2>) / 32;
        if (bytes > UINTPTR_MAX - begin[i]) {
            FFN_REJECT("address overflow");
        }
        end[i] = begin[i] + bytes;
    }
    for (size_t output = 0; output < 2; ++output) {
        for (size_t other = output + 1; other < 5; ++other) {
            if (begin[output] < end[other] && begin[other] < end[output]) {
                FFN_REJECT("overlapping storage");
            }
        }
    }
#undef FFN_REJECT
    return true;
}

namespace {
// The pack needs a 64-byte aligned base; realloc only guarantees max_align_t.
constexpr size_t PACK_ALIGN = 64;
// M tile size for F16-link GEMM (must match tensor_traits_f16::F16_M_TILE).
constexpr size_t FFN_M_TILE = 16;
}

size_t ggml_spacemit_ffn_f16_workspace(const ggml_tensor * first, const ggml_tensor * second) {
    if (!ggml_spacemit_ffn_f16_eligible(first, second)) {
        return 0;
    }
    const ggml_tensor * act   = first->src[1];
    const size_t        m_pad = GGML_PAD((size_t) act->ne[1], FFN_M_TILE);
    return m_pad * (size_t) act->ne[0] * sizeof(ggml_fp16_t) + PACK_ALIGN - 1;
}
