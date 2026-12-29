#pragma once

#include "spacemit-context.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <riscv_vector.h>

namespace spacemit_kernels {

template <typename T, typename U> constexpr auto div_round_up(T up, U down) {
    return (up + down - 1) / down;
}

// Q8 Blk [f32] [s16] [int8 * blk_len]
// Q8 Blk N [f32 * N] [s16 * N] [int8 * blk_len * N]
constexpr size_t q8_blk_size(size_t blk_len, bool with_blk_sum = false) {
    const size_t blk_size = sizeof(float) + blk_len * sizeof(int8_t) + (with_blk_sum ? sizeof(int16_t) : 0);
    return blk_size;
}

// Q8 HP row block: K is split into K32 subblocks.
// Each subblock stores [f32 scale] [int8 * 32], with an optional fp16 sum trailer per subblock.
constexpr size_t q8_hp_blk_size(size_t blk_len, bool with_blk_sum = false, bool with_blk_scale = false) {
    const size_t subblk_count = div_round_up(blk_len, size_t(32));
    const size_t blk_size     = blk_len * sizeof(int8_t) + subblk_count * sizeof(_Float16) +
                            (with_blk_sum ? subblk_count * sizeof(_Float16) : 0) +
                            (with_blk_scale ? sizeof(_Float16) : 0);
    return blk_size;
}

// Q8K Blk [f32] [s16 * (blk_len / 16)] [int8 * blk_len]
// Q8K Blk N [f32 * N] [s16 * (blk_len / 16) * N] [int8 * blk_len * N]
constexpr size_t q8k_blk_size(size_t blk_len) {
    const size_t blk_size = sizeof(float) + blk_len * sizeof(int8_t) + sizeof(int16_t) * blk_len / 16;
    return blk_size;
}

using quantize_a_row_def = std::function<void(size_t, const float *, size_t, uint8_t *)>;

// K256 A groups store eight K32 payloads followed by FP16 scales/sums.
// m4_al metadata pads to 64B; m8 metadata pads to 128B.
constexpr size_t q8_hp_m4al_blk_size =
    (8 * 4 * 32 + 8 * 4 * sizeof(_Float16) + 4 * 8 * sizeof(_Float16) + 4 * sizeof(_Float16) + 63) / 64 * 64;
constexpr size_t q8_hp_al_row_blk_size = q8_hp_m4al_blk_size / 4;
constexpr size_t q8_hp_m8_blk_size    = (8 * 8 * 32 + 8 * sizeof(_Float16) + sizeof(_Float16) + 127) / 128 * 128;
static_assert(q8_hp_m4al_blk_size == 1216, "m4al group layout");
static_assert(q8_hp_m8_blk_size == 2176, "m8 group layout");

constexpr size_t q8_hp_al_align = 128;

// Q8_0 r4 groups: 64B of padded row scales/sums, then four 32B payload lanes.
constexpr size_t q8_m4al_hdr_size     = (4 * (sizeof(float) + sizeof(int16_t)) + 63) / 64 * 64;
constexpr size_t q8_m4al_blk_size     = q8_m4al_hdr_size + 4 * 32;
constexpr size_t q8_m4al_row_blk_size = q8_m4al_blk_size / 4;
static_assert(q8_m4al_hdr_size == 64 && q8_m4al_blk_size == 192, "i8i8 group layout");

namespace rvv {

namespace detail {

inline size_t fa_tiled_thread_bytes(const ggml_tensor * dst, size_t qt, size_t kt) {
    const size_t dk = dst->src[1]->ne[0], dv = dst->src[2]->ne[0];
    const size_t scalar = dst->src[1]->type == GGML_TYPE_F16 ? sizeof(_Float16) : sizeof(float);
    return (qt * dk + kt * (dk + dv)) * scalar +
           (2 * qt * kt + qt * dv + ggml::spacemit::cache_line_size_f32) * sizeof(float);
}

inline void rvv_fill_f16(_Float16 * dst, float value, int64_t n) {
    for (int64_t d0 = 0; d0 < n;) {
        const size_t vl = __riscv_vsetvl_e16m2(n - d0);
        __riscv_vse16_v_f16m2(dst + d0, __riscv_vfmv_v_f_f16m2((_Float16) value, vl), vl);
        d0 += vl;
    }
}

inline float reduce_sum_f32m2_vlen1024(vfloat32m2_t v, size_t vl) {
    vfloat32m1_t s_v = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    s_v              = __riscv_vfredusum_vs_f32m2_f32m1(v, s_v, vl);
    return __riscv_vfmv_f_s_f32m1_f32(s_v);
}

// Adapted from ggml_v_expf_m2 in vec.h. This is accurate enough for softmax.
inline vfloat32m2_t rvv_expf_approx_f32m2(vfloat32m2_t x, size_t vl) {
    const vfloat32m2_t r = __riscv_vfmv_v_f_f32m2(0x1.8p23f, vl);
    const vfloat32m2_t z = __riscv_vfmacc_vf_f32m2(r, 0x1.715476p+0f, x, vl);
    const vfloat32m2_t n = __riscv_vfsub_vv_f32m2(z, r, vl);
    const vfloat32m2_t b =
        __riscv_vfnmsac_vf_f32m2(__riscv_vfnmsac_vf_f32m2(x, 0x1.62e4p-1f, n, vl), 0x1.7f7d1cp-20f, n, vl);
    const vuint32m2_t  e = __riscv_vsll_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(z), 23, vl);
    const vfloat32m2_t k = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vadd_vx_u32m2(e, 0x3f800000, vl));
    const vbool16_t    c = __riscv_vmfgt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(n, vl), 126.0f, vl);
    const vfloat32m2_t u = __riscv_vfmul_vv_f32m2(b, b, vl);
    const vfloat32m2_t j = __riscv_vfmacc_vv_f32m2(
        __riscv_vfmul_vf_f32m2(b, 0x1.ffffecp-1f, vl),
        __riscv_vfmacc_vv_f32m2(
            __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(0x1.fffdb6p-2f, vl), 0x1.555e66p-3f, b, vl),
            __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(0x1.573e2ep-5f, vl), 0x1.0e4020p-7f, b, vl), u, vl),
        u, vl);

    if (!__riscv_vcpop_m_b16(c, vl)) {
        return __riscv_vfmacc_vv_f32m2(k, j, k, vl);
    }

    const vbool16_t    dm = __riscv_vmfle_vf_f32m2_b16(n, 0.0f, vl);
    const vuint32m2_t  d  = __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), 0x82000000, dm, vl);
    const vfloat32m2_t s1 = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vadd_vx_u32m2(d, 0x7f000000, vl));
    const vfloat32m2_t s2 = __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vsub_vv_u32m2(e, d, vl));
    const vfloat32m2_t r1 =
        __riscv_vmerge_vvm_f32m2(__riscv_vfmacc_vv_f32m2(k, k, j, vl),
                                 __riscv_vfmul_vv_f32m2(__riscv_vfmacc_vv_f32m2(s2, s2, j, vl), s1, vl), c, vl);
    return __riscv_vmerge_vvm_f32m2(r1, __riscv_vfmul_vv_f32m2(s1, s1, vl),
                                    __riscv_vmfgt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(n, vl), 192.0f, vl), vl);
}

inline vfloat32m2_t rvv_tanh_approx_f32m2(vfloat32m2_t x, size_t vl) {
    const vfloat32m2_t abs_x       = __riscv_vfabs_v_f32m2(x, vl);
    const vfloat32m2_t neg_2_abs   = __riscv_vfmul_vf_f32m2(abs_x, -2.0f, vl);
    const vfloat32m2_t exp_term    = rvv_expf_approx_f32m2(neg_2_abs, vl);
    const vfloat32m2_t numerator   = __riscv_vfsub_vf_f32m2(exp_term, 1.0f, vl);
    const vfloat32m2_t denominator = __riscv_vfadd_vf_f32m2(exp_term, 1.0f, vl);
    const vfloat32m2_t tanh_abs    = __riscv_vfneg_v_f32m2(__riscv_vfdiv_vv_f32m2(numerator, denominator, vl), vl);
    const vbool16_t    neg_mask    = __riscv_vmflt_vf_f32m2_b16(x, 0.0f, vl);
    const vfloat32m2_t tanh_neg    = __riscv_vfneg_v_f32m2(tanh_abs, vl);
    return __riscv_vmerge_vvm_f32m2(tanh_abs, tanh_neg, neg_mask, vl);
}

inline void rvv_softcap_tanh_inplace_f32(float * dst, int64_t dst_stride, int64_t tile_rows, int64_t n, float softcap) {
    for (int tq = 0; tq < tile_rows; ++tq, dst += dst_stride) {
        float * dst_row   = dst;
        int64_t remaining = n;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m2(remaining);
            vfloat32m2_t v  = __riscv_vle32_v_f32m2(dst_row, vl);
            v               = rvv_tanh_approx_f32m2(v, vl);
            v               = __riscv_vfmul_vf_f32m2(v, softcap, vl);
            __riscv_vse32_v_f32m2(dst_row, v, vl);
            dst_row += vl;
            remaining -= vl;
        }
    }
}

inline float rvv_softmax_exp_inplace_f32(float * dst, int64_t n, float max_value) {
    float row_sum = 0.0f;
    while (n > 0) {
        const size_t vl = __riscv_vsetvl_e32m2(n);
        vfloat32m2_t v  = __riscv_vle32_v_f32m2(dst, vl);
        v               = __riscv_vfsub_vf_f32m2(v, max_value, vl);
        v               = rvv_expf_approx_f32m2(v, vl);
        __riscv_vse32_v_f32m2(dst, v, vl);
        row_sum += reduce_sum_f32m2_vlen1024(v, vl);
        dst += vl;
        n -= vl;
    }
    return row_sum;
}

inline void rvv_zero_f32(float * dst, int64_t n) {
    while (n > 0) {
        const size_t       vl = __riscv_vsetvl_e32m4(n);
        const vfloat32m4_t z  = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dst, z, vl);
        dst += vl;
        n -= vl;
    }
}

inline void rvv_scale_f32(float * dst, float scale, int64_t n) {
    while (n > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t v  = __riscv_vle32_v_f32m4(dst, vl);
        v               = __riscv_vfmul_vf_f32m4(v, scale, vl);
        __riscv_vse32_v_f32m4(dst, v, vl);
        dst += vl;
        n -= vl;
    }
}

inline void rvv_add_inplace_f32(float *       dst,
                                       int64_t       dst_stride,
                                       const float * src,
                                       int64_t       src_stride,
                                       int64_t       tile_rows,
                                       int64_t       n) {
    for (int tq = 0; tq < tile_rows; ++tq, dst += dst_stride, src += src_stride) {
        int64_t       remaining = n;
        float *       dst_row   = dst;
        const float * src_row   = src;
        while (remaining > 0) {
            const size_t vl   = __riscv_vsetvl_e32m4(remaining);
            vfloat32m4_t vdst = __riscv_vle32_v_f32m4(dst_row, vl);
            vfloat32m4_t vsrc = __riscv_vle32_v_f32m4(src_row, vl);
            vdst              = __riscv_vfadd_vv_f32m4(vdst, vsrc, vl);
            __riscv_vse32_v_f32m4(dst_row, vdst, vl);
            dst_row += vl;
            src_row += vl;
            remaining -= vl;
        }
    }
}

inline float rvv_max_f32(const float * src, int64_t n) {
    float max_val = -INFINITY;
    while (n > 0) {
        const size_t       vl   = __riscv_vsetvl_e32m4(n);
        const vfloat32m4_t v    = __riscv_vle32_v_f32m4(src, vl);
        vfloat32m1_t       seed = __riscv_vfmv_v_f_f32m1(max_val, 1);
        seed                    = __riscv_vfredmax_vs_f32m4_f32m1(v, seed, vl);
        max_val                 = __riscv_vfmv_f_s_f32m1_f32(seed);
        src += vl;
        n -= vl;
    }
    return max_val;
}

inline void rvv_pack_f32_as_scaled_f16(void *       dst,
                                       int64_t      dst_row_stride,
                                       const void * src,
                                       int64_t      src_row_stride,
                                       int64_t      tile_rows,
                                       int64_t      n,
                                       float        scale) {
    for (int tq = 0; tq < tile_rows; ++tq) {
        const float * row_ptr     = (const float *) ((const char *) src + tq * src_row_stride);
        _Float16 *    dst_row_ptr = (_Float16 *) ((char *) dst + tq * dst_row_stride);
        int64_t       remaining   = n;
        while (remaining > 0) {
            const size_t vl        = __riscv_vsetvl_e32m4(remaining);
            vfloat32m4_t v32       = __riscv_vle32_v_f32m4(row_ptr, vl);
            v32                    = __riscv_vfmul_vf_f32m4(v32, scale, vl);
            const vfloat16m2_t v16 = __riscv_vfncvt_f_f_w_f16m2(v32, vl);
            __riscv_vse16_v_f16m2(dst_row_ptr, v16, vl);
            dst_row_ptr += vl;
            row_ptr += vl;
            remaining -= vl;
        }
    }
}

inline void rvv_pack_scaled_f16_as_f32(void *       dst,
                                       int64_t      dst_row_stride,
                                       const void * src,
                                       int64_t      src_row_stride,
                                       int64_t      tile_rows,
                                       int64_t      n,
                                       float        scale) {
    for (int tq = 0; tq < tile_rows; ++tq) {
        const _Float16 * row_ptr     = (const _Float16 *) ((const char *) src + tq * src_row_stride);
        float *          dst_row_ptr = (float *) ((char *) dst + tq * dst_row_stride);
        int64_t          remaining   = n;
        while (remaining > 0) {
            const size_t       vl  = __riscv_vsetvl_e16m2(remaining);
            const vfloat16m2_t v16 = __riscv_vle16_v_f16m2(row_ptr, vl);
            vfloat32m4_t       v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
            v32                    = __riscv_vfmul_vf_f32m4(v32, scale, vl);
            __riscv_vse32_v_f32m4(dst_row_ptr, v32, vl);
            dst_row_ptr += vl;
            row_ptr += vl;
            remaining -= vl;
        }
    }
}

inline void rvv_pack_scaled_f32_as_f32(void *       dst,
                                       int64_t      dst_row_stride,
                                       const void * src,
                                       int64_t      src_row_stride,
                                       int64_t      tile_rows,
                                       int64_t      n,
                                       float *      scale) {
    for (int tq = 0; tq < tile_rows; ++tq) {
        const float * row_ptr     = (const float *) ((const char *) src + tq * src_row_stride);
        float *       dst_row_ptr = (float *) ((char *) dst + tq * dst_row_stride);
        int64_t       remaining   = n;
        while (remaining > 0) {
            const size_t vl  = __riscv_vsetvl_e32m4(remaining);
            vfloat32m4_t v32 = __riscv_vle32_v_f32m4(row_ptr, vl);
            v32              = __riscv_vfmul_vf_f32m4(v32, scale[tq], vl);
            __riscv_vse32_v_f32m4(dst_row_ptr, v32, vl);
            dst_row_ptr += vl;
            row_ptr += vl;
            remaining -= vl;
        }
    }
}

inline void fa_update_softmax(float * kq, const float * mask32, bool has_mask, float logit_softcap,
                              const int * active_kv, bool * skip, int tile_rows, int kv_stride, int64_t dv,
                              float * M, float * S, float * VKQ32) {
    for (int tq = 0; tq < tile_rows; tq++) {
        float * kq_row = kq + tq * kv_stride;
        const int row_active = active_kv[tq];

        if (row_active == 0) {
            skip[tq] = true;
            continue;
        }

        if (logit_softcap != 0.0f) {
            rvv_softcap_tanh_inplace_f32(kq_row, kv_stride, 1, row_active, logit_softcap);
        }
        if (has_mask) {
            rvv_add_inplace_f32(kq_row, kv_stride, mask32 + tq * kv_stride, kv_stride, 1, row_active);
        }

        const float tile_max = rvv_max_f32(kq_row, row_active);

        if (tile_max == -INFINITY) {
            skip[tq] = true;
            continue;
        }

        const float Mold = M[tq];
        const float Mnew = fmaxf(Mold, tile_max);

        if (Mnew > Mold) {
            const float ms = expf(Mold - Mnew);
            rvv_scale_f32(VKQ32 + tq * dv, ms, dv);
            S[tq] *= ms;
        }
        M[tq] = Mnew;

        S[tq] += rvv_softmax_exp_inplace_f32(kq_row, row_active, Mnew);
    }
}

inline void fa_store_tile(float * dst, int64_t dst_stride, float * VKQ32, int64_t dv, int tile_rows,
                          const float * M, float * S, const float * sink) {
    if (sink) {
        const float s = *sink;

        for (int tq = 0; tq < tile_rows; tq++) {
            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M[tq]) {
                ms = expf(M[tq] - s);
                rvv_scale_f32(VKQ32 + tq * dv, ms, dv);
            } else {
                vs = expf(s - M[tq]);
            }

            float S_temp = S[tq] * ms + vs;
            S[tq]        = S_temp == 0.0f ? 0.0f : 1.0f / S_temp;
        }
    } else {
        for (int tq = 0; tq < tile_rows; tq++) {
            const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            S[tq]             = S_inv;
        }
    }

    rvv_pack_scaled_f32_as_f32(dst, dst_stride, VKQ32, dv * sizeof(float), tile_rows, dv, S);
}

}  // namespace detail

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
void forward_mul_mat_f32_rvv(ggml::spacemit::context & ctx, ggml_tensor * dst, const uint16_t * packed);
void forward_mul_mat_bf16_rvv(ggml::spacemit::context & ctx, ggml_tensor * dst,
                              const uint16_t * packed_weights, size_t block_cols);
#endif
void quantize_q8_0_m4(const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);
void quantize_a_i8_r4_al(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);
void quantize_a_i8_r4_hp_al(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);
void quantize_a_i8_r4_hp_rows(size_t blk_len, const float * const rows[4], size_t count_k, uint8_t * quant_a_ptr);
void quantize_a_i8_r8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void memcpy1d(void * dst, const void * src, int64_t size);

void memcpy2d(void * dst, int64_t dst_stride, const void * src, int64_t src_stride, int64_t tile_rows, int64_t size);

void forward_flash_attn_ext_f16_one_chunk_vlen1024_vf16(ggml::spacemit::context & ctx,
                                                        ggml_tensor *             dst,
                                                        int                       ir0,
                                                        int                       ir1);

// split-KV decode: returns KV chunks per KV head when applicable, else 0
int  flash_attn_ext_f16_split_kv_chunks_vlen1024_vf16(const ggml_tensor * dst, int nth);
void forward_flash_attn_ext_f16_split_kv_partial_vlen1024_vf16(ggml::spacemit::context & ctx,
                                                               ggml_tensor *               dst,
                                                               int                         n_chunks,
                                                               float *                     partials,
                                                               void *                      tcm_buffer,
                                                               size_t                      tcm_buffer_size);
void forward_flash_attn_ext_f16_split_kv_reduce_vlen1024_vf16(ggml::spacemit::context & ctx,
                                                              ggml_tensor *               dst,
                                                              int                         n_chunks,
                                                              const float *               partials);

size_t flash_attn_ext_f16_tiled_workspace_size(const ggml_tensor * dst, int nth);

void forward_flash_attn_ext_f16_tiled_rvv(ggml::spacemit::context & ctx,
                                         ggml_tensor *             dst,
                                         int                       ir0,
                                         int                       ir1);

void forward_rms_norm_f32(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_norm_f32(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_cont_with_permute(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_cpy_with_permute(ggml::spacemit::context & ctx, ggml_tensor * op);

template <typename T> void forward_get_rows(ggml::spacemit::context & ctx, ggml_tensor * op);

template <typename T> void forward_concat(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_gated_delta_net(ggml::spacemit::context & ctx, ggml_tensor * op,
                             float * state_output = nullptr);
void forward_gdn_state_store(ggml::spacemit::context & ctx, ggml_tensor * gdn, ggml_tensor * copy);
// dim-0 concat of a contiguous src0 and a transposed src1 (channels contiguous), vectorized over rows;
// writes columns >= col0 only
bool forward_concat_dim0_transposed_f32(ggml::spacemit::context & ctx, ggml_tensor * op, int64_t col0);
// ssm_conv, d_conv == 4, vectorized over channels
bool forward_ssm_conv_f32(ggml::spacemit::context & ctx, ggml_tensor * dst);
// ssm_conv reading its concat(conv_states, transpose(qkv)) inputs directly (fused conv)
bool forward_ssm_conv_concat_f32(ggml::spacemit::context & ctx, ggml_tensor * dst);
void forward_ssm_conv_persistent(ggml::spacemit::context & ctx, ggml_tensor * ssm, ggml_tensor * copy);
void forward_hc_post_rms_f32(ggml::spacemit::context & ctx, ggml_tensor * post, const ggml_tensor * rms, ggml_tensor * mul);
void forward_hc_f32(ggml::spacemit::context & ctx, ggml_tensor * dst);
void forward_add_streams_f32(ggml::spacemit::context & ctx, const ggml_tensor * first, ggml_tensor * dst);
void forward_gated_rms_f32(ggml::spacemit::context & ctx, const ggml_tensor * rms, ggml_tensor * mul,
                           ggml_tensor * gate, ggml_tensor * dst);

// On IME2 (VLEN=1024), depth is 128 or 256 and a panel holds 16 Q or 32 K rows.
// Convert each row once. Both the dense cache and the temporary K8 panel
// receive the same rounded values. The query path has no dense destination.
inline void fa_pack_f32_k8(_Float16 * packed, _Float16 * dense, const char * src, size_t stride,
                           size_t dst_stride, int rows, int depth, int panel, float scale) {
    for (int r = 0; r < rows; ++r) {
        auto * out = packed + (r / panel) * panel * depth + (r % panel) * 8;
        const auto * in = reinterpret_cast<const float *>(src + r * stride);
        for (int d = 0; d < depth; d += 64) {
            auto x = __riscv_vle32_v_f32m2(in + d, 64);
            if (!dense) {
                x = __riscv_vfmul_vf_f32m2(x, scale, 64);
            }
            const auto h = __riscv_vfncvt_f_f_w_f16m1(x, 64);
            if (dense) {
                __riscv_vse16_v_f16m1(dense + r * dst_stride + d, h, 64);
            }
            // Each group of eight F16 values occupies two adjacent 64-bit words.
            const auto words = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(h));
            const auto even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
            const auto odd = __riscv_vadd_vx_u64m1(even, 1, 8);
            vuint64m1x2_t pair;
            pair = __riscv_vset_v_u64m1_u64m1x2(pair, 0, __riscv_vrgather_vv_u64m1(words, even, 8));
            pair = __riscv_vset_v_u64m1_u64m1x2(pair, 1, __riscv_vrgather_vv_u64m1(words, odd, 8));
            __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<uint64_t *>(out + d * panel), panel * 8 * sizeof(_Float16), pair, 8);
        }
    }
}

void forward_rms_norm_mul_rope_f32(ggml::spacemit::context & ctx, const ggml_tensor * rms,
                                   const ggml_tensor * mul, ggml_tensor * rope,
                                   _Float16 * dense_k = nullptr, _Float16 * packed_k = nullptr,
                                   int64_t padded_tokens = 0);

// RMS_NORM followed by MUL with a weight row, written to the MUL's dst
void forward_rms_norm_mul_f32(ggml::spacemit::context & ctx, const ggml_tensor * rms, ggml_tensor * mul);

template <ggml_op op_type, typename T> void forward_binary(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_scale_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_arange_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_cpy_strided_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
// F32 -> F32 with contiguous rows (nb[0] == sizeof(float)) but arbitrary outer strides on both sides;
// used by the GDN rollback-snapshot copies into the row-strided cache_s views
void forward_cpy_f32_row_strided(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_cpy_f32_to_f16(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_cpy_f32_to_i32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_cpy_i32_to_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_cpy_f16_to_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_tanh_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_gelu_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_gelu_erf_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_silu_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_exp_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_sigmoid_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_strided_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_neg_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_unary_softplus_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_soft_max_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_mul_mat_f16_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
template <typename T> void forward_cont_general(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_glu_geglu_f32(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_glu_swiglu_f32(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_set_rows(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_rope(ggml::spacemit::context & ctx, ggml_tensor * op);

template <typename T> void forward_sum_rows(ggml::spacemit::context & ctx, ggml_tensor * op);

template <typename T> void forward_repeat_nrows(ggml::spacemit::context & ctx, ggml_tensor * op);

template <typename T> void forward_repeat_dim1(ggml::spacemit::context & ctx, ggml_tensor * op);

void quantize_a_i8_r1(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void quantize_a_i8_r4(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void quantize_a_i8_r1_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void quantize_a_i8_r4_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void quantize_a_i8_r1_k(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

void quantize_a_i8_r4_k(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

}  // namespace rvv

}  // namespace spacemit_kernels
