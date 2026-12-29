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

inline int rvv_fa_mask_active_f16(const _Float16 * row, int64_t n, float scale) {
    if (n <= 0) {
        return 0;
    }

    // Negative infinity stays negative infinity for any finite positive scale.
    // With scale <= 1 no finite FP16 value can underflow to -inf, so raw FP16
    // classification is exact. Load each row contiguously once so the later
    // fused mask add hits the same cache lines instead of chasing tail words.
    if (scale > 0.0f && scale <= 1.0f) {
        const uint16_t * bits = reinterpret_cast<const uint16_t *>(row);
        int active = 0;
        for (int64_t off = 0; off < n;) {
            const size_t vl = __riscv_vsetvl_e16m2(n - off);
            const vuint16m2_t m16 = __riscv_vle16_v_u16m2(bits + off, vl);
            const vbool8_t valid = __riscv_vmsne_vx_u16m2_b8(m16, 0xfc00u, vl);
            const size_t valid_count = __riscv_vcpop_m_b8(valid, vl);
            if (valid_count == vl && off + (int64_t) vl == n) {
                return (int) n;
            }
            if (valid_count != 0) {
                const auto indices = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), 1, vl);
                const auto selected = __riscv_vmerge_vvm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), indices, valid, vl);
                const auto last_v = __riscv_vredmaxu_vs_u32m4_u32m1(selected, __riscv_vmv_v_x_u32m1(0, 1), vl);
                active = (int) std::max<int64_t>(active, off + __riscv_vmv_x_s_u32m1_u32(last_v));
            }
            off += (int64_t) vl;
        }
        return active;
    }

    if ((float) row[n - 1] * scale != -INFINITY) {
        return (int) n;
    }
    int active = 0;
    for (int64_t off = 0; off < n;) {
        const size_t vl = __riscv_vsetvl_e16m2(n - off);
        const vfloat16m2_t m16 = __riscv_vle16_v_f16m2(row + off, vl);
        vfloat32m4_t m32 = __riscv_vfwcvt_f_f_v_f32m4(m16, vl);
        m32 = __riscv_vfmul_vf_f32m4(m32, scale, vl);
        const vbool8_t valid = __riscv_vmfne_vf_f32m4_b8(m32, -INFINITY, vl);
        if (__riscv_vcpop_m_b8(valid, vl) != 0) {
            const auto indices = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), 1, vl);
            const auto selected = __riscv_vmerge_vvm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), indices, valid, vl);
            const auto last_v = __riscv_vredmaxu_vs_u32m4_u32m1(selected, __riscv_vmv_v_x_u32m1(0, 1), vl);
            active = (int) std::max<int64_t>(active, off + __riscv_vmv_x_s_u32m1_u32(last_v));
        }
        off += (int64_t) vl;
    }
    return active;
}

inline int rvv_fa_mask_active_from_pred(vbool8_t valid, size_t vl, size_t valid_count) {
    if (valid_count == 0) {
        return 0;
    }
    if (valid_count == vl) {
        return (int) vl;
    }
    const auto indices = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), 1, vl);
    const auto selected = __riscv_vmerge_vvm_u32m4(__riscv_vmv_v_x_u32m4(0, vl), indices, valid, vl);
    const auto last_v = __riscv_vredmaxu_vs_u32m4_u32m1(selected, __riscv_vmv_v_x_u32m1(0, 1), vl);
    return (int) __riscv_vmv_x_s_u32m1_u32(last_v);
}

inline void rvv_fa_mask_active_f16_x4(int * out,
                                      const uint16_t * row,
                                      int64_t row_stride_bytes,
                                      int64_t n,
                                      float scale) {
    if (scale > 0.0f && scale <= 1.0f && n > 0 && n <= 64) {
        const size_t vl = __riscv_vsetvl_e16m2(n);
        if ((int64_t) vl == n) {
            const uint16_t * r0 = row;
            const uint16_t * r1 = reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(row) + row_stride_bytes);
            const uint16_t * r2 = reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(r1) + row_stride_bytes);
            const uint16_t * r3 = reinterpret_cast<const uint16_t *>(reinterpret_cast<const char *>(r2) + row_stride_bytes);
            const vuint16m2_t m0 = __riscv_vle16_v_u16m2(r0, vl);
            const vuint16m2_t m1 = __riscv_vle16_v_u16m2(r1, vl);
            const vuint16m2_t m2 = __riscv_vle16_v_u16m2(r2, vl);
            const vuint16m2_t m3 = __riscv_vle16_v_u16m2(r3, vl);
            const vbool8_t p0 = __riscv_vmsne_vx_u16m2_b8(m0, 0xfc00u, vl);
            const vbool8_t p1 = __riscv_vmsne_vx_u16m2_b8(m1, 0xfc00u, vl);
            const vbool8_t p2 = __riscv_vmsne_vx_u16m2_b8(m2, 0xfc00u, vl);
            const vbool8_t p3 = __riscv_vmsne_vx_u16m2_b8(m3, 0xfc00u, vl);
            const size_t c0 = __riscv_vcpop_m_b8(p0, vl);
            const size_t c1 = __riscv_vcpop_m_b8(p1, vl);
            const size_t c2 = __riscv_vcpop_m_b8(p2, vl);
            const size_t c3 = __riscv_vcpop_m_b8(p3, vl);
            out[0] = rvv_fa_mask_active_from_pred(p0, vl, c0);
            out[1] = rvv_fa_mask_active_from_pred(p1, vl, c1);
            out[2] = rvv_fa_mask_active_from_pred(p2, vl, c2);
            out[3] = rvv_fa_mask_active_from_pred(p3, vl, c3);
            return;
        }
    }
    for (int i = 0; i < 4; ++i) {
        const auto * r = reinterpret_cast<const _Float16 *>(reinterpret_cast<const char *>(row) + i * row_stride_bytes);
        out[i] = rvv_fa_mask_active_f16(r, n, scale);
    }
}

inline void rvv_add_scaled_f16_inplace_f32(float * dst, const _Float16 * src, int64_t n, float scale) {
    for (int64_t off = 0; off < n;) {
        const size_t vl = __riscv_vsetvl_e16m2(n - off);
        const vfloat16m2_t m16 = __riscv_vle16_v_f16m2(src + off, vl);
        vfloat32m4_t m32 = __riscv_vfwcvt_f_f_v_f32m4(m16, vl);
        m32 = __riscv_vfmul_vf_f32m4(m32, scale, vl);
        vfloat32m4_t kq = __riscv_vle32_v_f32m4(dst + off, vl);
        kq = __riscv_vfadd_vv_f32m4(kq, m32, vl);
        __riscv_vse32_v_f32m4(dst + off, kq, vl);
        off += (int64_t) vl;
    }
}

// Compute one softmax row and keep its FP16 probabilities in a register.
inline vfloat16m1_t fa_softmax_row_pack_f16(float * kq_row,
                                             const char * mask_f16,
                                             int64_t mask_row_stride,
                                             float mask_scale,
                                             bool has_mask,
                                             float logit_softcap,
                                             int row_active,
                                             int kv_stride,
                                             int64_t dv,
                                             int tq,
                                             float * M,
                                             float * S,
                                             float * VKQ32,
                                             bool * skip) {
    const size_t vl_row = __riscv_vsetvl_e32m2(64);
    const vfloat16m1_t zero16 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, 64);
    GGML_ASSERT(vl_row == 64);

    if (row_active == 0) {
        if (skip) skip[tq] = true;
        return zero16;
    }
    if (logit_softcap != 0.0f) {
        rvv_softcap_tanh_inplace_f32(kq_row, kv_stride, 1, row_active, logit_softcap);
    }
    if (has_mask) {
        const _Float16 * mask_row =
            reinterpret_cast<const _Float16 *>(mask_f16 + tq * mask_row_stride);
        rvv_add_scaled_f16_inplace_f32(kq_row, mask_row, row_active, mask_scale);
    }

    const float tile_max = rvv_max_f32(kq_row, row_active);
    if (tile_max == -INFINITY) {
        if (skip) skip[tq] = true;
        return zero16;
    }

    const float Mold = M[tq];
    const float Mnew = fmaxf(Mold, tile_max);
    if (Mnew > Mold) {
        const float ms = expf(Mold - Mnew);
        rvv_scale_f32(VKQ32 + tq * dv, ms, dv);
        S[tq] *= ms;
    }
    M[tq] = Mnew;

    const size_t vl = __riscv_vsetvl_e32m2(row_active);
    vfloat32m2_t v = __riscv_vle32_v_f32m2(kq_row, vl);
    v = __riscv_vfsub_vf_f32m2(v, Mnew, vl);
    v = rvv_expf_approx_f32m2(v, vl);
    vfloat32m1_t sum_v = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    sum_v = __riscv_vfredusum_vs_f32m2_f32m1(v, sum_v, vl);

    if (vl < vl_row) {
        const vfloat32m2_t zero32 = __riscv_vfmv_v_f_f32m2(0.0f, vl_row);
        const auto indices = __riscv_vid_v_u32m2(vl_row);
        const vbool16_t keep =
            __riscv_vmsltu_vx_u32m2_b16(indices, (uint32_t) vl, vl_row);
        v = __riscv_vmerge_vvm_f32m2(zero32, v, keep, vl_row);
    }
    const vfloat16m1_t p16 = __riscv_vfncvt_f_f_w_f16m1(v, vl_row);
    asm volatile("" : "+vr"(sum_v));
    S[tq] += __riscv_vfmv_f_s_f32m1_f32(sum_v);
    return p16;
}

// Transpose 8x64 FP16 into eight K8 blocks using 128-bit vpack, then store.
inline __attribute__((always_inline)) void rvv_store8_f16_k8(
        _Float16 * dst,
        vfloat16m1_t p0,
        vfloat16m1_t p1,
        vfloat16m1_t p2,
        vfloat16m1_t p3,
        vfloat16m1_t p4,
        vfloat16m1_t p5,
        vfloat16m1_t p6,
        vfloat16m1_t p7) {
    asm volatile(
        "vsetvli t0, zero, e64, m1, ta, ma\n\t"
        "vpack.vv v8, %[p0], %[p4], 1\n\t"
        "vpack.vv v10, %[p1], %[p5], 1\n\t"
        "vpack.vv v12, %[p2], %[p6], 1\n\t"
        "vpack.vv v14, %[p3], %[p7], 1\n\t"
        "vpack.vv v16, v8, v12, 1\n\t"
        "vpack.vv v18, v10, v14, 1\n\t"
        "vpack.vv v20, v9, v13, 1\n\t"
        "vpack.vv v22, v11, v15, 1\n\t"
        "vpack.vv v24, v16, v18, 1\n\t"
        "vpack.vv v26, v17, v19, 1\n\t"
        "vpack.vv v28, v20, v22, 1\n\t"
        "vpack.vv v30, v21, v23, 1\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "mv t1, %[dst]\n\t"
        "vse16.v v24, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v25, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v26, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v27, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v28, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v29, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v30, (t1)\n\t"
        "addi t1, t1, 256\n\t"
        "vse16.v v31, (t1)\n\t"
        :
        : [dst] "r"(dst), [p0] "vr"(p0), [p1] "vr"(p1), [p2] "vr"(p2),
          [p3] "vr"(p3), [p4] "vr"(p4), [p5] "vr"(p5), [p6] "vr"(p6),
          [p7] "vr"(p7)
        : "t0", "t1", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
          "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}

// Partial-width variant used by the short-row pack fallback.
inline __attribute__((always_inline)) void rvv_store8_f16_k8_n(
        _Float16 * dst,
        size_t block_stride_bytes,
        int block_count,
        vfloat16m1_t p0,
        vfloat16m1_t p1,
        vfloat16m1_t p2,
        vfloat16m1_t p3,
        vfloat16m1_t p4,
        vfloat16m1_t p5,
        vfloat16m1_t p6,
        vfloat16m1_t p7) {
    asm volatile(
        "vsetvli t0, zero, e64, m1, ta, ma\n\t"
        "vpack.vv v8, %[p0], %[p4], 1\n\t"
        "vpack.vv v10, %[p1], %[p5], 1\n\t"
        "vpack.vv v12, %[p2], %[p6], 1\n\t"
        "vpack.vv v14, %[p3], %[p7], 1\n\t"
        "vpack.vv v16, v8, v12, 1\n\t"
        "vpack.vv v18, v10, v14, 1\n\t"
        "vpack.vv v20, v9, v13, 1\n\t"
        "vpack.vv v22, v11, v15, 1\n\t"
        "vpack.vv v24, v16, v18, 1\n\t"
        "vpack.vv v26, v17, v19, 1\n\t"
        "vpack.vv v28, v20, v22, 1\n\t"
        "vpack.vv v30, v21, v23, 1\n\t"
        "vsetvli t0, zero, e16, m1, ta, ma\n\t"
        "mv t1, %[dst]\n\t"
        "mv t2, %[count]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v24, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v25, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v26, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v27, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v28, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v29, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v30, (t1)\n\t"
        "addi t2, t2, -1\n\t"
        "add t1, t1, %[stride]\n\t"
        "beqz t2, 9f\n\t"
        "vse16.v v31, (t1)\n\t"
        "9:\n\t"
        :
        : [dst] "r"(dst), [stride] "r"(block_stride_bytes),
          [count] "r"(block_count),
          [p0] "vr"(p0), [p1] "vr"(p1), [p2] "vr"(p2), [p3] "vr"(p3),
          [p4] "vr"(p4), [p5] "vr"(p5), [p6] "vr"(p6), [p7] "vr"(p7)
        : "t0", "t1", "t2", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
          "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
}

inline void rvv_pack_f16_rows8_short(_Float16 * dst,
                                     const char * src,
                                     size_t row_bytes,
                                     int valid_rows,
                                     int width,
                                     size_t block_stride_bytes,
                                     int block_count) {
    const size_t vl = __riscv_vsetvl_e16m1(width);
    const vfloat16m1_t zero = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, 64);
    GGML_ASSERT(vl == (size_t) width && width > 0 && width <= 64);
    vfloat16m1_t p0 = zero;
    vfloat16m1_t p1 = zero;
    vfloat16m1_t p2 = zero;
    vfloat16m1_t p3 = zero;
    vfloat16m1_t p4 = zero;
    vfloat16m1_t p5 = zero;
    vfloat16m1_t p6 = zero;
    vfloat16m1_t p7 = zero;
#define RVV_LOAD_SHORT_ROW(DST, ROW, OFF)                                             \
    if (valid_rows > (ROW)) {                                                         \
        DST = __riscv_vle16_v_f16m1_tu(                                               \
            zero, reinterpret_cast<const _Float16 *>(src + (OFF) * row_bytes), vl);   \
    }
    RVV_LOAD_SHORT_ROW(p0, 0, 0)
    RVV_LOAD_SHORT_ROW(p1, 1, 1)
    RVV_LOAD_SHORT_ROW(p2, 2, 2)
    RVV_LOAD_SHORT_ROW(p3, 3, 3)
    RVV_LOAD_SHORT_ROW(p4, 4, 4)
    RVV_LOAD_SHORT_ROW(p5, 5, 5)
    RVV_LOAD_SHORT_ROW(p6, 6, 6)
    RVV_LOAD_SHORT_ROW(p7, 7, 7)
#undef RVV_LOAD_SHORT_ROW
    rvv_store8_f16_k8_n(dst, block_stride_bytes, block_count,
                        p0, p1, p2, p3, p4, p5, p6, p7);
}

inline void rvv_pack_f16_short_rows_to_k8(_Float16 * dst,
                                          const char * src,
                                          size_t row_bytes,
                                          int rows,
                                          int depth,
                                          int panel_rows) {
    const size_t block_stride_bytes = (size_t) panel_rows * 8 * sizeof(_Float16);
    for (int r0 = 0; r0 < rows; r0 += panel_rows) {
        const int panel_rows_valid = std::min(panel_rows, rows - r0);
        _Float16 * panel_dst = dst + (size_t) r0 * depth;
        const char * panel_src = src + (size_t) r0 * row_bytes;
        for (int sub = 0; sub < panel_rows_valid; sub += 8) {
            const int valid_rows = std::min(8, panel_rows_valid - sub);
            for (int k = 0; k < depth; k += 64) {
                const int width = std::min(64, depth - k);
                const int block_count = width / 8;
                _Float16 * out = panel_dst + (size_t) sub * 8 +
                                 (size_t) (k / 8) * panel_rows * 8;
                const char * block_src = panel_src + (size_t) sub * row_bytes +
                                         (size_t) k * sizeof(_Float16);
                rvv_pack_f16_rows8_short(out, block_src, row_bytes, valid_rows,
                                         width, block_stride_bytes, block_count);
            }
        }
    }
}

inline void fa_update_softmax(float * kq, const char * mask_f16, int64_t mask_row_stride,
                              float mask_scale, bool has_mask, float logit_softcap,
                              const int * active_kv, bool * skip, int tile_rows,
                              int kv_stride, int64_t dv,
                              float * M, float * S, float * VKQ32) {
    for (int tq = 0; tq < tile_rows; tq++) {
        float * kq_row = kq + tq * kv_stride;
        const int row_active = active_kv[tq];

        if (row_active == 0) {
            if (skip) skip[tq] = true;
            continue;
        }
        if (logit_softcap != 0.0f) {
            rvv_softcap_tanh_inplace_f32(kq_row, kv_stride, 1, row_active, logit_softcap);
        }
        if (has_mask) {
            const _Float16 * mask_row = (const _Float16 *) (mask_f16 + tq * mask_row_stride);
            rvv_add_scaled_f16_inplace_f32(kq_row, mask_row, row_active, mask_scale);
        }

        const float tile_max = rvv_max_f32(kq_row, row_active);
        if (tile_max == -INFINITY) {
            if (skip) skip[tq] = true;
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

// Keep eight converted rows live so vpack can replace segmented stores.
inline void fa_update_softmax_pack_k8(float * kq, const char * mask_f16, int64_t mask_row_stride,
                                      float mask_scale, bool has_mask, float logit_softcap,
                                      const int * active_kv, bool * skip, _Float16 * p_ime2,
                                      int tile_rows, int kv_stride, int64_t dv,
                                      float * M, float * S, float * VKQ32) {
    const vfloat16m1_t zero = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, 64);
    for (int tq0 = 0; tq0 < tile_rows; tq0 += 8) {
        vfloat16m1_t p0 = zero;
        vfloat16m1_t p1 = zero;
        vfloat16m1_t p2 = zero;
        vfloat16m1_t p3 = zero;
        vfloat16m1_t p4 = zero;
        vfloat16m1_t p5 = zero;
        vfloat16m1_t p6 = zero;
        vfloat16m1_t p7 = zero;

#define FA_PREP_ROW(DST, OFF)                                                         \
        if (tq0 + (OFF) < tile_rows) {                                               \
            DST = fa_softmax_row_pack_f16(kq + (tq0 + (OFF)) * kv_stride, mask_f16,  \
                                          mask_row_stride, mask_scale, has_mask,     \
                                          logit_softcap, active_kv[tq0 + (OFF)],     \
                                          kv_stride, dv, tq0 + (OFF), M, S, VKQ32,   \
                                          skip);                                     \
        }
        FA_PREP_ROW(p0, 0)
        FA_PREP_ROW(p1, 1)
        FA_PREP_ROW(p2, 2)
        FA_PREP_ROW(p3, 3)
        FA_PREP_ROW(p4, 4)
        FA_PREP_ROW(p5, 5)
        FA_PREP_ROW(p6, 6)
        FA_PREP_ROW(p7, 7)
#undef FA_PREP_ROW

        const int half = (tq0 % 16) / 8;
        _Float16 * dst = p_ime2 + (tq0 / 16) * 16 * kv_stride + half * 64;
        rvv_store8_f16_k8(dst, p0, p1, p2, p3, p4, p5, p6, p7);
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
                              const uint16_t * packed_weights, size_t block_cols,
                              const char * rhs_data, size_t rhs_row_size);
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
