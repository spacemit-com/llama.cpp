#include "rvv_kernels.h"

#include "common.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "../ggml-cpu/vec.h"
#include "string.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#if !defined(__riscv_v) || !defined(__riscv_v_intrinsic)
#    error "riscv v extension or v_intrinsic not enabled"
#else
#    include <riscv_vector.h>
#endif

#if !defined(__riscv_zfh)
#    error "riscv zfh extension not enabled"
#endif

#if defined(__GNUC__)
#    pragma GCC diagnostic ignored "-Woverlength-strings"
#    pragma GCC diagnostic ignored "-Wcast-qual"
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

namespace spacemit_kernels::rvv {

#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
__attribute__((noinline)) static void vec_dot_f32_columns(
        int64_t n, float * out0, float * out1, const float * shared_rhs, const uint16_t * weight0, const uint16_t * weight1) {
    float sum0, sum1;
    // Four m8 groups fill all registers; explicit scheduling avoids compiler vector spills.
    // Keep the native dot's lane grouping, tail retention and max-VL reduction.
    asm volatile(
        "vsetvli t0, zero, e32, m8, tu, ma\n\t"
        "vmv.v.i v0, 0\n\t"
        "vmv.v.i v8, 0\n\t"
        "blez %[n], 2f\n\t"
        "1:\n\t"
        "vsetvli t0, %[n], e32, m8, tu, ma\n\t"
        "vle32.v v16, (%[w])\n\t"
        "vle16.v v28, (%[y0])\n\t"
        "vzext.vf2 v24, v28\n\t"
        "vsll.vi v24, v24, 16\n\t"
        "vfmacc.vv v0, v16, v24\n\t"
        "vle16.v v28, (%[y1])\n\t"
        "vzext.vf2 v24, v28\n\t"
        "vsll.vi v24, v24, 16\n\t"
        "vfmacc.vv v8, v16, v24\n\t"
        "slli t1, t0, 2\n\t"
        "add %[w], %[w], t1\n\t"
        "slli t1, t0, 1\n\t"
        "add %[y0], %[y0], t1\n\t"
        "add %[y1], %[y1], t1\n\t"
        "sub %[n], %[n], t0\n\t"
        "bnez %[n], 1b\n\t"
        "2:\n\t"
        "vsetivli zero, 1, e32, m1, ta, ma\n\t"
        "vmv.v.i v16, 0\n\t"
        "vsetvli t0, zero, e32, m8, tu, ma\n\t"
        "vfredusum.vs v0, v0, v16\n\t"
        "vfredusum.vs v8, v8, v16\n\t"
        "vfmv.f.s %[s0], v0\n\t"
        "vfmv.f.s %[s1], v8\n\t"
        : [n] "+&r" (n), [w] "+&r" (shared_rhs), [y0] "+&r" (weight0), [y1] "+&r" (weight1),
          [s0] "=f" (sum0), [s1] "=f" (sum1)
        :
        : "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
    *out0 = 0.0f + sum0;
    *out1 = 0.0f + sum1;
}

void forward_mul_mat_f32_rvv(ggml::spacemit::context & ctx, ggml_tensor * dst, const uint16_t * packed) {
    const ggml_tensor * src1 = dst->src[1];
    const int64_t k = src1->ne[0];
    const int64_t n = dst->ne[0];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const size_t nb12 = src1->nb[2];
    const size_t nb13 = src1->nb[3];
    const size_t nb2 = dst->nb[2];
    const size_t nb3 = dst->nb[3];

    const int64_t per_thread = (n + ctx.nth - 1) / ctx.nth;
    const int64_t begin = per_thread * ctx.ith;
    const int64_t end = std::min(n, begin + per_thread);
    for (int64_t i3 = 0; i3 < ne13; ++i3) {
        for (int64_t i2 = 0; i2 < ne12; ++i2) {
            const auto * rhs = (const float *) ((const char *) src1->data + i2 * nb12 + i3 * nb13);
            auto * output = (float *) ((char *) dst->data + i2 * nb2 + i3 * nb3);
            for (int64_t col = begin; col < end; col += 2) {
                const int64_t second = col + 1 < end ? col + 1 : col;
                float unused;
                vec_dot_f32_columns(k, output + col, col + 1 < end ? output + second : &unused,
                    rhs, packed + col * k, packed + second * k);
            }
        }
    }
}

// Each lane handles one output column of the packed BF16 panel.
// Accumulate F32 products in K order in F64.
template <int LMUL>
__attribute__((noinline)) static void vec_dot_bf16_columns(
        size_t k, size_t columns, size_t pitch, const uint16_t * packed_weights, const float * rhs, float * out) {
    // VLEN1024 gives 32 F32 lanes per register. Preserve the N128 storage
    // pitch even when multiple workers process slices of the same panel.
    static_assert(LMUL == 1 || LMUL == 2 || LMUL == 4);
    const size_t vl = columns;
    auto sum = [&]() {
        if constexpr (LMUL == 1) {
            return __riscv_vfmv_v_f_f64m2(0.0, vl);
        } else if constexpr (LMUL == 2) {
            return __riscv_vfmv_v_f_f64m4(0.0, vl);
        } else {
            return __riscv_vfmv_v_f_f64m8(0.0, vl);
        }
    }();
    for (size_t i = 0; i < k; ++i) {
        const uint16_t * row = packed_weights + i * pitch;
        const auto weight = [&]() {
            if constexpr (LMUL == 1) {
                return __riscv_vreinterpret_f32m1(__riscv_vwsll(__riscv_vle16_v_u16mf2(row, vl), 16, vl));
            } else if constexpr (LMUL == 2) {
                return __riscv_vreinterpret_f32m2(__riscv_vwsll(__riscv_vle16_v_u16m1(row, vl), 16, vl));
            } else {
                return __riscv_vreinterpret_f32m4(__riscv_vwsll(__riscv_vle16_v_u16m2(row, vl), 16, vl));
            }
        }();
        sum = __riscv_vfwadd_wv(sum, __riscv_vfmul(weight, rhs[i], vl), vl);
    }
    __riscv_vse32(out, __riscv_vfncvt_f(sum, vl), vl);
}

void forward_mul_mat_bf16_rvv(ggml::spacemit::context & ctx, ggml_tensor * dst,
                              const uint16_t * packed_weights, size_t block_cols) {
    const ggml_tensor * src1 = dst->src[1];
    const size_t k = dst->src[0]->ne[0];
    const size_t n = dst->ne[0];
    const size_t batches2 = dst->ne[2];
    const size_t batches3 = dst->ne[3];
    const size_t nb2 = dst->nb[2];
    const size_t nb3 = dst->nb[3];

    // Subdivide the existing N128 panels only when there are too few jobs.
    size_t width = block_cols;
    while (width > 16 && n / width * batches2 * batches3 < ctx.nth) {
        width /= 2;
    }
    const size_t tiles = n / width;
    const auto dot = width <= 32 ? vec_dot_bf16_columns<1> :
                     width <= 64 ? vec_dot_bf16_columns<2> : vec_dot_bf16_columns<4>;
    for (size_t job = ctx.ith; job < tiles * batches2 * batches3; job += ctx.nth) {
        const size_t col = (job % tiles) * width;
        const size_t batch = job / tiles;
        const auto * rhs = reinterpret_cast<const float *>(static_cast<const char *>(src1->data) +
                (batch % batches2) * src1->nb[2] + (batch / batches2) * src1->nb[3]);
        auto * row = static_cast<char *>(dst->data) + (batch % batches2) * nb2 + (batch / batches2) * nb3;
        const size_t lane = col % block_cols;
        dot(k, width, block_cols, packed_weights + (col - lane) * k + lane, rhs,
            reinterpret_cast<float *>(row) + col);
    }
}
#endif

namespace {

using namespace detail;

enum class spacemit_fa_decode_kernel { generic, packed_pv4, packed_pv8 };

// Split-KV GQA8 decode uses the same QK layout for both head geometries.
// The two-KV-head layout also benefits from sharing V loads across eight rows.
constexpr spacemit_fa_decode_kernel spacemit_select_fa_decode(
        int64_t q_heads, int64_t kv_heads, int64_t dk, int64_t dv) {
    if (dk == dv && q_heads == 8 && kv_heads == 1 && (dk == 256 || dk == 512)) {
        return spacemit_fa_decode_kernel::packed_pv4;
    }
    if (dk == 256 && dv == 256 && q_heads == 16 && kv_heads == 2) {
        return spacemit_fa_decode_kernel::packed_pv8;
    }
    return spacemit_fa_decode_kernel::generic;
}

auto align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// head dims above vlmax(e16m2) = 128 are processed in 128-wide segments
static constexpr int64_t FA_VLEN1024_MAX_D = 512;
// split-KV decode handles up to this many query tokens (speculative-decoding verification)
static constexpr int64_t FA_SPLIT_KV_MAX_Q = 4;

static inline bool flash_attn_ext_supported_d_vlen1024_vf16(int64_t d) {
    return d > 0 && d <= FA_VLEN1024_MAX_D;
}

static inline bool flash_attn_ext_supported_shape_vlen1024_vf16(int64_t DK, int64_t DV) {
    return flash_attn_ext_supported_d_vlen1024_vf16(DK) && flash_attn_ext_supported_d_vlen1024_vf16(DV);
}

static inline float reduce_sum_f32m4_vlen1024(vfloat32m4_t v, size_t vl) {
    vfloat32m1_t s_v = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    s_v              = __riscv_vfredusum_vs_f32m4_f32m1(v, s_v, vl);
    return __riscv_vfmv_f_s_f32m1_f32(s_v);
}

static inline void rvv_scale_f16(_Float16 * dst, float scale, int64_t n) {
    for (int64_t d0 = 0; d0 < n;) {
        const size_t vl = __riscv_vsetvl_e16m2(n - d0);
        vfloat16m2_t v  = __riscv_vle16_v_f16m2(dst + d0, vl);
        __riscv_vse16_v_f16m2(dst + d0, __riscv_vfmul_vf_f16m2(v, scale, vl), vl);
        d0 += vl;
    }
}

// acc = acc * ms + vs * v (the multiply by ms is skipped when ms == 1, as in the online-softmax update)
static inline void rvv_scale_mad_f16(_Float16 * acc, float ms, float vs, const _Float16 * v, int64_t n) {
    for (int64_t d0 = 0; d0 < n;) {
        const size_t vl = __riscv_vsetvl_e16m2(n - d0);
        vfloat16m2_t a  = __riscv_vle16_v_f16m2(acc + d0, vl);
        if (ms != 1.0f) {
            a = __riscv_vfmul_vf_f16m2(a, ms, vl);
        }
        a = __riscv_vfmacc_vf_f16m2(a, vs, __riscv_vle16_v_f16m2(v + d0, vl), vl);
        __riscv_vse16_v_f16m2(acc + d0, a, vl);
        d0 += vl;
    }
}

// f16 . f16 with f32 products, reduced per segment
static inline float rvv_dot_f16_f32(const _Float16 * a, const _Float16 * b, int64_t n) {
    float s = 0.0f;
    for (int64_t d0 = 0; d0 < n;) {
        const size_t       vl = __riscv_vsetvl_e16m2(n - d0);
        const vfloat32m4_t p =
            __riscv_vfwmul_vv_f32m4(__riscv_vle16_v_f16m2(a + d0, vl), __riscv_vle16_v_f16m2(b + d0, vl), vl);
        vfloat32m1_t r = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        s += __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(p, r, vl));
        d0 += vl;
    }
    return s;
}

// dst = VKQ16 / S, after folding in the attention sink (if any)
static inline void flash_attn_ext_finalize_row_f16(float *          dst,
                                                   const _Float16 * vkq16,
                                                   int64_t          dv,
                                                   float            S,
                                                   float            M,
                                                   const float *    sink) {
    float ms = 1.0f;
    if (sink) {
        const float s  = *sink;
        float       vs = 1.0f;
        if (s > M) {
            ms = expf(M - s);
        } else {
            vs = expf(s - M);
        }
        S = S * ms + vs;
    }
    const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;

    for (int64_t d0 = 0; d0 < dv;) {
        const size_t vl = __riscv_vsetvl_e16m2(dv - d0);
        vfloat32m4_t v  = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(vkq16 + d0, vl), vl);
        if (ms != 1.0f) {
            v = __riscv_vfmul_vf_f32m4(v, ms, vl);
        }
        __riscv_vse32_v_f32m4(dst + d0, __riscv_vfmul_vf_f32m4(v, S_inv, vl), vl);
        d0 += vl;
    }
}

// log1p(t) for t in [0, 1] (Cephes logf polynomial). 1 + t is rounded, so the rounding error
// (t - ((1 + t) - 1), exact in float) is added back as a first-order correction; for tiny t the
// result is t. Used by softplus, whose t = exp(-|x|) keeps it within ~4 ulp for normal results.
static inline vfloat32m2_t rvv_log1pf_01_f32m2(vfloat32m2_t t, size_t vl) {
    const vfloat32m2_t u   = __riscv_vfadd_vf_f32m2(t, 1.0f, vl);
    const vfloat32m2_t err = __riscv_vfdiv_vv_f32m2(
        __riscv_vfsub_vv_f32m2(t, __riscv_vfsub_vf_f32m2(u, 1.0f, vl), vl), u, vl);
    // u in [1, 2]: reduce to m in [sqrt(2)/2, sqrt(2)], u = m * 2^e with e in {0, 1}
    const vbool16_t    big = __riscv_vmfgt_vf_f32m2_b16(u, 0x1.6a09e6p+0f, vl);
    const vfloat32m2_t m   = __riscv_vmerge_vvm_f32m2(u, __riscv_vfmul_vf_f32m2(u, 0.5f, vl), big, vl);
    const vfloat32m2_t e   = __riscv_vfmerge_vfm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f, vl), 1.0f, big, vl);
    const vfloat32m2_t f   = __riscv_vfsub_vf_f32m2(m, 1.0f, vl);
    const vfloat32m2_t z   = __riscv_vfmul_vv_f32m2(f, f, vl);
    vfloat32m2_t p = __riscv_vfmv_v_f_f32m2(7.0376836292E-2f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(-1.1514610310E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2( 1.1676998740E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(-1.2420140846E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2( 1.4249322787E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(-1.6668057665E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2( 2.0000714765E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2(-2.4999993993E-1f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, f, __riscv_vfmv_v_f_f32m2( 3.3333331174E-1f, vl), vl);
    vfloat32m2_t y = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(p, f, vl), z, vl);  // f^3 P(f)
    y = __riscv_vfmacc_vf_f32m2(y, -2.12194440e-4f, e, vl);
    y = __riscv_vfmacc_vf_f32m2(y, -0.5f, z, vl);
    y = __riscv_vfadd_vv_f32m2(y, err, vl);
    return __riscv_vfmacc_vf_f32m2(__riscv_vfadd_vv_f32m2(f, y, vl), 0.693359375f, e, vl);
}

static inline float rvv_add_max_inplace_f32(float * dst, const float * src, int64_t n) {
    float max_val = -INFINITY;
    while (n > 0) {
        const size_t vl   = __riscv_vsetvl_e32m4(n);
        vfloat32m4_t vdst = __riscv_vle32_v_f32m4(dst, vl);
        vfloat32m4_t vsrc = __riscv_vle32_v_f32m4(src, vl);
        vdst              = __riscv_vfadd_vv_f32m4(vdst, vsrc, vl);
        __riscv_vse32_v_f32m4(dst, vdst, vl);

        vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(max_val, 1);
        seed              = __riscv_vfredmax_vs_f32m4_f32m1(vdst, seed, vl);
        max_val           = __riscv_vfmv_f_s_f32m1_f32(seed);

        dst += vl;
        src += vl;
        n -= vl;
    }
    return max_val;
}

static inline float rvv_softcap_add_max_inplace_f32(float * dst, const float * src, int64_t n, float softcap) {
    if (softcap == 0.0f) {
        return rvv_add_max_inplace_f32(dst, src, n);
    }

    float max_val = -INFINITY;
    while (n > 0) {
        const size_t vl   = __riscv_vsetvl_e32m2(n);
        vfloat32m2_t vdst = __riscv_vle32_v_f32m2(dst, vl);
        vfloat32m2_t vsrc = __riscv_vle32_v_f32m2(src, vl);
        vdst              = rvv_tanh_approx_f32m2(vdst, vl);
        vdst              = __riscv_vfmul_vf_f32m2(vdst, softcap, vl);
        vdst              = __riscv_vfadd_vv_f32m2(vdst, vsrc, vl);
        __riscv_vse32_v_f32m2(dst, vdst, vl);

        vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(max_val, 1);
        seed              = __riscv_vfredmax_vs_f32m2_f32m1(vdst, seed, vl);
        max_val           = __riscv_vfmv_f_s_f32m1_f32(seed);

        dst += vl;
        src += vl;
        n -= vl;
    }
    return max_val;
}

static inline void rvv_transposed_s32_mn_to_nm(int8_t * dst,
                                               int64_t  n_dst_stride,
                                               int8_t * src,
                                               int64_t  m_src_stride,
                                               int64_t  m,
                                               int64_t  n) {
    int8_t * in  = src;
    int8_t * out = dst;

    __asm__ volatile(
        "vsetvli                t0, zero, e32, m1, tu, mu     \n\t"
        "mul                    t3, t0, %[os0]                \n\t"
        "srli                   t2, %[isz0], 3                \n\t"
        "blez                   t2, M1%=                      \n\t"

        "LOOP_M8%=:                                           \n\t"
        "addi                   a1, %[dst], 0                 \n\t"
        "addi                   s1, %[src], 0                 \n\t"
        "add                    s2, %[src], %[is0]            \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   t1, %[isz1], 0                \n\t"

        "LOOP_M8N%=:                                          \n\t"
        "vsetvli                t0, t1, e32, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vle32.v                v0, (s1)                      \n\t"
        "sh2add                 s1, t0, s1                    \n\t"
        "vle32.v                v1, (s2)                      \n\t"
        "sh2add                 s2, t0, s2                    \n\t"
        "vle32.v                v2, (s3)                      \n\t"
        "sh2add                 s3, t0, s3                    \n\t"
        "vle32.v                v3, (s4)                      \n\t"
        "sh2add                 s4, t0, s4                    \n\t"
        "vle32.v                v4, (s5)                      \n\t"
        "sh2add                 s5, t0, s5                    \n\t"
        "vle32.v                v5, (s6)                      \n\t"
        "sh2add                 s6, t0, s6                    \n\t"
        "vle32.v                v6, (s7)                      \n\t"
        "sh2add                 s7, t0, s7                    \n\t"
        "vle32.v                v7, (s8)                      \n\t"
        "sh2add                 s8, t0, s8                    \n\t"
        "vssseg8e32.v           v0, (a1), %[os0]              \n\t"
        "add                    a1, a1, t3                    \n\t"
        "bnez                   t1, LOOP_M8N%=                \n\t"
        "sh3add                 %[src], %[is0], %[src]        \n\t"
        "addi                   %[dst], %[dst], 32            \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M8%=                 \n\t"

        "M1%=:                                                \n\t"
        "andi                   t2, %[isz0], 7                \n\t"
        "blez                   t2, END%=                     \n\t"

        "LOOP_M1%=:                                           \n\t"
        "addi                   a1, %[dst], 0                 \n\t"
        "addi                   s1, %[src], 0                 \n\t"
        "addi                   t1, %[isz1], 0                \n\t"

        "LOOP_M1N%=:                                          \n\t"
        "vsetvli                t0, t1, e32, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vle32.v                v0, (s1)                      \n\t"
        "sh2add                 s1, t0, s1                    \n\t"
        "vsse32.v               v0, (a1), %[os0]              \n\t"
        "add                    a1, a1, t3                    \n\t"
        "bnez                   t1, LOOP_M1N%=                \n\t"
        "add                    %[src], %[is0], %[src]        \n\t"
        "addi                   %[dst], %[dst], 4             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M1%=                 \n\t"
        "END%=:                                               \n\t"

        : [src] "+r"(in), [dst] "+r"(out), [isz0] "+r"(m)
        : [isz1] "r"(n), [is0] "r"(m_src_stride), [os0] "r"(n_dst_stride)
        : "cc", "t0", "t1", "t2", "t3", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "a1");
}

static inline void rvv_transposed_s16_mn_to_nm(int8_t * dst,
                                               int64_t  n_dst_stride,
                                               int8_t * src,
                                               int64_t  m_src_stride,
                                               int64_t  m,
                                               int64_t  n) {
    int8_t * in  = src;
    int8_t * out = dst;

    __asm__ volatile(
        "vsetvli                t0, zero, e16, m1, tu, mu     \n\t"
        "mul                    t3, t0, %[os0]                \n\t"
        "srli                   t2, %[isz0], 3                \n\t"
        "blez                   t2, M1%=                      \n\t"

        "LOOP_M8%=:                                           \n\t"
        "addi                   a1, %[dst], 0                 \n\t"
        "addi                   s1, %[src], 0                 \n\t"
        "add                    s2, %[src], %[is0]            \n\t"
        "add                    s3, s2, %[is0]                \n\t"
        "add                    s4, s3, %[is0]                \n\t"
        "add                    s5, s4, %[is0]                \n\t"
        "add                    s6, s5, %[is0]                \n\t"
        "add                    s7, s6, %[is0]                \n\t"
        "add                    s8, s7, %[is0]                \n\t"
        "addi                   t1, %[isz1], 0                \n\t"

        "LOOP_M8N%=:                                          \n\t"
        "vsetvli                t0, t1, e16, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "sh1add                 s1, t0, s1                    \n\t"
        "vle16.v                v1, (s2)                      \n\t"
        "sh1add                 s2, t0, s2                    \n\t"
        "vle16.v                v2, (s3)                      \n\t"
        "sh1add                 s3, t0, s3                    \n\t"
        "vle16.v                v3, (s4)                      \n\t"
        "sh1add                 s4, t0, s4                    \n\t"
        "vle16.v                v4, (s5)                      \n\t"
        "sh1add                 s5, t0, s5                    \n\t"
        "vle16.v                v5, (s6)                      \n\t"
        "sh1add                 s6, t0, s6                    \n\t"
        "vle16.v                v6, (s7)                      \n\t"
        "sh1add                 s7, t0, s7                    \n\t"
        "vle16.v                v7, (s8)                      \n\t"
        "sh1add                 s8, t0, s8                    \n\t"
        "vssseg8e16.v           v0, (a1), %[os0]              \n\t"
        "add                    a1, a1, t3                    \n\t"
        "bnez                   t1, LOOP_M8N%=                \n\t"
        "sh3add                 %[src], %[is0], %[src]        \n\t"
        "addi                   %[dst], %[dst], 16            \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M8%=                 \n\t"

        "M1%=:                                                \n\t"
        "andi                   t2, %[isz0], 7                \n\t"
        "blez                   t2, END%=                     \n\t"

        "LOOP_M1%=:                                           \n\t"
        "addi                   a1, %[dst], 0                 \n\t"
        "addi                   s1, %[src], 0                 \n\t"
        "addi                   t1, %[isz1], 0                \n\t"

        "LOOP_M1N%=:                                          \n\t"
        "vsetvli                t0, t1, e16, m1, tu, mu       \n\t"
        "sub                    t1, t1, t0                    \n\t"
        "vle16.v                v0, (s1)                      \n\t"
        "sh1add                 s1, t0, s1                    \n\t"
        "vsse16.v               v0, (a1), %[os0]              \n\t"
        "add                    a1, a1, t3                    \n\t"
        "bnez                   t1, LOOP_M1N%=                \n\t"
        "add                    %[src], %[is0], %[src]        \n\t"
        "addi                   %[dst], %[dst], 2             \n\t"
        "addi                   t2, t2, -1                    \n\t"
        "bnez                   t2, LOOP_M1%=                 \n\t"
        "END%=:                                               \n\t"

        : [src] "+r"(in), [dst] "+r"(out), [isz0] "+r"(m)
        : [isz1] "r"(n), [is0] "r"(m_src_stride), [os0] "r"(n_dst_stride)
        : "cc", "t0", "t1", "t2", "t3", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "a1");
}

static inline void rvv_qk_dot_tile_f16_x1(float *          dst,
                                          const _Float16 * q_row,
                                          const _Float16 * k_pack,
                                          int64_t          dk,
                                          int64_t          kv_tile) {
    for (int64_t tk = 0; tk < kv_tile;) {
        const size_t vl  = __riscv_vsetvl_e16m1(kv_tile - tk);
        vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (int64_t d = 0; d < dk; ++d) {
            const vfloat16m1_t k_vec = __riscv_vle16_v_f16m1(k_pack + d * ggml_fa_tile_config::KV + tk, vl);
            acc                      = __riscv_vfwmacc_vf_f32m2(acc, q_row[d], k_vec, vl);
        }
        __riscv_vse32_v_f32m2(dst + tk, acc, vl);
        tk += vl;
    }
}

static inline void rvv_qk_dot_tile_f16_x4(float *          dst0,
                                          float *          dst1,
                                          float *          dst2,
                                          float *          dst3,
                                          const _Float16 * q0,
                                          const _Float16 * q1,
                                          const _Float16 * q2,
                                          const _Float16 * q3,
                                          const _Float16 * k_pack,
                                          int64_t          dk,
                                          int64_t          kv_tile) {
    for (int64_t tk = 0; tk < kv_tile;) {
        const size_t vl   = __riscv_vsetvl_e16m1(kv_tile - tk);
        vfloat32m2_t acc0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t acc1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t acc2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t acc3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        for (int64_t d = 0; d < dk; ++d) {
            const vfloat16m1_t k_vec = __riscv_vle16_v_f16m1(k_pack + d * ggml_fa_tile_config::KV + tk, vl);
            acc0                     = __riscv_vfwmacc_vf_f32m2(acc0, q0[d], k_vec, vl);
            acc1                     = __riscv_vfwmacc_vf_f32m2(acc1, q1[d], k_vec, vl);
            acc2                     = __riscv_vfwmacc_vf_f32m2(acc2, q2[d], k_vec, vl);
            acc3                     = __riscv_vfwmacc_vf_f32m2(acc3, q3[d], k_vec, vl);
        }
        __riscv_vse32_v_f32m2(dst0 + tk, acc0, vl);
        __riscv_vse32_v_f32m2(dst1 + tk, acc1, vl);
        __riscv_vse32_v_f32m2(dst2 + tk, acc2, vl);
        __riscv_vse32_v_f32m2(dst3 + tk, acc3, vl);
        tk += vl;
    }
}

static inline void rvv_pv_accumulate_f16_x1(float *          dst,
                                            const float *    prob,
                                            const _Float16 * v_pack,
                                            int64_t          kv_tile,
                                            int64_t          dv) {
    int64_t d_left = dv;
    int64_t d_off  = 0;

    while (d_left > 0) {
        const size_t vl  = __riscv_vsetvl_e16m2(d_left);
        vfloat32m4_t acc = __riscv_vle32_v_f32m4(dst + d_off, vl);

        for (int64_t tk = 0; tk < kv_tile; ++tk) {
            const vfloat16m2_t v16 = __riscv_vle16_v_f16m2(v_pack + tk * dv + d_off, vl);
            const vfloat32m4_t v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
            acc                    = __riscv_vfmacc_vf_f32m4(acc, prob[tk], v32, vl);
        }

        __riscv_vse32_v_f32m4(dst + d_off, acc, vl);
        d_left -= vl;
        d_off += vl;
    }
}

static inline void rvv_pv_accumulate_f16_x4(float *          dst0,
                                            float *          dst1,
                                            float *          dst2,
                                            float *          dst3,
                                            const float *    prob0,
                                            const float *    prob1,
                                            const float *    prob2,
                                            const float *    prob3,
                                            const _Float16 * v_pack,
                                            int64_t          kv_tile,
                                            int64_t          dv) {
    int64_t d_left = dv;
    int64_t d_off  = 0;

    while (d_left > 0) {
        const size_t vl   = __riscv_vsetvl_e16m2(d_left);
        vfloat32m4_t acc0 = __riscv_vle32_v_f32m4(dst0 + d_off, vl);
        vfloat32m4_t acc1 = __riscv_vle32_v_f32m4(dst1 + d_off, vl);
        vfloat32m4_t acc2 = __riscv_vle32_v_f32m4(dst2 + d_off, vl);
        vfloat32m4_t acc3 = __riscv_vle32_v_f32m4(dst3 + d_off, vl);

        for (int64_t tk = 0; tk < kv_tile; ++tk) {
            const vfloat16m2_t v16 = __riscv_vle16_v_f16m2(v_pack + tk * dv + d_off, vl);
            const vfloat32m4_t v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
            acc0                   = __riscv_vfmacc_vf_f32m4(acc0, prob0[tk], v32, vl);
            acc1                   = __riscv_vfmacc_vf_f32m4(acc1, prob1[tk], v32, vl);
            acc2                   = __riscv_vfmacc_vf_f32m4(acc2, prob2[tk], v32, vl);
            acc3                   = __riscv_vfmacc_vf_f32m4(acc3, prob3[tk], v32, vl);
        }

        __riscv_vse32_v_f32m4(dst0 + d_off, acc0, vl);
        __riscv_vse32_v_f32m4(dst1 + d_off, acc1, vl);
        __riscv_vse32_v_f32m4(dst2 + d_off, acc2, vl);
        __riscv_vse32_v_f32m4(dst3 + d_off, acc3, vl);
        d_left -= vl;
        d_off += vl;
    }
}

static void permute_transpose_impl(const ggml_tensor * src0,
                                   ggml_tensor *       dst,
                                   int64_t             batch,
                                   int64_t             m,
                                   int64_t             n,
                                   int64_t             batch_stride,
                                   int64_t             m_src_stride,
                                   int64_t             n_src_stride,
                                   int64_t             n_dst_stride,
                                   int                 ith,
                                   int                 nth) {
    GGML_ASSERT(n_src_stride == sizeof(int32_t) || n_src_stride == sizeof(int16_t));

    if (n_src_stride == sizeof(int32_t)) {
        for (int64_t bi = ith; bi < batch; bi += nth) {
            rvv_transposed_s32_mn_to_nm((int8_t *) ((char *) dst->data + bi * batch_stride), n_dst_stride,
                                        (int8_t *) ((char *) src0->data + bi * batch_stride), m_src_stride, m, n);
        }
    } else if (n_src_stride == sizeof(int16_t)) {
        for (int64_t bi = ith; bi < batch; bi += nth) {
            rvv_transposed_s16_mn_to_nm((int8_t *) ((char *) dst->data + bi * batch_stride), n_dst_stride,
                                        (int8_t *) ((char *) src0->data + bi * batch_stride), m_src_stride, m, n);
        }
    } else {
        GGML_ABORT("not implemented");
    }
}

// Software pipeline for four Q heads: load the next depth before consuming
// the current one. Each FP32 accumulator retains the ascending depth/FMA order.
static __attribute__((noinline)) void fa_decode_qk4_pipeline(
        float * out, const _Float16 * q, const _Float16 * k,
        int64_t depth, int64_t stride, int64_t count, float scale) {
    GGML_ASSERT(depth >= 2 && depth % 2 == 0 && count > 0 && count <= 64);
    const _Float16 * q0 = q;
    const _Float16 * q1 = q + depth;
    const _Float16 * q2 = q + 2 * depth;
    const _Float16 * q3 = q + 3 * depth;
    int64_t pairs = depth / 2 - 1;
    const int64_t k_stride = stride * sizeof(_Float16);
    const int64_t out_stride = stride * sizeof(float);
    // clang-format off
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8\n\t"
        "vxor.vv v8, v8, v8\n\t"
        "vsetvli t0, %[count], e16, m1\n\t"
        "vle16.v v1, (%[k])\n\t"
        "add %[k], %[k], %[ks]\n\t"
        "flh f0, 0(%[q0])\n\t"
        "flh f1, 0(%[q1])\n\t"
        "flh f2, 0(%[q2])\n\t"
        "flh f3, 0(%[q3])\n\t"
        "beqz %[pairs], QK4_PIPE_TAIL%=\n\t"
        ".align 4\n\t"
        "QK4_PIPE_LOOP%=:\n\t"
        "vle16.v v2, (%[k])\n\t"
        "add %[k], %[k], %[ks]\n\t"
        "flh f4, 2(%[q0])\n\t"
        "flh f5, 2(%[q1])\n\t"
        "flh f6, 2(%[q2])\n\t"
        "flh f7, 2(%[q3])\n\t"
        "vfwmacc.vf v8, f0, v1\n\t"
        "vfwmacc.vf v10, f1, v1\n\t"
        "vfwmacc.vf v12, f2, v1\n\t"
        "vfwmacc.vf v14, f3, v1\n\t"
        "vle16.v v1, (%[k])\n\t"
        "add %[k], %[k], %[ks]\n\t"
        "flh f0, 4(%[q0])\n\t"
        "flh f1, 4(%[q1])\n\t"
        "flh f2, 4(%[q2])\n\t"
        "flh f3, 4(%[q3])\n\t"
        "vfwmacc.vf v8, f4, v2\n\t"
        "vfwmacc.vf v10, f5, v2\n\t"
        "vfwmacc.vf v12, f6, v2\n\t"
        "vfwmacc.vf v14, f7, v2\n\t"
        "addi %[q0], %[q0], 4\n\t"
        "addi %[q1], %[q1], 4\n\t"
        "addi %[q2], %[q2], 4\n\t"
        "addi %[q3], %[q3], 4\n\t"
        "addi %[pairs], %[pairs], -1\n\t"
        "bnez %[pairs], QK4_PIPE_LOOP%=\n\t"
        "QK4_PIPE_TAIL%=:\n\t"
        "vle16.v v2, (%[k])\n\t"
        "flh f4, 2(%[q0])\n\t"
        "flh f5, 2(%[q1])\n\t"
        "flh f6, 2(%[q2])\n\t"
        "flh f7, 2(%[q3])\n\t"
        "vfwmacc.vf v8, f0, v1\n\t"
        "vfwmacc.vf v10, f1, v1\n\t"
        "vfwmacc.vf v12, f2, v1\n\t"
        "vfwmacc.vf v14, f3, v1\n\t"
        "vfwmacc.vf v8, f4, v2\n\t"
        "vfwmacc.vf v10, f5, v2\n\t"
        "vfwmacc.vf v12, f6, v2\n\t"
        "vfwmacc.vf v14, f7, v2\n\t"
        "vsetvli t0, %[count], e32, m2\n\t"
        "vfmul.vf v8, v8, %[scale]\n\t"
        "vse32.v v8, (%[out])\n\t"
        "add %[out], %[out], %[os]\n\t"
        "vfmul.vf v10, v10, %[scale]\n\t"
        "vse32.v v10, (%[out])\n\t"
        "add %[out], %[out], %[os]\n\t"
        "vfmul.vf v12, v12, %[scale]\n\t"
        "vse32.v v12, (%[out])\n\t"
        "add %[out], %[out], %[os]\n\t"
        "vfmul.vf v14, v14, %[scale]\n\t"
        "vse32.v v14, (%[out])\n\t"
        : [q0] "+&r"(q0), [q1] "+&r"(q1), [q2] "+&r"(q2), [q3] "+&r"(q3),
          [k] "+&r"(k), [out] "+&r"(out), [pairs] "+&r"(pairs)
        : [count] "r"(count), [ks] "r"(k_stride), [os] "r"(out_stride), [scale] "f"(scale)
        : "memory", "t0", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7",
          "v1", "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
    // clang-format on
}

// The decode PV path already rounds each probability to FP16. Convert a tile
// once with RVV, then reuse the same rounded values across all V segments.
static void fa_pack_decode_prob_f16(_Float16 * out, const float * prob,
                                     int64_t stride, int64_t count) {
    for (int64_t row = 0; row < 8; ++row) {
        for (int64_t i = 0; i < count;) {
            const size_t vl = __riscv_vsetvl_e32m4(count - i);
            const auto values = __riscv_vle32_v_f32m4(prob + row * stride + i, vl);
            __riscv_vse16_v_f16m2(out + row * stride + i,
                                  __riscv_vfncvt_f_f_w_f16m2(values, vl), vl);
            i += vl;
        }
    }
}

template <typename P>
static void fa_decode_pv4_prob(_Float16 * out, const P * prob, const char * v,
                                int64_t row_bytes, int64_t width, int64_t stride, int64_t count) {
    for (int64_t d = 0; d < width;) {
        const size_t vl = __riscv_vsetvl_e16m4(width - d);
        for (int64_t g = 0; g < 8; g += 4) {
            auto a0 = __riscv_vle16_v_f16m4(out + (g + 0) * width + d, vl);
            auto a1 = __riscv_vle16_v_f16m4(out + (g + 1) * width + d, vl);
            auto a2 = __riscv_vle16_v_f16m4(out + (g + 2) * width + d, vl);
            auto a3 = __riscv_vle16_v_f16m4(out + (g + 3) * width + d, vl);
            for (int64_t t = 0; t < count; ++t) {
                const auto vv = __riscv_vle16_v_f16m4(
                    reinterpret_cast<const _Float16 *>(v + t * row_bytes) + d, vl);
                a0 = __riscv_vfmacc_vf_f16m4(a0, (_Float16) prob[(g + 0) * stride + t], vv, vl);
                a1 = __riscv_vfmacc_vf_f16m4(a1, (_Float16) prob[(g + 1) * stride + t], vv, vl);
                a2 = __riscv_vfmacc_vf_f16m4(a2, (_Float16) prob[(g + 2) * stride + t], vv, vl);
                a3 = __riscv_vfmacc_vf_f16m4(a3, (_Float16) prob[(g + 3) * stride + t], vv, vl);
            }
            __riscv_vse16_v_f16m4(out + (g + 0) * width + d, a0, vl);
            __riscv_vse16_v_f16m4(out + (g + 1) * width + d, a1, vl);
            __riscv_vse16_v_f16m4(out + (g + 2) * width + d, a2, vl);
            __riscv_vse16_v_f16m4(out + (g + 3) * width + d, a3, vl);
        }
        d += vl;
    }
}

// Eight query heads reuse each V segment once. Two V registers preserve
// ascending token/FMA order while loading the next row before current FMAs.
template <typename P>
static __attribute__((noinline)) void fa_decode_pv8_pipeline(
        _Float16 * out, const P * prob, const char * v,
        int64_t row_bytes, int64_t width, int64_t stride, int64_t count) {
    GGML_ASSERT(count >= 2 && count % 2 == 0 && stride >= count);
    for (int64_t d = 0; d < width;) {
        const size_t vl = __riscv_vsetvl_e16m2(width - d);
        const P * p0 = prob + 0 * stride;
        const P * p1 = prob + 1 * stride;
        const P * p2 = prob + 2 * stride;
        const P * p3 = prob + 3 * stride;
        const P * p4 = prob + 4 * stride;
        const P * p5 = prob + 5 * stride;
        const P * p6 = prob + 6 * stride;
        const P * p7 = prob + 7 * stride;
        const char * vp = v + d * sizeof(_Float16);
        int64_t pairs = count / 2 - 1;
        __asm__ volatile(
            "vsetvli zero, %[vl], e16, m2\n\t"
            "mv t0, %[out]\n\t"
            "vle16.v v0, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v2, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v4, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v6, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v8, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v10, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v12, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vle16.v v14, (t0)\n\t"
            "vle16.v v16, (%[vp])\n\t"
            "add %[vp], %[vp], %[row_bytes]\n\t"
            ".if %[psize] == 4\n\t"
            "flw f0, 0(%[p0])\n\t"
            "fcvt.h.s f0, f0\n\t"
            "flw f1, 0(%[p1])\n\t"
            "fcvt.h.s f1, f1\n\t"
            "flw f2, 0(%[p2])\n\t"
            "fcvt.h.s f2, f2\n\t"
            "flw f3, 0(%[p3])\n\t"
            "fcvt.h.s f3, f3\n\t"
            "flw f4, 0(%[p4])\n\t"
            "fcvt.h.s f4, f4\n\t"
            "flw f5, 0(%[p5])\n\t"
            "fcvt.h.s f5, f5\n\t"
            "flw f6, 0(%[p6])\n\t"
            "fcvt.h.s f6, f6\n\t"
            "flw f7, 0(%[p7])\n\t"
            "fcvt.h.s f7, f7\n\t"
            ".else\n\t"
            "flh f0, 0(%[p0])\n\t"
            "flh f1, 0(%[p1])\n\t"
            "flh f2, 0(%[p2])\n\t"
            "flh f3, 0(%[p3])\n\t"
            "flh f4, 0(%[p4])\n\t"
            "flh f5, 0(%[p5])\n\t"
            "flh f6, 0(%[p6])\n\t"
            "flh f7, 0(%[p7])\n\t"
            ".endif\n\t"
            "beqz %[pairs], PV8_PIPE_TAIL%=\n\t"
            ".align 4\n\t"
            "PV8_PIPE_LOOP%=:\n\t"
            "vle16.v v18, (%[vp])\n\t"
            "add %[vp], %[vp], %[row_bytes]\n\t"
            ".if %[psize] == 4\n\t"
            "flw f8, 4(%[p0])\n\t"
            "fcvt.h.s f8, f8\n\t"
            "flw f9, 4(%[p1])\n\t"
            "fcvt.h.s f9, f9\n\t"
            "flw f10, 4(%[p2])\n\t"
            "fcvt.h.s f10, f10\n\t"
            "flw f11, 4(%[p3])\n\t"
            "fcvt.h.s f11, f11\n\t"
            "flw f12, 4(%[p4])\n\t"
            "fcvt.h.s f12, f12\n\t"
            "flw f13, 4(%[p5])\n\t"
            "fcvt.h.s f13, f13\n\t"
            "flw f14, 4(%[p6])\n\t"
            "fcvt.h.s f14, f14\n\t"
            "flw f15, 4(%[p7])\n\t"
            "fcvt.h.s f15, f15\n\t"
            ".else\n\t"
            "flh f8, 2(%[p0])\n\t"
            "flh f9, 2(%[p1])\n\t"
            "flh f10, 2(%[p2])\n\t"
            "flh f11, 2(%[p3])\n\t"
            "flh f12, 2(%[p4])\n\t"
            "flh f13, 2(%[p5])\n\t"
            "flh f14, 2(%[p6])\n\t"
            "flh f15, 2(%[p7])\n\t"
            ".endif\n\t"
            "vfmacc.vf v0, f0, v16\n\t"
            "vfmacc.vf v2, f1, v16\n\t"
            "vfmacc.vf v4, f2, v16\n\t"
            "vfmacc.vf v6, f3, v16\n\t"
            "vfmacc.vf v8, f4, v16\n\t"
            "vfmacc.vf v10, f5, v16\n\t"
            "vfmacc.vf v12, f6, v16\n\t"
            "vfmacc.vf v14, f7, v16\n\t"
            "vle16.v v16, (%[vp])\n\t"
            "add %[vp], %[vp], %[row_bytes]\n\t"
            ".if %[psize] == 4\n\t"
            "flw f0, 8(%[p0])\n\t"
            "fcvt.h.s f0, f0\n\t"
            "flw f1, 8(%[p1])\n\t"
            "fcvt.h.s f1, f1\n\t"
            "flw f2, 8(%[p2])\n\t"
            "fcvt.h.s f2, f2\n\t"
            "flw f3, 8(%[p3])\n\t"
            "fcvt.h.s f3, f3\n\t"
            "flw f4, 8(%[p4])\n\t"
            "fcvt.h.s f4, f4\n\t"
            "flw f5, 8(%[p5])\n\t"
            "fcvt.h.s f5, f5\n\t"
            "flw f6, 8(%[p6])\n\t"
            "fcvt.h.s f6, f6\n\t"
            "flw f7, 8(%[p7])\n\t"
            "fcvt.h.s f7, f7\n\t"
            ".else\n\t"
            "flh f0, 4(%[p0])\n\t"
            "flh f1, 4(%[p1])\n\t"
            "flh f2, 4(%[p2])\n\t"
            "flh f3, 4(%[p3])\n\t"
            "flh f4, 4(%[p4])\n\t"
            "flh f5, 4(%[p5])\n\t"
            "flh f6, 4(%[p6])\n\t"
            "flh f7, 4(%[p7])\n\t"
            ".endif\n\t"
            "vfmacc.vf v0, f8, v18\n\t"
            "vfmacc.vf v2, f9, v18\n\t"
            "vfmacc.vf v4, f10, v18\n\t"
            "vfmacc.vf v6, f11, v18\n\t"
            "vfmacc.vf v8, f12, v18\n\t"
            "vfmacc.vf v10, f13, v18\n\t"
            "vfmacc.vf v12, f14, v18\n\t"
            "vfmacc.vf v14, f15, v18\n\t"
            "addi %[p0], %[p0], %[pstep]\n\t"
            "addi %[p1], %[p1], %[pstep]\n\t"
            "addi %[p2], %[p2], %[pstep]\n\t"
            "addi %[p3], %[p3], %[pstep]\n\t"
            "addi %[p4], %[p4], %[pstep]\n\t"
            "addi %[p5], %[p5], %[pstep]\n\t"
            "addi %[p6], %[p6], %[pstep]\n\t"
            "addi %[p7], %[p7], %[pstep]\n\t"
            "addi %[pairs], %[pairs], -1\n\t"
            "bnez %[pairs], PV8_PIPE_LOOP%=\n\t"
            "PV8_PIPE_TAIL%=:\n\t"
            "vle16.v v18, (%[vp])\n\t"
            ".if %[psize] == 4\n\t"
            "flw f8, 4(%[p0])\n\t"
            "fcvt.h.s f8, f8\n\t"
            "flw f9, 4(%[p1])\n\t"
            "fcvt.h.s f9, f9\n\t"
            "flw f10, 4(%[p2])\n\t"
            "fcvt.h.s f10, f10\n\t"
            "flw f11, 4(%[p3])\n\t"
            "fcvt.h.s f11, f11\n\t"
            "flw f12, 4(%[p4])\n\t"
            "fcvt.h.s f12, f12\n\t"
            "flw f13, 4(%[p5])\n\t"
            "fcvt.h.s f13, f13\n\t"
            "flw f14, 4(%[p6])\n\t"
            "fcvt.h.s f14, f14\n\t"
            "flw f15, 4(%[p7])\n\t"
            "fcvt.h.s f15, f15\n\t"
            ".else\n\t"
            "flh f8, 2(%[p0])\n\t"
            "flh f9, 2(%[p1])\n\t"
            "flh f10, 2(%[p2])\n\t"
            "flh f11, 2(%[p3])\n\t"
            "flh f12, 2(%[p4])\n\t"
            "flh f13, 2(%[p5])\n\t"
            "flh f14, 2(%[p6])\n\t"
            "flh f15, 2(%[p7])\n\t"
            ".endif\n\t"
            "vfmacc.vf v0, f0, v16\n\t"
            "vfmacc.vf v2, f1, v16\n\t"
            "vfmacc.vf v4, f2, v16\n\t"
            "vfmacc.vf v6, f3, v16\n\t"
            "vfmacc.vf v8, f4, v16\n\t"
            "vfmacc.vf v10, f5, v16\n\t"
            "vfmacc.vf v12, f6, v16\n\t"
            "vfmacc.vf v14, f7, v16\n\t"
            "vfmacc.vf v0, f8, v18\n\t"
            "vfmacc.vf v2, f9, v18\n\t"
            "vfmacc.vf v4, f10, v18\n\t"
            "vfmacc.vf v6, f11, v18\n\t"
            "vfmacc.vf v8, f12, v18\n\t"
            "vfmacc.vf v10, f13, v18\n\t"
            "vfmacc.vf v12, f14, v18\n\t"
            "vfmacc.vf v14, f15, v18\n\t"
            "mv t0, %[out]\n\t"
            "vse16.v v0, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v2, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v4, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v6, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v8, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v10, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v12, (t0)\n\t"
            "add t0, t0, %[out_step]\n\t"
            "vse16.v v14, (t0)\n\t"
            : [p0] "+&r"(p0), [p1] "+&r"(p1), [p2] "+&r"(p2), [p3] "+&r"(p3), [p4] "+&r"(p4), [p5] "+&r"(p5), [p6] "+&r"(p6), [p7] "+&r"(p7), [vp] "+&r"(vp), [pairs] "+&r"(pairs)
            : [out] "r"(out + d), [out_step] "r"(width * sizeof(_Float16)),
              [vl] "r"(vl), [row_bytes] "r"(row_bytes),
              [psize] "i"(sizeof(P)), [pstep] "i"(2 * sizeof(P))
            : "memory", "t0", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19");
        d += vl;
    }
}

template <size_t QLEN>
static void flash_attn_ext_f16_one_chunk_inner_vlen1024_vf16_mrow(float **            pq,
                                                                  const char *        k_data_row,
                                                                  const char *        v_data_row,
                                                                  const ggml_fp16_t * mp,
                                                                  float **            sinks,
                                                                  float **            dst,
                                                                  float               scale,
                                                                  float               logit_softcap,
                                                                  float               slope,
                                                                  int64_t             nek1,
                                                                  int64_t             nbk1,
                                                                  int64_t             nbv1,
                                                                  int64_t             DV,
                                                                  int64_t             DK,
                                                                  void *              tcm_buffer,
                                                                  size_t              tcm_buffer_size,
                                                                  float **            partial         = nullptr,
                                                                  int64_t             n_mask_rows     = 1,
                                                                  size_t              mask_row_stride = 0,
                                                                  spacemit_fa_decode_kernel kernel = spacemit_fa_decode_kernel::generic,
                                                                  const fa_decode_ops * ops = nullptr) {
    // QLEN rows share K/V; groups of 4 rows are computed from the packed K/V tile in TCM.
    // Rows may come from n_mask_rows query tokens (QLEN / n_mask_rows consecutive rows per token), each with
    // its own mask row at mp + m * mask_row_stride bytes; a KV position is packed if any token can see it.
    // With partial != nullptr row i writes {M, S, unnormalized VKQ[DV]} to partial[i] (for a later split-KV
    // reduction) instead of the normalized output to dst[i].
    static_assert(QLEN == 2 || QLEN == 4 || QLEN == 8 || QLEN == 16 || QLEN == 24 || QLEN == 32,
                  "unsupported QLEN");
    GGML_ASSERT(n_mask_rows >= 1 && QLEN % n_mask_rows == 0 && n_mask_rows <= 16);
    const int64_t rows_per_mask = QLEN / n_mask_rows;
    auto          mask_at       = [&](int64_t m, int64_t ic) -> float {
        return mp ? slope * ((const _Float16 *) ((const char *) mp + m * mask_row_stride))[ic] : 0.0f;
    };
    GGML_ASSERT(flash_attn_ext_supported_shape_vlen1024_vf16(DK, DV));
    float S[QLEN];  // sum
    float M[QLEN];  // maximum KQ value
    for (size_t i = 0; i < QLEN; ++i) {
        S[i] = 0.0f;
        M[i] = -INFINITY;
    }

    // rows longer than vlmax(e16m2) = 128 are processed in segments
    const int64_t seg = (int64_t) __riscv_vsetvlmax_e16m2();

    _Float16 *   kq16_buffer          = (_Float16 *) tcm_buffer;
    _Float16 *   qv_buffer            = kq16_buffer + QLEN * DV;
    const size_t qkv_temp_buffer_size = (QLEN * DV + QLEN * DK) * sizeof(_Float16);
    char *       kv_tile_buffer       = (char *) (qv_buffer + QLEN * DK);

    for (size_t i = 0; i < QLEN; ++i) {
        rvv_fill_f16(kq16_buffer + i * DV, 0.0f, DV);
        for (int64_t d0 = 0; d0 < DK; d0 += seg) {
            const size_t vl = __riscv_vsetvl_e16m2(DK - d0);
            __riscv_vse16_v_f16m2(qv_buffer + i * DK + d0,
                                  __riscv_vfncvt_f_f_w_f16m2(__riscv_vle32_v_f32m4(pq[i] + d0, vl), vl), vl);
        }
    }

    const uintptr_t scratch_addr = reinterpret_cast<uintptr_t>(kv_tile_buffer);
    const size_t    scratch_size = tcm_buffer_size > qkv_temp_buffer_size ? tcm_buffer_size - qkv_temp_buffer_size : 0;
    const uintptr_t kq_tile_addr = align_up(scratch_addr, alignof(float));
    const size_t    scratch_prefix = kq_tile_addr - scratch_addr;
    const size_t    packed_tile_size =
        QLEN * sizeof(float) + DK * sizeof(_Float16) + DV * sizeof(_Float16) + n_mask_rows * sizeof(float);
    const int64_t max_ic_tile_step = ((int64_t) __riscv_vsetvlmax_e16m1()) & ~((int64_t) 7);
    const int64_t max_fit_by_tcm =
        scratch_size > scratch_prefix ? (int64_t) ((scratch_size - scratch_prefix) / packed_tile_size) : 0;
    const int64_t ic_tile_step = std::min(max_ic_tile_step, max_fit_by_tcm) & ~((int64_t) 7);

    const uintptr_t k_tile_addr  = kq_tile_addr + QLEN * ic_tile_step * sizeof(float);
    const uintptr_t v_tile_addr  = k_tile_addr + DK * ic_tile_step * sizeof(_Float16);
    const uintptr_t mv_tile_addr = v_tile_addr + ic_tile_step * DV * sizeof(_Float16);
    const uintptr_t q_m8_addr = align_up(mv_tile_addr + n_mask_rows * ic_tile_step * sizeof(float), 128);
    bool decode_m8 = false;
    char * k_stage = nullptr;
    size_t k_stage_bytes = 0;
    if constexpr (QLEN == 8) {
        const uintptr_t scratch_end = reinterpret_cast<uintptr_t>(tcm_buffer) + tcm_buffer_size;
        decode_m8 = ops && kernel != spacemit_fa_decode_kernel::generic &&
                    partial && n_mask_rows == 1 && DK == DV && (DK == 256 || DK == 512) &&
                    ic_tile_step == 64 && q_m8_addr <= scratch_end &&
                    8 * DK * sizeof(_Float16) <= scratch_end - q_m8_addr;
        if (decode_m8) {
            ops->pack_f16_k8(reinterpret_cast<_Float16 *>(q_m8_addr), (const char *) qv_buffer,
                             DK * sizeof(_Float16), 8, DK, 8);
            const uintptr_t stage_addr = align_up(q_m8_addr + 8 * DK * sizeof(_Float16), 128);
            const size_t row_bytes = DK * sizeof(_Float16);
            // Preserve the physical span, including interleaved KV heads.
            if (stage_addr <= scratch_end && scratch_end - stage_addr >= row_bytes &&
                nbk1 >= row_bytes && nbk1 <= (scratch_end - stage_addr - row_bytes) / (ic_tile_step - 1)) {
                k_stage = reinterpret_cast<char *>(stage_addr);
                k_stage_bytes = (ic_tile_step - 1) * nbk1 + row_bytes;
            }
        }
    }

    if (ic_tile_step >= 8) {
        float *    kq_tile_buffer = reinterpret_cast<float *>(kq_tile_addr);
        _Float16 * k_tile_pack    = reinterpret_cast<_Float16 *>(k_tile_addr);
        _Float16 * v_tile_pack    = reinterpret_cast<_Float16 *>(v_tile_addr);
        float *    mv_tile_pack   = reinterpret_cast<float *>(mv_tile_addr);

        const int64_t k_tile_byte_stride = ic_tile_step * (int64_t) sizeof(_Float16);

        int64_t ic_step = 0;
        for (int64_t ic = 0; ic < nek1; ++ic) {
            // No pending tile needs flushing when all preceding rows were masked.
            if constexpr (QLEN == 8) {
                if (partial && n_mask_rows == 1 && ic_step == 0 && mask_at(0, ic) == -INFINITY) {
                    continue;
                }
            }
            const char * direct_v = nullptr;
            bool packed_tile = false;
            if constexpr (QLEN == 4) {
                const bool d128 = DK == 128 && DV == 128 && ic_tile_step == 64;
                if (partial && n_mask_rows == 1 && (d128 || (DK == 256 && DV == 256)) &&
                    ic_step == 0 && nek1 - ic >= ic_tile_step) {
                    bool all_visible = true;
                    if (d128) {
                        if (mp) {
                            const vuint16m1_t mask = __riscv_vle16_v_u16m1(mp + ic, ic_tile_step);
                            all_visible = __riscv_vfirst_m_b16(__riscv_vmsne_vx_u16m1_b16(mask, 0, ic_tile_step), ic_tile_step) < 0;
                        }
                        if (all_visible) {
                            rvv_zero_f32(mv_tile_pack, ic_tile_step);
                        }
                    } else {
                        for (int64_t tk = 0; tk < ic_tile_step; ++tk) {
                            mv_tile_pack[tk] = mask_at(0, ic + tk);
                            all_visible &= mv_tile_pack[tk] != -INFINITY;
                        }
                    }
                    if (all_visible) {
                        // Eight-row segmented stores avoid channel-strided scatters into TCM.
                        rvv_transposed_s16_mn_to_nm((int8_t *) k_tile_pack, k_tile_byte_stride,
                                                   (int8_t *) k_data_row + ic * nbk1, nbk1, ic_tile_step, DK);
                        // This single PV group consumes each visible V row once.
                        direct_v = v_data_row + ic * nbv1;
                        ic += ic_tile_step - 1;
                        ic_step = ic_tile_step;
                        packed_tile = true;
                    }
                }
            }

            // Pack full visible K tiles; masked and partial tiles retain the per-row path.
            if constexpr (QLEN == 8) {
                if (partial && n_mask_rows == 1 &&
                    DK == DV && (DK == 256 || DK == 512) && ic_step == 0 &&
                    ic + ic_tile_step <= nek1) {
                    bool all_visible = true;
                    for (int64_t tk = 0; tk < ic_tile_step; ++tk) {
                        mv_tile_pack[tk] = mask_at(0, ic + tk);
                        if (mv_tile_pack[tk] == -INFINITY) {
                            all_visible = false;
                            break;
                        }
                    }
                    if (all_visible) {
                        if (decode_m8) {
                            const char * tile_src = k_data_row + ic * nbk1;
                            if (k_stage) {
                                memcpy(k_stage, tile_src, k_stage_bytes);
                                tile_src = k_stage;
                            }
                            ops->pack_f16_k8(k_tile_pack, tile_src, nbk1, ic_tile_step, DK, 32);
                        } else {
                            rvv_transposed_s16_mn_to_nm((int8_t *) k_tile_pack, k_tile_byte_stride,
                                                       (int8_t *) k_data_row + ic * nbk1, nbk1, ic_tile_step, DK);
                        }
                        if (kernel != spacemit_fa_decode_kernel::generic) {
                            // Full visible tiles already have consecutive KV
                            // positions; PV can read the original physical rows.
                            direct_v = v_data_row + ic * nbv1;
                        } else if (nbv1 == DV * (int64_t) sizeof(_Float16)) {
                            memcpy(v_tile_pack, v_data_row + ic * nbv1,
                                   ic_tile_step * DV * sizeof(_Float16));
                        } else {
                            for (int64_t tk = 0; tk < ic_tile_step; ++tk) {
                                memcpy(v_tile_pack + tk * DV, v_data_row + (ic + tk) * nbv1,
                                       DV * sizeof(_Float16));
                            }
                        }
                        ic += ic_tile_step - 1;
                        ic_step = ic_tile_step;
                        packed_tile = true;
                    }
                }
            }

            float mvs[16];
            bool  visible = false;
            for (int64_t m = 0; !packed_tile && m < n_mask_rows; ++m) {
                mvs[m] = mask_at(m, ic);
                visible |= mvs[m] != -INFINITY;
            }

            if (visible) {
                const _Float16 * k_data = (const _Float16 *) (k_data_row + ic * nbk1);
                const _Float16 * v_data = (const _Float16 *) (v_data_row + ic * nbv1);

                if (__riscv_vlenb() == 128 && QLEN == 8 && DK == 256 && DV == 256 && ic_tile_step == 64) {
                    const auto key = __riscv_vle16_v_f16m4(k_data, 256);
                    const auto val = __riscv_vle16_v_f16m4(v_data, 256);
                    __riscv_vsse16_v_f16m4(k_tile_pack + ic_step, k_tile_byte_stride, key, 256);
                    __riscv_vse16_v_f16m4(v_tile_pack + ic_step * DV, val, 256);
                } else {
                    for (int64_t d0 = 0; d0 < DK; d0 += seg) {
                        const size_t       vl       = __riscv_vsetvl_e16m2(DK - d0);
                        const vfloat16m2_t k_data_v = __riscv_vle16_v_f16m2(k_data + d0, vl);
                        __riscv_vsse16_v_f16m2(k_tile_pack + d0 * ic_tile_step + ic_step, k_tile_byte_stride, k_data_v,
                                               vl);
                    }
                    for (int64_t d0 = 0; d0 < DV; d0 += seg) {
                        const size_t       vl       = __riscv_vsetvl_e16m2(DV - d0);
                        const vfloat16m2_t v_data_v = __riscv_vle16_v_f16m2(v_data + d0, vl);
                        __riscv_vse16_v_f16m2(v_tile_pack + ic_step * DV + d0, v_data_v, vl);
                    }
                }
                for (int64_t m = 0; m < n_mask_rows; ++m) {
                    mv_tile_pack[m * ic_tile_step + ic_step] = mvs[m];
                }
                ic_step++;
            }

            if (ic_step > 0 && (ic_step == ic_tile_step || ic == (nek1 - 1))) {
                const size_t qk_vl = __riscv_vsetvl_e16m1(ic_step);
                bool qk8 = false;
                if (decode_m8 && packed_tile) {
                    for (int64_t tk = 0; tk < ic_step; tk += 32) {
                        ops->qk_m8n32(
                            DK, k_tile_pack + tk * DK, reinterpret_cast<const _Float16 *>(q_m8_addr),
                            kq_tile_buffer + tk, ic_tile_step);
                    }
                    for (size_t row = 0; row < QLEN; ++row) {
                        rvv_scale_f32(kq_tile_buffer + row * ic_tile_step, scale, ic_step);
                    }
                    qk8 = true;
                }
                if constexpr (QLEN == 8) {
                    if (!qk8 && kernel != spacemit_fa_decode_kernel::generic && partial && n_mask_rows == 1 &&
                        (DK == 256 || DK == 512) && ic_step <= 64) {
                        for (size_t g = 0; g < QLEN; g += 4) {
                            fa_decode_qk4_pipeline(kq_tile_buffer + g * ic_tile_step, qv_buffer + g * DK,
                                                  k_tile_pack, DK, ic_tile_step, ic_step, scale);
                        }
                        qk8 = true;
                    }
                }
                for (size_t g = 0; !qk8 && g < QLEN; g += 4) {
                    if constexpr (QLEN >= 4) {
                        const _Float16 * q0 = qv_buffer + (g + 0) * DK;
                        const _Float16 * q1 = qv_buffer + (g + 1) * DK;
                        const _Float16 * q2 = qv_buffer + (g + 2) * DK;
                        const _Float16 * q3 = qv_buffer + (g + 3) * DK;

                        vfloat32m2_t qk_acc0 = __riscv_vfmv_v_f_f32m2(0.0f, qk_vl);
                        vfloat32m2_t qk_acc1 = __riscv_vfmv_v_f_f32m2(0.0f, qk_vl);
                        vfloat32m2_t qk_acc2 = __riscv_vfmv_v_f_f32m2(0.0f, qk_vl);
                        vfloat32m2_t qk_acc3 = __riscv_vfmv_v_f_f32m2(0.0f, qk_vl);

                        for (int64_t d = 0; d < DK; ++d) {
                            const vfloat16m1_t k_vec = __riscv_vle16_v_f16m1(k_tile_pack + d * ic_tile_step, qk_vl);
                            qk_acc0 = __riscv_vfwmacc_vf_f32m2(qk_acc0, q0[d], k_vec, qk_vl);
                            qk_acc1 = __riscv_vfwmacc_vf_f32m2(qk_acc1, q1[d], k_vec, qk_vl);
                            qk_acc2 = __riscv_vfwmacc_vf_f32m2(qk_acc2, q2[d], k_vec, qk_vl);
                            qk_acc3 = __riscv_vfwmacc_vf_f32m2(qk_acc3, q3[d], k_vec, qk_vl);
                        }

                        qk_acc0 = __riscv_vfmul_vf_f32m2(qk_acc0, scale, qk_vl);
                        qk_acc1 = __riscv_vfmul_vf_f32m2(qk_acc1, scale, qk_vl);
                        qk_acc2 = __riscv_vfmul_vf_f32m2(qk_acc2, scale, qk_vl);
                        qk_acc3 = __riscv_vfmul_vf_f32m2(qk_acc3, scale, qk_vl);

                        __riscv_vse32_v_f32m2(kq_tile_buffer + (g + 0) * ic_tile_step, qk_acc0, qk_vl);
                        __riscv_vse32_v_f32m2(kq_tile_buffer + (g + 1) * ic_tile_step, qk_acc1, qk_vl);
                        __riscv_vse32_v_f32m2(kq_tile_buffer + (g + 2) * ic_tile_step, qk_acc2, qk_vl);
                        __riscv_vse32_v_f32m2(kq_tile_buffer + (g + 3) * ic_tile_step, qk_acc3, qk_vl);
                    } else {
                        vfloat32m2_t qk_acc0 = __riscv_vfmv_v_f_f32m2(0.0f, qk_vl);
                        vfloat32m2_t qk_acc1 = __riscv_vfmv_v_f_f32m2(0.0f, qk_vl);

                        for (int64_t d = 0; d < DK; ++d) {
                            const vfloat16m1_t k_vec = __riscv_vle16_v_f16m1(k_tile_pack + d * ic_tile_step, qk_vl);
                            qk_acc0 = __riscv_vfwmacc_vf_f32m2(qk_acc0, qv_buffer[0 * DK + d], k_vec, qk_vl);
                            qk_acc1 = __riscv_vfwmacc_vf_f32m2(qk_acc1, qv_buffer[1 * DK + d], k_vec, qk_vl);
                        }

                        qk_acc0 = __riscv_vfmul_vf_f32m2(qk_acc0, scale, qk_vl);
                        qk_acc1 = __riscv_vfmul_vf_f32m2(qk_acc1, scale, qk_vl);

                        __riscv_vse32_v_f32m2(kq_tile_buffer + 0 * ic_tile_step, qk_acc0, qk_vl);
                        __riscv_vse32_v_f32m2(kq_tile_buffer + 1 * ic_tile_step, qk_acc1, qk_vl);
                    }
                }

                for (size_t i = 0; i < QLEN; ++i) {
                    float *     row_ptr = kq_tile_buffer + i * ic_tile_step;
                    const float tile_max = rvv_softcap_add_max_inplace_f32(
                        row_ptr, mv_tile_pack + (i / rows_per_mask) * ic_tile_step, ic_step, logit_softcap);

                    if (tile_max == -INFINITY) {
                        rvv_zero_f32(row_ptr, ic_step);
                        continue;
                    }
                    const float Mold = M[i];

                    if (tile_max > Mold) {
                        const float ms = expf(Mold - tile_max);
                        M[i]           = tile_max;
                        S[i] *= ms;
                        rvv_scale_f16(kq16_buffer + i * DV, ms, DV);
                    }

                    S[i] += rvv_softmax_exp_inplace_f32(row_ptr, ic_step, M[i]);
                }

                const char * pv_data = direct_v ? direct_v : reinterpret_cast<const char *>(v_tile_pack);
                const int64_t pv_row_bytes = direct_v ? nbv1 : DV * sizeof(_Float16);
                bool pv_m4 = false;
                if constexpr (QLEN == 8) {
                    if (kernel != spacemit_fa_decode_kernel::generic && partial && n_mask_rows == 1 && DK == DV &&
                        (DK == 256 || DK == 512) && ic_tile_step <= 64) {
                        // QK is complete and this K scratch is unused until the
                        // next tile.
                        auto * p16 = k_tile_pack;
                        fa_pack_decode_prob_f16(p16, kq_tile_buffer, ic_tile_step, ic_step);
                        if (kernel == spacemit_fa_decode_kernel::packed_pv8 && ic_tile_step == 64 && ic_step == 64) {
                            fa_decode_pv8_pipeline(kq16_buffer, p16, pv_data, pv_row_bytes, DV, ic_tile_step, ic_step);
                        } else {
                            fa_decode_pv4_prob(kq16_buffer, p16, pv_data, pv_row_bytes, DV, ic_tile_step, ic_step);
                        }
                        pv_m4 = true;
                    }
                }

                if constexpr (QLEN == 4) {
                    if (partial && n_mask_rows == 1 && DK == 256 && DV == 256) {
                        const size_t vl = __riscv_vsetvl_e16m4(DV);
                        vfloat16m4_t pv_acc0 = __riscv_vle16_v_f16m4(kq16_buffer + 0 * DV, vl);
                        vfloat16m4_t pv_acc1 = __riscv_vle16_v_f16m4(kq16_buffer + 1 * DV, vl);
                        vfloat16m4_t pv_acc2 = __riscv_vle16_v_f16m4(kq16_buffer + 2 * DV, vl);
                        vfloat16m4_t pv_acc3 = __riscv_vle16_v_f16m4(kq16_buffer + 3 * DV, vl);
                        const float * p0 = kq_tile_buffer + 0 * ic_tile_step;
                        const float * p1 = kq_tile_buffer + 1 * ic_tile_step;
                        const float * p2 = kq_tile_buffer + 2 * ic_tile_step;
                        const float * p3 = kq_tile_buffer + 3 * ic_tile_step;

                        for (int64_t tk = 0; tk < ic_step; ++tk) {
                            const _Float16 * vrow = direct_v ? (const _Float16 *) (direct_v + tk * nbv1) :
                                                               v_tile_pack + tk * DV;
                            const vfloat16m4_t v16 = __riscv_vle16_v_f16m4(vrow, vl);
                            pv_acc0 = __riscv_vfmacc_vf_f16m4(pv_acc0, (_Float16) p0[tk], v16, vl);
                            pv_acc1 = __riscv_vfmacc_vf_f16m4(pv_acc1, (_Float16) p1[tk], v16, vl);
                            pv_acc2 = __riscv_vfmacc_vf_f16m4(pv_acc2, (_Float16) p2[tk], v16, vl);
                            pv_acc3 = __riscv_vfmacc_vf_f16m4(pv_acc3, (_Float16) p3[tk], v16, vl);
                        }

                        __riscv_vse16_v_f16m4(kq16_buffer + 0 * DV, pv_acc0, vl);
                        __riscv_vse16_v_f16m4(kq16_buffer + 1 * DV, pv_acc1, vl);
                        __riscv_vse16_v_f16m4(kq16_buffer + 2 * DV, pv_acc2, vl);
                        __riscv_vse16_v_f16m4(kq16_buffer + 3 * DV, pv_acc3, vl);
                        pv_m4 = true;
                    }
                }

                if constexpr (QLEN == 8) {
                    if (!pv_m4 && partial && n_mask_rows == 1 &&
                        DK == DV && (DK == 256 || DK == 512)) {
                        // Four m4 accumulators plus one m4 V row fit in registers.
                        // Each output element retains the original token/FMA order.
                        for (int64_t d0 = 0; d0 < DV;) {
                            const size_t vl = __riscv_vsetvl_e16m4(DV - d0);
                            for (size_t g = 0; g < QLEN; g += 4) {
                                _Float16 * o0 = kq16_buffer + (g + 0) * DV + d0;
                                _Float16 * o1 = kq16_buffer + (g + 1) * DV + d0;
                                _Float16 * o2 = kq16_buffer + (g + 2) * DV + d0;
                                _Float16 * o3 = kq16_buffer + (g + 3) * DV + d0;
                                const float * p0 = kq_tile_buffer + (g + 0) * ic_tile_step;
                                const float * p1 = kq_tile_buffer + (g + 1) * ic_tile_step;
                                const float * p2 = kq_tile_buffer + (g + 2) * ic_tile_step;
                                const float * p3 = kq_tile_buffer + (g + 3) * ic_tile_step;
                                vfloat16m4_t a0 = __riscv_vle16_v_f16m4(o0, vl);
                                vfloat16m4_t a1 = __riscv_vle16_v_f16m4(o1, vl);
                                vfloat16m4_t a2 = __riscv_vle16_v_f16m4(o2, vl);
                                vfloat16m4_t a3 = __riscv_vle16_v_f16m4(o3, vl);
                                for (int64_t tk = 0; tk < ic_step; ++tk) {
                                    const vfloat16m4_t vv = __riscv_vle16_v_f16m4(reinterpret_cast<const _Float16 *>(pv_data + tk * pv_row_bytes) + d0, vl);
                                    a0 = __riscv_vfmacc_vf_f16m4(a0, (_Float16) p0[tk], vv, vl);
                                    a1 = __riscv_vfmacc_vf_f16m4(a1, (_Float16) p1[tk], vv, vl);
                                    a2 = __riscv_vfmacc_vf_f16m4(a2, (_Float16) p2[tk], vv, vl);
                                    a3 = __riscv_vfmacc_vf_f16m4(a3, (_Float16) p3[tk], vv, vl);
                                }
                                __riscv_vse16_v_f16m4(o0, a0, vl);
                                __riscv_vse16_v_f16m4(o1, a1, vl);
                                __riscv_vse16_v_f16m4(o2, a2, vl);
                                __riscv_vse16_v_f16m4(o3, a3, vl);
                            }
                            d0 += vl;
                        }
                        pv_m4 = true;
                    }
                }

                for (int64_t d0 = 0; !pv_m4 && d0 < DV; d0 += seg) {
                    const size_t vl = __riscv_vsetvl_e16m2(DV - d0);
                    for (size_t g = 0; g < QLEN; g += 4) {
                        if constexpr (QLEN >= 4) {
                            _Float16 *    o0 = kq16_buffer + (g + 0) * DV + d0;
                            _Float16 *    o1 = kq16_buffer + (g + 1) * DV + d0;
                            _Float16 *    o2 = kq16_buffer + (g + 2) * DV + d0;
                            _Float16 *    o3 = kq16_buffer + (g + 3) * DV + d0;
                            const float * p0 = kq_tile_buffer + (g + 0) * ic_tile_step;
                            const float * p1 = kq_tile_buffer + (g + 1) * ic_tile_step;
                            const float * p2 = kq_tile_buffer + (g + 2) * ic_tile_step;
                            const float * p3 = kq_tile_buffer + (g + 3) * ic_tile_step;

                            vfloat16m2_t pv_acc0 = __riscv_vle16_v_f16m2(o0, vl);
                            vfloat16m2_t pv_acc1 = __riscv_vle16_v_f16m2(o1, vl);
                            vfloat16m2_t pv_acc2 = __riscv_vle16_v_f16m2(o2, vl);
                            vfloat16m2_t pv_acc3 = __riscv_vle16_v_f16m2(o3, vl);

                            for (int64_t tk = 0; tk < ic_step; ++tk) {
                                const vfloat16m2_t v16 = __riscv_vle16_v_f16m2(reinterpret_cast<const _Float16 *>(pv_data + tk * pv_row_bytes) + d0, vl);
                                pv_acc0 = __riscv_vfmacc_vf_f16m2(pv_acc0, (_Float16) p0[tk], v16, vl);
                                pv_acc1 = __riscv_vfmacc_vf_f16m2(pv_acc1, (_Float16) p1[tk], v16, vl);
                                pv_acc2 = __riscv_vfmacc_vf_f16m2(pv_acc2, (_Float16) p2[tk], v16, vl);
                                pv_acc3 = __riscv_vfmacc_vf_f16m2(pv_acc3, (_Float16) p3[tk], v16, vl);
                            }

                            __riscv_vse16_v_f16m2(o0, pv_acc0, vl);
                            __riscv_vse16_v_f16m2(o1, pv_acc1, vl);
                            __riscv_vse16_v_f16m2(o2, pv_acc2, vl);
                            __riscv_vse16_v_f16m2(o3, pv_acc3, vl);
                        } else {
                            vfloat16m2_t pv_acc0 = __riscv_vle16_v_f16m2(kq16_buffer + 0 * DV + d0, vl);
                            vfloat16m2_t pv_acc1 = __riscv_vle16_v_f16m2(kq16_buffer + 1 * DV + d0, vl);

                            for (int64_t tk = 0; tk < ic_step; ++tk) {
                                const vfloat16m2_t v16 = __riscv_vle16_v_f16m2(reinterpret_cast<const _Float16 *>(pv_data + tk * pv_row_bytes) + d0, vl);
                                pv_acc0 = __riscv_vfmacc_vf_f16m2(
                                    pv_acc0, (_Float16) kq_tile_buffer[0 * ic_tile_step + tk], v16, vl);
                                pv_acc1 = __riscv_vfmacc_vf_f16m2(
                                    pv_acc1, (_Float16) kq_tile_buffer[1 * ic_tile_step + tk], v16, vl);
                            }

                            __riscv_vse16_v_f16m2(kq16_buffer + 0 * DV + d0, pv_acc0, vl);
                            __riscv_vse16_v_f16m2(kq16_buffer + 1 * DV + d0, pv_acc1, vl);
                        }
                    }
                }

                ic_step = 0;
            }
        }
    } else {
        for (int64_t ic = 0; ic < nek1; ++ic) {
            const _Float16 * k_data = (const _Float16 *) (k_data_row + ic * nbk1);
            const _Float16 * v_data = (const _Float16 *) (v_data_row + ic * nbv1);

            for (size_t i = 0; i < QLEN; ++i) {
                const float mv = mask_at(i / rows_per_mask, ic);
                if (mv == -INFINITY) {
                    continue;
                }
                float s = rvv_dot_f16_f32(k_data, qv_buffer + i * DK, DK) * scale;
                if (logit_softcap != 0.0f) {
                    s = logit_softcap * tanhf(s);
                }
                s += mv;

                const float Mold = M[i];

                float ms = 1.0f;  // upon new higher max val, scale VKQ and KQ sum with this value
                float vs = 1.0f;  // post-softmax KQ value, expf(s - M)

                if (s > M[i]) {
                    // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                    M[i] = s;
                    ms   = expf(Mold - M[i]);
                } else {
                    // no new maximum, ms == 1.0f, vs != 1.0f
                    vs = expf(s - M[i]);
                }
                rvv_scale_mad_f16(kq16_buffer + i * DV, ms, vs, v_data, DV);
                S[i] = S[i] * ms + vs;  // scale and increment sum with partial sum
            }
        }
    }

    for (size_t i = 0; i < QLEN; ++i) {
        if (partial) {
            float * pr = partial[i];
            pr[0]      = M[i];
            pr[1]      = S[i];
            for (int64_t d0 = 0; d0 < DV; d0 += seg) {
                const size_t vl = __riscv_vsetvl_e16m2(DV - d0);
                __riscv_vse32_v_f32m4(pr + 2 + d0,
                                      __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(kq16_buffer + i * DV + d0, vl), vl),
                                      vl);
            }
        } else {
            flash_attn_ext_finalize_row_f16(dst[i], kq16_buffer + i * DV, DV, S[i], M[i], sinks[i]);
        }
    }
}

static void flash_attn_ext_f16_one_chunk_inner_vlen1024_vf16_m1(const float *       pq,
                                                                const char *        k_data_row,
                                                                const char *        v_data_row,
                                                                const ggml_fp16_t * mp,
                                                                const float *       sinks,
                                                                float *             dst,
                                                                float               scale,
                                                                float               logit_softcap,
                                                                float               slope,
                                                                int64_t             nek1,
                                                                int64_t             nbk1,
                                                                int64_t             nbv1,
                                                                int64_t             DV,
                                                                int64_t             DK) {
    GGML_ASSERT(flash_attn_ext_supported_shape_vlen1024_vf16(DK, DV));

    float S = 0.0f;       // sum
    float M = -INFINITY;  // maximum KQ value

    _Float16 VKQ16[FA_VLEN1024_MAX_D];
    _Float16 Q16[FA_VLEN1024_MAX_D];

    const int64_t seg = (int64_t) __riscv_vsetvlmax_e16m2();
    rvv_fill_f16(VKQ16, 0.0f, DV);
    for (int64_t d0 = 0; d0 < DK; d0 += seg) {
        const size_t vl = __riscv_vsetvl_e16m2(DK - d0);
        __riscv_vse16_v_f16m2(Q16 + d0, __riscv_vfncvt_f_f_w_f16m2(__riscv_vle32_v_f32m4(pq + d0, vl), vl), vl);
    }

    for (int64_t ic = 0; ic < nek1; ++ic) {
        const float mv = mp ? slope * ((_Float16 *) mp)[ic] : 0.0f;
        if (mv == -INFINITY) {
            continue;
        }

        const _Float16 * k_data = (const _Float16 *) (k_data_row + ic * nbk1);

        float s = rvv_dot_f16_f32(k_data, Q16, DK);

        s = s * scale;  // scale KQ value

        if (logit_softcap != 0.0f) {
            s = logit_softcap * tanhf(s);
        }

        s += mv;  // apply mask

        const float Mold = M;

        float ms = 1.0f;  // upon new higher max val, scale VKQ and KQ sum with this value
        float vs = 1.0f;  // post-softmax KQ value, expf(s - M)

        if (s > M) {
            // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
            M  = s;
            ms = expf(Mold - M);
        } else {
            // no new maximum, ms == 1.0f, vs != 1.0f
            vs = expf(s - M);
        }

        // V = V*expf(Mold - M) + vs*v
        rvv_scale_mad_f16(VKQ16, ms, vs, (const _Float16 *) (v_data_row + ic * nbv1), DV);

        S = S * ms + vs;  // scale and increment sum with partial sum
    }

    flash_attn_ext_finalize_row_f16(dst, VKQ16, DV, S, M, sinks);
}

}  // namespace

void memcpy1d(void * dst, const void * src, int64_t size) {
    size_t byte_size_all = size;
    size_t vlen          = __riscv_vlenb() * 8;
    if (vlen == 256) {
        // 1024 bytes
        __asm__ volatile(
            //
            "srli           t0, %[size], 10             \n\t"
            "blez           t0, memcpy_tail%=           \n\t"
            "vsetvli        t1, x0, e8, m8, tu, mu      \n\t"
            "memcpy_main_loop%=:                        \n\t"
            "addi           t0, t0, -1                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "addi           %[s], %[s], 256             \n\t"
            "vle8.v         v8, (%[s])                  \n\t"
            "addi           %[s], %[s], 256             \n\t"
            "vle8.v         v16, (%[s])                 \n\t"
            "addi           %[s], %[s], 256             \n\t"
            "vle8.v         v24, (%[s])                 \n\t"
            "addi           %[s], %[s], 256             \n\t"
            //
            "vse8.v         v0, (%[d])                  \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v8, (%[d])                  \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v16, (%[d])                 \n\t"
            "addi           %[d], %[d], 256             \n\t"
            "vse8.v         v24, (%[d])                 \n\t"
            "addi           %[d], %[d], 256             \n\t"
            //
            "bnez           t0, memcpy_main_loop%=      \n\t"
            "memcpy_tail%=:                             \n\t"
            "andi           t1, %[size], 1023           \n\t"
            "blez           t1, out%=                   \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t0              \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            "out%=:                                     \n\t"
            : [s] "+r"(src), [d] "+r"(dst)
            : [size] "r"(byte_size_all)
            : "cc", "t0", "t1");
    } else if (vlen == 1024) {
        // 2048 bytes
        __asm__ volatile(
            //
            "srli           t0, %[size], 11             \n\t"
            "blez           t0, memcpy_tail%=           \n\t"
            "vsetvli        t1, x0, e8, m8, tu, mu      \n\t"
            "addi           t2, %[s], 1024              \n\t"
            "addi           t3, %[d], 1024              \n\t"
            "li             t5, 2048                    \n\t"
            "memcpy_main_loop%=:                        \n\t"
            "addi           t0, t0, -1                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t5              \n\t"
            "vle8.v         v8, (t2)                    \n\t"
            "add            t2, t2, t5                  \n\t"
            //
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t5              \n\t"
            "vse8.v         v8, (t3)                    \n\t"
            "add            t3, t3, t5                  \n\t"
            //
            "bnez           t0, memcpy_main_loop%=      \n\t"
            "memcpy_tail%=:                             \n\t"
            "andi           t1, %[size], 2047           \n\t"
            "blez           t1, out%=                   \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m2, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t0              \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            "out%=:                                     \n\t"
            : [s] "+r"(src), [d] "+r"(dst)
            : [size] "r"(byte_size_all)
            : "cc", "t0", "t1", "t2", "t3", "t5");
    } else {
        __asm__ volatile(
            //
            "add            t1, %[size], zero           \n\t"
            "memcpy_tail_loop%=:                        \n\t"
            "vsetvli        t0, t1, e8, m8, tu, mu      \n\t"
            "sub            t1, t1, t0                  \n\t"
            "vle8.v         v0, (%[s])                  \n\t"
            "add            %[s], %[s], t0              \n\t"
            "vse8.v         v0, (%[d])                  \n\t"
            "add            %[d], %[d], t0              \n\t"
            "bnez           t1, memcpy_tail_loop%=      \n\t"
            : [s] "+r"(src), [d] "+r"(dst)
            : [size] "r"(byte_size_all)
            : "cc", "t0", "t1", "t2", "t4", "t3");
    }
}

void memcpy2d(void * dst, int64_t dst_stride, const void * src, int64_t src_stride, int64_t tile_rows, int64_t size) {
    for (int64_t i = 0; i < tile_rows; ++i) {
        memcpy1d((char *) dst + i * dst_stride, (const char *) src + i * src_stride, size);
    }
}

void forward_flash_attn_ext_f16_one_chunk_vlen1024_vf16(ggml::spacemit::context & ctx,
                                                        ggml_tensor *             dst,
                                                        int                       ir0,
                                                        int                       ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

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
    const int64_t N  = neq1;

    GGML_ASSERT(flash_attn_ext_supported_shape_vlen1024_vf16(DK, DV));

    // broadcast factors
    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;

    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = *((float *) dst->op_params + 0);
    float max_bias      = *((float *) dst->op_params + 1);
    float logit_softcap = *((float *) dst->op_params + 2);

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const int KV_row_size = DK * sizeof(_Float16) + DV * sizeof(_Float16);

    void * tcm_buffer = ctx.shared.data;
    size_t tcm_buffer_size = ctx.shared.size;
    int ith     = ctx.ith;
    int ir_step = 1;
    for (int ir = ir0; ir < ir1; ir += ir_step) {
        // q indices (group heads within each token so M=1..4 share KV/mask and keep 4-row packing consistent)
        const int iq3 = ir / (neq2 * neq1);
        const int iq1 = (ir - iq3 * neq2 * neq1) / neq2;
        const int iq2 = (ir - iq3 * neq2 * neq1 - iq1 * neq2);

        const int iq3_1 = (ir + 1) / (neq2 * neq1);
        const int iq1_1 = (ir + 1 - iq3_1 * neq2 * neq1) / neq2;
        const int iq2_1 = (ir + 1 - iq3_1 * neq2 * neq1 - iq1_1 * neq2);

        const int iq3_2 = (ir + 2) / (neq2 * neq1);
        const int iq1_2 = (ir + 2 - iq3_2 * neq2 * neq1) / neq2;
        const int iq2_2 = (ir + 2 - iq3_2 * neq2 * neq1 - iq1_2 * neq2);

        const int iq3_3 = (ir + 3) / (neq2 * neq1);
        const int iq1_3 = (ir + 3 - iq3_3 * neq2 * neq1) / neq2;
        const int iq2_3 = (ir + 3 - iq3_3 * neq2 * neq1 - iq1_3 * neq2);

        const uint32_t h = iq2;  // head index
        const float    slope =
            (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1) : 1.0f;

        const ggml_fp16_t * mp =
            mask ? (ggml_fp16_t *) ((char *) mask->data + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2] +
                                    (iq3 % mask->ne[3]) * mask->nb[3]) :
                   NULL;

        const bool mp_equal_2 = mask && iq1_1 == iq1 && (iq2 % mask->ne[2]) == (iq2_1 % mask->ne[2]) &&
                                (iq3 % mask->ne[3]) == (iq3_1 % mask->ne[3]);

        const bool mp_equal_4 = mp_equal_2 && iq1_2 == iq1 && (iq2 % mask->ne[2]) == (iq2_2 % mask->ne[2]) &&
                                (iq3 % mask->ne[3]) == (iq3_2 % mask->ne[3]) && iq1_3 == iq1 &&
                                (iq2 % mask->ne[2]) == (iq2_3 % mask->ne[2]) &&
                                (iq3 % mask->ne[3]) == (iq3_3 % mask->ne[3]);

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        const int ik3_1 = iq3_1 / rk3;
        const int ik2_1 = iq2_1 / rk2;

        const int ik3_2 = iq3_2 / rk3;
        const int ik2_2 = iq2_2 / rk2;

        const int ik3_3 = iq3_3 / rk3;
        const int ik2_3 = iq2_3 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const int iv3_1 = iq3_1 / rv3;
        const int iv2_1 = iq2_1 / rv2;

        const int iv3_2 = iq3_2 / rv3;
        const int iv2_2 = iq2_2 / rv2;

        const int iv3_3 = iq3_3 / rv3;
        const int iv2_3 = iq2_3 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1 * nbq1 + iq2 * nbq2 + iq3 * nbq3));

        std::array<float *, 4> pq_buffer;
        std::array<float *, 4> sinks_buffer;
        std::array<float *, 4> dst_buffer;

        if (max_bias == 0.0f && tcm_buffer != nullptr && 4 * KV_row_size < tcm_buffer_size && ir < (ir1 - 3) && mp_equal_4 &&
            ik3_3 == ik3 && ik2_3 == ik2 && iv3_3 == iv3 && iv2_3 == iv2 && ik3_2 == ik3 && ik2_2 == ik2 &&
            iv3_2 == iv3 && iv2_2 == iv2 && ik3_1 == ik3 && ik2_1 == ik2 && iv3_1 == iv3 && iv2_1 == iv2) {
            ir_step = 4;

            pq_buffer[0] = (float *) ((char *) q->data + (iq1 * nbq1 + iq2 * nbq2 + iq3 * nbq3));
            pq_buffer[1] = (float *) ((char *) q->data + (iq1_1 * nbq1 + iq2_1 * nbq2 + iq3_1 * nbq3));
            pq_buffer[2] = (float *) ((char *) q->data + (iq1_2 * nbq1 + iq2_2 * nbq2 + iq3_2 * nbq3));
            pq_buffer[3] = (float *) ((char *) q->data + (iq1_3 * nbq1 + iq2_3 * nbq2 + iq3_3 * nbq3));

            sinks_buffer[0] = sinks ? ((float *) ((char *) sinks->data)) + iq2 : nullptr;
            sinks_buffer[1] = sinks ? ((float *) ((char *) sinks->data)) + iq2_1 : nullptr;
            sinks_buffer[2] = sinks ? ((float *) ((char *) sinks->data)) + iq2_2 : nullptr;
            sinks_buffer[3] = sinks ? ((float *) ((char *) sinks->data)) + iq2_3 : nullptr;

            dst_buffer[0] = (float *) ((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * nb1);
            dst_buffer[1] = (float *) ((char *) dst->data + (iq3_1 * ne2 * ne1 + iq2_1 + iq1_1 * ne1) * nb1);
            dst_buffer[2] = (float *) ((char *) dst->data + (iq3_2 * ne2 * ne1 + iq2_2 + iq1_2 * ne1) * nb1);
            dst_buffer[3] = (float *) ((char *) dst->data + (iq3_3 * ne2 * ne1 + iq2_3 + iq1_3 * ne1) * nb1);

            flash_attn_ext_f16_one_chunk_inner_vlen1024_vf16_mrow<4>(  //
                pq_buffer.data(),                                      //
                (const char *) k->data + (ik2 * nbk2 + ik3 * nbk3),    //
                (const char *) v->data + (iv2 * nbv2 + iv3 * nbv3),    //
                mp,                                                    //
                sinks_buffer.data(),                                   //
                dst_buffer.data(),                                     //
                scale, logit_softcap, slope, nek1, nbk1, nbv1, DV, DK, tcm_buffer, tcm_buffer_size);
        } else if (max_bias == 0.0f && tcm_buffer != nullptr && 2 * KV_row_size < tcm_buffer_size && ir < (ir1 - 1) && mp_equal_2 &&
                   ik3_1 == ik3 && ik2_1 == ik2 && iv3_1 == iv3 && iv2_1 == iv2) {
            ir_step = 2;

            pq_buffer[0] = (float *) ((char *) q->data + (iq1 * nbq1 + iq2 * nbq2 + iq3 * nbq3));
            pq_buffer[1] = (float *) ((char *) q->data + (iq1_1 * nbq1 + iq2_1 * nbq2 + iq3_1 * nbq3));

            sinks_buffer[0] = sinks ? ((float *) ((char *) sinks->data)) + iq2 : nullptr;
            sinks_buffer[1] = sinks ? ((float *) ((char *) sinks->data)) + iq2_1 : nullptr;

            dst_buffer[0] = (float *) ((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * nb1);
            dst_buffer[1] = (float *) ((char *) dst->data + (iq3_1 * ne2 * ne1 + iq2_1 + iq1_1 * ne1) * nb1);

            flash_attn_ext_f16_one_chunk_inner_vlen1024_vf16_mrow<2>(  //
                pq_buffer.data(),                                      //
                (const char *) k->data + (ik2 * nbk2 + ik3 * nbk3),    //
                (const char *) v->data + (iv2 * nbv2 + iv3 * nbv3),    //
                mp,                                                    //
                sinks_buffer.data(),                                   //
                dst_buffer.data(),                                     //
                scale, logit_softcap, slope, nek1, nbk1, nbv1, DV, DK, tcm_buffer, tcm_buffer_size);
        } else {
            ir_step = 1;
            flash_attn_ext_f16_one_chunk_inner_vlen1024_vf16_m1(                             //
                pq,                                                                          //
                (const char *) k->data + (ik2 * nbk2 + ik3 * nbk3),                          //
                (const char *) v->data + (iv2 * nbv2 + iv3 * nbv3),                          //
                mp,                                                                          //
                sinks ? ((float *) ((char *) sinks->data)) + h : nullptr,                    //
                (float *) ((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * nb1),  //
                scale, logit_softcap, slope, nek1, nbk1, nbv1, DV, DK);
        }
    }
}

// Split-KV decode (flash-decoding) for 1..FA_SPLIT_KV_MAX_Q query tokens (single-token decode and
// speculative-decoding verification): one work unit is (KV head, KV chunk) and computes all rk2 query
// heads that share that KV head, token by token (each token has its own mask row), so every K/V row is
// read once per token instead of once per query row. Partials {M, S, VKQ[DV]} go to a shared buffer laid
// out [token][q head][chunk]; a second pass (after a grid barrier) merges the chunks of each row.
int flash_attn_ext_f16_split_kv_chunks_vlen1024_vf16(const ggml_tensor * dst, int nth) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const float max_bias = ((const float *) dst->op_params)[1];

    if (q->ne[1] < 1 || q->ne[1] > FA_SPLIT_KV_MAX_Q || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || k->ne[2] != v->ne[2] ||
        q->ne[2] % k->ne[2] != 0 || max_bias != 0.0f || (mask && (mask->ne[2] != 1 || mask->ne[3] != 1))) {
        return 0;
    }
    const int64_t rk2 = q->ne[2] / k->ne[2];
    if (rk2 != 2 && rk2 != 4 && rk2 != 8) {
        return 0;
    }
    const int64_t n_chunks = std::max<int64_t>(1, nth / k->ne[2]);
    // short contexts: the per-row path is already cheap
    if (k->ne[1] < 128 * n_chunks) {
        return 0;
    }
    return (int) n_chunks;
}

static void fa_pack_sparse_k_256(_Float16 * dst, const char * keys, size_t row_bytes, const uint16_t * ids, int64_t count) {
    constexpr int64_t width = 256;
    constexpr int64_t tile  = 64;
    int64_t j = 0;
    for (; j + 4 <= count; j += 4) {
        const char * k0  = keys + ids[j + 0] * row_bytes;
        const char * k1  = keys + ids[j + 1] * row_bytes;
        const char * k2  = keys + ids[j + 2] * row_bytes;
        const char * k3  = keys + ids[j + 3] * row_bytes;
        _Float16 *   out = dst + j;
        asm volatile(
            "vsetvli         t0, zero, e16, m2, ta, ma  \n\t"
            "vl2r.v          v0, (%[k0])                \n\t"
            "addi            %[k0], %[k0], 256          \n\t"
            "vl2r.v          v2, (%[k1])                \n\t"
            "addi            %[k1], %[k1], 256          \n\t"
            "vl2r.v          v4, (%[k2])                \n\t"
            "addi            %[k2], %[k2], 256          \n\t"
            "vl2r.v          v6, (%[k3])                \n\t"
            "addi            %[k3], %[k3], 256          \n\t"
            "vl2r.v          v8, (%[k0])                \n\t"
            "vl2r.v          v10, (%[k1])               \n\t"
            "vl2r.v          v12, (%[k2])               \n\t"
            "vl2r.v          v14, (%[k3])               \n\t"
            "vssseg4e16.v    v0, (%[out]), %[stride]    \n\t"
            "add             %[out], %[out], %[step]    \n\t"
            "vssseg4e16.v    v8, (%[out]), %[stride]    \n\t"
            : [out] "+&r"(out), [k0] "+&r"(k0), [k1] "+&r"(k1), [k2] "+&r"(k2), [k3] "+&r"(k3)
            : [stride] "r"(tile * sizeof(_Float16)), [step] "r"(128 * tile * sizeof(_Float16))
            : "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
    }
    for (; j < count; ++j) {
        const auto * k = reinterpret_cast<const _Float16 *>(keys + ids[j] * row_bytes);
        __riscv_vsse16_v_f16m4(dst + j, tile * sizeof(_Float16), __riscv_vle16_v_f16m4(k, width), width);
    }
}

static inline void fa_sparse_pv_128(_Float16 * acc, const _Float16 * prob, const char * v, size_t stride,
                                    const uint16_t * ids, int count, int offset, int width) {
    constexpr int vl = 128;
    auto load = [&](int i) {
        return __riscv_vle16_v_f16m2(reinterpret_cast<const _Float16 *>(v + ids[i] * stride) + offset, vl);
    };
    auto a0 = __riscv_vle16_v_f16m2(acc + 0 * width, vl);
    auto a1 = __riscv_vle16_v_f16m2(acc + 1 * width, vl);
    auto a2 = __riscv_vle16_v_f16m2(acc + 2 * width, vl);
    auto a3 = __riscv_vle16_v_f16m2(acc + 3 * width, vl);
    auto a4 = __riscv_vle16_v_f16m2(acc + 4 * width, vl);
    auto a5 = __riscv_vle16_v_f16m2(acc + 5 * width, vl);
    auto a6 = __riscv_vle16_v_f16m2(acc + 6 * width, vl);
    auto a7 = __riscv_vle16_v_f16m2(acc + 7 * width, vl);
    auto update = [&](vfloat16m2_t values, int i) {
        a0 = __riscv_vfmacc_vf_f16m2(a0, prob[0 * 64 + i], values, vl);
        a1 = __riscv_vfmacc_vf_f16m2(a1, prob[1 * 64 + i], values, vl);
        a2 = __riscv_vfmacc_vf_f16m2(a2, prob[2 * 64 + i], values, vl);
        a3 = __riscv_vfmacc_vf_f16m2(a3, prob[3 * 64 + i], values, vl);
        a4 = __riscv_vfmacc_vf_f16m2(a4, prob[4 * 64 + i], values, vl);
        a5 = __riscv_vfmacc_vf_f16m2(a5, prob[5 * 64 + i], values, vl);
        a6 = __riscv_vfmacc_vf_f16m2(a6, prob[6 * 64 + i], values, vl);
        a7 = __riscv_vfmacc_vf_f16m2(a7, prob[7 * 64 + i], values, vl);
    };
    int i = 0;
    for (; i + 6 <= count; i += 6) {
        const auto v0 = load(i + 0);
        const auto v1 = load(i + 1);
        const auto v2 = load(i + 2);
        const auto v3 = load(i + 3);
        const auto v4 = load(i + 4);
        const auto v5 = load(i + 5);
        update(v0, i + 0);
        update(v1, i + 1);
        update(v2, i + 2);
        update(v3, i + 3);
        update(v4, i + 4);
        update(v5, i + 5);
    }
    for (; i < count; ++i) {
        update(load(i), i);
    }
    __riscv_vse16_v_f16m2(acc + 0 * width, a0, vl);
    __riscv_vse16_v_f16m2(acc + 1 * width, a1, vl);
    __riscv_vse16_v_f16m2(acc + 2 * width, a2, vl);
    __riscv_vse16_v_f16m2(acc + 3 * width, a3, vl);
    __riscv_vse16_v_f16m2(acc + 4 * width, a4, vl);
    __riscv_vse16_v_f16m2(acc + 5 * width, a5, vl);
    __riscv_vse16_v_f16m2(acc + 6 * width, a6, vl);
    __riscv_vse16_v_f16m2(acc + 7 * width, a7, vl);
}

// Each sparse tile holds four heads and up to 64 keys.
static __attribute__((noinline)) void fa_sparse_qk_4x64(
        const float * q, const _Float16 * k, float * out, float scale, size_t active) {
    int steps = 256 / 4;
    const float * q1 = q + 2 * 256;
    asm volatile(
            "vsetvli         t0, zero, e32, m8, ta, ma      \n\t"
            "vmv.v.i         v16, 0                         \n\t"
            ".align          4                              \n\t"
            "1:                                             \n\t"
            "vsetvli         t0, %[active], e16, m1, ta, ma \n\t"
            "vl1r.v          v0, (%[k])                     \n\t"
            "addi            %[k], %[k], 128                \n\t"
            "vl1r.v          v1, (%[k])                     \n\t"
            "addi            %[k], %[k], 128                \n\t"
            "vl1r.v          v2, (%[k])                     \n\t"
            "addi            %[k], %[k], 128                \n\t"
            "vl1r.v          v3, (%[k])                     \n\t"
            "addi            %[k], %[k], 128                \n\t"
            "vfwcvt.f.f.v    v8, v0                         \n\t"
            "vfwcvt.f.f.v    v10, v1                        \n\t"
            "vfwcvt.f.f.v    v12, v2                        \n\t"
            "vfwcvt.f.f.v    v14, v3                        \n\t"
            "flw             f0, 0(%[q0])                   \n\t"
            "flw             f1, 1024(%[q0])                \n\t"
            "flw             f2, 0(%[q1])                   \n\t"
            "flw             f3, 1024(%[q1])                \n\t"
            "vsetvli         t0, %[active], e32, m2, ta, ma \n\t"
            "flw             f4, 4(%[q0])                   \n\t"
            "flw             f5, 1028(%[q0])                \n\t"
            "flw             f6, 4(%[q1])                   \n\t"
            "flw             f7, 1028(%[q1])                \n\t"
            "vfmacc.vf       v16, f0, v8                    \n\t"
            "vfmacc.vf       v18, f1, v8                    \n\t"
            "vfmacc.vf       v20, f2, v8                    \n\t"
            "vfmacc.vf       v22, f3, v8                    \n\t"
            "flw             f8, 8(%[q0])                   \n\t"
            "flw             f9, 1032(%[q0])                \n\t"
            "flw             f10, 8(%[q1])                  \n\t"
            "flw             f11, 1032(%[q1])               \n\t"
            "vfmacc.vf       v16, f4, v10                   \n\t"
            "vfmacc.vf       v18, f5, v10                   \n\t"
            "vfmacc.vf       v20, f6, v10                   \n\t"
            "vfmacc.vf       v22, f7, v10                   \n\t"
            "flw             f12, 12(%[q0])                 \n\t"
            "flw             f13, 1036(%[q0])               \n\t"
            "flw             f14, 12(%[q1])                 \n\t"
            "flw             f15, 1036(%[q1])               \n\t"
            "vfmacc.vf       v16, f8, v12                   \n\t"
            "vfmacc.vf       v18, f9, v12                   \n\t"
            "vfmacc.vf       v20, f10, v12                  \n\t"
            "vfmacc.vf       v22, f11, v12                  \n\t"
            "vfmacc.vf       v16, f12, v14                  \n\t"
            "vfmacc.vf       v18, f13, v14                  \n\t"
            "vfmacc.vf       v20, f14, v14                  \n\t"
            "vfmacc.vf       v22, f15, v14                  \n\t"
            "addi            %[q0], %[q0], 16               \n\t"
            "addi            %[q1], %[q1], 16               \n\t"
            "addi            %[steps], %[steps], -1         \n\t"
            "bnez            %[steps], 1b                   \n\t"
            "vsetvli         t0, %[active], e32, m2, ta, ma \n\t"
            "vfmul.vf        v16, v16, %[s]                 \n\t"
            "vfmul.vf        v18, v18, %[s]                 \n\t"
            "vfmul.vf        v20, v20, %[s]                 \n\t"
            "vfmul.vf        v22, v22, %[s]                 \n\t"
            "vs8r.v          v16, (%[out])                  \n\t"
        : [steps] "+&r"(steps), [k] "+&r"(k), [q0] "+&r"(q), [q1] "+&r"(q1)
        : [s] "f"(scale), [active] "r"(active), [out] "r"(out)
        : "t0", "memory", "v0", "v1", "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7",
          "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15");
}

static bool fa_decode_sparse(ggml::spacemit::context & ctx, const ggml_tensor * dst, float * partials, void * scratch,
                             float scale, float logit_softcap, const fa_decode_ops & ops) {
    using namespace detail;
    const auto *      q                   = dst->src[0];
    const auto *      k                   = dst->src[1];
    const auto *      v                   = dst->src[2];
    const auto *      mask                = static_cast<const uint16_t *>(dst->src[3]->data);
    constexpr int64_t chunks              = 4;
    constexpr int64_t heads               = 8;
    constexpr int64_t width               = 256;
    constexpr int64_t tile                = 64;
    constexpr int64_t result_size         = width + 2;
    const int64_t     nk                  = k->ne[1];
    const int64_t     step                = (nk + chunks - 1) / chunks;
    const int64_t     h                   = ctx.ith / 2 % 2;
    const int64_t     rank                = 2 * (ctx.ith / 4) + ctx.ith % 2;
    const auto *      kd                  = static_cast<const char *>(k->data) + h * k->nb[2];
    const auto *      vd                  = static_cast<const char *>(v->data) + h * v->nb[2];
    auto *            q16                 = static_cast<_Float16 *>(scratch);
    auto *            qp                  = q16 + heads * width;
    auto *            kv                  = qp + heads * width;
    auto *            biases              = reinterpret_cast<float *>(kv + tile * width);
    auto *            ids                 = reinterpret_cast<uint16_t *>(biases + tile);
    int64_t           offsets[chunks + 1] = {};
    int64_t           starts[chunks + 1]  = {};
    const auto lanes  = __riscv_vid_v_u16m2(128);
    bool       binary = true;
    for (int c = 0; c < chunks; ++c) {
        int64_t end = std::min(nk, (c + 1) * step);
        int64_t n   = offsets[c];
        for (int64_t i = c * step; i < end;) {
            const size_t vl       = __riscv_vsetvl_e16m2(end - i);
            const auto   m        = __riscv_vle16_v_u16m2(mask + i, vl);
            const auto   on       = __riscv_vmsne_vx_u16m2_b8(m, 0xfc00, vl);
            const auto   nonzero  = __riscv_vmsne_vx_u16m2_b8(m, 0, vl);
            binary &= __riscv_vfirst_m_b8(__riscv_vmand_mm_b8(on, nonzero, vl), vl) < 0;
            const auto   index    = __riscv_vadd_vx_u16m2(lanes, i, vl);
            const auto   selected = __riscv_vcompress_vm_u16m2(index, on, vl);
            const size_t count    = __riscv_vcpop_m_b8(on, vl);
            __riscv_vse16_v_u16m2(ids + n, selected, count);
            n += count;
            i += vl;
        }
        offsets[c + 1] = n;
        starts[c + 1]  = starts[c] + (n - offsets[c] + tile - 1) / tile;
    }
    const int64_t tiles     = starts[chunks];
    const int64_t part_size = 2 * chunks * heads * result_size;
    if ((part_size + 2 * tiles * heads * tile) * sizeof(float) > ctx.workspace_size || offsets[chunks] * 2 > nk) {
        return false;
    }
    // One shared score tile per visible group, following the standard split-KV partials.
    float * shared = partials + part_size + h * tiles * heads * tile;
    // The scratch buffer reserves 16384 uint16_t slots for indices before q32.
    float * q32 = reinterpret_cast<float *>(ids + 16384);
    for (int r = 0; r < heads; ++r) {
        auto * p = reinterpret_cast<const float *>(static_cast<const char *>(q->data) + (h * heads + r) * q->nb[2]);
        for (int i = 0; i < width; i += 128) {
            const auto f = __riscv_vle32_v_f32m4(p + i, 128);
            const auto half = __riscv_vfncvt_f_f_w_f16m2(f, 128);
            __riscv_vse16_v_f16m2(q16 + r * width + i, half, 128);
            __riscv_vse32_v_f32m4(q32 + r * width + i, __riscv_vfwcvt_f_f_v_f32m4(half, 128), 128);
        }
    }
    int64_t full = 0;
    int64_t tail = 0;
    bool packed = false;
    for (int c = 0; c < chunks; ++c) {
        for (int64_t t = starts[c]; t < starts[c + 1]; ++t) {
            const int64_t    first = offsets[c] + (t - starts[c]) * tile;
            const int64_t    count = std::min(tile, offsets[c + 1] - first);
            const uint16_t * ix    = ids + first;
            const int64_t worker = count == tile ? full++ % chunks : chunks - 1 - tail++ % chunks;
            if (worker != rank) {
                continue;
            }
            float * out = shared + t * heads * tile;
            if (count == tile && ix[tile - 1] == ix[0] + tile - 1) {
                if (!packed) {
                    ops.pack_f16_k8(qp, reinterpret_cast<const char *>(q16), width * sizeof(_Float16), heads, width, 8);
                    packed = true;
                }
                ops.pack_f16_k8(kv, kd + ix[0] * k->nb[1], k->nb[1], tile, width, 32);
                for (int64_t j = 0; j < tile; j += 32) {
                    ops.qk_m8n32(width, kv + j * width, qp, out + j, tile);
                }
                for (int j = 0; j < heads; ++j) {
                    rvv_scale_f32(out + j * tile, scale, tile);
                }
            } else {
                fa_pack_sparse_k_256(kv, kd, k->nb[1], ix, count);
                for (int j = 0; j < heads; j += 4) {
                    fa_sparse_qk_4x64(q32 + j * width, kv, out + j * tile, scale, count);
                }
            }
        }
    }
    ctx.sync();

    int  order[] = {0, 1, 2, 3};
    auto size    = [&](int i) { return offsets[i + 1] - offsets[i]; };
    for (int i = 1; i < chunks; ++i) {
        for (int j = i; j > 0 && size(order[j]) < size(order[j - 1]); --j) {
            std::swap(order[j - 1], order[j]);
        }
    }
    const bool split = 2 * size(order[3]) > 2 * size(order[1]) + size(order[2]);
    const int  tasks = split && rank < 2 ? 2 : 1;
    for (int task = 0; task < tasks; ++task) {
        const bool half   = split && (rank >= 2 || task == 1);
        const int  part   = half ? 2 + rank / 2 : rank;
        const int  lane   = split ? order[part] : rank;
        const int  cols   = half ? width / 2 : width;
        const int  offset = half && (rank & 1) ? width / 2 : 0;
        auto *     acc    = q16;
        rvv_fill_f16(acc, 0.0f, heads * cols);
        float M[heads], S[heads] = {};
        std::fill_n(M, heads, -INFINITY);
        for (int64_t t = starts[lane]; t < starts[lane + 1]; ++t) {
            const int64_t    first = offsets[lane] + (t - starts[lane]) * tile;
            const int64_t    count = std::min(tile, offsets[lane + 1] - first);
            const uint16_t * ix    = ids + first;
            auto bias = __riscv_vfmv_v_f_f32m2(0.0f, count);
            if (!binary) {
                for (int64_t i = 0; i < count; ++i) {
                    biases[i] = reinterpret_cast<const _Float16 *>(mask)[ix[i]];
                }
                bias = __riscv_vle32_v_f32m2(biases, count);
            }
            for (int i = 0; i < heads; ++i) {
                auto row = __riscv_vle32_v_f32m2(shared + (t * heads + i) * tile, count);
                if (logit_softcap != 0.0f) {
                    row = __riscv_vfmul_vf_f32m2(rvv_tanh_approx_f32m2(row, count), logit_softcap, count);
                }
                row = __riscv_vfadd_vv_f32m2(row, bias, count);
                const auto seed = __riscv_vfmv_v_f_f32m1(-INFINITY, 1);
                const float tile_max = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m2_f32m1(row, seed, count));
                if (tile_max == -INFINITY) {
                    rvv_fill_f16(qp + i * tile, 0.0f, count);
                    continue;
                }
                if (tile_max > M[i]) {
                    const float ms = expf(M[i] - tile_max);
                    M[i] = tile_max;
                    S[i] *= ms;
                    rvv_scale_f16(acc + i * cols, ms, cols);
                }
                row = rvv_expf_approx_f32m2(__riscv_vfsub_vf_f32m2(row, M[i], count), count);
                S[i] += reduce_sum_f32m2_vlen1024(row, count);
                __riscv_vse16_v_f16m1(qp + i * tile, __riscv_vfncvt_f_f_w_f16m1(row, count), count);
            }
            if (cols == width / 2) {
                fa_sparse_pv_128(acc, qp, vd, v->nb[1], ix, count, offset, cols);
                continue;
            }
            auto load_v = [&](int64_t i) {
                return __riscv_vle16_v_f16m4(reinterpret_cast<const _Float16 *>(vd + ix[i] * v->nb[1]), width);
            };
            int64_t i = 0;
            for (; i + 4 <= count; i += 4) {
                const auto v0 = load_v(i + 0);
                const auto v1 = load_v(i + 1);
                const auto v2 = load_v(i + 2);
                const auto v3 = load_v(i + 3);
                __riscv_vse16_v_f16m4(kv + (i + 0) * width, v0, width);
                __riscv_vse16_v_f16m4(kv + (i + 1) * width, v1, width);
                __riscv_vse16_v_f16m4(kv + (i + 2) * width, v2, width);
                __riscv_vse16_v_f16m4(kv + (i + 3) * width, v3, width);
            }
            for (; i < count; ++i) {
                __riscv_vse16_v_f16m4(kv + i * width, load_v(i), width);
            }
            fa_decode_pv4_prob(acc, qp, reinterpret_cast<const char *>(kv), width * sizeof(_Float16), width, tile, count);
        }
        for (int i = 0; i < heads; ++i) {
            float * pr = partials + ((h * heads + i) * chunks + lane) * result_size;
            if (offset == 0) {
                pr[0] = M[i];
                pr[1] = S[i];
            }
            for (int j = 0; j < cols; j += 128) {
                auto y = __riscv_vle16_v_f16m2(acc + i * cols + j, 128);
                __riscv_vse32_v_f32m4(pr + 2 + offset + j, __riscv_vfwcvt_f_f_v_f32m4(y, 128), 128);
            }
        }
    }
    return true;
}

void forward_flash_attn_ext_f16_split_kv_partial_vlen1024_vf16(ggml::spacemit::context & ctx,
                                                               ggml_tensor *               dst,
                                                               int                         n_chunks,
                                                               float *                     partials,
                                                               void *                      tcm_buffer,
                                                               size_t                      tcm_buffer_size,
                                                               const fa_decode_ops *       ops) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t DK    = k->ne[0];
    const int64_t DV    = v->ne[0];
    const int64_t n_kv  = k->ne[1];
    const int64_t n_kvh = k->ne[2];
    const int64_t nh    = q->ne[2];
    const int64_t nq    = q->ne[1];
    const int64_t rk2   = nh / n_kvh;
    const auto kernel = spacemit_select_fa_decode(nh, n_kvh, DK, DV);

    float scale         = ((const float *) dst->op_params)[0];
    float logit_softcap = ((const float *) dst->op_params)[2];
    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const int64_t chunk  = (n_kv + n_chunks - 1) / n_chunks;

    if (__riscv_vlenb() == 128 && ops && kernel == spacemit_fa_decode_kernel::packed_pv8 &&
        n_chunks == 4 && nq == 1 && ctx.nth == 8 && mask && mask->type == GGML_TYPE_F16 &&
        mask->nb[0] == sizeof(ggml_fp16_t) && mask->ne[0] >= n_kv && n_kv >= 2048 && n_kv <= 16384 &&
        tcm_buffer && tcm_buffer_size >= 96 * 1024 &&
        fa_decode_sparse(ctx, dst, partials, tcm_buffer, scale, logit_softcap, *ops)) {
        return;
    }

    std::array<float *, 32> pq;
    std::array<float *, 32> pr;
    std::array<float *, 32> unused = {};

    // All query tokens share one K/V pack when their combined row count is supported.
    const int64_t rows   = rk2 * nq;
    const size_t wide_qkv_bytes = rows * (DK + DV) * sizeof(_Float16);
    const size_t wide_tile_bytes = 8 * (rows * sizeof(float) + (DK + DV) * sizeof(_Float16) + nq * sizeof(float));
    const bool wide_fits = tcm_buffer_size >= wide_qkv_bytes + wide_tile_bytes + 64;
    const bool    fused  = rows == 2 || rows == 4 || rows == 8 || rows == 16 ||
                          (wide_fits && (DK > 256 || DV > 256) && (rows == 24 || rows == 32));
    const int64_t queries_per_pass = fused ? nq :
        (rk2 == 8 && (nq == 3 || nq == 4) ? 2 : 1);

    for (int64_t u = ctx.ith; u < n_kvh * n_chunks; u += ctx.nth) {
        const int64_t kvh = u / n_chunks;
        const int64_t c   = u % n_chunks;
        const int64_t c0  = std::min(n_kv, c * chunk);
        const int64_t c1  = std::min(n_kv, c0 + chunk);
        const int64_t h0  = kvh * rk2;
        const char *  kd  = (const char *) k->data + kvh * k->nb[2] + c0 * k->nb[1];
        const char *  vd  = (const char *) v->data + kvh * v->nb[2] + c0 * v->nb[1];

        for (int64_t t0 = 0; t0 < nq; t0 += queries_per_pass) {
            const int64_t n_mask_rows = std::min(queries_per_pass, nq - t0);
            const int64_t prows = rk2 * n_mask_rows;
            for (int64_t r = 0; r < prows; ++r) {
                const int64_t t = t0 + r / rk2;
                const int64_t i = r % rk2;
                pq[r] = (float *) ((char *) q->data + t * q->nb[1] + (h0 + i) * q->nb[2]);
                pr[r] = partials + ((t * nh + h0 + i) * n_chunks + c) * (2 + DV);
            }
            const ggml_fp16_t * mp =
                mask ? (const ggml_fp16_t *) ((const char *) mask->data + t0 * mask->nb[1]) + c0 : nullptr;
            const size_t  mstride     = mask ? mask->nb[1] : 0;

#define FA_SPLIT_MROW(QL)                                                                                          \
    flash_attn_ext_f16_one_chunk_inner_vlen1024_vf16_mrow<QL>(pq.data(), kd, vd, mp, unused.data(), unused.data(),     \
                                                              scale, logit_softcap, 1.0f, c1 - c0, k->nb[1],          \
                                                              v->nb[1], DV, DK, tcm_buffer, tcm_buffer_size, pr.data(), \
                                                              n_mask_rows, mstride, kernel, ops)
            switch (prows) {
                case 2: FA_SPLIT_MROW(2); break;
                case 4: FA_SPLIT_MROW(4); break;
                case 8: FA_SPLIT_MROW(8); break;
                case 24: FA_SPLIT_MROW(24); break;
                case 32: FA_SPLIT_MROW(32); break;
                default: FA_SPLIT_MROW(16); break;
            }
#undef FA_SPLIT_MROW
        }
    }
}

void forward_flash_attn_ext_f16_split_kv_reduce_vlen1024_vf16(ggml::spacemit::context & ctx,
                                                              ggml_tensor *               dst,
                                                              int                         n_chunks,
                                                              const float *               partials) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * sinks = dst->src[4];

    const int64_t DV = v->ne[0];
    const int64_t nh = q->ne[2];
    const int64_t nq = q->ne[1];

    float acc[FA_VLEN1024_MAX_D];

    for (int64_t r = ctx.ith; r < nq * nh; r += ctx.nth) {
        const int64_t t  = r / nh;
        const int64_t h  = r % nh;
        const float * pr = partials + r * n_chunks * (2 + DV);

        float M = -INFINITY;
        for (int c = 0; c < n_chunks; ++c) {
            M = std::max(M, pr[c * (2 + DV)]);
        }

        rvv_zero_f32(acc, DV);
        float S = 0.0f;
        if (M != -INFINITY) {
            for (int c = 0; c < n_chunks; ++c) {
                const float * pc = pr + c * (2 + DV);
                if (pc[0] == -INFINITY) {
                    continue;
                }
                const float w = expf(pc[0] - M);
                S += w * pc[1];
                for (int64_t d0 = 0; d0 < DV;) {
                    const size_t vl = __riscv_vsetvl_e32m4(DV - d0);
                    vfloat32m4_t a  = __riscv_vle32_v_f32m4(acc + d0, vl);
                    a               = __riscv_vfmacc_vf_f32m4(a, w, __riscv_vle32_v_f32m4(pc + 2 + d0, vl), vl);
                    __riscv_vse32_v_f32m4(acc + d0, a, vl);
                    d0 += vl;
                }
            }
        }

        float ms = 1.0f;
        if (sinks) {
            const float s  = ((const float *) sinks->data)[h];
            float       vs = 1.0f;
            if (s > M) {
                ms = M == -INFINITY ? 0.0f : expf(M - s);
            } else {
                vs = expf(s - M);
            }
            S = S * ms + vs;
        }
        const float f = S == 0.0f ? 0.0f : ms / S;

        float * out = (float *) ((char *) dst->data + (t * dst->ne[1] + h) * dst->nb[1]);
        for (int64_t d0 = 0; d0 < DV;) {
            const size_t vl = __riscv_vsetvl_e32m4(DV - d0);
            __riscv_vse32_v_f32m4(out + d0, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(acc + d0, vl), f, vl), vl);
            d0 += vl;
        }
    }
}

size_t flash_attn_ext_f16_tiled_workspace_size(const ggml_tensor * dst, int nth) {
    return fa_tiled_thread_bytes(dst, ggml_fa_tile_config::Q, ggml_fa_tile_config::KV) * nth;
}

void forward_flash_attn_ext_f16_tiled_rvv(ggml::spacemit::context & ctx,
                                         ggml_tensor *             dst,
                                         int                       ir0,
                                         int                       ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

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
    const int64_t N  = neq1;

    GGML_ASSERT(flash_attn_ext_supported_shape_vlen1024_vf16(DK, DV));

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);

    // broadcast factors
    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;

    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;

    float * param_list    = (float *) dst->op_params;
    float   scale         = param_list[0];
    float   max_bias      = param_list[1];
    float   logit_softcap = param_list[2];

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    int ith = ctx.ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // Q/K/V are F16; KQ, mask and the output accumulator are F32.
    const size_t q_bytes = Q_TILE_SZ * DK * sizeof(_Float16);
    const size_t v_bytes = KV_TILE_SZ * DV * sizeof(_Float16);
    const size_t base_size = fa_tiled_thread_bytes(dst, Q_TILE_SZ, KV_TILE_SZ);
    char * base = (char *) ctx.workspace + ith * base_size;

    if (base_size <= ctx.shared.size && ctx.shared.data != nullptr) {
        base = (char *) ctx.shared.data;
    }

    float   S_M_Buf[Q_TILE_SZ * 2];  // buffer to hold S, M, bias for one tile to reduce register pressure in main loop
    float * S = S_M_Buf;
    float * M = S_M_Buf + Q_TILE_SZ;

    int ir = ir0;
    while (ir < ir1) {
        // q indices for the start of this tile
        const int iq3 = ir / (neq2 * neq1);
        const int iq2 = (ir - iq3 * neq2 * neq1) / neq1;
        const int iq1 = (ir - iq3 * neq2 * neq1 - iq2 * neq1);

        // Number of valid rows in this tile:
        // - limited by tile size (Q_TILE_SZ)
        // - limited by chunk boundary (ir1 - ir)
        // - limited by head boundary (neq1 - iq1) to avoid crossing into next head
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int) (ir1 - ir), (int) (neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h = iq2;  // head index
        const float    slope =
            (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1) : 1.0f;

        for (int i = 0; i < Q_TILE_SZ; ++i) {
            S[i] = 0.;
            M[i] = -INFINITY;
        }

        _Float16 * Q_f16  = (_Float16 *) base;
        float *    KQ     = (float *) (base + q_bytes);
        float *    mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float *    VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;
        _Float16 * V_f16  = (_Float16 *) (VKQ32 + Q_TILE_SZ * DV);
        _Float16 * K_f16  = (_Float16 *) ((char *) V_f16 + v_bytes);

        rvv_zero_f32(VKQ32, Q_TILE_SZ * DV);

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1 * nbq1 + iq2 * nbq2 + iq3 * nbq3));
        rvv_pack_f32_as_scaled_f16((uint8_t *) Q_f16, DK * sizeof(_Float16), (uint8_t *) pq, nbq1, tile_rows, DK,
                                   scale);

        for (int64_t ic = 0; ic < nek1; ic += KV_TILE_SZ) {
            const int kv_tile = (int) std::min((int64_t) KV_TILE_SZ, nek1 - ic);
            int       active_kv[Q_TILE_SZ];
            int       max_active_kv = kv_tile;

            // skip the tile entirely if all the masks are -inf
            if (mask) {
                const ggml_fp16_t * mp_row =
                    (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] +
                                           (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3]);
                rvv_pack_scaled_f16_as_f32(mask32, KV_TILE_SZ * sizeof(float), mp_row + ic, mask->nb[1], tile_rows,
                                           kv_tile, slope);

                max_active_kv = 0;
                for (int tq = 0; tq < tile_rows; tq++) {
                    int tk = kv_tile;
                    while (tk > 0 && mask32[tq * KV_TILE_SZ + tk - 1] == -INFINITY) {
                        --tk;
                    }
                    active_kv[tq] = tk;
                    max_active_kv = std::max(max_active_kv, tk);
                }

                if (max_active_kv == 0) {
                    continue;
                }
            } else {
                std::fill_n(active_kv, tile_rows, kv_tile);
            }

            rvv_transposed_s16_mn_to_nm((int8_t *) K_f16, KV_TILE_SZ * sizeof(_Float16),
                                        (int8_t *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3, nbk1,
                                        max_active_kv,
                                        DK);

            int tq = 0;
            for (; tq + 3 < tile_rows; tq += 4) {
                const int group_active = std::max(std::max(active_kv[tq + 0], active_kv[tq + 1]),
                                                  std::max(active_kv[tq + 2], active_kv[tq + 3]));
                if (group_active > 0) {
                    rvv_qk_dot_tile_f16_x4(KQ + (tq + 0) * KV_TILE_SZ, KQ + (tq + 1) * KV_TILE_SZ,
                                           KQ + (tq + 2) * KV_TILE_SZ, KQ + (tq + 3) * KV_TILE_SZ,
                                           Q_f16 + (tq + 0) * DK, Q_f16 + (tq + 1) * DK, Q_f16 + (tq + 2) * DK,
                                           Q_f16 + (tq + 3) * DK, K_f16, DK, group_active);
                }
            }
            for (; tq < tile_rows; ++tq) {
                if (active_kv[tq] > 0) {
                    rvv_qk_dot_tile_f16_x1(KQ + tq * KV_TILE_SZ, Q_f16 + tq * DK, K_f16, DK, active_kv[tq]);
                }
            }

            bool skip[Q_TILE_SZ] = {};

            fa_update_softmax(KQ, mask32, mask != nullptr, logit_softcap, active_kv, skip,
                              tile_rows, KV_TILE_SZ, DV, M, S, VKQ32);

            const char * v_data = (const char *) v->data + ic * nbv1 + iv2 * nbv2 + iv3 * nbv3;
            memcpy2d(V_f16, DV * sizeof(_Float16), v_data, nbv1, max_active_kv, DV * sizeof(_Float16));

            tq = 0;
            for (; tq + 3 < tile_rows; tq += 4) {
                if (skip[tq + 0] || skip[tq + 1] || skip[tq + 2] || skip[tq + 3]) {
                    for (int i = 0; i < 4; ++i) {
                        if (!skip[tq + i]) {
                            rvv_pv_accumulate_f16_x1(VKQ32 + (tq + i) * DV, KQ + (tq + i) * KV_TILE_SZ, V_f16,
                                                     active_kv[tq + i], DV);
                        }
                    }
                    continue;
                }

                const int group_active = std::max(std::max(active_kv[tq + 0], active_kv[tq + 1]),
                                                  std::max(active_kv[tq + 2], active_kv[tq + 3]));
                for (int i = 0; i < 4; ++i) {
                    std::fill(KQ + (tq + i) * KV_TILE_SZ + active_kv[tq + i],
                              KQ + (tq + i) * KV_TILE_SZ + group_active, 0.0f);
                }
                rvv_pv_accumulate_f16_x4(VKQ32 + (tq + 0) * DV, VKQ32 + (tq + 1) * DV, VKQ32 + (tq + 2) * DV,
                                         VKQ32 + (tq + 3) * DV, KQ + (tq + 0) * KV_TILE_SZ,
                                         KQ + (tq + 1) * KV_TILE_SZ, KQ + (tq + 2) * KV_TILE_SZ,
                                         KQ + (tq + 3) * KV_TILE_SZ, V_f16, group_active, DV);
            }
            for (; tq < tile_rows; ++tq) {
                if (!skip[tq]) {
                    rvv_pv_accumulate_f16_x1(VKQ32 + tq * DV, KQ + tq * KV_TILE_SZ, V_f16, active_kv[tq], DV);
                }
            }
        }

        const float * sink = sinks ? (const float *) sinks->data + h : nullptr;
        float * dst_ptr = (float *) ((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * nb1);
        fa_store_tile(dst_ptr, nb1 * ne1, VKQ32, DV, tile_rows, M, S, sink);

        ir += tile_rows;
    }
}

void forward_rms_norm_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    int ith = ctx.ith;
    int nth = ctx.nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float epsilon = *((float *) dst->op_params);

    GGML_ASSERT(epsilon > 0.0f);

    auto * input  = (char *) src0->data;
    auto * output = (char *) dst->data;

    const auto hidden_size     = ne00;
    const auto task_count      = ne01 * ne02 * ne03;
    const auto task_per_thread = (task_count + nth - 1) / nth;

    const auto task_begin = ith * task_per_thread;
    const auto task_end   = std::min((ith + 1) * task_per_thread, task_count);

    for (auto task_idx = task_begin; task_idx < task_end; task_idx++) {
        int64_t i03 = task_idx / (ne02 * ne01);
        int64_t i02 = (task_idx - i03 * ne02 * ne01) / ne01;
        int64_t i01 = (task_idx - i03 * ne02 * ne01 - i02 * ne01);

        auto * p_input       = (float *) (input + i01 * nb01 + i02 * nb02 + i03 * nb03);
        auto * p_output      = (float *) (output + i01 * nb1 + i02 * nb2 + i03 * nb3);
        auto * p_temp_output = p_output;

        size_t       gvl    = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t sum_sq = __riscv_vfmv_v_f_f32m4(0.f, gvl);
        int64_t      length = hidden_size;
        while (length > 0) {
            gvl                   = __riscv_vsetvl_e32m4(length);
            vfloat32m4_t src_data = __riscv_vle32_v_f32m4(p_input, gvl);
            sum_sq                = __riscv_vfmacc_vv_f32m4(sum_sq, src_data, src_data, gvl);
            __riscv_vse32_v_f32m4(p_temp_output, src_data, gvl);

            p_input += gvl;
            p_temp_output += gvl;
            length -= gvl;
        }

        gvl                 = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t zero_v = __riscv_vfmv_v_f_f32m1(0.f, gvl);
        vfloat32m1_t mean_square_v =
            __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(sum_sq, 0), __riscv_vget_v_f32m4_f32m1(sum_sq, 1), gvl);

        mean_square_v = __riscv_vfadd_vv_f32m1(mean_square_v, __riscv_vget_v_f32m4_f32m1(sum_sq, 2), gvl);
        mean_square_v = __riscv_vfadd_vv_f32m1(mean_square_v, __riscv_vget_v_f32m4_f32m1(sum_sq, 3), gvl);
        mean_square_v = __riscv_vfredusum_vs_f32m1_f32m1(mean_square_v, zero_v, gvl);

        float mean_square = __riscv_vfmv_f_s_f32m1_f32(mean_square_v);
        mean_square /= hidden_size;

        mean_square = sqrt(mean_square + epsilon);

        mean_square   = 1.0f / mean_square;
        length        = hidden_size;
        p_temp_output = p_output;

        while (length > 0) {
            gvl                   = __riscv_vsetvl_e32m4(length);
            vfloat32m4_t src_data = __riscv_vle32_v_f32m4(p_temp_output, gvl);
            src_data              = __riscv_vfmul_vf_f32m4(src_data, mean_square, gvl);
            __riscv_vse32_v_f32m4(p_output, src_data, gvl);
            p_temp_output += gvl;
            p_output += gvl;
            length -= gvl;
        }
    }
}

template <size_t MB_ROWS>
void quantize_a_nrow_i8_ref(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    int64_t a_blk_stride        = q8_blk_size(blk_len, true);
    int64_t a_nrow_block_stride = a_blk_stride * MB_ROWS;
    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
        float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
        int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * MB_ROWS);
        int8_t *  quant_a_blk =
            reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) * MB_ROWS + sizeof(int16_t) * MB_ROWS);

        for (size_t row = 0; row < MB_ROWS; row++) {
            float max_abs_a = 0.0f;
            for (size_t bk = 0; bk < blk_len; bk++) {
                max_abs_a = std::max(max_abs_a, std::abs(a_ptr[row * count_k + k + bk]));
            }

            float rep_scale_a = ((1 << 7) - 1) / max_abs_a;
            scale_a_ptr[row]  = 1 / rep_scale_a;

            int16_t a_sum = 0;
            for (size_t bk = 0; bk < blk_len; bk++) {
                const int8_t quantized = static_cast<int8_t>(
                    std::clamp(std::nearbyintf(a_ptr[row * count_k + k + bk] * rep_scale_a), -128.0f, 127.0f));
                quant_a_blk[row * blk_len + bk] = quantized;
                a_sum += quantized;
            }
            a_sum_ptr[row] = -a_sum;
        }
    }
}

template <size_t MB_ROWS>
void quantize_a_nrow_i8_hp_ref(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    const size_t     subblk_count = blk_len / k_subblk_len;

    GGML_ASSERT(blk_len == 256);

    float   scale_temp[8]       = { 0.0f };
    int64_t a_blk_stride        = q8_hp_blk_size(blk_len, true, true);
    int64_t a_nrow_block_stride = a_blk_stride * MB_ROWS;
    int64_t a_subblk_stride     = q8_hp_blk_size(k_subblk_len, false, false) * MB_ROWS;

    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
        _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);

        float scale_avg = 0.0f;
        for (size_t kk = 0; kk < subblk_count; kk++) {
            float max_abs_a = 0.0f;
            for (size_t row = 0; row < MB_ROWS; row++) {
                for (size_t bk = 0; bk < k_subblk_len; bk++) {
                    max_abs_a = std::max(max_abs_a, std::abs(a_ptr[row * count_k + k + bk + kk * k_subblk_len]));
                }
            }
            scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
            scale_avg += scale_temp[kk];
        }

        scale_avg /= subblk_count;
        float scale_factor = 1.0f / scale_avg;

        _Float16 * scale_avg_ptr =
            reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * MB_ROWS);
        scale_avg_ptr[0] = scale_avg;

        for (size_t kk = 0; kk < subblk_count; kk++) {
            uint8_t *  a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
            _Float16 * scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
            int8_t *   quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * MB_ROWS);

            scale_a_ptr[0] = static_cast<_Float16>(scale_temp[kk] * scale_factor);

            const float rep_scale_a = 1.0f / scale_temp[kk];

            for (size_t row = 0; row < MB_ROWS; row++) {
                int16_t a_sum = 0;
                for (size_t bk = 0; bk < k_subblk_len; bk++) {
                    const int8_t quantized = static_cast<int8_t>(
                        std::clamp(std::nearbyintf(a_ptr[row * count_k + k + bk + kk * k_subblk_len] * rep_scale_a),
                                   -128.0f, 127.0f));
                    quant_a_blk[row * k_subblk_len + bk] = quantized;
                    a_sum += quantized;
                }
                a_sum_ptr[row * subblk_count + kk] = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);
            }
        }
    }
}

template <size_t MB_ROWS>
void quantize_a_nrow_i8k_ref(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    int64_t a_blk_stride        = q8k_blk_size(256);
    int64_t a_nrow_block_stride = a_blk_stride * MB_ROWS;
    int64_t a_sum_size          = 256 / 16;

    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
        float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
        int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * MB_ROWS);
        int8_t *  quant_a_blk =
            reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) * MB_ROWS + sizeof(int16_t) * a_sum_size * MB_ROWS);

        for (size_t row = 0; row < MB_ROWS; row++) {
            float max_a     = 0.0f;
            float max_abs_a = 0.0f;
            for (size_t bk = 0; bk < blk_len; bk++) {
                float ax = std::abs(a_ptr[row * count_k + k + bk]);
                if (ax > max_abs_a) {
                    max_abs_a = ax;
                    max_a     = a_ptr[row * count_k + k + bk];
                }
            }

            if (!max_abs_a) {
                scale_a_ptr[row] = 0;
                for (size_t bki = 0; bki < a_sum_size; bki++) {
                    for (size_t bk = bki * 16; bk < (bki + 1) * 16; bk++) {
                        quant_a_blk[row * blk_len + bk] = 0;
                    }
                    a_sum_ptr[row * a_sum_size + bki] = 0;
                }
                continue;
            }

            float rep_scale_a = ((1 << 7) - 1) / max_abs_a;
            scale_a_ptr[row]  = 1 / rep_scale_a;

            for (size_t bki = 0; bki < a_sum_size; bki++) {
                int16_t a_sum = 0;
                for (size_t bk = bki * 16; bk < (bki + 1) * 16; bk++) {
                    const int8_t quantized = static_cast<int8_t>(
                        std::clamp(std::nearbyintf(a_ptr[row * count_k + k + bk] * rep_scale_a), -128.0f, 127.0f));
                    quant_a_blk[row * blk_len + bk] = quantized;
                    a_sum += quantized;
                }
                a_sum_ptr[row * a_sum_size + bki] = -a_sum;
            }
        }
    }
}

void quantize_a_i8_r1(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 32);
    int64_t a_blk_stride = q8_blk_size(blk_len, true);
    size_t  vlenb        = __riscv_vlenb();

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float));
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) + sizeof(int16_t));

            size_t       vl      = __riscv_vsetvl_e32m1(blk_len);
            vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + k, vl);
            vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

            vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
            float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[0]    = scale_a;

            vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
            vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
            vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

            vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
            int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
            a_sum_ptr[0]       = -a_sum;

            __riscv_vse8_v_i8mf4(quant_a_blk, v_a_quant_i8, vl);
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float));
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) + sizeof(int16_t));

            size_t       vl      = __riscv_vsetvl_e32m4(blk_len);
            vfloat32m4_t v_a     = __riscv_vle32_v_f32m4(a_ptr + k, vl);
            vfloat32m4_t v_a_abs = __riscv_vfabs_v_f32m4(v_a, vl);

            vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_a_abs, tmp, vl);
            float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[0]    = scale_a;

            vfloat32m4_t v_a_scale    = __riscv_vfmul_vf_f32m4(v_a, rep_scale_a, vl);
            vint16m2_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a_scale, vl);
            vint8m1_t    v_a_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a_quant, vl);

            vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a_quant_i8, tmp_sum, vl);
            int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
            a_sum_ptr[0]       = -a_sum;

            __riscv_vse8_v_i8m1(quant_a_blk, v_a_quant_i8, vl);
        }
    } else {
        quantize_a_nrow_i8_ref<1>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void quantize_a_i8_r4(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 32);
    int64_t a_blk_stride        = q8_blk_size(blk_len, true);
    int64_t a_nrow_block_stride = a_blk_stride * 4;
    size_t  vlenb               = __riscv_vlenb();

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) * 4 + sizeof(int16_t) * 4);

            for (size_t mi = 0; mi < 4; mi++) {
                size_t       vl      = __riscv_vsetvl_e32m1(blk_len);
                vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + mi * count_k + k, vl);
                vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                float scale_a     = max_abs_a / ((1 << 7) - 1);
                float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
                scale_a_ptr[mi]   = scale_a;

                vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[mi]      = -a_sum;

                __riscv_vse8_v_i8mf4(quant_a_blk + mi * blk_len, v_a_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
            int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) * 4 + sizeof(int16_t) * 4);

            for (size_t mi = 0; mi < 4; mi++) {
                size_t       vl      = __riscv_vsetvl_e32m4(blk_len);
                vfloat32m4_t v_a     = __riscv_vle32_v_f32m4(a_ptr + mi * count_k + k, vl);
                vfloat32m4_t v_a_abs = __riscv_vfabs_v_f32m4(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                float scale_a     = max_abs_a / ((1 << 7) - 1);
                float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
                scale_a_ptr[mi]   = scale_a;

                vfloat32m4_t v_a_scale    = __riscv_vfmul_vf_f32m4(v_a, rep_scale_a, vl);
                vint16m2_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a_scale, vl);
                vint8m1_t    v_a_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[mi]      = -a_sum;

                __riscv_vse8_v_i8m1(quant_a_blk + mi * blk_len, v_a_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8_ref<4>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void quantize_a_i8_r1_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    GGML_ASSERT(blk_len == 256);

    constexpr size_t subblk_count             = 256 / k_subblk_len;
    int64_t          a_blk_stride             = q8_hp_blk_size(blk_len, true, true);
    int64_t          a_subblk_stride          = q8_hp_blk_size(k_subblk_len, false, false);
    size_t           vlenb                    = __riscv_vlenb();
    float            scale_temp[subblk_count] = { 0.0f };

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            _Float16 * a_sum_ptr     = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_blk_stride - sizeof(_Float16));
            float      scale_avg     = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr = a_ptr + k + kk * k_subblk_len;

                size_t       vl      = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_src_ptr, vl);
                vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16));
                const float * a_src_ptr     = a_ptr + k + kk * k_subblk_len;

                size_t       vl          = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a         = __riscv_vle32_v_f32m1(a_src_ptr, vl);
                float        rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]           = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[kk]      = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8mf4(quant_a_blk, v_a_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            _Float16 * a_sum_ptr     = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_blk_stride - sizeof(_Float16));
            float      scale_avg     = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr = a_ptr + k + kk * k_subblk_len;

                size_t       vl      = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a     = __riscv_vle32_v_f32m4(a_src_ptr, vl);
                vfloat32m4_t v_a_abs = __riscv_vfabs_v_f32m4(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16));
                const float * a_src_ptr     = a_ptr + k + kk * k_subblk_len;

                size_t       vl          = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a         = __riscv_vle32_v_f32m4(a_src_ptr, vl);
                float        rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]           = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m4_t v_a_scale    = __riscv_vfmul_vf_f32m4(v_a, rep_scale_a, vl);
                vint16m2_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a_scale, vl);
                vint8m1_t    v_a_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[kk]      = static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8m1(quant_a_blk, v_a_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8_hp_ref<1>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void quantize_a_i8_r4_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    GGML_ASSERT(blk_len == 256);

    constexpr size_t subblk_count             = 256 / k_subblk_len;
    int64_t          a_blk_stride             = q8_hp_blk_size(blk_len, true, true);
    int64_t          a_nrow_block_stride      = a_blk_stride * 4;
    int64_t          a_subblk_stride          = q8_hp_blk_size(k_subblk_len, false, false) * 4;
    size_t           vlenb                    = __riscv_vlenb();
    float            scale_temp[subblk_count] = { 0.0f };

    if (vlenb == 128) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr =
                reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * 4);
            float scale_avg = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr0 = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1 = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2 = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3 = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl       = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a0     = __riscv_vle32_v_f32m1(a_src_ptr0, vl);
                vfloat32m1_t v_a1     = __riscv_vle32_v_f32m1(a_src_ptr1, vl);
                vfloat32m1_t v_a2     = __riscv_vle32_v_f32m1(a_src_ptr2, vl);
                vfloat32m1_t v_a3     = __riscv_vle32_v_f32m1(a_src_ptr3, vl);
                vfloat32m1_t v_a0_abs = __riscv_vfabs_v_f32m1(v_a0, vl);
                vfloat32m1_t v_a1_abs = __riscv_vfabs_v_f32m1(v_a1, vl);
                vfloat32m1_t v_a2_abs = __riscv_vfabs_v_f32m1(v_a2, vl);
                vfloat32m1_t v_a3_abs = __riscv_vfabs_v_f32m1(v_a3, vl);

                vfloat32m1_t v_max_abs = __riscv_vfmax_vv_f32m1(v_a0_abs, v_a1_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m1(v_max_abs, v_a2_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m1(v_max_abs, v_a3_abs, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * 4);
                const float * a_src_ptr0    = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1    = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2    = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3    = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl   = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a0 = __riscv_vle32_v_f32m1(a_src_ptr0, vl);
                vfloat32m1_t v_a1 = __riscv_vle32_v_f32m1(a_src_ptr1, vl);
                vfloat32m1_t v_a2 = __riscv_vle32_v_f32m1(a_src_ptr2, vl);
                vfloat32m1_t v_a3 = __riscv_vle32_v_f32m1(a_src_ptr3, vl);

                float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]    = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m1_t v_a0_scale    = __riscv_vfmul_vf_f32m1(v_a0, rep_scale_a, vl);
                vfloat32m1_t v_a1_scale    = __riscv_vfmul_vf_f32m1(v_a1, rep_scale_a, vl);
                vfloat32m1_t v_a2_scale    = __riscv_vfmul_vf_f32m1(v_a2, rep_scale_a, vl);
                vfloat32m1_t v_a3_scale    = __riscv_vfmul_vf_f32m1(v_a3, rep_scale_a, vl);
                vint16mf2_t  v_a0_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a0_scale, vl);
                vint16mf2_t  v_a1_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a1_scale, vl);
                vint16mf2_t  v_a2_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a2_scale, vl);
                vint16mf2_t  v_a3_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a3_scale, vl);
                vint8mf4_t   v_a0_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a0_quant, vl);
                vint8mf4_t   v_a1_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a1_quant, vl);
                vint8mf4_t   v_a2_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a2_quant, vl);
                vint8mf4_t   v_a3_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a3_quant, vl);

                vint16m1_t tmp_sum0 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum1 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum2 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum3 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a0_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a0_quant_i8, tmp_sum0, vl);
                vint16m1_t v_a1_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a1_quant_i8, tmp_sum1, vl);
                vint16m1_t v_a2_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a2_quant_i8, tmp_sum2, vl);
                vint16m1_t v_a3_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a3_quant_i8, tmp_sum3, vl);

                a_sum_ptr[0 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a0_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[1 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a1_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[2 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a2_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[3 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a3_sum)) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8mf4(quant_a_blk + 0 * k_subblk_len, v_a0_quant_i8, vl);
                __riscv_vse8_v_i8mf4(quant_a_blk + 1 * k_subblk_len, v_a1_quant_i8, vl);
                __riscv_vse8_v_i8mf4(quant_a_blk + 2 * k_subblk_len, v_a2_quant_i8, vl);
                __riscv_vse8_v_i8mf4(quant_a_blk + 3 * k_subblk_len, v_a3_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
            _Float16 * scale_avg_ptr =
                reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * 4);
            float scale_avg = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                const float * a_src_ptr0 = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1 = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2 = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3 = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl   = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a0 = __riscv_vle32_v_f32m4(a_src_ptr0, vl);
                vfloat32m4_t v_a1 = __riscv_vle32_v_f32m4(a_src_ptr1, vl);
                vfloat32m4_t v_a2 = __riscv_vle32_v_f32m4(a_src_ptr2, vl);
                vfloat32m4_t v_a3 = __riscv_vle32_v_f32m4(a_src_ptr3, vl);

                vfloat32m4_t v_a0_abs = __riscv_vfabs_v_f32m4(v_a0, vl);
                vfloat32m4_t v_a1_abs = __riscv_vfabs_v_f32m4(v_a1, vl);
                vfloat32m4_t v_a2_abs = __riscv_vfabs_v_f32m4(v_a2, vl);
                vfloat32m4_t v_a3_abs = __riscv_vfabs_v_f32m4(v_a3, vl);

                vfloat32m4_t v_max_abs = __riscv_vfmax_vv_f32m4(v_a0_abs, v_a1_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m4(v_max_abs, v_a2_abs, vl);
                v_max_abs              = __riscv_vfmax_vv_f32m4(v_max_abs, v_a3_abs, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m4_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? 1.0f / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                uint8_t *     a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
                _Float16 *    scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
                int8_t *      quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * 4);
                const float * a_src_ptr0    = a_ptr + 0 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr1    = a_ptr + 1 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr2    = a_ptr + 2 * count_k + k + kk * k_subblk_len;
                const float * a_src_ptr3    = a_ptr + 3 * count_k + k + kk * k_subblk_len;

                size_t       vl   = __riscv_vsetvl_e32m4(k_subblk_len);
                vfloat32m4_t v_a0 = __riscv_vle32_v_f32m4(a_src_ptr0, vl);
                vfloat32m4_t v_a1 = __riscv_vle32_v_f32m4(a_src_ptr1, vl);
                vfloat32m4_t v_a2 = __riscv_vle32_v_f32m4(a_src_ptr2, vl);
                vfloat32m4_t v_a3 = __riscv_vle32_v_f32m4(a_src_ptr3, vl);

                float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]    = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                vfloat32m4_t v_a0_scale    = __riscv_vfmul_vf_f32m4(v_a0, rep_scale_a, vl);
                vfloat32m4_t v_a1_scale    = __riscv_vfmul_vf_f32m4(v_a1, rep_scale_a, vl);
                vfloat32m4_t v_a2_scale    = __riscv_vfmul_vf_f32m4(v_a2, rep_scale_a, vl);
                vfloat32m4_t v_a3_scale    = __riscv_vfmul_vf_f32m4(v_a3, rep_scale_a, vl);
                vint16m2_t   v_a0_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a0_scale, vl);
                vint16m2_t   v_a1_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a1_scale, vl);
                vint16m2_t   v_a2_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a2_scale, vl);
                vint16m2_t   v_a3_quant    = __riscv_vfncvt_x_f_w_i16m2(v_a3_scale, vl);
                vint8m1_t    v_a0_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a0_quant, vl);
                vint8m1_t    v_a1_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a1_quant, vl);
                vint8m1_t    v_a2_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a2_quant, vl);
                vint8m1_t    v_a3_quant_i8 = __riscv_vncvt_x_x_w_i8m1(v_a3_quant, vl);

                vint16m1_t tmp_sum0 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum1 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum2 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t tmp_sum3 = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a0_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a0_quant_i8, tmp_sum0, vl);
                vint16m1_t v_a1_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a1_quant_i8, tmp_sum1, vl);
                vint16m1_t v_a2_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a2_quant_i8, tmp_sum2, vl);
                vint16m1_t v_a3_sum = __riscv_vwredsum_vs_i8m1_i16m1(v_a3_quant_i8, tmp_sum3, vl);

                a_sum_ptr[0 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a0_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[1 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a1_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[2 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a2_sum)) * static_cast<_Float16>(8.0f);
                a_sum_ptr[3 * subblk_count + kk] =
                    static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a3_sum)) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8m1(quant_a_blk + 0 * k_subblk_len, v_a0_quant_i8, vl);
                __riscv_vse8_v_i8m1(quant_a_blk + 1 * k_subblk_len, v_a1_quant_i8, vl);
                __riscv_vse8_v_i8m1(quant_a_blk + 2 * k_subblk_len, v_a2_quant_i8, vl);
                __riscv_vse8_v_i8m1(quant_a_blk + 3 * k_subblk_len, v_a3_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8_hp_ref<4>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void quantize_a_i8_r1_k(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 256);
    constexpr int64_t a_blk_stride = q8k_blk_size(256);
    constexpr int64_t a_sum_size   = 256 / 16;
    size_t            vlenb        = __riscv_vlenb();

    if (vlenb == 128) {
        // vlen = 1024 bits, can process 32 float32 elements with m1
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float));
            int8_t *  quant_a_blk =
                reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) + sizeof(int16_t) * a_sum_size);

            // Find max absolute value across all 256 elements
            size_t       vl        = __riscv_vsetvl_e32m1(16);
            vfloat32m1_t v_max_abs = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            for (size_t bki = 0; bki < a_sum_size; bki++) {
                vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + k + bki * 16, vl);
                vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);
                v_max_abs            = __riscv_vfmax_vv_f32m1(v_a_abs, v_max_abs, vl);
            }
            vfloat32m1_t tmp         = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_local_max = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, tmp, vl);
            float        max_abs_a   = __riscv_vfmv_f_s_f32m1_f32(v_local_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[0]    = scale_a;

            // Quantize and compute sums for each 16-element group
            for (size_t bki = 0; bki < a_sum_size; bki++) {
                vfloat32m1_t v_a          = __riscv_vle32_v_f32m1(a_ptr + k + bki * 16, vl);
                vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[bki]     = -a_sum;

                __riscv_vse8_v_i8mf4(quant_a_blk + bki * 16, v_a_quant_i8, vl);
            }
        }
    } else if (vlenb == 32) {
        // vlen = 256 bits, can process 8 float32 elements with m1
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_blk_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float));
            int8_t *  quant_a_blk =
                reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) + sizeof(int16_t) * a_sum_size);

            // Find max absolute value across all 256 elements
            size_t       vl        = __riscv_vsetvl_e32m2(16);
            vfloat32m2_t v_max_abs = __riscv_vfmv_v_f_f32m2(0.0f, vl);

            for (size_t bki = 0; bki < a_sum_size; bki++) {
                vfloat32m2_t v_a     = __riscv_vle32_v_f32m2(a_ptr + k + bki * 16, vl);
                vfloat32m2_t v_a_abs = __riscv_vfabs_v_f32m2(v_a, vl);
                v_max_abs            = __riscv_vfmax_vv_f32m2(v_a_abs, v_max_abs, vl);
            }
            vfloat32m1_t tmp         = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_local_max = __riscv_vfredmax_vs_f32m2_f32m1(v_max_abs, tmp, vl);
            float        max_abs_a   = __riscv_vfmv_f_s_f32m1_f32(v_local_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[0]    = scale_a;

            // Quantize and compute sums for each 16-element group
            for (size_t bki = 0; bki < a_sum_size; bki++) {
                vfloat32m2_t v_a          = __riscv_vle32_v_f32m2(a_ptr + k + bki * 16, vl);
                vfloat32m2_t v_a_scale    = __riscv_vfmul_vf_f32m2(v_a, rep_scale_a, vl);
                vint16m1_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m1(v_a_scale, vl);
                vint8mf2_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf2(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf2_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[bki]     = -a_sum;

                __riscv_vse8_v_i8mf2(quant_a_blk + bki * 16, v_a_quant_i8, vl);
            }
        }
    } else {
        quantize_a_nrow_i8k_ref<1>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void quantize_a_i8_r4_k(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 256);
    constexpr int64_t a_blk_stride        = q8k_blk_size(256);
    constexpr int64_t a_nrow_block_stride = a_blk_stride * 4;
    constexpr int64_t a_sum_size          = 256 / 16;
    size_t            vlenb               = __riscv_vlenb();

    if (vlenb == 128) {
        // vlen = 1024 bits
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
            int8_t *  quant_a_blk =
                reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) * 4 + sizeof(int16_t) * a_sum_size * 4);

            for (size_t mi = 0; mi < 4; mi++) {
                // Find max absolute value across all 256 elements for this row
                size_t       vl        = __riscv_vsetvl_e32m1(16);
                vfloat32m1_t v_max_abs = __riscv_vfmv_v_f_f32m1(0.0f, vl);

                for (size_t bki = 0; bki < a_sum_size; bki++) {
                    vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + mi * count_k + k + bki * 16, vl);
                    vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);
                    v_max_abs            = __riscv_vfmax_vv_f32m1(v_a_abs, v_max_abs, vl);
                }
                vfloat32m1_t tmp         = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_local_max = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a   = __riscv_vfmv_f_s_f32m1_f32(v_local_max);

                float scale_a     = max_abs_a / ((1 << 7) - 1);
                float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
                scale_a_ptr[mi]   = scale_a;

                // Quantize and compute sums for each 16-element group
                for (size_t bki = 0; bki < a_sum_size; bki++) {
                    vfloat32m1_t v_a          = __riscv_vle32_v_f32m1(a_ptr + mi * count_k + k + bki * 16, vl);
                    vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                    vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                    vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                    vint16m1_t tmp_sum               = __riscv_vmv_v_x_i16m1(0, vl);
                    vint16m1_t v_a_sum               = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                    int16_t    a_sum                 = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                    a_sum_ptr[mi * a_sum_size + bki] = -a_sum;

                    __riscv_vse8_v_i8mf4(quant_a_blk + mi * blk_len + bki * 16, v_a_quant_i8, vl);
                }
            }
        }
    } else if (vlenb == 32) {
        // vlen = 256 bits
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
            float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
            int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
            int8_t *  quant_a_blk =
                reinterpret_cast<int8_t *>(quant_a_ptr + sizeof(float) * 4 + sizeof(int16_t) * a_sum_size * 4);

            for (size_t mi = 0; mi < 4; mi++) {
                // Find max absolute value across all 256 elements for this row
                size_t       vl        = __riscv_vsetvl_e32m2(16);
                vfloat32m2_t v_max_abs = __riscv_vfmv_v_f_f32m2(0.0f, vl);

                for (size_t bki = 0; bki < a_sum_size; bki++) {
                    vfloat32m2_t v_a     = __riscv_vle32_v_f32m2(a_ptr + mi * count_k + k + bki * 16, vl);
                    vfloat32m2_t v_a_abs = __riscv_vfabs_v_f32m2(v_a, vl);
                    v_max_abs            = __riscv_vfmax_vv_f32m2(v_a_abs, v_max_abs, vl);
                }
                vfloat32m1_t tmp         = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_local_max = __riscv_vfredmax_vs_f32m2_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a   = __riscv_vfmv_f_s_f32m1_f32(v_local_max);

                float scale_a     = max_abs_a / ((1 << 7) - 1);
                float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
                scale_a_ptr[mi]   = scale_a;

                // Quantize and compute sums for each 16-element group
                for (size_t bki = 0; bki < a_sum_size; bki++) {
                    vfloat32m2_t v_a          = __riscv_vle32_v_f32m2(a_ptr + mi * count_k + k + bki * 16, vl);
                    vfloat32m2_t v_a_scale    = __riscv_vfmul_vf_f32m2(v_a, rep_scale_a, vl);
                    vint16m1_t   v_a_quant    = __riscv_vfncvt_x_f_w_i16m1(v_a_scale, vl);
                    vint8mf2_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf2(v_a_quant, vl);

                    vint16m1_t tmp_sum               = __riscv_vmv_v_x_i16m1(0, vl);
                    vint16m1_t v_a_sum               = __riscv_vwredsum_vs_i8mf2_i16m1(v_a_quant_i8, tmp_sum, vl);
                    int16_t    a_sum                 = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                    a_sum_ptr[mi * a_sum_size + bki] = -a_sum;

                    __riscv_vse8_v_i8mf2(quant_a_blk + mi * blk_len + bki * 16, v_a_quant_i8, vl);
                }
            }
        }
    } else {
        quantize_a_nrow_i8k_ref<4>(blk_len, a_ptr, count_k, quant_a_ptr);
    }
}

void forward_cpy_with_permute(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;
    const int           ith  = ctx.ith;
    const int           nth  = ctx.nth;

    // [batch, m, n] -> [batch, n, m]
    int64_t batch = src0->ne[2] * src0->ne[3];
    // The source is a transposed view: ne[0] is the physical row count.
    int64_t m     = src0->ne[0];
    int64_t n     = src0->ne[1];

    int64_t batch_stride = src0->nb[2];
    int64_t m_src_stride = src0->nb[0];
    int64_t n_src_stride = src0->nb[1];
    int64_t n_dst_stride = n_src_stride * m;

    permute_transpose_impl(src0, dst, batch, m, n, batch_stride, m_src_stride, n_src_stride, n_dst_stride, ith, nth);
}

void forward_cont_with_permute(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;
    const int           ith  = ctx.ith;
    const int           nth  = ctx.nth;

    // [batch, m, n] -> [batch, n, m]
    int64_t batch = dst->ne[2] * dst->ne[3];
    int64_t n     = dst->ne[1];
    int64_t m     = dst->ne[0];

    int64_t batch_stride = dst->nb[2];
    int64_t m_src_stride = src0->nb[0];
    int64_t n_src_stride = src0->nb[1];
    int64_t n_dst_stride = dst->nb[1];

    permute_transpose_impl(src0, dst, batch, m, n, batch_stride, m_src_stride, n_src_stride, n_dst_stride, ith, nth);
}

void forward_norm_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    int ith = ctx.ith;
    int nth = ctx.nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float epsilon = *((float *) dst->op_params);

    GGML_ASSERT(epsilon > 0.0f);

    auto * input  = (char *) src0->data;
    auto * output = (char *) dst->data;

    const auto hidden_size     = ne00;
    const auto task_count      = ne01 * ne02 * ne03;
    const auto task_per_thread = (task_count + nth - 1) / nth;

    const auto task_begin = ith * task_per_thread;
    const auto task_end   = std::min((ith + 1) * task_per_thread, task_count);

    for (auto task_idx = task_begin; task_idx < task_end; task_idx++) {
        int64_t i03 = task_idx / (ne02 * ne01);
        int64_t i02 = (task_idx - i03 * ne02 * ne01) / ne01;
        int64_t i01 = (task_idx - i03 * ne02 * ne01 - i02 * ne01);

        auto * p_input       = (float *) (input + i01 * nb01 + i02 * nb02 + i03 * nb03);
        auto * p_output      = (float *) (output + i01 * nb1 + i02 * nb2 + i03 * nb3);
        auto * p_temp_output = p_output;

        size_t       gvl    = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t sum    = __riscv_vfmv_v_f_f32m4(0.f, gvl);
        vfloat32m4_t sum_sq = __riscv_vfmv_v_f_f32m4(0.f, gvl);
        int64_t      length = hidden_size;
        while (length > 0) {
            gvl                   = __riscv_vsetvl_e32m4(length);
            // load data
            vfloat32m4_t src_data = __riscv_vle32_v_f32m4(p_input, gvl);

            sum    = __riscv_vfadd_vv_f32m4(sum, src_data, gvl);
            sum_sq = __riscv_vfmacc_vv_f32m4(sum_sq, src_data, src_data, gvl);

            __riscv_vse32_v_f32m4(p_temp_output, src_data, gvl);

            p_input += gvl;
            p_temp_output += gvl;
            length -= gvl;
        }

        gvl = __riscv_vsetvlmax_e32m1();

        float        mean   = 0.f;
        vfloat32m1_t zero_v = __riscv_vfmv_v_f_f32m1(0.f, gvl);
        vfloat32m1_t mean_v =
            __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(sum, 0), __riscv_vget_v_f32m4_f32m1(sum, 1), gvl);
        mean_v = __riscv_vfadd_vv_f32m1(mean_v, __riscv_vget_v_f32m4_f32m1(sum, 2), gvl);
        mean_v = __riscv_vfadd_vv_f32m1(mean_v, __riscv_vget_v_f32m4_f32m1(sum, 3), gvl);
        mean_v = __riscv_vfredusum_vs_f32m1_f32m1(mean_v, zero_v, gvl);
        mean   = __riscv_vfmv_f_s_f32m1_f32(mean_v);
        mean /= hidden_size;

        vfloat32m1_t mean_square_v =
            __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(sum_sq, 0), __riscv_vget_v_f32m4_f32m1(sum_sq, 1), gvl);
        mean_square_v = __riscv_vfadd_vv_f32m1(mean_square_v, __riscv_vget_v_f32m4_f32m1(sum_sq, 2), gvl);
        mean_square_v = __riscv_vfadd_vv_f32m1(mean_square_v, __riscv_vget_v_f32m4_f32m1(sum_sq, 3), gvl);
        mean_square_v = __riscv_vfredusum_vs_f32m1_f32m1(mean_square_v, zero_v, gvl);

        float mean_square = __riscv_vfmv_f_s_f32m1_f32(mean_square_v);
        mean_square /= hidden_size;
        mean_square = sqrt(mean_square - mean * mean + epsilon);

        mean_square   = 1.0f / mean_square;
        length        = hidden_size;
        p_temp_output = p_output;

        while (length > 0) {
            gvl                   = __riscv_vsetvl_e32m4(length);
            vfloat32m4_t src_data = __riscv_vle32_v_f32m4(p_temp_output, gvl);
            src_data              = __riscv_vfsub_vf_f32m4(src_data, mean, gvl);
            src_data              = __riscv_vfmul_vf_f32m4(src_data, mean_square, gvl);
            __riscv_vse32_v_f32m4(p_output, src_data, gvl);
            p_temp_output += gvl;
            p_output += gvl;
            length -= gvl;
        }
    }
}

template <ggml_op op_type, typename T> void forward_binary(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    ggml_tensor *       dst  = op;
    GGML_ASSERT(ggml_can_repeat(src1, src0) && ggml_are_same_shape(src0, dst));

    auto src0_rows = ggml_nrows(src0);
    auto src1_rows = ggml_nrows(src1);

    int ith = ctx.ith;
    int nth = ctx.nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(T));
    GGML_ASSERT(nb00 == sizeof(T));

    const int64_t nr  = ggml_nrows(src0);
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    auto compute_func_vv = [&](int64_t blk_len, int64_t r, T * src0_ptr, T * src1_ptr, T * dst_ptr) {
        int64_t idx = 0;
        if constexpr (op_type == GGML_OP_ADD) {
            if constexpr (std::is_same_v<T, float>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e32m4(blk_len);
                    vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + idx + r, vl);
                    vfloat32m4_t rhs = __riscv_vle32_v_f32m4(src1_ptr + idx, vl);
                    vfloat32m4_t res = __riscv_vfadd_vv_f32m4(lhs, rhs, vl);
                    __riscv_vse32_v_f32m4(dst_ptr + idx + r, res, vl);
                }
            } else if constexpr (std::is_same_v<T, _Float16>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e16m4(blk_len);
                    vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + idx + r), vl);
                    vfloat16m4_t rhs = __riscv_vle16_v_f16m4((src1_ptr + idx), vl);
                    vfloat16m4_t res = __riscv_vfadd_vv_f16m4(lhs, rhs, vl);
                    __riscv_vse16_v_f16m4((dst_ptr + idx + r), res, vl);
                }
            } else {
                GGML_ABORT("fatal error");
            }
        } else if constexpr (op_type == GGML_OP_SUB) {
            if constexpr (std::is_same_v<T, float>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e32m4(blk_len);
                    vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + idx + r, vl);
                    vfloat32m4_t rhs = __riscv_vle32_v_f32m4(src1_ptr + idx, vl);
                    vfloat32m4_t res = __riscv_vfsub_vv_f32m4(lhs, rhs, vl);
                    __riscv_vse32_v_f32m4(dst_ptr + idx + r, res, vl);
                }
            } else if constexpr (std::is_same_v<T, _Float16>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e16m4(blk_len);
                    vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + idx + r), vl);
                    vfloat16m4_t rhs = __riscv_vle16_v_f16m4((src1_ptr + idx), vl);
                    vfloat16m4_t res = __riscv_vfsub_vv_f16m4(lhs, rhs, vl);
                    __riscv_vse16_v_f16m4((dst_ptr + idx + r), res, vl);
                }
            } else {
                GGML_ABORT("fatal error");
            }
        } else if constexpr (op_type == GGML_OP_MUL) {
            if constexpr (std::is_same_v<T, float>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e32m4(blk_len);
                    vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + idx + r, vl);
                    vfloat32m4_t rhs = __riscv_vle32_v_f32m4(src1_ptr + idx, vl);
                    vfloat32m4_t res = __riscv_vfmul_vv_f32m4(lhs, rhs, vl);
                    __riscv_vse32_v_f32m4(dst_ptr + idx + r, res, vl);
                }
            } else if constexpr (std::is_same_v<T, _Float16>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e16m4(blk_len);
                    vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + idx + r), vl);
                    vfloat16m4_t rhs = __riscv_vle16_v_f16m4((src1_ptr + idx), vl);
                    vfloat16m4_t res = __riscv_vfmul_vv_f16m4(lhs, rhs, vl);
                    __riscv_vse16_v_f16m4((dst_ptr + idx + r), res, vl);
                }
            } else {
                GGML_ABORT("fatal error");
            }
        } else if constexpr (op_type == GGML_OP_DIV) {
            if constexpr (std::is_same_v<T, float>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e32m4(blk_len);
                    vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + idx + r, vl);
                    vfloat32m4_t rhs = __riscv_vle32_v_f32m4(src1_ptr + idx, vl);
                    vfloat32m4_t res = __riscv_vfdiv_vv_f32m4(lhs, rhs, vl);
                    __riscv_vse32_v_f32m4(dst_ptr + idx + r, res, vl);
                }
            } else if constexpr (std::is_same_v<T, _Float16>) {
                for (size_t vl; blk_len > 0; blk_len -= vl, idx += vl) {
                    vl               = __riscv_vsetvl_e16m4(blk_len);
                    vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + idx + r), vl);
                    vfloat16m4_t rhs = __riscv_vle16_v_f16m4((src1_ptr + idx), vl);
                    vfloat16m4_t res = __riscv_vfdiv_vv_f16m4(lhs, rhs, vl);
                    __riscv_vse16_v_f16m4((dst_ptr + idx + r), res, vl);
                }
            } else {
                GGML_ABORT("fatal error");
            }
        } else {
            GGML_ABORT("fatal error");
        }
    };

    if (src0_rows == src1_rows && src0_rows == 1 && ne00 == ne10) {
        int64_t task_per_thread = (ne00 + nth - 1) / nth;
        int64_t task_begin      = ith * task_per_thread;
        int64_t task_end        = std::min((ith + 1) * task_per_thread, ne00);

        T * dst_ptr  = ((T *) dst->data) + task_begin;
        T * src0_ptr = ((T *) src0->data) + task_begin;
        T * src1_ptr = ((T *) src1->data) + task_begin;

        compute_func_vv(task_end - task_begin, 0, src0_ptr, src1_ptr, dst_ptr);
    } else if (ne10 > 1) {
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t i03 = ir / (ne02 * ne01);
            const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
            const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

            const int64_t i13 = i03 % ne13;
            const int64_t i12 = i02 % ne12;
            const int64_t i11 = i01 % ne11;

            T * dst_ptr  = (T *) ((char *) dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1);
            T * src0_ptr = (T *) ((char *) src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);
            T * src1_ptr = (T *) ((char *) src1->data + i13 * nb13 + i12 * nb12 + i11 * nb11);

            // src1 is broadcastable across src0 and dst in i1, i2, i3
            for (int64_t r = 0; r < ne00; r += ne10) {
                compute_func_vv(ne10, r, src0_ptr, src1_ptr, dst_ptr);
            }
        }
    } else {
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const int64_t i03 = ir / (ne02 * ne01);
            const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
            const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

            const int64_t i13 = i03 % ne13;
            const int64_t i12 = i02 % ne12;
            const int64_t i11 = i01 % ne11;

            T * dst_ptr  = (T *) ((char *) dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1);
            T * src0_ptr = (T *) ((char *) src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);
            T * src1_ptr = (T *) ((char *) src1->data + i13 * nb13 + i12 * nb12 + i11 * nb11);

            T       rhs_scalar = src1_ptr[0];
            int64_t blk_len    = ne00;
            int64_t r          = 0;

            for (size_t vl; blk_len > 0; blk_len -= vl, r += vl) {
                if constexpr (op_type == GGML_OP_ADD) {
                    if constexpr (std::is_same_v<T, float>) {
                        vl               = __riscv_vsetvl_e32m4(blk_len);
                        vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + r, vl);
                        vfloat32m4_t res = __riscv_vfadd_vf_f32m4(lhs, rhs_scalar, vl);
                        __riscv_vse32_v_f32m4(dst_ptr + r, res, vl);
                    } else if constexpr (std::is_same_v<T, _Float16>) {
                        vl               = __riscv_vsetvl_e16m4(blk_len);
                        vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + r), vl);
                        vfloat16m4_t res = __riscv_vfadd_vf_f16m4(lhs, rhs_scalar, vl);
                        __riscv_vse16_v_f16m4((dst_ptr + r), res, vl);
                    } else {
                        GGML_ABORT("fatal error");
                    }
                } else if constexpr (op_type == GGML_OP_SUB) {
                    if constexpr (std::is_same_v<T, float>) {
                        vl               = __riscv_vsetvl_e32m4(blk_len);
                        vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + r, vl);
                        vfloat32m4_t res = __riscv_vfsub_vf_f32m4(lhs, rhs_scalar, vl);
                        __riscv_vse32_v_f32m4(dst_ptr + r, res, vl);
                    } else if constexpr (std::is_same_v<T, _Float16>) {
                        vl               = __riscv_vsetvl_e16m4(blk_len);
                        vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + r), vl);
                        vfloat16m4_t res = __riscv_vfsub_vf_f16m4(lhs, rhs_scalar, vl);
                        __riscv_vse16_v_f16m4((dst_ptr + r), res, vl);
                    } else {
                        GGML_ABORT("fatal error");
                    }
                } else if constexpr (op_type == GGML_OP_MUL) {
                    if constexpr (std::is_same_v<T, float>) {
                        vl               = __riscv_vsetvl_e32m4(blk_len);
                        vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + r, vl);
                        vfloat32m4_t res = __riscv_vfmul_vf_f32m4(lhs, rhs_scalar, vl);
                        __riscv_vse32_v_f32m4(dst_ptr + r, res, vl);
                    } else if constexpr (std::is_same_v<T, _Float16>) {
                        vl               = __riscv_vsetvl_e16m4(blk_len);
                        vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + r), vl);
                        vfloat16m4_t res = __riscv_vfmul_vf_f16m4(lhs, rhs_scalar, vl);
                        __riscv_vse16_v_f16m4((dst_ptr + r), res, vl);
                    } else {
                        GGML_ABORT("fatal error");
                    }
                } else if constexpr (op_type == GGML_OP_DIV) {
                    if constexpr (std::is_same_v<T, float>) {
                        vl               = __riscv_vsetvl_e32m4(blk_len);
                        vfloat32m4_t lhs = __riscv_vle32_v_f32m4(src0_ptr + r, vl);
                        vfloat32m4_t res = __riscv_vfdiv_vf_f32m4(lhs, rhs_scalar, vl);
                        __riscv_vse32_v_f32m4(dst_ptr + r, res, vl);
                    } else if constexpr (std::is_same_v<T, _Float16>) {
                        vl               = __riscv_vsetvl_e16m4(blk_len);
                        vfloat16m4_t lhs = __riscv_vle16_v_f16m4((src0_ptr + r), vl);
                        vfloat16m4_t res = __riscv_vfdiv_vf_f16m4(lhs, rhs_scalar, vl);
                        __riscv_vse16_v_f16m4((dst_ptr + r), res, vl);
                    } else {
                        GGML_ABORT("fatal error");
                    }
                } else {
                    GGML_ABORT("fatal error");
                }
            }
        }
    }
}

template <typename T> void forward_sum_rows(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    const int ith = ctx.ith;
    const int nth = ctx.nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    int64_t n_task          = ne01 * ne02 * ne03;
    int64_t task_per_thread = (n_task + nth - 1) / nth;
    int64_t ir_start        = ith * task_per_thread;
    int64_t ir_end          = std::min(ir_start + task_per_thread, n_task);

    for (int64_t ir = ir_start; ir < ir_end; ir++) {
        const int64_t i3 = ir / (ne02 * ne01);
        const int64_t i2 = (ir - i3 * ne02 * ne01) / ne01;
        const int64_t i1 = (ir - i3 * ne02 * ne01 - i2 * ne01);

        T * src_row = (T *) ((char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
        T * dst_row = (T *) ((char *) op->data + i1 * nb1 + i2 * nb2 + i3 * nb3);

        float row_sum = 0;

        if constexpr (std::is_same_v<T, float>) {
            size_t        gvl     = __riscv_vsetvlmax_e32m4();
            vfloat32m4_t  acc_vec = __riscv_vfmv_v_f_f32m4(0.0f, gvl);
            int64_t       length  = ne00;
            const float * p_data  = src_row;

            while (length > 0) {
                size_t       vl  = __riscv_vsetvl_e32m4(length);
                vfloat32m4_t vec = __riscv_vle32_v_f32m4(p_data, vl);
                acc_vec          = __riscv_vfadd_vv_f32m4(acc_vec, vec, vl);
                p_data += vl;
                length -= vl;
            }

            gvl                 = __riscv_vsetvlmax_e32m1();
            vfloat32m1_t zero_v = __riscv_vfmv_v_f_f32m1(0.0f, gvl);
            vfloat32m1_t sum_v  = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(acc_vec, 0),
                                                         __riscv_vget_v_f32m4_f32m1(acc_vec, 1), gvl);
            sum_v               = __riscv_vfadd_vv_f32m1(sum_v, __riscv_vget_v_f32m4_f32m1(acc_vec, 2), gvl);
            sum_v               = __riscv_vfadd_vv_f32m1(sum_v, __riscv_vget_v_f32m4_f32m1(acc_vec, 3), gvl);
            sum_v               = __riscv_vfredusum_vs_f32m1_f32m1(sum_v, zero_v, gvl);
            row_sum             = __riscv_vfmv_f_s_f32m1_f32(sum_v);
        } else if constexpr (std::is_same_v<T, _Float16>) {
            size_t           gvl     = __riscv_vsetvlmax_e16m2();
            vfloat32m4_t     acc_vec = __riscv_vfmv_v_f_f32m4(0.0f, gvl);
            int64_t          length  = ne00;
            const _Float16 * p_data  = src_row;

            while (length > 0) {
                size_t       vl      = __riscv_vsetvl_e16m2(length);
                vfloat16m2_t vec_f16 = __riscv_vle16_v_f16m2(p_data, vl);
                vfloat32m4_t vec_f32 = __riscv_vfwcvt_f_f_v_f32m4(vec_f16, vl);
                acc_vec              = __riscv_vfadd_vv_f32m4(acc_vec, vec_f32, vl);
                p_data += vl;
                length -= vl;
            }

            gvl                 = __riscv_vsetvlmax_e32m1();
            vfloat32m1_t zero_v = __riscv_vfmv_v_f_f32m1(0.0f, gvl);
            vfloat32m1_t sum_v  = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m4_f32m1(acc_vec, 0),
                                                         __riscv_vget_v_f32m4_f32m1(acc_vec, 1), gvl);
            sum_v               = __riscv_vfadd_vv_f32m1(sum_v, __riscv_vget_v_f32m4_f32m1(acc_vec, 2), gvl);
            sum_v               = __riscv_vfadd_vv_f32m1(sum_v, __riscv_vget_v_f32m4_f32m1(acc_vec, 3), gvl);
            sum_v               = __riscv_vfredusum_vs_f32m1_f32m1(sum_v, zero_v, gvl);
            row_sum             = __riscv_vfmv_f_s_f32m1_f32(sum_v);
        } else {
            GGML_ABORT("fatal error");
        }

        dst_row[0] = row_sum;
    }
}

static inline bool repeat_rows_packed(const ggml_tensor * t) {
    return t->nb[2] == t->ne[1] * t->nb[1] && t->nb[3] == t->ne[2] * t->nb[2];
}

static inline size_t repeat_row_offset(const ggml_tensor * t, int64_t ir, bool packed) {
    if (packed) {
        return ir * t->nb[1];
    }
    const int64_t i1 = ir % t->ne[1];
    const int64_t i2 = (ir / t->ne[1]) % t->ne[2];
    const int64_t i3 = ir / (t->ne[1] * t->ne[2]);
    return i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
}

template <typename T>
static inline void repeat_copy_row(const T * src, T * dst, int64_t ne0, size_t stride) {
    for (int64_t i = 0; i < ne0;) {
        const T * p = (const T *) ((const char *) src + i * stride);
        if constexpr (std::is_same_v<T, int32_t>) {
            const size_t vl = __riscv_vsetvl_e32m4(ne0 - i);
            const auto vec  = stride == sizeof(T) ? __riscv_vle32_v_i32m4(p, vl) : __riscv_vlse32_v_i32m4(p, stride, vl);
            __riscv_vse32_v_i32m4(dst + i, vec, vl);
            i += vl;
        } else if constexpr (std::is_same_v<T, int16_t>) {
            const size_t vl = __riscv_vsetvl_e16m4(ne0 - i);
            const auto vec  = stride == sizeof(T) ? __riscv_vle16_v_i16m4(p, vl) : __riscv_vlse16_v_i16m4(p, stride, vl);
            __riscv_vse16_v_i16m4(dst + i, vec, vl);
            i += vl;
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

template <typename T> void forward_repeat_nrows(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    const int ith = ctx.ith;
    const int nth = ctx.nth;

    int64_t nrows            = ggml_nrows(src0);
    int64_t nrows_per_thread = (nrows + nth - 1) / nth;
    int64_t ir_start         = ith * nrows_per_thread;
    int64_t ir_end           = std::min(ir_start + nrows_per_thread, nrows);

    if constexpr (std::is_same_v<T, int32_t>) {
        if (src0->ne[0] == 1 && dst->ne[0] == 4 && nrows >= 512 &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
            const auto * x = static_cast<const int32_t *>(src0->data);
            auto *       y = static_cast<int32_t *>(dst->data);
            for (int64_t i = ir_start; i < ir_end;) {
                const size_t vl = __riscv_vsetvl_e32m2(ir_end - i);
                const auto v = __riscv_vle32_v_i32m2(x + i, vl);
                vint32m2x4_t rows;
                rows = __riscv_vset_v_i32m2_i32m2x4(rows, 0, v);
                rows = __riscv_vset_v_i32m2_i32m2x4(rows, 1, v);
                rows = __riscv_vset_v_i32m2_i32m2x4(rows, 2, v);
                rows = __riscv_vset_v_i32m2_i32m2x4(rows, 3, v);
                __riscv_vsseg4e32_v_i32m2x4(y + 4 * i, rows, vl);
                i += vl;
            }
            return;
        }
    }

    const bool src_packed = repeat_rows_packed(src0);
    const bool dst_packed = repeat_rows_packed(dst);

    if (src0->ne[0] == 1) {
        for (int64_t ir = ir_start; ir < ir_end; ir++) {
            T * src_row = (T *) ((char *) src0->data + repeat_row_offset(src0, ir, src_packed));
            T * dst_row = (T *) ((char *) dst->data + repeat_row_offset(dst, ir, dst_packed));

            T src_scalar = src_row[0];

            int64_t length = dst->ne[0];
            int64_t idx    = 0;
            size_t  vl     = 0;

            while (length > 0) {
                if constexpr (std::is_same_v<T, int32_t>) {
                    vl             = __riscv_vsetvl_e32m4(length);
                    vint32m4_t vec = __riscv_vmv_v_x_i32m4(src_scalar, vl);
                    __riscv_vse32_v_i32m4(dst_row + idx, vec, vl);
                } else if constexpr (std::is_same_v<T, int16_t>) {
                    vl             = __riscv_vsetvl_e16m4(length);
                    vint16m4_t vec = __riscv_vmv_v_x_i16m4(src_scalar, vl);
                    __riscv_vse16_v_i16m4((dst_row + idx), vec, vl);
                } else {
                    GGML_ABORT("fatal error");
                }
                idx += vl;
                length -= vl;
            }
        }
    } else if (src0->ne[0] == dst->ne[0]) {
        for (int64_t ir = ir_start; ir < ir_end; ir++) {
            T * src_row = (T *) ((char *) src0->data + repeat_row_offset(src0, ir, src_packed));
            T * dst_row = (T *) ((char *) dst->data + repeat_row_offset(dst, ir, dst_packed));

            repeat_copy_row(src_row, dst_row, dst->ne[0], src0->nb[0]);
        }
    } else {
        GGML_ABORT("fatal error");
    }
}

template <typename T> void forward_repeat_dim1(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    const int ith = ctx.ith;
    const int nth = ctx.nth;

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t ne3 = dst->ne[3];

    if (ne2 == 1 && ne3 == 1 && ne1 >= nth && src0->nb[0] == sizeof(T) && dst->nb[0] == sizeof(T)) {
        for (int64_t row = ne1 * ith / nth; row < ne1 * (ith + 1) / nth; ++row) {
            memcpy1d(static_cast<char *>(dst->data) + row * dst->nb[1], src0->data, ne0 * sizeof(T));
        }
        return;
    }

    const int64_t total_batches      = ne2 * ne3;
    const int64_t batches_per_thread = (total_batches + nth - 1) / nth;
    const int64_t batch_start        = ith * batches_per_thread;
    const int64_t batch_end          = std::min(batch_start + batches_per_thread, total_batches);

    for (int64_t b = batch_start; b < batch_end; b++) {
        const int64_t i3 = b / ne2;
        const int64_t i2 = b % ne2;

        T * src_base  = (T *) ((char *) src0->data + (i2 % src0->ne[2]) * src0->nb[2] + (i3 % src0->ne[3]) * src0->nb[3]);
        T * dst_batch = (T *) ((char *) dst->data + i2 * dst->nb[2] + i3 * dst->nb[3]);

        for (int64_t i1 = 0; i1 < ne1; i1++) {
            T * dst_ptr = (T *) ((char *) dst_batch + i1 * dst->nb[1]);
            repeat_copy_row(src_base, dst_ptr, ne0, src0->nb[0]);
        }
    }
}

template <typename T> void forward_get_rows(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    ggml_tensor *       dst  = op;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0 == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(T));
    assert(ggml_nrows(op) == nr);

    const int ith = ctx.ith;
    const int nth = ctx.nth;

    int rows_nth = nth;
    int cols_nth = 1;

    if (nr == 1) {
        rows_nth = 1;
        cols_nth = nth;
    }

    // rows per thread
    const int dr = (nr + rows_nth - 1) / rows_nth;
    const int dc = (nc + cols_nth - 1) / cols_nth;

    int rows_ith = ith % rows_nth;
    int cols_ith = ith % cols_nth;

    // row range for this thread
    const int ir0 = dr * rows_ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const int cr0 = dc * cols_ith;
    const int cr1 = MIN(cr0 + dc, nc);

    if (ir0 >= ir1 || cr0 >= cr1) {
        return;
    }

    if (ne10 >= 512 && ne12 == 1 && ne01 <= INT32_MAX / 16 && src1->type == GGML_TYPE_I32 &&
        ((nc == 1 && src0->type == GGML_TYPE_F32) || (nc == 4 && src0->type == GGML_TYPE_I32)) &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        const size_t bytes = ne01 * nc * sizeof(int32_t);
        for (int64_t i = ir0; i < ir1;) {
            const int64_t batch = i / ne10;
            const int64_t end   = std::min<int64_t>(ir1, (batch + 1) * ne10);
            const void *  plane = static_cast<const char *>(src0->data) + batch * bytes;
            if (ctx.shared.data && bytes <= ctx.shared.size && (nc == 1 || ne10 > 512)) {
                memcpy1d(ctx.shared.data, plane, bytes);
                plane = ctx.shared.data;
            }
            while (i < end) {
                const size_t vl = __riscv_vsetvl_e32m2(end - i);
                const auto * ids = static_cast<const uint32_t *>(src1->data) + i;
                const auto id = __riscv_vle32_v_u32m2(ids, vl);
                GGML_ASSERT(__riscv_vfirst_m_b16(__riscv_vmsgeu_vx_u32m2_b16(id, ne01, vl), vl) < 0);
                if (nc == 1) {
                    const auto off = __riscv_vsll_vx_u32m2(id, 2, vl);
                    const auto val = __riscv_vluxei32_v_f32m2(static_cast<const float *>(plane), off, vl);
                    __riscv_vse32_v_f32m2(static_cast<float *>(dst->data) + i, val, vl);
                } else {
                    const auto off = __riscv_vsll_vx_u32m2(id, 4, vl);
                    const auto val = __riscv_vluxseg4ei32_v_i32m2x4(static_cast<const int32_t *>(plane), off, vl);
                    __riscv_vsseg4e32_v_i32m2x4(static_cast<int32_t *>(dst->data) + i * 4, val, vl);
                }
                i += vl;
            }
        }
        return;
    }

    if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32 &&
        nc == 128 && nr == ne10 && nr >= 512 && nb00 == sizeof(_Float16) && nb10 == sizeof(int32_t) &&
        nb0 == sizeof(float) && nth == 8 && __riscv_vlenb() == 128) {
        const auto * ids = static_cast<const int32_t *>(src1->data);
        const auto * src = static_cast<const char *>(src0->data);
        auto *       out = static_cast<char *>(dst->data);
        auto load = [&](int64_t i) {
            const int64_t j = ids[i];
            GGML_ASSERT(j >= 0 && j < ne01);
            return __riscv_vle16_v_f16m2(reinterpret_cast<const _Float16 *>(src + j * nb01), 128);
        };
        auto store = [&](int64_t i, vfloat32m4_t v) {
            __riscv_vse32_v_f32m4(reinterpret_cast<float *>(out + i * nb1), v, 128);
        };
        const int64_t first = ith < 4 ? 0 : nr / 2;
        const int64_t limit = ith < 4 ? nr / 2 : nr;
        for (int64_t start = first + 8 * (ith % 4); start < limit; start += 8 * 4) {
            const int64_t end = std::min(start + 8, limit);
            int64_t i = start;
            for (; i + 4 <= end; i += 4) {
                const int64_t j0 = ids[i + 0];
                const int64_t j1 = ids[i + 1];
                const int64_t j2 = ids[i + 2];
                const int64_t j3 = ids[i + 3];
                GGML_ASSERT(j0 >= 0 && j0 < ne01 && j1 >= 0 && j1 < ne01 &&
                            j2 >= 0 && j2 < ne01 && j3 >= 0 && j3 < ne01);
                char * y = out + i * nb1;
                asm volatile(
                    "vsetvli         t0, zero, e16, m2, ta, ma  \n\t"
                    "vl2r.v          v0, (%[x0])                \n\t"
                    "vl2r.v          v2, (%[x1])                \n\t"
                    "vl2r.v          v4, (%[x2])                \n\t"
                    "vl2r.v          v6, (%[x3])                \n\t"
                    "vfwcvt.f.f.v    v16, v0                    \n\t"
                    "vs4r.v          v16, (%[y])                \n\t"
                    "add             %[y], %[y], %[pitch]       \n\t"
                    "vfwcvt.f.f.v    v20, v2                    \n\t"
                    "vs4r.v          v20, (%[y])                \n\t"
                    "add             %[y], %[y], %[pitch]       \n\t"
                    "vfwcvt.f.f.v    v24, v4                    \n\t"
                    "vs4r.v          v24, (%[y])                \n\t"
                    "add             %[y], %[y], %[pitch]       \n\t"
                    "vfwcvt.f.f.v    v28, v6                    \n\t"
                    "vs4r.v          v28, (%[y])                \n\t"
                    : [y] "+&r"(y)
                    : [pitch] "r"(nb1), [x0] "r"(src + j0 * nb01), [x1] "r"(src + j1 * nb01),
                      [x2] "r"(src + j2 * nb01), [x3] "r"(src + j3 * nb01)
                    : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                      "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                      "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
            }
            for (; i < end; ++i) {
                store(i, __riscv_vfwcvt_f_f_v_f32m4(load(i), 128));
            }
        }
        return;
    }

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i / (ne11 * ne10);
        const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
        const int64_t i10 = (i - i12 * ne11 * ne10 - i11 * ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10 * nb10 + i11 * nb11 + i12 * nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        const char * src = (const char *) src0->data + i01 * nb01 + i11 * nb02 + i12 * nb03;
        char * out = (char *) dst->data + i10 * nb1 + i11 * nb2 + i12 * nb3;
        if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
            for (int c = cr0; c < cr1;) {
                const size_t vl = __riscv_vsetvl_e16m2(cr1 - c);
                const auto v = __riscv_vle16_v_f16m2((const _Float16 *) src + c, vl);
                __riscv_vse32_v_f32m4((float *) out + c, __riscv_vfwcvt_f_f_v_f32m4(v, vl), vl);
                c += vl;
            }
        } else {
            memcpy1d(out + cr0 * sizeof(T), src + cr0 * sizeof(T), (cr1 - cr0) * sizeof(T));
        }
    }
}

template <typename T> void forward_concat(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(ggml_type_size(src0->type) == sizeof(T));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim == 0 && nb0 == sizeof(T) && nb1 == sizeof(T) * (ne00 + ne10));

    const int64_t nr = ggml_nrows(dst);
    const int64_t nc = ne0;

    const int ith = ctx.ith;
    const int nth = ctx.nth;

    int rows_nth = nth;
    int cols_nth = 1;

    if (nr == 1) {
        rows_nth = 1;
        cols_nth = nth;
    }

    const int dr = (nr + rows_nth - 1) / rows_nth;
    const int dc = (nc + cols_nth - 1) / cols_nth;

    int rows_ith = ith % rows_nth;
    int cols_ith = ith % cols_nth;

    // row range for this thread
    const int ir0 = dr * rows_ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const int cr0 = dc * cols_ith;
    const int cr1 = MIN(cr0 + dc, nc);

    int64_t o[4] = { 0, 0, 0, 0 };
    o[dim]       = src0->ne[dim];
    const T * x;

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i3 = i / (ne02 * ne01);
        const int64_t i2 = (i - i3 * ne02 * ne01) / ne01;
        const int64_t i1 = (i - i3 * ne02 * ne01 - i2 * ne01);

        for (int i0 = cr0; i0 < cr1; i0++) {
            if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                x = (const T *) ((const char *) src0->data + (i0) *nb00 + (i1) *nb01 + (i2) *nb02 + (i3) *nb03);
            } else {
                x = (const T *) ((const char *) src1->data + (i0 - o[0]) * nb10 + (i1 - o[1]) * nb11 +
                                     (i2 - o[2]) * nb12 + (i3 - o[3]) * nb13);
            }

            T * y = (T *) ((char *) dst->data + i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3);

            *y = *x;
        }
    }
}

// Fused single-pass row update: decays the state row, derives the delta-rule
// correction from the decayed row, applies it and writes the updated row with
// one load/store pair. Each state row is independent within a token, so the
// separate decay-store / update-reload passes of the reference implementation
// collapse into this. `src` and `dst` may only alias when they are the same
// row (the row is loaded before it is stored). Returns the attention output.
static inline float rvv_gdn_fused_row_f32(float *            dst,
                                          const float *      src,
                                          const vfloat32m8_t kv,
                                          const vfloat32m8_t qv,
                                          const vfloat32m8_t dv,
                                          const float        v_j,
                                          const float        beta,
                                          const float        kq,
                                          const float        scale,
                                          const size_t       vl) {
    vfloat32m8_t s      = __riscv_vle32_v_f32m8(src, vl);
    s                   = __riscv_vfmul_vv_f32m8(s, dv, vl);
    vfloat32m1_t sum_k  = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t sum_q  = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    sum_k               = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(s, kv, vl), sum_k, vl);
    sum_q               = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(s, qv, vl), sum_q, vl);
    const float state_k = __riscv_vfmv_f_s_f32m1_f32(sum_k);
    const float state_q = __riscv_vfmv_f_s_f32m1_f32(sum_q);
    const float delta_j = (v_j - state_k) * beta;
    s                   = __riscv_vfmacc_vf_f32m8(s, delta_j, kv, vl);
    __riscv_vse32_v_f32m8(dst, s, vl);
    return (state_q + delta_j * kq) * scale;
}

// A head that fits in m4 leaves registers for the state and reduction
// temporaries alongside k, q and decay, avoiding whole-vector row-loop spills.
static inline float rvv_gdn_fused_row_f32(float *            dst,
                                          const float *      src,
                                          const vfloat32m4_t kv,
                                          const vfloat32m4_t qv,
                                          const vfloat32m4_t dv,
                                          const float        v_j,
                                          const float        beta,
                                          const float        kq,
                                          const float        scale,
                                          const size_t       vl) {
    vfloat32m4_t s      = __riscv_vle32_v_f32m4(src, vl);
    s                   = __riscv_vfmul_vv_f32m4(s, dv, vl);
    vfloat32m1_t sum_k  = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t sum_q  = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    sum_k               = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(s, kv, vl), sum_k, vl);
    sum_q               = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(s, qv, vl), sum_q, vl);
    const float state_k = __riscv_vfmv_f_s_f32m1_f32(sum_k);
    const float state_q = __riscv_vfmv_f_s_f32m1_f32(sum_q);
    const float delta_j = (v_j - state_k) * beta;
    s                   = __riscv_vfmacc_vf_f32m4(s, delta_j, kv, vl);
    __riscv_vse32_v_f32m4(dst, s, vl);
    return (state_q + delta_j * kq) * scale;
}

static inline float rvv_gdn_dot_f32(const float * x, const float * y, int64_t n) {
    vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    for (int64_t i = 0; i < n;) {
        const size_t       vl   = __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t xv   = __riscv_vle32_v_f32m8(x + i, vl);
        const vfloat32m8_t yv   = __riscv_vle32_v_f32m8(y + i, vl);
        const vfloat32m8_t prod = __riscv_vfmul_vv_f32m8(xv, yv, vl);
        sum                     = __riscv_vfredusum_vs_f32m8_f32m1(prod, sum, vl);
        i += vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(sum);
}

struct rvv_gdn_decay_dots_f32 {
    float state_k;
    float state_q;
};

// Two-pass row update of the reference implementation: decay the state row,
// store it back and reduce the two dot products in the same sweep, then apply
// the delta-rule correction in a second sweep over the rows. The early store
// keeps the loads of subsequent rows pipelined on the in-order cores, which
// makes this form the faster one once the chunk has enough tokens that the
// state stays bandwidth-bound (measured crossover vs the fused form: ~8
// tokens/chunk; prefill chunks are 64, kda chunks 16).
template <bool with_query>
static inline rvv_gdn_decay_dots_f32 rvv_gdn_decay_dots_f32_impl(float *       state,
                                                                 const float * decay,
                                                                 float         decay_scalar,
                                                                 const float * k,
                                                                 const float * q,
                                                                 int64_t       n,
                                                                 bool          kda) {
    vfloat32m1_t sum_k = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t sum_q = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    for (int64_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t s  = __riscv_vle32_v_f32m8(state + i, vl);
        if (kda) {
            const vfloat32m8_t d = __riscv_vle32_v_f32m8(decay + i, vl);
            s                    = __riscv_vfmul_vv_f32m8(s, d, vl);
        } else {
            s = __riscv_vfmul_vf_f32m8(s, decay_scalar, vl);
        }
        __riscv_vse32_v_f32m8(state + i, s, vl);

        const vfloat32m8_t kv = __riscv_vle32_v_f32m8(k + i, vl);
        sum_k                 = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(s, kv, vl), sum_k, vl);
        if constexpr (with_query) {
            const vfloat32m8_t qv = __riscv_vle32_v_f32m8(q + i, vl);
            sum_q = __riscv_vfredusum_vs_f32m8_f32m1(__riscv_vfmul_vv_f32m8(s, qv, vl), sum_q, vl);
        }
        i += vl;
    }
    return { __riscv_vfmv_f_s_f32m1_f32(sum_k), __riscv_vfmv_f_s_f32m1_f32(sum_q) };
}

static inline void rvv_gdn_update_f32(float * state, const float * k, float delta, int64_t n) {
    for (int64_t i = 0; i < n;) {
        const size_t       vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t       s  = __riscv_vle32_v_f32m8(state + i, vl);
        const vfloat32m8_t kv = __riscv_vle32_v_f32m8(k + i, vl);
        s                     = __riscv_vfmacc_vf_f32m8(s, delta, kv, vl);
        __riscv_vse32_v_f32m8(state + i, s, vl);
        i += vl;
    }
}

static void gdn_replay_head(const ggml_tensor * op, int64_t seq, int64_t head_k, int64_t head_v,
                            int64_t n_replay, float * state, float * decay) {
    const ggml_tensor * pk     = op->src[6];
    const ggml_tensor * pv     = op->src[7];
    const ggml_tensor * pgb    = op->src[8];
    const int64_t       n_pend = ggml_get_op_params_i32(op, 1);
    const int64_t       width  = pv->ne[0];
    const bool          kda    = pgb->ne[0] == width;
    GGML_ASSERT(n_replay > 0 && n_replay <= n_pend);

    const char * ks = (const char *) pk->data  + seq * pk->nb[3]  + head_k * pk->nb[1];
    const char * vs = (const char *) pv->data  + seq * pv->nb[3]  + head_v * pv->nb[1];
    const char * gb = (const char *) pgb->data + seq * pgb->nb[3] + head_v * pgb->nb[1];
    for (int64_t t = 0; t < n_replay; ++t) {
        const float * k    = (const float *) (ks + t * pk->nb[2]);
        const float * v    = (const float *) (vs + t * pv->nb[2]);
        const float * g    = (const float *) (gb + t * pgb->nb[2]);
        const float   beta = *(const float *) (gb + (n_pend + t) * pgb->nb[2]);
        float decay_scalar = 0.0f;
        if (kda) {
            for (int64_t i = 0; i < width; ++i) {
                decay[i] = expf(g[i]);
            }
        } else {
            decay_scalar = expf(g[0]);
        }
        for (int64_t j = 0; j < width; ++j) {
            float * row = state + j * width;
            const float state_k = rvv_gdn_decay_dots_f32_impl<false>(row, decay, decay_scalar, k, nullptr, width, kda).state_k;
            rvv_gdn_update_f32(row, k, (v[j] - state_k) * beta, width);
        }
    }
}

// Ported from ggml-cpu/spacemit (linpengt/qwen35-opt); the IME variant (off by default there) is not.
// ---- chunkwise gated delta net (prefill) ----
// Per head, with S the k x v state (the op stores its transpose), chunk-local cumulative log decay
// gam_r = sum_{s<=r} g_s, Gam_r = exp(gam_r) and E_rs = exp(gam_r - gam_s) <= 1 for s <= r:
//   U   = (I + L)^-1 * beta (V - Gam K S0),  L_rs = beta_r E_rs (k_r . k_s), s < r   (forward substitution)
//   O   = scale (Gam Q S0 + (E o QK^T)_lower-incl U)
//   S1  = Gam_C S0 + (E_C. o K)^T U
// which equals the token recurrence S_t = e^{g_t} S_{t-1} + k_t beta_t (v_t - e^{g_t} S_{t-1}^T k_t)^T,
// o_t = scale S_t^T q_t, up to float rounding. All products are 4-row blocked RVV matmuls.
// Default chunk 16: everything runs at the A100's fp32 vector rate, so smaller chunks (less C^2 work) are
// faster (Qwen3.6 pp512 GDN ms/token: chunk 8 1.23, 16 1.29, 32 1.53, 64 1.98, 128 2.74; recurrence 2.56).
// KLD vs the recurrence is 0.004-0.005 for all chunk sizes (rounding-level for this MoE model).
constexpr int64_t GDN_CHUNK_SIZE    = 16;
// 128 bytes is a suitable alignment size for the TCM state buffer.
constexpr size_t  GDN_TCM_ALIGNMENT = 128;

// C[m x n] = (C0 ? c0s * C0 : 0) + A[m x k] B[k x n]. A rows strided by lda; B, C, C0 rows contiguous
// with leading dims ldb, ldc, ldc0; n <= vlmax(e32m4). C may alias C0 (row-wise in place).
static void gdn_gemm(int64_t       m,
                     int64_t       n,
                     int64_t       k,
                     const float * A,
                     int64_t       lda,
                     const float * B,
                     int64_t       ldb,
                     float *       C,
                     int64_t       ldc,
                     const float * C0,
                     int64_t       ldc0,
                     float         c0s) {
    const size_t vl = __riscv_vsetvl_e32m4(n);
    int64_t      r  = 0;
    for (; r + 4 <= m; r += 4) {
        vfloat32m4_t c0, c1, c2, c3;
        if (C0) {
            c0 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(C0 + (r + 0) * ldc0, vl), c0s, vl);
            c1 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(C0 + (r + 1) * ldc0, vl), c0s, vl);
            c2 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(C0 + (r + 2) * ldc0, vl), c0s, vl);
            c3 = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(C0 + (r + 3) * ldc0, vl), c0s, vl);
        } else {
            c0 = c1 = c2 = c3 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        }
        const float * a0 = A + (r + 0) * lda;
        const float * a1 = A + (r + 1) * lda;
        const float * a2 = A + (r + 2) * lda;
        const float * a3 = A + (r + 3) * lda;
        for (int64_t p = 0; p < k; ++p) {
            const vfloat32m4_t b = __riscv_vle32_v_f32m4(B + p * ldb, vl);
            c0                   = __riscv_vfmacc_vf_f32m4(c0, a0[p], b, vl);
            c1                   = __riscv_vfmacc_vf_f32m4(c1, a1[p], b, vl);
            c2                   = __riscv_vfmacc_vf_f32m4(c2, a2[p], b, vl);
            c3                   = __riscv_vfmacc_vf_f32m4(c3, a3[p], b, vl);
        }
        __riscv_vse32_v_f32m4(C + (r + 0) * ldc, c0, vl);
        __riscv_vse32_v_f32m4(C + (r + 1) * ldc, c1, vl);
        __riscv_vse32_v_f32m4(C + (r + 2) * ldc, c2, vl);
        __riscv_vse32_v_f32m4(C + (r + 3) * ldc, c3, vl);
    }
    for (; r < m; ++r) {
        vfloat32m4_t  c = C0 ? __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(C0 + r * ldc0, vl), c0s, vl) :
                               __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const float * a = A + r * lda;
        for (int64_t p = 0; p < k; ++p) {
            c = __riscv_vfmacc_vf_f32m4(c, a[p], __riscv_vle32_v_f32m4(B + p * ldb, vl), vl);
        }
        __riscv_vse32_v_f32m4(C + r * ldc, c, vl);
    }
}

// dst[j * ld_dst + i] = src[i * ld_src + j] for an n x n block (n <= vlmax(e32m4))
static void gdn_transpose(int64_t       n_rows,
                          int64_t       n_cols,
                          const float * src,
                          int64_t       ld_src,
                          float *       dst,
                          int64_t       ld_dst) {
    const size_t vl = __riscv_vsetvl_e32m4(n_cols);
    for (int64_t i = 0; i < n_rows; ++i) {
        __riscv_vsse32_v_f32m4(dst + i, ld_dst * sizeof(float), __riscv_vle32_v_f32m4(src + i * ld_src, vl), vl);
    }
}

struct gdn_chunk_args {
    const ggml_tensor *src_q, *src_k, *src_v, *src_g, *src_beta;
    int64_t            S_v, H, n_tokens;
    float              scale;
};

// One (head, seq). A null s_out leaves the committed state intact.
static void gdn_chunked_head(const gdn_chunk_args & a,
                             int64_t                iq1,
                             int64_t                ik1,
                             int64_t                iv1,
                             int64_t                iq3,
                             int64_t                ik3,
                             int64_t                iv3,
                             const float *          s_in,
                             float *                s_out,
                             float *                attn_data) {
    const int64_t D  = a.S_v;
    const int64_t CS = GDN_CHUNK_SIZE;

    static thread_local std::vector<float> buf;
    // State, seven token tiles, three chunk matrices, and four per-token vectors.
    // All accesses use their logical lengths; no extra tail padding is needed.
    const size_t                           need = D * D + 7 * CS * D + 3 * CS * CS + 4 * CS;
    if (buf.size() < need) {
        buf.resize(need);
    }
    float * S   = buf.data();
    float * Qc  = S + D * D;
    float * Kc  = Qc + CS * D;
    float * U   = Kc + CS * D;   // v rows, then U in place
    float * KT  = U + CS * D;    // D x CS
    float * KTs = KT + CS * D;   // D x CS, columns scaled by exp(gam_C - gam_s)
    float * P   = KTs + CS * D;  // K S0, then reused
    float * QS  = P + CS * D;    // Q S0 (rows scaled by Gam)
    float * KK  = QS + CS * D;   // CS x CS
    float * QK  = KK + CS * CS;
    float * E   = QK + CS * CS;
    float * gam = E + CS * CS;
    float * Gam = gam + CS;
    float * bet = Gam + CS;
    float * wst = bet + CS;

    const size_t vl = __riscv_vsetvl_e32m4(D);

    gdn_transpose(D, D, s_in, D, S, D);  // S[i][j] = s_in[j][i]

    GGML_TENSOR_LOCALS(size_t, nbq, a.src_q, nb);
    GGML_TENSOR_LOCALS(size_t, nbk, a.src_k, nb);
    GGML_TENSOR_LOCALS(size_t, nbv, a.src_v, nb);
    GGML_TENSOR_LOCALS(size_t, nbg, a.src_g, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, a.src_beta, nb);

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += CS) {
        const int64_t Cn = std::min(CS, a.n_tokens - t0);

        float acc_g = 0.0f;
        for (int64_t r = 0; r < Cn; ++r) {
            const int64_t t = t0 + r;
            memcpy(Qc + r * D, (const char *) a.src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1, D * sizeof(float));
            memcpy(Kc + r * D, (const char *) a.src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1, D * sizeof(float));
            memcpy(U + r * D, (const char *) a.src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1, D * sizeof(float));
            acc_g += *(const float *) ((const char *) a.src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);
            gam[r] = acc_g;
            Gam[r] = expf(acc_g);
            bet[r] = *(const float *) ((const char *) a.src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
        }
        for (int64_t r = 0; r < Cn; ++r) {
            for (int64_t c = 0; c <= r; ++c) {
                E[r * CS + c] = expf(gam[r] - gam[c]);
            }
            wst[r] = expf(gam[Cn - 1] - gam[r]);
        }

        gdn_transpose(Cn, D, Kc, D, KT, CS);                           // KT[i][r] = K[r][i]
        gdn_gemm(Cn, Cn, D, Kc, D, KT, CS, KK, CS, nullptr, 0, 0.0f);  // K K^T
        gdn_gemm(Cn, Cn, D, Qc, D, KT, CS, QK, CS, nullptr, 0, 0.0f);  // Q K^T
        gdn_gemm(Cn, D, D, Kc, D, S, D, P, D, nullptr, 0, 0.0f);       // K S0
        gdn_gemm(Cn, D, D, Qc, D, S, D, QS, D, nullptr, 0, 0.0f);      // Q S0

        // U_r = beta_r (v_r - Gam_r P_r) - sum_{s<r} beta_r E_rs KK_rs U_s
        for (int64_t r = 0; r < Cn; ++r) {
            vfloat32m4_t u = __riscv_vle32_v_f32m4(U + r * D, vl);
            u              = __riscv_vfnmsac_vf_f32m4(u, Gam[r], __riscv_vle32_v_f32m4(P + r * D, vl), vl);
            u              = __riscv_vfmul_vf_f32m4(u, bet[r], vl);
            for (int64_t c = 0; c < r; ++c) {
                const float l = bet[r] * E[r * CS + c] * KK[r * CS + c];
                u             = __riscv_vfnmsac_vf_f32m4(u, l, __riscv_vle32_v_f32m4(U + c * D, vl), vl);
            }
            __riscv_vse32_v_f32m4(U + r * D, u, vl);
        }

        // O = scale (Gam Q S0 + A U), A_rs = E_rs QK_rs for s <= r (zero above the diagonal)
        for (int64_t r = 0; r < Cn; ++r) {
            float * qkr = QK + r * CS;
            for (int64_t c = 0; c <= r; ++c) {
                qkr[c] *= E[r * CS + c];
            }
            for (int64_t c = r + 1; c < Cn; ++c) {
                qkr[c] = 0.0f;
            }
            float * qs = QS + r * D;
            __riscv_vse32_v_f32m4(qs, __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(qs, vl), Gam[r], vl), vl);
        }
        gdn_gemm(Cn, D, Cn, QK, CS, U, D, P, D, QS, D, 1.0f);
        for (int64_t r = 0; r < Cn; ++r) {
            __riscv_vse32_v_f32m4(attn_data + (t0 + r) * D * a.H,
                                  __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(P + r * D, vl), a.scale, vl), vl);
        }

        // S = Gam_C S + KTs U
        for (int64_t i = 0; i < D; ++i) {
            for (int64_t c = 0; c < Cn; ++c) {
                KTs[i * CS + c] = KT[i * CS + c] * wst[c];
            }
        }
        gdn_gemm(D, D, Cn, KTs, CS, U, D, S, D, S, D, Gam[Cn - 1]);
    }

    if (s_out) {
        gdn_transpose(D, D, S, D, s_out, D);
    }
}

// Transposed state makes each vector lane an independent output row. Four partial
// sums shorten the dot-product dependency chains without reducing across lanes.
// The four-way unroll requires d % 4 == 0, checked by the dispatcher.
static __attribute__((noinline)) void gdn_recurrent_transposed(float *       state,
                                                               const float * k,
                                                               const float * q,
                                                               float         decay_scalar,
                                                               const float * v,
                                                               float         beta,
                                                               float         kq,
                                                               float         scale,
                                                               float *       out,
                                                               int64_t       d) {
    for (int64_t j = 0; j < d;) {
        const size_t vl = __riscv_vsetvl_e32m2(d - j);
        auto         k0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        auto         k1 = k0, k2 = k0, k3 = k0, q0 = k0, q1 = k0, q2 = k0, q3 = k0;
        for (int64_t i = 0; i < d; i += 4) {
            auto s0 = __riscv_vle32_v_f32m2(state + (i + 0) * d + j, vl);
            auto s1 = __riscv_vle32_v_f32m2(state + (i + 1) * d + j, vl);
            auto s2 = __riscv_vle32_v_f32m2(state + (i + 2) * d + j, vl);
            auto s3 = __riscv_vle32_v_f32m2(state + (i + 3) * d + j, vl);
            s0      = __riscv_vfmul_vf_f32m2(s0, decay_scalar, vl);
            s1      = __riscv_vfmul_vf_f32m2(s1, decay_scalar, vl);
            s2      = __riscv_vfmul_vf_f32m2(s2, decay_scalar, vl);
            s3      = __riscv_vfmul_vf_f32m2(s3, decay_scalar, vl);
            k0      = __riscv_vfadd_vv_f32m2(k0, __riscv_vfmul_vf_f32m2(s0, k[i + 0], vl), vl);
            k1      = __riscv_vfadd_vv_f32m2(k1, __riscv_vfmul_vf_f32m2(s1, k[i + 1], vl), vl);
            k2      = __riscv_vfadd_vv_f32m2(k2, __riscv_vfmul_vf_f32m2(s2, k[i + 2], vl), vl);
            k3      = __riscv_vfadd_vv_f32m2(k3, __riscv_vfmul_vf_f32m2(s3, k[i + 3], vl), vl);
            q0      = __riscv_vfadd_vv_f32m2(q0, __riscv_vfmul_vf_f32m2(s0, q[i + 0], vl), vl);
            q1      = __riscv_vfadd_vv_f32m2(q1, __riscv_vfmul_vf_f32m2(s1, q[i + 1], vl), vl);
            q2      = __riscv_vfadd_vv_f32m2(q2, __riscv_vfmul_vf_f32m2(s2, q[i + 2], vl), vl);
            q3      = __riscv_vfadd_vv_f32m2(q3, __riscv_vfmul_vf_f32m2(s3, q[i + 3], vl), vl);
        }
        const auto sk =
            __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(k0, k1, vl), __riscv_vfadd_vv_f32m2(k2, k3, vl), vl);
        const auto sq =
            __riscv_vfadd_vv_f32m2(__riscv_vfadd_vv_f32m2(q0, q1, vl), __riscv_vfadd_vv_f32m2(q2, q3, vl), vl);
        auto delta = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(v + j, vl), sk, vl);
        delta      = __riscv_vfmul_vf_f32m2(delta, beta, vl);
        __riscv_vse32_v_f32m2(out + j, __riscv_vfmul_vf_f32m2(__riscv_vfmacc_vf_f32m2(sq, kq, delta, vl), scale, vl),
                              vl);
        for (int64_t i = 0; i < d; i += 4) {
            auto s0 = __riscv_vle32_v_f32m2(state + (i + 0) * d + j, vl);
            auto s1 = __riscv_vle32_v_f32m2(state + (i + 1) * d + j, vl);
            auto s2 = __riscv_vle32_v_f32m2(state + (i + 2) * d + j, vl);
            auto s3 = __riscv_vle32_v_f32m2(state + (i + 3) * d + j, vl);
            s0      = __riscv_vfmul_vf_f32m2(s0, decay_scalar, vl);
            s1      = __riscv_vfmul_vf_f32m2(s1, decay_scalar, vl);
            s2      = __riscv_vfmul_vf_f32m2(s2, decay_scalar, vl);
            s3      = __riscv_vfmul_vf_f32m2(s3, decay_scalar, vl);
            s0      = __riscv_vfmacc_vf_f32m2(s0, k[i + 0], delta, vl);
            s1      = __riscv_vfmacc_vf_f32m2(s1, k[i + 1], delta, vl);
            s2      = __riscv_vfmacc_vf_f32m2(s2, k[i + 2], delta, vl);
            s3      = __riscv_vfmacc_vf_f32m2(s3, k[i + 3], delta, vl);
            __riscv_vse32_v_f32m2(state + (i + 0) * d + j, s0, vl);
            __riscv_vse32_v_f32m2(state + (i + 1) * d + j, s1, vl);
            __riscv_vse32_v_f32m2(state + (i + 2) * d + j, s2, vl);
            __riscv_vse32_v_f32m2(state + (i + 3) * d + j, s3, vl);
        }
        j += vl;
    }
}

// D=128, VLEN=1024, one final state. Keep the previous delta until the next
// token so its update shares a TCM load with the current decay and both dots.
// v0..v15 hold eight m2 sums, v16 the pending delta, v18..v25 four state rows,
// v26 and v28 the K/Q products. The only free output groups are v0 and v30.
static __attribute__((noinline)) void gdn_recurrent_pipeline_128(
        float * state, const float * k, const float * q, float decay, const float * v,
        float beta, float kq, float scale, float * out, const float * prev_k, float * pending, bool last) {
    constexpr int64_t d = 128;
    const size_t      vl = __riscv_vsetvl_e32m2(64);
    for (int64_t j = 0; j < d;) {
        float * r = state + j;
        float * w = r;
        const uintptr_t end = reinterpret_cast<uintptr_t>(r) + d * d * sizeof(float);
        const float * x = prev_k;
        const float * y = k;
        const float * z = q;
        vfloat32m2_t sk, sq;
        asm volatile(
            "vsetvli zero, %[vl], e32,m2,ta,ma\n"
            "vmv.v.i v0,0\n"
            "vmv.v.i v2,0\n"
            "vmv.v.i v4,0\n"
            "vmv.v.i v6,0\n"
            "vmv.v.i v8,0\n"
            "vmv.v.i v10,0\n"
            "vmv.v.i v12,0\n"
            "vmv.v.i v14,0\n"
            "vle32.v v16,(%[pd])\n"
            "vle32.v v18,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft0,0(%[pk])\n"
            "flw ft4,0(%[k])\n"
            "flw ft8,0(%[q])\n"
            "vle32.v v20,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft1,4(%[pk])\n"
            "flw ft5,4(%[k])\n"
            "vfmacc.vf v18,ft0,v16\n"
            "flw ft9,4(%[q])\n"
            "vle32.v v22,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft2,8(%[pk])\n"
            "flw ft6,8(%[k])\n"
            "vfmacc.vf v20,ft1,v16\n"
            "vfmul.vf v18,v18,%[decay]\n"
            "flw ft10,8(%[q])\n"
            "vle32.v v24,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft3,12(%[pk])\n"
            "flw ft7,12(%[k])\n"
            "vfmacc.vf v22,ft2,v16\n"
            "vfmul.vf v20,v20,%[decay]\n"
            "flw ft11,12(%[q])\n"
            "vse32.v v18,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v18,ft4\n"
            "vfmul.vf v28,v18,ft8\n"
            "addi %[pk],%[pk],16\n"
            "addi %[k],%[k],16\n"
            "addi %[q],%[q],16\n"
            // Four rows per iteration. Load i, update i-1, decay i-2,
            // store and multiply i-3, accumulate i-4 in its original lane.
            "1:\n"
            "vle32.v v18,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft0,0(%[pk])\n"
            "vfadd.vv v0,v0,v26\n"
            "vfadd.vv v8,v8,v28\n"
            "flw ft4,0(%[k])\n"
            "vfmacc.vf v24,ft3,v16\n"
            "vfmul.vf v22,v22,%[decay]\n"
            "flw ft8,0(%[q])\n"
            "vse32.v v20,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v20,ft5\n"
            "vfmul.vf v28,v20,ft9\n"
            "vle32.v v20,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft1,4(%[pk])\n"
            "vfadd.vv v2,v2,v26\n"
            "vfadd.vv v10,v10,v28\n"
            "flw ft5,4(%[k])\n"
            "vfmacc.vf v18,ft0,v16\n"
            "vfmul.vf v24,v24,%[decay]\n"
            "flw ft9,4(%[q])\n"
            "vse32.v v22,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v22,ft6\n"
            "vfmul.vf v28,v22,ft10\n"
            "vle32.v v22,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft2,8(%[pk])\n"
            "vfadd.vv v4,v4,v26\n"
            "vfadd.vv v12,v12,v28\n"
            "flw ft6,8(%[k])\n"
            "vfmacc.vf v20,ft1,v16\n"
            "vfmul.vf v18,v18,%[decay]\n"
            "flw ft10,8(%[q])\n"
            "vse32.v v24,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v24,ft7\n"
            "vfmul.vf v28,v24,ft11\n"
            "vle32.v v24,(%[r])\n"
            "addi %[r],%[r],512\n"
            "flw ft3,12(%[pk])\n"
            "vfadd.vv v6,v6,v26\n"
            "vfadd.vv v14,v14,v28\n"
            "flw ft7,12(%[k])\n"
            "vfmacc.vf v22,ft2,v16\n"
            "vfmul.vf v20,v20,%[decay]\n"
            "flw ft11,12(%[q])\n"
            "vse32.v v18,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v18,ft4\n"
            "vfmul.vf v28,v18,ft8\n"
            "addi %[pk],%[pk],16\n"
            "addi %[k],%[k],16\n"
            "addi %[q],%[q],16\n"
            "bne %[r],%[end],1b\n"
            // Drain the four rows still in flight.
            "vfadd.vv v0,v0,v26\n"
            "vfadd.vv v8,v8,v28\n"
            "vfmacc.vf v24,ft3,v16\n"
            "vfmul.vf v22,v22,%[decay]\n"
            "vse32.v v20,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v20,ft5\n"
            "vfmul.vf v28,v20,ft9\n"
            "vfadd.vv v2,v2,v26\n"
            "vfadd.vv v10,v10,v28\n"
            "vfmul.vf v24,v24,%[decay]\n"
            "vse32.v v22,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v22,ft6\n"
            "vfmul.vf v28,v22,ft10\n"
            "vfadd.vv v4,v4,v26\n"
            "vfadd.vv v12,v12,v28\n"
            "vse32.v v24,(%[w])\n"
            "addi %[w],%[w],512\n"
            "vfmul.vf v26,v24,ft7\n"
            "vfmul.vf v28,v24,ft11\n"
            "vfadd.vv v6,v6,v26\n"
            "vfadd.vv v14,v14,v28\n"
            // Keep the original pairwise reduction tree.
            "vfadd.vv v0,v0,v2\n"
            "vfadd.vv v4,v4,v6\n"
            "vfadd.vv %[sk],v0,v4\n"
            "vfadd.vv v8,v8,v10\n"
            "vfadd.vv v12,v12,v14\n"
            "vfadd.vv %[sq],v8,v12\n"
            : [sk] "=vr"(sk), [sq] "=vr"(sq), [r] "+&r"(r), [w] "+&r"(w),
              [pk] "+&r"(x), [k] "+&r"(y), [q] "+&r"(z)
            : [vl] "r"(vl), [pd] "r"(pending + j), [decay] "f"(decay), [end] "r"(end)
            : "memory", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
              "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", "ft10", "ft11");
        auto delta = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(v + j, vl), sk, vl);
        delta      = __riscv_vfmul_vf_f32m2(delta, beta, vl);
        __riscv_vse32_v_f32m2(out + j, __riscv_vfmul_vf_f32m2(__riscv_vfmacc_vf_f32m2(sq, kq, delta, vl), scale, vl),
                              vl);
        if (!last) {
            __riscv_vse32_v_f32m2(pending + j, delta, vl);
        } else {
            // Flush the final rank-one update before transposing back to the cache.
            for (int64_t i = 0; i < d; ++i) {
                auto row = __riscv_vle32_v_f32m2(state + i * d + j, vl);
                __riscv_vse32_v_f32m2(state + i * d + j, __riscv_vfmacc_vf_f32m2(row, k[i], delta, vl), vl);
            }
        }
        j += vl;
    }
}

// Both m4 rows are read before either is overwritten. The dispatcher requires even d.
static __attribute__((noinline)) void gdn_recurrent_rows_pair(float *       dst,
                                                                   const float * src,
                                                                   const float * k,
                                                                   const float * q,
                                                                   const float * v,
                                                                   float         decay,
                                                                   float         beta,
                                                                   float         kq,
                                                                   float         scale,
                                                                   int64_t       d,
                                                                   float *       out) {
    const size_t vl = __riscv_vsetvl_e32m4(d);
    const auto   kv = __riscv_vle32_v_f32m4(k, vl);
    const auto   qv = __riscv_vle32_v_f32m4(q, vl);
    for (int64_t j = 0; j < d; j += 2) {
        auto s0 = __riscv_vle32_v_f32m4(src + j * d, vl);
        auto s1 = __riscv_vle32_v_f32m4(src + (j + 1) * d, vl);
        s0                 = __riscv_vfmul_vf_f32m4(s0, decay, vl);
        s1                 = __riscv_vfmul_vf_f32m4(s1, decay, vl);
        const auto  zero   = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        const auto  pk0    = __riscv_vfmul_vv_f32m4(s0, kv, vl);
        const auto  pk1    = __riscv_vfmul_vv_f32m4(s1, kv, vl);
        const auto  sk0    = __riscv_vfredusum_vs_f32m4_f32m1(pk0, zero, vl);
        const auto  sk1    = __riscv_vfredusum_vs_f32m4_f32m1(pk1, zero, vl);
        // Finish the K reductions before forming Q products to avoid spilling m4 vectors.
        asm volatile("" : : "vr"(sk0), "vr"(sk1));
        const auto  pq0    = __riscv_vfmul_vv_f32m4(s0, qv, vl);
        const auto  pq1    = __riscv_vfmul_vv_f32m4(s1, qv, vl);
        const auto  sq0    = __riscv_vfredusum_vs_f32m4_f32m1(pq0, zero, vl);
        const auto  sq1    = __riscv_vfredusum_vs_f32m4_f32m1(pq1, zero, vl);
        const float delta0 = (v[j] - __riscv_vfmv_f_s_f32m1_f32(sk0)) * beta;
        const float delta1 = (v[j + 1] - __riscv_vfmv_f_s_f32m1_f32(sk1)) * beta;
        s0                 = __riscv_vfmacc_vf_f32m4(s0, delta0, kv, vl);
        s1                 = __riscv_vfmacc_vf_f32m4(s1, delta1, kv, vl);
        __riscv_vse32_v_f32m4(dst + j * d, s0, vl);
        __riscv_vse32_v_f32m4(dst + (j + 1) * d, s1, vl);
        const float y0 = (__riscv_vfmv_f_s_f32m1_f32(sq0) + delta0 * kq) * scale;
        const float y1 = (__riscv_vfmv_f_s_f32m1_f32(sq1) + delta1 * kq) * scale;
        out[j]         = y0;
        out[j + 1]     = y1;
    }
}

void forward_gated_delta_net(ggml::spacemit::context & ctx, ggml_tensor * op,
                             float * state_output) {
    const ggml_tensor * src_q     = op->src[0];
    const ggml_tensor * src_k     = op->src[1];
    const ggml_tensor * src_v     = op->src[2];
    const ggml_tensor * src_g     = op->src[3];
    const ggml_tensor * src_beta  = op->src[4];
    const ggml_tensor * src_state = op->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    GGML_ASSERT(ggml_get_op_params_i32(op, 0) == 1);

    const int32_t * replay_counts = op->src[9] ? (const int32_t *) op->src[9]->data : nullptr;
    const bool      keep          = replay_counts && ggml_get_op_params_i32(op, 2) != 0;

    const int64_t nr  = H * n_seqs;
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith;
    const int64_t ir1 = std::min(nr, ir0 + dr);

    const int64_t state_seq_stride    = src_state->nb[3] / sizeof(float);
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_elems         = S_v * S_v;
    float *       attn_out_base       = (float *) op->data;
    float *       state_out_base      = state_output ? state_output : attn_out_base + attn_score_elems;
    const float * state_in_base       = (const float *) src_state->data;

    const float scale = 1.0f / sqrtf((float) S_v);
    // Scalar GDN uses g[0]; KDA supplies one gate per state column.
    // When S_v == 1 the two forms coincide; retain the existing KDA dispatch.
    const bool  kda   = src_g->ne[0] == S_v;

    // State outputs remain row-major even when the working state lives transposed
    // in TCM. Amortize the TCM transpose over prefill tokens; short tails use the row kernels.
    const uintptr_t shared_begin = reinterpret_cast<uintptr_t>(ctx.shared.data);
    const size_t    tcm_offset   = align_up(shared_begin, GDN_TCM_ALIGNMENT) - shared_begin;
    const size_t    tcm_bytes    = (S_v * S_v + 3 * S_v) * sizeof(float);
    const bool      transposed   = !kda &&
                            n_tokens >= GDN_CHUNK_SIZE && S_v % 4 == 0 &&
                            S_v >= (int64_t) __riscv_vsetvlmax_e32m2() && S_v <= (int64_t) __riscv_vsetvlmax_e32m4() &&
                            ctx.shared.data && tcm_offset <= ctx.shared.size &&
                            tcm_bytes <= ctx.shared.size - tcm_offset;
    float * tcm_state = transposed ? reinterpret_cast<float *>(shared_begin + tcm_offset) : nullptr;
    float * staged    = transposed ? tcm_state + S_v * S_v : nullptr;

    // Two alternating K buffers, Q and a deferred delta. Replay uses the original state path.
    const bool pipeline = transposed && !replay_counts && S_v == 128 && __riscv_vsetvlmax_e32m2() == 64 &&
                          tcm_bytes + S_v * sizeof(float) <= ctx.shared.size - tcm_offset;

    // prefill: chunkwise form (the token recurrence below handles the remaining cases)
    const bool chunked = !transposed && !kda && n_tokens >= GDN_CHUNK_SIZE && S_v <= (int64_t) __riscv_vsetvlmax_e32m4() &&
        src_q->type == GGML_TYPE_F32 && src_k->type == GGML_TYPE_F32 && src_v->type == GGML_TYPE_F32 &&
        src_g->type == GGML_TYPE_F32 && src_beta->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(src_q) &&
        ggml_is_contiguous_rows(src_k) && ggml_is_contiguous_rows(src_v) && ggml_is_contiguous(src_g) &&
        ggml_is_contiguous(src_beta) && src_beta->ne[0] == 1;
    const gdn_chunk_args chunk_args = { src_q, src_k, src_v, src_g, src_beta, S_v, H, n_tokens, scale };
    // Decode (n_tokens == 1, any n_seqs) and prefill tail chunks up to 4 tokens
    // run the fused single-pass row update: the state is read/written once per
    // token instead of once per phase, which halves the kernel time at
    // n_tokens == 1. Larger chunks keep the reference two-pass form — its early
    // state store keeps row loads pipelined, and with the chunk state L2
    // resident it already runs at the DRAM floor, so the fused form cannot win
    // there (measured crossover ~8 tokens; chunks are 64, or 16 with kda).
    // The fused form keeps a whole row in registers; wider rows (e.g. S_v = 128
    // at VLEN = 256) take the two-pass form, whose helpers strip-mine the row.
    const bool fused    = n_tokens <= 4 && S_v <= (int64_t) __riscv_vsetvlmax_e32m8();
    const bool two_pass = !fused && !transposed && !chunked;
    std::vector<float> scratch(two_pass ? (size_t) (3 * S_v) : kda ? (size_t) S_v : 0);
    float * decay   = scratch.data();
    float * delta   = two_pass ? decay + S_v : nullptr;
    float * state_q = two_pass ? delta + S_v : nullptr;

    static thread_local std::vector<float> state_work;
    if (keep && !transposed && !chunked && state_work.size() < (size_t) state_elems) {
        state_work.resize(state_elems);
    }

    const int64_t rq3 = src_v->ne[3] / src_q->ne[3];
    const int64_t rk3 = src_v->ne[3] / src_k->ne[3];

    const bool cyclic = state_output && !replay_counts && n_tokens == 1 && !kda && n_seqs == 1 &&
                        H == 32 && S_v == 128 && ctx.nth == 8 && __riscv_vsetvlmax_e32m4() == 128;
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = cyclic ? (ir - ir0) * ctx.nth + ctx.ith : ir % H;
        const int64_t iv3 = ir / H;
        const int64_t iq1 = iv1 % src_q->ne[1];
        const int64_t ik1 = iv1 % src_k->ne[1];
        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        float *       state_dst = state_out_base + (iv3 * H + iv1) * state_elems;
        const float * s_in      = state_in_base + iv3 * state_seq_stride + iv1 * state_elems;
        const int64_t n_replay  = replay_counts ? replay_counts[iv3] : 0;
        if (n_replay || keep) {
            if (state_dst != s_in) {
                memcpy(state_dst, s_in, state_elems * sizeof(float));
            }
            if (n_replay) {
                gdn_replay_head(op, iv3, ik1, iv1, n_replay, state_dst, decay);
            }
            s_in = state_dst;
        }
        // With keep set, the output is the state before the current ubatch.
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;
        if (chunked) {
            gdn_chunked_head(chunk_args, iq1, ik1, iv1, iq3, ik3, iv3, s_in, keep ? nullptr : state_dst, attn_data);
            continue;
        }

        float * s_out = transposed ? tcm_state : keep ? state_work.data() : state_dst;
        if (transposed) {
            gdn_transpose(S_v, S_v, s_in, S_v, s_out, S_v);
            if (pipeline) {
                // A pending product of -0 preserves either sign of an input zero in RNE.
                std::fill_n(staged + S_v, S_v, 0.0f);
                std::fill_n(staged + 3 * S_v, S_v, -0.0f);
            }
        } else if (!fused && s_out != s_in) {
            memcpy(s_out, s_in, (size_t) (S_v * S_v) * sizeof(float));
        }
        // In the fused form the first token is fused with the state copy: it
        // reads the input state row and writes the updated row straight to the
        // output, so decode (n_tokens == 1) never materialises an intermediate
        // copy.
        const float * s_cur = s_in;

        for (int64_t t = 0; t < n_tokens; ++t) {
            const float * q    = (const float *) ((const char *) src_q->data + iq3 * src_q->nb[3] + t * src_q->nb[2] +
                                               iq1 * src_q->nb[1]);
            const float * k    = (const float *) ((const char *) src_k->data + ik3 * src_k->nb[3] + t * src_k->nb[2] +
                                               ik1 * src_k->nb[1]);
            const float * v    = (const float *) ((const char *) src_v->data + iv3 * src_v->nb[3] + t * src_v->nb[2] +
                                               iv1 * src_v->nb[1]);
            const float   beta = *(const float *) ((const char *) src_beta->data + iv3 * src_beta->nb[3] +
                                                 t * src_beta->nb[2] + iv1 * src_beta->nb[1]);
            const float * g    = (const float *) ((const char *) src_g->data + iv3 * src_g->nb[3] + t * src_g->nb[2] +
                                               iv1 * src_g->nb[1]);

            if (pipeline) {
                float *      keys  = staged + (t & 1) * S_v;
                float *      query = staged + 2 * S_v;
                const size_t vl    = __riscv_vsetvl_e32m4(S_v);
                __riscv_vse32_v_f32m4(keys, __riscv_vle32_v_f32m4(k, vl), vl);
                __riscv_vse32_v_f32m4(query, __riscv_vle32_v_f32m4(q, vl), vl);
                gdn_recurrent_pipeline_128(s_out, keys, query, expf(g[0]), v, beta,
                                           rvv_gdn_dot_f32(keys, query, S_v), scale, attn_data,
                                           staged + (1 - (t & 1)) * S_v, staged + 3 * S_v, t + 1 == n_tokens);
                attn_data += S_v * H;
                continue;
            }
            if (transposed) {
                memcpy(staged, k, S_v * sizeof(float));
                memcpy(staged + S_v, q, S_v * sizeof(float));
                memcpy(staged + 2 * S_v, v, S_v * sizeof(float));
                k = staged;
                q = staged + S_v;
                v = staged + 2 * S_v;
            }
            const float kq = rvv_gdn_dot_f32(k, q, S_v);

            if (transposed) {
                gdn_recurrent_transposed(s_out, k, q, expf(g[0]), v, beta, kq, scale, attn_data, S_v);
            } else if (fused) {
                float decay_scalar = 0.0f;
                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        decay[i] = expf(g[i]);
                    }
                } else {
                    decay_scalar = expf(g[0]);
                }

                if (n_tokens == 1 && !kda && S_v % 2 == 0 && S_v == (int64_t) __riscv_vsetvlmax_e32m4()) {
                    gdn_recurrent_rows_pair(s_out, s_cur, k, q, v, decay_scalar, beta, kq, scale, S_v, attn_data);
                } else if (S_v <= (int64_t) __riscv_vsetvlmax_e32m4()) {
                    const size_t       vl = __riscv_vsetvl_e32m4(S_v);
                    const vfloat32m4_t kv = __riscv_vle32_v_f32m4(k, vl);
                    const vfloat32m4_t qv = __riscv_vle32_v_f32m4(q, vl);
                    const vfloat32m4_t dv =
                        kda ? __riscv_vle32_v_f32m4(decay, vl) : __riscv_vfmv_v_f_f32m4(decay_scalar, vl);
                    for (int64_t j = 0; j < S_v; ++j) {
                        attn_data[j] = rvv_gdn_fused_row_f32(s_out + j * S_v, s_cur + j * S_v, kv, qv, dv, v[j], beta,
                                                             kq, scale, vl);
                    }
                } else {
                    const size_t       vl = __riscv_vsetvl_e32m8(S_v);
                    const vfloat32m8_t kv = __riscv_vle32_v_f32m8(k, vl);
                    const vfloat32m8_t qv = __riscv_vle32_v_f32m8(q, vl);
                    const vfloat32m8_t dv =
                        kda ? __riscv_vle32_v_f32m8(decay, vl) : __riscv_vfmv_v_f_f32m8(decay_scalar, vl);
                    for (int64_t j = 0; j < S_v; ++j) {
                        attn_data[j] = rvv_gdn_fused_row_f32(s_out + j * S_v, s_cur + j * S_v, kv, qv, dv, v[j], beta,
                                                             kq, scale, vl);
                    }
                }
                s_cur = s_out;
            } else {
                float decay_scalar = 0.0f;
                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        decay[i] = expf(g[i]);
                    }
                } else {
                    decay_scalar = expf(g[0]);
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    const auto dots = rvv_gdn_decay_dots_f32_impl<true>(s_out + j * S_v, decay, decay_scalar, k, q, S_v, kda);
                    delta[j]        = (v[j] - dots.state_k) * beta;
                    state_q[j]      = dots.state_q;
                }
                for (int64_t j = 0; j < S_v; ++j) {
                    rvv_gdn_update_f32(s_out + j * S_v, k, delta[j], S_v);
                    attn_data[j] = (state_q[j] + delta[j] * kq) * scale;
                }
            }
            attn_data += S_v * H;
        }
        if (pipeline) {
            const size_t vl = __riscv_vsetvl_e32m4(S_v);
            for (int64_t j = 0; j < S_v; ++j) {
                const auto col = __riscv_vlse32_v_f32m4(s_out + j, S_v * sizeof(float), vl);
                __riscv_vse32_v_f32m4(state_dst + j * S_v, col, vl);
            }
        } else if (transposed && !keep) {
            gdn_transpose(S_v, S_v, s_out, S_v, state_dst, S_v);
        }
    }
}

static bool gdn_state_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (!na || !nb) {
        return false;
    }
    const uintptr_t x = reinterpret_cast<uintptr_t>(a);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < na : x - y < nb;
}

static bool gdn_state_direct_valid(const ggml_tensor * gdn, const ggml_tensor * copy) {
    const size_t state_bytes = ggml_nbytes(gdn->src[5]);
    if (!gdn->data || !copy->data || copy->data != gdn->src[5]->data ||
        !ggml_is_contiguous(copy) || ggml_nbytes(copy) != state_bytes ||
        gdn_state_ranges_overlap(copy->data, state_bytes, gdn->data, ggml_nbytes(gdn))) {
        return false;
    }
    for (int j = 0; j < 5; ++j) {
        if (!gdn->src[j]->data || gdn_state_ranges_overlap(copy->data, state_bytes,
                                                         gdn->src[j]->data, ggml_nbytes(gdn->src[j]))) {
            return false;
        }
    }
    return true;
}

void forward_gdn_state_store(ggml::spacemit::context & ctx, ggml_tensor * gdn, ggml_tensor * copy) {
    if (gdn_state_direct_valid(gdn, copy)) {
        // Each head owns disjoint state rows.
        forward_gated_delta_net(ctx, gdn, (float *) copy->data);
    } else {
        forward_gated_delta_net(ctx, gdn);
        ctx.sync();
        forward_cpy_strided_f32(ctx, copy);
    }
}

void forward_arange_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const float start = ggml_get_op_params_f32(op, 0);
    const float step  = ggml_get_op_params_f32(op, 2);
    float * dst = static_cast<float *>(op->data);

    const int64_t n = ggml_nelements(op);
    const int64_t chunk = (n + ctx.nth - 1) / ctx.nth;
    const int64_t begin = chunk * ctx.ith;
    const int64_t end = std::min(begin + chunk, n);
    for (int64_t i = begin; i < end; ) {
        const size_t vl = __riscv_vsetvl_e64m4(end - i);
        vuint64m4_t index = __riscv_vadd_vx_u64m4(__riscv_vid_v_u64m4(vl), i, vl);
        vfloat32m2_t values = __riscv_vfncvt_f_xu_w_f32m2(index, vl);
        values = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(start, vl), step, values, vl);
        __riscv_vse32_v_f32m2(dst + i, values, vl);
        i += vl;
    }
}

void forward_scale_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    float scale;
    float bias;
    memcpy(&scale, op->op_params, sizeof(float));
    memcpy(&bias, op->op_params + 1, sizeof(float));

    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const int64_t ne0 = src0->ne[0], ne1 = src0->ne[1],
                  ne2 = src0->ne[2], ne3 = src0->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr    = (nrows + nth - 1) / nth;
    const int64_t ir0   = dr * ith;
    const int64_t ir1   = MIN(ir0 + dr, nrows);

    // The pooled mask stores one element per row.
    const int64_t step = ne0 == 1 && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) ? dr : 1;
    for (int64_t ir = ir0; ir < ir1; ir += step) {
        const int64_t i3 = ir / (ne1 * ne2);
        const int64_t i2 = (ir - i3 * ne1 * ne2) / ne1;
        const int64_t i1 = ir % ne1;

        const float * src_row = (const float *)((const char *)src0->data
            + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
        float * dst_row = (float *)((char *)dst->data
            + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        int64_t remaining = ne0 * MIN(step, ir1 - ir);
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m4(remaining);
            vfloat32m4_t v  = __riscv_vle32_v_f32m4(src_row, vl);
            if (bias == 0.0f) {
                v = __riscv_vfmul_vf_f32m4(v, scale, vl);
            } else {
                const auto offset = __riscv_vfmv_v_f_f32m4(bias, vl);
                v = __riscv_vfmacc_vf_f32m4(offset, scale, v, vl);
            }
            __riscv_vse32_v_f32m4(dst_row, v, vl);
            src_row   += vl;
            dst_row   += vl;
            remaining -= vl;
        }
    }
}

void forward_cpy_strided_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nelements(src0) == ggml_nelements(dst));

    const int64_t ne    = ggml_nelements(src0);
    const int64_t ith   = ctx.ith;
    const int64_t nth   = ctx.nth;

    // Include the source row gaps when checking for overlap. Keep aliased
    // views on the coordinate-aware path below.
    const uintptr_t src_begin = reinterpret_cast<uintptr_t>(src0->data);
    const uintptr_t dst_begin = reinterpret_cast<uintptr_t>(dst->data);
    const size_t src_bytes = ggml_nbytes(src0);
    const size_t dst_bytes = ggml_nbytes(dst);
    const bool disjoint = src_begin < dst_begin ? dst_begin - src_begin >= src_bytes
                                               : src_begin - dst_begin >= dst_bytes;

    // The convolution state view contains three floats out of each four-float
    // row. Load exactly those three fields, including on the final row where
    // a four-field load would read beyond the backing allocation.
    if (disjoint && src0->ne[0] == 3 && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->nb[0] == sizeof(float) && src0->nb[1] == 4 * sizeof(float)) {
        const int64_t rows_per_thread = (src0->ne[1] + nth - 1) / nth;
        const int64_t row0 = rows_per_thread * ith;
        const int64_t row1 = MIN(row0 + rows_per_thread, src0->ne[1]);
        if (row0 >= row1) {
            return;
        }

        for (int64_t row = row0; row < row1;) {
            const size_t vl = __riscv_vsetvl_e32m1(row1 - row);
            const float * src_ptr = (const float *) ((const char *) src0->data + row * src0->nb[1]);
            float * dst_ptr = (float *) dst->data + 3 * row;
            const vfloat32m1x3_t rows = __riscv_vlsseg3e32_v_f32m1x3(src_ptr, 4 * sizeof(float), vl);
            __riscv_vsseg3e32_v_f32m1x3(dst_ptr, rows, vl);
            row += vl;
        }
        return;
    }

    const int64_t dr    = (ne + nth - 1) / nth;
    const int64_t i0    = dr * ith;
    const int64_t i1    = MIN(i0 + dr, ne);
    if (i0 >= i1) {
        return;
    }

    // A contiguous source can be copied with the RVV memcpy primitive, but
    // CPY is also used for state/view updates where source and destination
    // may alias.  Only take the flat-copy path when the complete byte ranges
    // are disjoint; otherwise retain the coordinate-aware implementation
    // below (which is safe for exact/self-overlapping views).
    if (disjoint && ggml_is_contiguous(src0)) {
        memcpy1d((char *) dst->data + i0 * sizeof(float),
                 (const char *) src0->data + i0 * sizeof(float),
                 (i1 - i0) * sizeof(float));
        return;
    }

    float *       dst_ptr = (float *) dst->data + i0;

    for (int64_t i = i0; i < i1; i++) {
        int64_t rem = i;
        const int64_t i3_  = rem / (src0->ne[0] * src0->ne[1] * src0->ne[2]); rem -= i3_ * src0->ne[0] * src0->ne[1] * src0->ne[2];
        const int64_t i2_  = rem / (src0->ne[0] * src0->ne[1]);                rem -= i2_ * src0->ne[0] * src0->ne[1];
        const int64_t i1_  = rem / src0->ne[0];
        const int64_t i0_  = rem % src0->ne[0];
        const float * src_elem = (const float *)((const char *)src0->data
            + i0_ * src0->nb[0] + i1_ * src0->nb[1]
            + i2_ * src0->nb[2] + i3_ * src0->nb[3]);
        dst_ptr[i - i0] = *src_elem;
    }
}

void forward_cpy_f32_row_strided(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32);
    GGML_ASSERT(op->nb[0] == sizeof(float) && src0->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_nelements(src0) == ggml_nelements(dst));

    const int64_t nc  = src0->ne[0];
    const int64_t nr1 = src0->ne[1];
    const int64_t nr2 = src0->ne[2];
    const int64_t nr3 = src0->ne[3];
    const int64_t nrows = nr1 * nr2 * nr3; // rows of nc floats

    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    // rows per thread, flattened over the outer dims
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = MIN(r0 + dr, nrows);
    if (r0 >= r1) {
        return;
    }

    // each row is contiguous (nb[0] == sizeof(float)); the row strides (nb[1..3]) are arbitrary on
    // either side, including partial writes into recurrent cache views.
    const size_t row_bytes = nc * sizeof(float);
    for (int64_t r = r0; r < r1; ++r) {
        int64_t rem = r;
        const int64_t i3 = rem / (nr1 * nr2); rem -= i3 * nr1 * nr2;
        const int64_t i2 = rem / nr1;
        const int64_t i1 = rem - i2 * nr1;

        const char * sp = (const char *) src0->data + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3];
        char *       dp = (char *)       dst->data + i1 * dst->nb[1]  + i2 * dst->nb[2]  + i3 * dst->nb[3];
        memcpy1d(dp, sp, row_bytes);
    }
}

void forward_cpy_i32_to_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(op) && ggml_nelements(src) == ggml_nelements(op));
    const int64_t ne = ggml_nelements(op);
    const int64_t dr = (ne + ctx.nth - 1) / ctx.nth;
    const int64_t end = std::min(ne, dr * (ctx.ith + 1));
    for (int64_t i = dr * ctx.ith; i < end;) {
        const size_t vl = __riscv_vsetvl_e32m4(end - i);
        const vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *) src->data + i, vl);
        __riscv_vse32_v_f32m4((float *) op->data + i, __riscv_vfcvt_f_x_v_f32m4(v, vl), vl);
        i += vl;
    }
}

void forward_cpy_f32_to_i32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const float * src = static_cast<const float *>(op->src[0]->data);
    int32_t * dst = static_cast<int32_t *>(op->data);
    const int64_t n = ggml_nelements(op);
    const int64_t chunk = (n + ctx.nth - 1) / ctx.nth;
    const int64_t begin = chunk * ctx.ith;
    const int64_t end = std::min(begin + chunk, n);
    for (int64_t i = begin; i < end; ) {
        const size_t vl = __riscv_vsetvl_e32m4(end - i);
        vfloat32m4_t values = __riscv_vle32_v_f32m4(src + i, vl);
        __riscv_vse32_v_i32m4(dst + i, __riscv_vfcvt_rtz_x_f_v_i32m4(values, vl), vl);
        i += vl;
    }
}

void forward_cpy_f32_to_f16(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nelements(src0) == ggml_nelements(dst));

    const int64_t ne  = ggml_nelements(src0);
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const int64_t dr = (ne + nth - 1) / nth;
    const int64_t i0 = dr * ith;
    const int64_t i1 = MIN(i0 + dr, ne);

    const float *    sp = (const float *)    src0->data + i0;
    _Float16 *       dp = (_Float16 *)       dst->data  + i0;

    int64_t remaining = i1 - i0;
    while (remaining > 0) {
        const size_t     vl  = __riscv_vsetvl_e32m4(remaining);
        vfloat32m4_t     v32 = __riscv_vle32_v_f32m4(sp, vl);
        vfloat16m2_t     v16 = __riscv_vfncvt_f_f_w_f16m2(v32, vl);
        __riscv_vse16_v_f16m2(dp, v16, vl);
        sp        += vl;
        dp        += vl;
        remaining -= vl;
    }
}

void forward_cpy_f16_to_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nelements(src0) == ggml_nelements(dst));

    const int64_t ne  = ggml_nelements(src0);
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const int64_t dr = (ne + nth - 1) / nth;
    const int64_t i0 = dr * ith;
    const int64_t i1 = MIN(i0 + dr, ne);

    const _Float16 * sp = (const _Float16 *) src0->data + i0;
    float *          dp = (float *)          dst->data  + i0;

    int64_t remaining = i1 - i0;
    while (remaining > 0) {
        const size_t     vl  = __riscv_vsetvl_e16m2(remaining);
        vfloat16m2_t     v16 = __riscv_vle16_v_f16m2(sp, vl);
        vfloat32m4_t     v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
        __riscv_vse32_v_f32m4(dp, v32, vl);
        sp        += vl;
        dp        += vl;
        remaining -= vl;
    }
}

void forward_unary_tanh_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t ne  = ggml_nelements(src0);
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const int64_t dr = (ne + nth - 1) / nth;
    const int64_t i0 = dr * ith;
    const int64_t i1 = MIN(i0 + dr, ne);

    const float * src_ptr = (const float *) src0->data + i0;
    float *       dst_ptr = (float *) dst->data + i0;

    int64_t remaining = i1 - i0;

    while (remaining > 0) {
        const size_t vl = __riscv_vsetvl_e32m2(remaining);
        vfloat32m2_t v  = __riscv_vle32_v_f32m2(src_ptr, vl);
        v               = rvv_tanh_approx_f32m2(v, vl);
        __riscv_vse32_v_f32m2(dst_ptr, v, vl);
        src_ptr   += vl;
        dst_ptr   += vl;
        remaining -= vl;
    }
}

void forward_unary_gelu_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t ne  = ggml_nelements(src0);
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const int64_t dr = (ne + nth - 1) / nth;
    const int64_t i0 = dr * ith;
    const int64_t i1 = MIN(i0 + dr, ne);

    const float * src_ptr = (const float *) src0->data;
    float *       dst_ptr = (float *) dst->data;

    static constexpr float GELU_ALPHA = 0.7978845608f;
    static constexpr float GELU_BETA  = 0.044715f;

    int64_t i = i0;
    while (i < i1) {
        const size_t vl = __riscv_vsetvl_e32m2(i1 - i);

        vfloat32m2_t x     = __riscv_vle32_v_f32m2(src_ptr + i, vl);
        vfloat32m2_t x2    = __riscv_vfmul_vv_f32m2(x, x, vl);
        vfloat32m2_t inner = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(1.0f, vl), GELU_BETA, x2, vl);
        inner              = __riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(x, inner, vl), GELU_ALPHA, vl);
        vfloat32m2_t th    = rvv_tanh_approx_f32m2(inner, vl);
        vfloat32m2_t out   = __riscv_vfmul_vf_f32m2(
                __riscv_vfmul_vv_f32m2(x, __riscv_vfadd_vf_f32m2(th, 1.0f, vl), vl), 0.5f, vl);
        __riscv_vse32_v_f32m2(dst_ptr + i, out, vl);
        i += vl;
    }
}

void forward_unary_strided_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const bool silu = ggml_get_unary_op(op) == GGML_UNARY_OP_SILU;
    GGML_ASSERT(silu || ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID);
    GGML_ASSERT(src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(src->nb[0] == sizeof(float) && ggml_is_contiguous(op) && ggml_are_same_shape(src, op));

    int64_t span = src->ne[0];
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->nb[d] != span * sizeof(float)) {
            break;
        }
        span *= src->ne[d];
    }
    const int64_t ne = ggml_nelements(op);
    const int64_t dr = (ne + ctx.nth - 1) / ctx.nth;
    const int64_t end = std::min(ne, dr * (ctx.ith + 1));
    float * dst = (float *) op->data;
    for (int64_t i = dr * ctx.ith; i < end;) {
        const int64_t i0 = i % src->ne[0];
        const int64_t i1 = i / src->ne[0] % src->ne[1];
        const int64_t i2 = i / (src->ne[0] * src->ne[1]) % src->ne[2];
        const int64_t i3 = i / (src->ne[0] * src->ne[1] * src->ne[2]);
        const float * row = (const float *) ((const char *) src->data + i0 * src->nb[0] +
                i1 * src->nb[1] + i2 * src->nb[2] + i3 * src->nb[3]);
        const int64_t count = std::min(end - i, span - i % span);
        // Preserve CPU arithmetic on newly offloaded views: recurrent state can
        // amplify differences from the backend's approximate exponential.
        if (silu) {
            for (int64_t j = 0; j < count;) {
                const size_t vl = __riscv_vsetvl_e32m2(count - j);
                const vfloat32m2_t x = __riscv_vle32_v_f32m2(row + j, vl);
                __riscv_vse32_v_f32m2(dst + i + j, ggml_v_silu_m2(x, vl), vl);
                j += vl;
            }
        } else {
            for (int64_t j = 0; j < count;) {
                const int n = (int) std::min<int64_t>(count - j, INT32_MAX);
                ggml_vec_sigmoid_f32(n, dst + i + j, row + j);
                j += n;
            }
        }
        i += count;
    }
}

void forward_unary_silu_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t ne  = ggml_nelements(src0);
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const int64_t dr = (ne + nth - 1) / nth;
    const int64_t i0 = dr * ith;
    const int64_t i1 = MIN(i0 + dr, ne);

    const float * src_ptr = (const float *) src0->data;
    float *       dst_ptr = (float *) dst->data;

    int64_t i = i0;
    while (i < i1) {
        const size_t     vl      = __riscv_vsetvl_e32m2(i1 - i);
        vfloat32m2_t     x       = __riscv_vle32_v_f32m2(src_ptr + i, vl);
        vfloat32m2_t     neg_x   = __riscv_vfneg_v_f32m2(x, vl);
        vfloat32m2_t     exp_neg = rvv_expf_approx_f32m2(neg_x, vl);
        vfloat32m2_t     denom   = __riscv_vfadd_vf_f32m2(exp_neg, 1.0f, vl);
        vfloat32m2_t     out     = __riscv_vfdiv_vv_f32m2(x, denom, vl);
        __riscv_vse32_v_f32m2(dst_ptr + i, out, vl);
        i += vl;
    }
}

// Helper macro: simple elementwise F32 unary kernel with RVV
#define DEFINE_UNARY_F32_RVV(name, rvv_expr) \
void name(ggml::spacemit::context & ctx, ggml_tensor * op) { \
    const ggml_tensor * src0 = op->src[0]; \
    ggml_tensor *       dst  = op; \
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32); \
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_are_same_shape(src0, dst)); \
    const int64_t ne  = ggml_nelements(src0); \
    const int64_t ith = ctx.ith, nth = ctx.nth; \
    const int64_t dr  = (ne + nth - 1) / nth; \
    const int64_t i0  = dr * ith, i1 = MIN(i0 + dr, ne); \
    const float * sp  = (const float *) src0->data; \
    float *       dp  = (float *)       dst->data; \
    int64_t i = i0; \
    while (i < i1) { \
        const size_t vl = __riscv_vsetvl_e32m2(i1 - i); \
        vfloat32m2_t v  = __riscv_vle32_v_f32m2(sp + i, vl); \
        vfloat32m2_t r  = (rvv_expr); \
        __riscv_vse32_v_f32m2(dp + i, r, vl); \
        i += vl; \
    } \
}

static inline vfloat32m2_t rvv_gelu_erf_f32m2(vfloat32m2_t x, size_t vl) {
    // Abramowitz and Stegun 7.1.26 on |x| / sqrt(2), restoring the sign after evaluation.
    const vfloat32m2_t z = __riscv_vfmul_vf_f32m2(__riscv_vfabs_v_f32m2(x, vl), 0.7071067812f, vl);
    const vfloat32m2_t one = __riscv_vfmv_v_f_f32m2(1.0f, vl);
    const vfloat32m2_t t = __riscv_vfrdiv_vf_f32m2(__riscv_vfmacc_vf_f32m2(one, 0.3275911f, z, vl), 1.0f, vl);
    vfloat32m2_t p = __riscv_vfmv_v_f_f32m2(1.061405429f, vl);
    p = __riscv_vfmadd_vv_f32m2(p, t, __riscv_vfmv_v_f_f32m2(-1.453152027f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, t, __riscv_vfmv_v_f_f32m2( 1.421413741f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, t, __riscv_vfmv_v_f_f32m2(-0.284496736f, vl), vl);
    p = __riscv_vfmadd_vv_f32m2(p, t, __riscv_vfmv_v_f_f32m2( 0.254829592f, vl), vl);
    const vfloat32m2_t e = rvv_expf_approx_f32m2(__riscv_vfneg_v_f32m2(__riscv_vfmul_vv_f32m2(z, z, vl), vl), vl);
    const vfloat32m2_t mag = __riscv_vfnmsac_vv_f32m2(one, __riscv_vfmul_vv_f32m2(p, t, vl), e, vl);
    const vfloat32m2_t erf = __riscv_vfsgnj_vv_f32m2(mag, x, vl);
    return __riscv_vfmul_vv_f32m2(__riscv_vfmul_vf_f32m2(x, 0.5f, vl), __riscv_vfadd_vf_f32m2(erf, 1.0f, vl), vl);
}

DEFINE_UNARY_F32_RVV(forward_unary_gelu_erf_f32,
    rvv_gelu_erf_f32m2(v, vl))
DEFINE_UNARY_F32_RVV(forward_unary_exp_f32,
    rvv_expf_approx_f32m2(v, vl))
DEFINE_UNARY_F32_RVV(forward_unary_sigmoid_f32,
    __riscv_vfdiv_vv_f32m2(
        __riscv_vfmv_v_f_f32m2(1.0f, vl),
        __riscv_vfadd_vf_f32m2(rvv_expf_approx_f32m2(__riscv_vfneg_v_f32m2(v, vl), vl), 1.0f, vl),
        vl))
DEFINE_UNARY_F32_RVV(forward_unary_neg_f32,
    __riscv_vfneg_v_f32m2(v, vl))
DEFINE_UNARY_F32_RVV(forward_unary_softplus_f32,
    /* softplus(x) = log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|)) */
    __riscv_vfadd_vv_f32m2(
        __riscv_vfmax_vf_f32m2(v, 0.0f, vl),
        rvv_log1pf_01_f32m2(rvv_expf_approx_f32m2(
            __riscv_vfneg_v_f32m2(__riscv_vfabs_v_f32m2(v, vl), vl), vl), vl),
        vl))

// Plain softmax (no mask, no sinks, no ALiBi) — RVV fast path
static void forward_soft_max_plain_f32(ggml::spacemit::context & ctx, ggml_tensor * op, float scale) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t ncols      = ne00;
    const int64_t task_count = ne01 * ne02 * ne03;
    const int64_t ith        = ctx.ith;
    const int64_t nth        = ctx.nth;

    const int64_t dr    = (task_count + nth - 1) / nth;
    const int64_t row0  = dr * ith;
    const int64_t row1  = MIN(row0 + dr, task_count);

    for (int64_t row = row0; row < row1; row++) {
        const int64_t i03 = row / (ne02 * ne01);
        const int64_t i02 = (row - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = row - i03 * ne02 * ne01 - i02 * ne01;

        const float * src_row = (const float *) ((const char *) src0->data
            + i01 * nb01 + i02 * nb02 + i03 * nb03);
        float * dst_row = (float *) ((const char *) dst->data
            + i01 * nb1  + i02 * nb2  + i03 * nb3);

        // find max
        float max_val = -INFINITY;
        {
            int64_t n = ncols;
            const float * p = src_row;
            while (n > 0) {
                const size_t     vl  = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t     v   = __riscv_vle32_v_f32m4(p, vl);
                vfloat32m1_t     red = __riscv_vfredmax_vs_f32m4_f32m1(
                    v, __riscv_vfmv_v_f_f32m1(-INFINITY, 1), vl);
                float cur_max = __riscv_vfmv_f_s_f32m1_f32(red);
                if (cur_max > max_val) max_val = cur_max;
                p += vl;
                n -= vl;
            }
        }
        max_val *= scale;

        // copy src*scale into dst, then compute exp(dst[i] - max_val) in-place and sum
        {
            int64_t       n  = ncols;
            const float * sp = src_row;
            float *       dp = dst_row;
            while (n > 0) {
                const size_t vl = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t v  = __riscv_vle32_v_f32m4(sp, vl);
                v               = __riscv_vfmul_vf_f32m4(v, scale, vl);
                __riscv_vse32_v_f32m4(dp, v, vl);
                sp += vl;
                dp += vl;
                n  -= vl;
            }
        }
        const float sum = rvv_softmax_exp_inplace_f32(dst_row, ncols, max_val);

        // normalize
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        {
            int64_t n  = ncols;
            float * dp = dst_row;
            while (n > 0) {
                const size_t vl = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t v  = __riscv_vle32_v_f32m4(dp, vl);
                v               = __riscv_vfmul_vf_f32m4(v, inv_sum, vl);
                __riscv_vse32_v_f32m4(dp, v, vl);
                dp += vl;
                n  -= vl;
            }
        }
    }
}

void forward_soft_max_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];  // mask (f32 or f16), optional
    const ggml_tensor * src2 = op->src[2];  // sinks (f32 [ne2]), optional
    ggml_tensor *       dst  = op;

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    (const float *) op->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));

    if (!src1 && !src2 && max_bias == 0.0f) {
        forward_soft_max_plain_f32(ctx, op, scale);
        return;
    }

    // mask / sinks / ALiBi path — mirrors ggml_compute_forward_soft_max_f32
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;

    const bool use_f16 = src1 && src1->type == GGML_TYPE_F16;
    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const float * sk = src2 ? (const float *) src2->data : nullptr;

    for (int64_t i3 = 0; i3 < ne03; ++i3) {
        for (int64_t i2 = 0; i2 < ne02; ++i2) {
            for (int64_t i1 = ith; i1 < ne01; i1 += nth) {
                const float * sp = (const float *) ((const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03);
                float       * dp = (float *)       ((char *) dst->data  + i1 * nb1  + i2 * nb2  + i3 * nb3);

                const char * mp = nullptr;
                if (src1) {
                    const int64_t i12 = i2 % ne12;
                    const int64_t i13 = i3 % ne13;
                    mp = (const char *) src1->data + i1 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3];
                }

                const uint32_t h     = i2;
                const float    slope = (max_bias > 0.0f)
                    ? (h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1))
                    : 1.0f;

                // pass 1: max of src*scale (+ slope*mask), corrected by the sink
                float max_val = -INFINITY;
                for (int64_t i0 = 0; i0 < ne00; ++i0) {
                    float val = sp[i0] * scale;
                    if (mp) {
                        const float mv = use_f16
                            ? ggml_compute_fp16_to_fp32(*(const ggml_fp16_t *) (mp + i0 * src1->nb[0]))
                            : *(const float *) (mp + i0 * src1->nb[0]);
                        val += slope * mv;
                    }
                    if (val > max_val) max_val = val;
                }
                if (sk && sk[i2] > max_val) max_val = sk[i2];

                // pass 2: exp and normalise (double accumulation like ggml-cpu)
                double sum = 0.0;
                for (int64_t i0 = 0; i0 < ne00; ++i0) {
                    float val = sp[i0] * scale;
                    if (mp) {
                        const float mv = use_f16
                            ? ggml_compute_fp16_to_fp32(*(const ggml_fp16_t *) (mp + i0 * src1->nb[0]))
                            : *(const float *) (mp + i0 * src1->nb[0]);
                        val += slope * mv;
                    }
                    dp[i0] = expf(val - max_val);
                    sum   += dp[i0];
                }
                if (sk) sum += expf(sk[i2] - max_val);

                const float inv_sum = (sum > 0.0) ? (float) (1.0 / sum) : 0.0f;
                for (int64_t i0 = 0; i0 < ne00; ++i0) dp[i0] *= inv_sum;
            }
        }
    }
}

// F16 weight (src0[K,M]) x F32 activation (src1[K,N]) -> F32 output (dst[M,N])
// Parallel over output rows m across ctx.nth cores.
void forward_mul_mat_f16_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(_Float16) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    const int64_t M    = src0->ne[1];
    const int64_t K    = src0->ne[0];
    const int64_t N    = src1->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t bn2  = src1->ne[2];
    const int64_t bn3  = src1->ne[3];
    const int64_t ith  = ctx.ith;
    const int64_t nth  = ctx.nth;

    // one work unit per (batch3, batch2, m): a-rows across all b batches
    const int64_t nr = M * bn2 * bn3;
    const int64_t dr = (nr + nth - 1) / nth;
    const int64_t r0 = ith * dr;
    const int64_t r1 = MIN(r0 + dr, nr);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3 = r / (M * bn2);
        const int64_t i2 = (r - i3 * M * bn2) / M;
        const int64_t m  = r - i3 * M * bn2 - i2 * M;
        // src0 batch dims broadcast by block-stretch like ggml-cpu: i02 = i12/r2
        const int64_t r2 = bn2 / ne02;
        const int64_t r3 = bn3 / ne03;
        const int64_t a2 = i2 / r2;
        const int64_t a3 = i3 / r3;

        const _Float16 * w_row = (const _Float16 *)
            ((const char *) src0->data + a2 * src0->nb[2] + a3 * src0->nb[3] + m * src0->nb[1]);

        for (int64_t n = 0; n < N; ++n) {
            const float * x_row = (const float *)
                ((const char *) src1->data + i2 * src1->nb[2] + i3 * src1->nb[3] + n * src1->nb[1]);

            vfloat32m4_t     acc    = __riscv_vfmv_v_f_f32m4(0.0f, __riscv_vsetvlmax_e32m4());
            int64_t          k_left = K;
            const _Float16 * wp     = w_row;
            const float *    xp     = x_row;

            while (k_left > 0) {
                const size_t vl  = __riscv_vsetvl_e16m2(k_left);
                vfloat16m2_t w16 = __riscv_vle16_v_f16m2(wp, vl);
                vfloat32m4_t w32 = __riscv_vfwcvt_f_f_v_f32m4(w16, vl);
                vfloat32m4_t x32 = __riscv_vle32_v_f32m4(xp, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, w32, x32, vl);
                wp     += vl;
                xp     += vl;
                k_left -= vl;
            }

            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t sum  = __riscv_vfredusum_vs_f32m4_f32m1(acc, zero, __riscv_vsetvlmax_e32m4());
            // dst is [M, N, bn2, bn3]: row n of batch (i2, i3) holds M results
            float * d_row = (float *) ((char *) dst->data + i2 * dst->nb[2] + i3 * dst->nb[3] + n * dst->nb[1]);
            d_row[m]      = __riscv_vfmv_f_s_f32m1_f32(sum);
        }
    }
}

// General stride-aware contiguous copy for F32/F16.
// src0 may be non-contiguous; dst is always contiguous.
// Parallel over elements across ctx.nth cores.
template <typename T>
void forward_cont_general(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    ggml_tensor *       dst  = op;

    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_type_size(src0->type) == sizeof(T));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nelements(src0) == ggml_nelements(dst));

    const int64_t ith   = ctx.ith;
    const int64_t nth   = ctx.nth;
    const int64_t nr    = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const int64_t dr    = (nr + nth - 1) / nth;
    const int64_t r0    = dr * ith;
    const int64_t r1    = MIN(r0 + dr, nr);
    const size_t row_size = (size_t) src0->ne[0] * sizeof(T);

    // Match ggml-cpu's fast duplicate path: when the source row itself is
    // contiguous, copy complete rows instead of doing per-element index math.
    if (src0->nb[0] == sizeof(T)) {
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t i3 = r / (src0->ne[2] * src0->ne[1]);
            const int64_t rem = r - i3 * src0->ne[2] * src0->ne[1];
            const int64_t i2 = rem / src0->ne[1];
            const int64_t i1 = rem - i2 * src0->ne[1];
            const char * src_row = (const char *) src0->data + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3];
            char * dst_row = (char *) dst->data + r * row_size;
            memcpy(dst_row, src_row, row_size);
        }
        return;
    }

    // Fully general strided fallback (rare for model graphs).
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3 = r / (src0->ne[2] * src0->ne[1]);
        const int64_t rem = r - i3 * src0->ne[2] * src0->ne[1];
        const int64_t i2 = rem / src0->ne[1];
        const int64_t i1 = rem - i2 * src0->ne[1];
        for (int64_t i0 = 0; i0 < src0->ne[0]; ++i0) {
            const T * src_elem = (const T *)((const char *)src0->data + i0 * src0->nb[0] + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
            ((T *) dst->data)[r * src0->ne[0] + i0] = *src_elem;
        }
    }
}

template void forward_cont_general<float>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_cont_general<_Float16>(ggml::spacemit::context & ctx, ggml_tensor * op);

void forward_glu_geglu_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);

    const int64_t nc    = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int64_t nr    = ggml_nrows(src0);
    const int64_t total = nr * nc;
    const int64_t ith   = ctx.ith;
    const int64_t nth   = ctx.nth;

    const int64_t dr = (total + nth - 1) / nth;
    const int64_t e0 = dr * ith;
    const int64_t e1 = MIN(e0 + dr, total);

    const int32_t swapped = ggml_get_op_params_i32(op, 1);

    static constexpr float GELU_ALPHA = 0.79788456080286535587989211986876f;
    static constexpr float GELU_BETA  = 0.044715f;

    int64_t e = e0;
    while (e < e1) {
        const int64_t r   = e / nc;
        const int64_t c   = e % nc;
        const int64_t run = MIN(nc - c, e1 - e);

        const float * x_row = (const float *) ((const char *) src0->data + r * src0->nb[1]);
        const float * g_row;
        if (src1) {
            g_row = (const float *) ((const char *) src1->data + r * src1->nb[1]);
        } else {
            x_row = x_row + (swapped ? nc : 0);
            g_row = (const float *) ((const char *) src0->data + r * src0->nb[1]) + (swapped ? 0 : nc);
        }
        float * y_row = (float *) ((char *) op->data + r * op->nb[1]);

        const float * xp = x_row + c;
        const float * gp = g_row + c;
        float *       yp = y_row + c;

        int64_t remaining = run;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m2(remaining);

            vfloat32m2_t xv = __riscv_vle32_v_f32m2(xp, vl);
            vfloat32m2_t gv = __riscv_vle32_v_f32m2(gp, vl);

            vfloat32m2_t x2    = __riscv_vfmul_vv_f32m2(xv, xv, vl);
            vfloat32m2_t inner = __riscv_vfmacc_vf_f32m2(__riscv_vfmv_v_f_f32m2(1.0f, vl), GELU_BETA, x2, vl);
            inner              = __riscv_vfmul_vf_f32m2(__riscv_vfmul_vv_f32m2(xv, inner, vl), GELU_ALPHA, vl);

            vfloat32m2_t th   = rvv_tanh_approx_f32m2(inner, vl);
            vfloat32m2_t gelu = __riscv_vfmul_vf_f32m2(
                    __riscv_vfmul_vv_f32m2(xv, __riscv_vfadd_vf_f32m2(th, 1.0f, vl), vl), 0.5f, vl);

            __riscv_vse32_v_f32m2(yp, __riscv_vfmul_vv_f32m2(gelu, gv, vl), vl);

            xp        += vl;
            gp        += vl;
            yp        += vl;
            remaining -= vl;
        }
        e += run;
    }
}

template <typename T>
static void forward_rope_impl(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0         = op->src[0];
    const ggml_tensor * src1         = op->src[1];
    const ggml_tensor * src2         = op->src[2];
    const float *       freq_factors = src2 ? (const float *) src2->data : nullptr;

    const int n_dims     = ggml_get_op_params_i32(op, 1);
    const int mode       = ggml_get_op_params_i32(op, 2);
    const int n_ctx_orig = ggml_get_op_params_i32(op, 4);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   op->op_params + 5,  sizeof(float));
    memcpy(&freq_scale,  op->op_params + 6,  sizeof(float));
    memcpy(&ext_factor,  op->op_params + 7,  sizeof(float));
    memcpy(&attn_factor, op->op_params + 8,  sizeof(float));
    memcpy(&beta_fast,   op->op_params + 9,  sizeof(float));
    memcpy(&beta_slow,   op->op_params + 10, sizeof(float));

    int sections[4] = {0, 0, 0, 0};
    memcpy(sections, op->op_params + 11, sizeof(int) * 4);

    const bool mrope_used = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope  = (mode == GGML_ROPE_TYPE_IMROPE);

    // YaRN correction dims
    float corr_dims[2] = { 0.0f, 0.0f };
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                                 ggml_rope_get_truncate(op), corr_dims);
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const int64_t ne2 = op->ne[2];  // seq-len dimension
    const int64_t nr  = ggml_nrows(op);
    const int64_t dr  = (nr + ctx.nth - 1) / ctx.nth;
    const int64_t ir0 = dr * ctx.ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);
    const int32_t * pos = (const int32_t *) src1->data;
    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[0] + sections[1];
    const int sec_e     = sec_w + sections[2];

    // The small F32 NEOX shape used by Qwen3-0.6B is latency-sensitive and
    // was faster on the original scalar path.  Keep that path shape-based
    // (never model-name based), while larger rotary dimensions use the RVV
    // implementation below.
    const bool legacy_small_f32 = std::is_same_v<T, float> &&
        mode == GGML_ROPE_TYPE_NEOX && op->ne[0] <= 128 &&
        src0->nb[0] == sizeof(float);
    float legacy_cache[512];
    float * cache = legacy_small_f32 ? legacy_cache : nullptr;
    if (!legacy_small_f32) {
        GGML_ASSERT(ctx.workspace_size >= (size_t) ctx.nth * (size_t) (op->ne[0] + ggml::spacemit::cache_line_size_f32) * sizeof(float));
        cache = (float *) ctx.workspace +
                ctx.ith * (op->ne[0] + ggml::spacemit::cache_line_size_f32);
    }
    int64_t last_i2 = -1;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (op->ne[2] * op->ne[1]);
        const int64_t i2 = (ir / op->ne[1]) % op->ne[2];
        const int64_t i1 = ir % op->ne[1];

        if (i2 != last_i2) {
            if (!mrope_used) {
                // Standard / YaRN rope
                float theta = (float) pos[i2];
                for (int i0 = 0; i0 < n_dims; i0 += 2) {
                    const float ff           = freq_factors ? freq_factors[i0 / 2] : 1.0f;
                    const float theta_extrap = theta / ff;
                    const float theta_interp = freq_scale * theta_extrap;
                    float t;
                    if (ext_factor != 0.0f) {
                        const float y        = (i0 / 2 - corr_dims[0]) / fmaxf(0.001f, corr_dims[1] - corr_dims[0]);
                        const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
                        t = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                    } else {
                        t = theta_interp;
                    }
                    float s, c;
                    s = sinf(t);
                    c = cosf(t);
                    cache[i0 + 0] = c * mscale;
                    cache[i0 + 1] = s * mscale;
                    theta *= theta_scale;
                }
            } else {
                // M-RoPE / IMROPE: multiple position sequences in src1
                const float p_t = (float) pos[i2];
                const float p_h = (float) pos[i2 + ne2];
                const float p_w = (float) pos[i2 + ne2 * 2];
                const float p_e = (float) pos[i2 + ne2 * 3];

                float theta_t = p_t;
                float theta_h = p_h;
                float theta_w = p_w;
                float theta_e = p_e;

                for (int i0 = 0; i0 < n_dims; i0 += 2) {
                    const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
                    int sector = (sect_dims > 0) ? (i0 / 2) % sect_dims : 0;

                    float theta;
                    if (is_imrope) {
                        if      (sector % 3 == 0 && sector < 3 * sections[0]) theta = theta_t;
                        else if (sector % 3 == 1 && sector < 3 * sections[1]) theta = theta_h;
                        else if (sector % 3 == 2 && sector < 3 * sections[2]) theta = theta_w;
                        else                                                    theta = theta_e;
                    } else {
                        if      (sector < sections[0])  theta = theta_t;
                        else if (sector < sec_w)         theta = theta_h;
                        else if (sector < sec_e)         theta = theta_w;
                        else                             theta = theta_e;
                    }

                    const float theta_extrap = theta / ff;
                    const float theta_interp = freq_scale * theta_extrap;
                    float t;
                    if (ext_factor != 0.0f) {
                        const float y        = (i0 / 2 - corr_dims[0]) / fmaxf(0.001f, corr_dims[1] - corr_dims[0]);
                        const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
                        t = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                    } else {
                        t = theta_interp;
                    }
                    float s, c;
                    s = sinf(t);
                    c = cosf(t);
                    cache[i0 + 0] = c * mscale;
                    cache[i0 + 1] = s * mscale;

                    theta_t *= theta_scale;
                    theta_h *= theta_scale;
                    theta_w *= theta_scale;
                    theta_e *= theta_scale;
                }
            }
            last_i2 = i2;
        }

        const T * src = (const T *) ((const char *) src0->data + i3 * src0->nb[3] + i2 * src0->nb[2] + i1 * src0->nb[1]);
        T * dst_row   = (T *) ((char *) op->data + i3 * op->nb[3] + i2 * op->nb[2] + i1 * op->nb[1]);

        if (legacy_small_f32) {
            // Preserve the original low-dimensional F32 NEOX implementation.
            const int offset = n_dims / 2;
            for (int i0 = 0; i0 < n_dims; i0 += 2) {
                const int ic = i0 / 2;
                const float x0 = src[ic];
                const float x1 = src[ic + offset];
                dst_row[ic]          = x0 * cache[i0] - x1 * cache[i0 + 1];
                dst_row[ic + offset] = x0 * cache[i0 + 1] + x1 * cache[i0];
            }
        } else {
        // NEOX / MROPE / IMROPE use half-offset rotation.  Qwen3.5 uses
        // contiguous F32 rows here; process all pairs with RVV loads instead
        // of the old scalar element loop.  Keep NORMAL and non-F32 layouts on
        // the reference path because their pair mapping differs.
        if constexpr (std::is_same_v<T, float>) {
            if (mode == GGML_ROPE_TYPE_NEOX || mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
                const int64_t pairs = n_dims / 2;
                int64_t j = 0;
                while (j < pairs) {
                    const size_t vl = __riscv_vsetvl_e32m4((size_t) (pairs - j));
                    const vfloat32m4_t x0 = __riscv_vle32_v_f32m4(src + j, vl);
                    const vfloat32m4_t x1 = __riscv_vle32_v_f32m4(src + j + pairs, vl);
                    const vfloat32m4_t c = __riscv_vlse32_v_f32m4(cache + 2*j, (ptrdiff_t) (2*sizeof(float)), vl);
                    const vfloat32m4_t s = __riscv_vlse32_v_f32m4(cache + 2*j + 1, (ptrdiff_t) (2*sizeof(float)), vl);
                    const vfloat32m4_t y0 = __riscv_vfsub_vv_f32m4(__riscv_vfmul_vv_f32m4(x0, c, vl),
                                                                    __riscv_vfmul_vv_f32m4(x1, s, vl), vl);
                    const vfloat32m4_t y1 = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vv_f32m4(x0, s, vl),
                                                                    __riscv_vfmul_vv_f32m4(x1, c, vl), vl);
                    __riscv_vse32_v_f32m4(dst_row + j, y0, vl);
                    __riscv_vse32_v_f32m4(dst_row + j + pairs, y1, vl);
                    j += vl;
                }
            } else {
                for (int i0 = 0; i0 < n_dims; i0 += 2) {
                    const float x0 = src[i0];
                    const float x1 = src[i0 + 1];
                    dst_row[i0] = x0 * cache[i0] - x1 * cache[i0 + 1];
                    dst_row[i0 + 1] = x0 * cache[i0 + 1] + x1 * cache[i0];
                }
            }
        } else {
            const int offset = n_dims / 2;
            for (int i0 = 0; i0 < n_dims; i0 += 2) {
                const int ic = (mode == GGML_ROPE_TYPE_NORMAL) ? i0 : i0 / 2;
                const int no = (mode == GGML_ROPE_TYPE_NORMAL) ? 1 : offset;
                const float x0 = (float) src[ic];
                const float x1 = (float) src[ic + no];
                dst_row[ic]          = (T) (x0 * cache[i0] - x1 * cache[i0 + 1]);
                dst_row[ic + no] = (T) (x0 * cache[i0 + 1] + x1 * cache[i0]);
            }
        }
        }
        for (int64_t i0 = n_dims; i0 < op->ne[0]; ++i0) {
            dst_row[i0] = src[i0];
        }
    }
}

void forward_rope(ggml::spacemit::context & ctx, ggml_tensor * op) {
    if (op->src[0]->type == GGML_TYPE_F32) {
        forward_rope_impl<float>(ctx, op);
    } else {
        forward_rope_impl<_Float16>(ctx, op);
    }
}

void forward_set_rows(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    ggml_tensor *       dst  = op;

    const int64_t nc  = src0->ne[0];
    const int64_t nr  = src0->ne[1];

    const auto disjoint_from_dst = [dst](const ggml_tensor * src) {
        const uintptr_t sb = reinterpret_cast<uintptr_t>(src->data);
        const uintptr_t db = reinterpret_cast<uintptr_t>(dst->data);
        return sb < db ? db - sb >= ggml_nbytes(src) : sb - db >= ggml_nbytes(dst);
    };

    if (nc == 1 && nr > 0 && src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16 &&
        dst->ne[0] == 1 && dst->ne[2] == src0->ne[2] && dst->ne[3] == src0->ne[3] &&
        src1->type == GGML_TYPE_I32 && src1->nb[0] == sizeof(int32_t) && src1->ne[0] == nr &&
        src1->ne[1] > 0 && src1->ne[2] > 0 && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
        disjoint_from_dst(src0) && disjoint_from_dst(src1)) {
        const int64_t planes = src0->ne[2] * src0->ne[3];
        const int64_t chunk = (planes + ctx.nth - 1) / ctx.nth;
        const int64_t end = MIN(planes, chunk * (ctx.ith + 1));
        for (int64_t plane = ctx.ith * chunk; plane < end; ++plane) {
            const int64_t i11 = plane % src0->ne[2] % src1->ne[1];
            const int64_t i12 = plane / src0->ne[2] % src1->ne[2];
            const int32_t * indices = (const int32_t *) ((const char *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2]);
            const ggml_fp16_t * src = (const ggml_fp16_t *) src0->data + plane * nr;
            ggml_fp16_t * out = (ggml_fp16_t *) dst->data + plane * dst->ne[1];
            for (int64_t i = 0; i < nr; ++i) {
                const int32_t idx = indices[i];
                GGML_ASSERT(idx >= 0 && idx < dst->ne[1]);
                out[idx] = src[i];
            }
        }
        return;
    }

    // Convolution rollback windows contain three adjacent F32 fields per
    // channel, with the snapshot slots outside the channel/sequence planes.
    // These conservative stride guards make every channel/sequence group
    // disjoint even when different source rows select the same slot. Inputs
    // and indices must not alias destination writes.
    const size_t channel_plane = static_cast<size_t>(src0->ne[2]) * 3 * sizeof(float);
    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        nc == 3 && nr > 0 && src0->ne[2] > 0 && src0->ne[3] > 0 &&
        src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src1->ne[1] == 1 && src1->ne[2] == 1 &&
        dst->nb[2] == 3 * sizeof(float) && dst->nb[3] >= channel_plane &&
        dst->nb[1] / static_cast<size_t>(src0->ne[3]) >= dst->nb[3] &&
        disjoint_from_dst(src0) && disjoint_from_dst(src1)) {
        const int64_t channels = src0->ne[2];
        const int64_t groups = channels * src0->ne[3];
        const int64_t dg = (groups + ctx.nth - 1) / ctx.nth;
        const int64_t end = MIN(dg * (ctx.ith + 1), groups);
        for (int64_t group = dg * ctx.ith; group < end;) {
            const int64_t seq = group / channels;
            const int64_t ch0 = group % channels;
            const int64_t ch1 = MIN(channels, ch0 + end - group);
            // Retain source-row order for every owned channel: repeated slot
            // indices therefore keep the final source row, as in the fallback.
            for (int64_t row = 0; row < nr; ++row) {
                const char * index_ptr = (const char *) src1->data + row * src1->nb[0];
                const int64_t idx = src1->type == GGML_TYPE_I64
                        ? *(const int64_t *) index_ptr : *(const int32_t *) index_ptr;
                GGML_ASSERT(idx >= 0 && idx < dst->ne[1]);
                for (int64_t ch = ch0; ch < ch1;) {
                    const size_t vl = __riscv_vsetvl_e32m1(ch1 - ch);
                    const float * src = (const float *) ((const char *) src0->data +
                            row * src0->nb[1] + ch * src0->nb[2] + seq * src0->nb[3]);
                    float * out = (float *) ((char *) dst->data +
                            idx * dst->nb[1] + ch * dst->nb[2] + seq * dst->nb[3]);
                    const vfloat32m1x3_t values = __riscv_vlsseg3e32_v_f32m1x3(src, src0->nb[2], vl);
                    __riscv_vsseg3e32_v_f32m1x3(out, values, vl);
                    ch += vl;
                }
            }
            group += ch1 - ch0;
        }
        return;
    }

    const int64_t dc  = (nc + ctx.nth - 1) / ctx.nth;
    const int64_t c0  = dc * ctx.ith;
    const int64_t c1  = MIN(c0 + dc, nc);

    // Every core owns a disjoint column range but visits source rows in the
    // same order. If indices repeat, this preserves SET_ROWS' last-row-wins
    // semantics without cross-core write races.
    for (int64_t i03 = 0; i03 < src0->ne[3]; ++i03) {
        for (int64_t i02 = 0; i02 < src0->ne[2]; ++i02) {
            const int64_t i11 = i02 % src1->ne[1];
            const int64_t i12 = i03 % src1->ne[2];
            for (int64_t i = 0; i < nr; ++i) {
                const int64_t idx = src1->type == GGML_TYPE_I64
                        ? *(const int64_t *) ((const char *) src1->data + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2])
                        : *(const int32_t *) ((const char *) src1->data + i * src1->nb[0] + i11 * src1->nb[1] + i12 * src1->nb[2]);
                GGML_ASSERT(idx >= 0 && idx < dst->ne[1]);

                const char * src = (const char *) src0->data + i * src0->nb[1] + i02 * src0->nb[2] + i03 * src0->nb[3];
                char * out = (char *) dst->data + idx * dst->nb[1] + i02 * dst->nb[2] + i03 * dst->nb[3];

                int64_t c = c0;
                while (c < c1) {
                    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) {
                        const size_t vl = __riscv_vsetvl_e32m4(c1 - c);
                        const vfloat32m4_t v32 = __riscv_vle32_v_f32m4((const float *) src + c, vl);
                        __riscv_vse16_v_f16m2((_Float16 *) out + c, __riscv_vfncvt_f_f_w_f16m2(v32, vl), vl);
                        c += vl;
                    } else if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) {
                        const size_t vl = __riscv_vsetvl_e16m2(c1 - c);
                        const vfloat16m2_t v16 = __riscv_vle16_v_f16m2((const _Float16 *) src + c, vl);
                        __riscv_vse32_v_f32m4((float *) out + c, __riscv_vfwcvt_f_f_v_f32m4(v16, vl), vl);
                        c += vl;
                    } else if (src0->type == GGML_TYPE_F32) {
                        const size_t vl = __riscv_vsetvl_e32m4(c1 - c);
                        __riscv_vse32_v_f32m4((float *) out + c, __riscv_vle32_v_f32m4((const float *) src + c, vl), vl);
                        c += vl;
                    } else {
                        const size_t vl = __riscv_vsetvl_e16m2(c1 - c);
                        __riscv_vse16_v_f16m2((_Float16 *) out + c,
                                              __riscv_vle16_v_f16m2((const _Float16 *) src + c, vl), vl);
                        c += vl;
                    }
                }
            }
        }
    }
}

void forward_glu_swiglu_f32(ggml::spacemit::context & ctx, ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);

    const int64_t nc      = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int64_t nr      = ggml_nrows(src0);
    const int64_t total   = nr * nc;
    const int64_t dr      = (total + ctx.nth - 1) / ctx.nth;
    const int64_t e0      = dr * ctx.ith;
    const int64_t e1      = MIN(e0 + dr, total);
    const int32_t swapped = ggml_get_op_params_i32(op, 1);

    int64_t e = e0;
    while (e < e1) {
        const int64_t r   = e / nc;
        const int64_t c   = e % nc;
        const int64_t run = MIN(nc - c, e1 - e);

        const float * x_row = (const float *) ((const char *) src0->data + r * src0->nb[1]);
        const float * g_row;
        if (src1) {
            g_row = (const float *) ((const char *) src1->data + r * src1->nb[1]);
        } else {
            x_row += swapped ? nc : 0;
            g_row = (const float *) ((const char *) src0->data + r * src0->nb[1]) + (swapped ? 0 : nc);
        }
        float * y_row = (float *) ((char *) op->data + r * op->nb[1]);

        const float * xp = x_row + c;
        const float * gp = g_row + c;
        float *       yp = y_row + c;
        int64_t remaining = run;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m2(remaining);
            const vfloat32m2_t x = __riscv_vle32_v_f32m2(xp, vl);
            const vfloat32m2_t g = __riscv_vle32_v_f32m2(gp, vl);
            const vfloat32m2_t exp_neg_x = rvv_expf_approx_f32m2(__riscv_vfneg_v_f32m2(x, vl), vl);
            const vfloat32m2_t silu = __riscv_vfdiv_vv_f32m2(
                    x, __riscv_vfadd_vf_f32m2(exp_neg_x, 1.0f, vl), vl);
            __riscv_vse32_v_f32m2(yp, __riscv_vfmul_vv_f32m2(silu, g, vl), vl);
            xp += vl;
            gp += vl;
            yp += vl;
            remaining -= vl;
        }
        e += run;
    }
}

template void forward_binary<GGML_OP_ADD, float>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_SUB, float>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_MUL, float>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_DIV, float>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_ADD, _Float16>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_SUB, _Float16>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_MUL, _Float16>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_binary<GGML_OP_DIV, _Float16>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_sum_rows<float>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_sum_rows<_Float16>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_repeat_nrows<int32_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_repeat_nrows<int16_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_repeat_dim1<int32_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_repeat_dim1<int16_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_get_rows<int32_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_get_rows<int16_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
// Ported from ggml-cpu/spacemit (linpengt/qwen35-opt).
// y = rms_norm(x) * w, fused (the RMS_NORM + MUL pair that ggml_cpu_try_fuse_ops would otherwise run as a
// scalar loop). One pass for the sum of squares, one for y = x * s * w. Rows of at most vlmax(e32m4) elements are
// done four at a time so the four reductions overlap. Each output row is written after its input row is read,
// the same aliasing contract as the generic fused kernel.
void forward_rms_norm_mul_f32(ggml::spacemit::context & ctx, const ggml_tensor * rms, ggml_tensor * mul) {
    const ggml_tensor * src0 = rms->src[0];
    const ggml_tensor * w    = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    ggml_tensor *       dst  = mul;

    const int ith = (int64_t) ctx.ith;
    const int nth = (int64_t) ctx.nth;

    const int64_t n   = src0->ne[0];
    const int64_t ne1 = src0->ne[1], ne2 = src0->ne[2], ne3 = src0->ne[3];
    float         eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    const int64_t rows = ne1 * ne2 * ne3;
    const int64_t per  = (rows + nth - 1) / nth;
    const int64_t r0   = std::min(rows, per * ith);
    const int64_t r1   = std::min(rows, r0 + per);

    auto x_row = [&](int64_t r, int64_t & i1, int64_t & i2, int64_t & i3) {
        i3 = r / (ne2 * ne1);
        i2 = (r - i3 * ne2 * ne1) / ne1;
        i1 = r - i3 * ne2 * ne1 - i2 * ne1;
        return (const float *) ((const char *) src0->data + i1 * src0->nb[1] + i2 * src0->nb[2] + i3 * src0->nb[3]);
    };
    auto y_row = [&](int64_t i1, int64_t i2, int64_t i3) {
        return (float *) ((char *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
    };
    auto w_row = [&](int64_t i1, int64_t i2, int64_t i3) {
        return (const float *) ((const char *) w->data + (i1 % w->ne[1]) * w->nb[1] + (i2 % w->ne[2]) * w->nb[2] +
                                (i3 % w->ne[3]) * w->nb[3]);
    };

    const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    int64_t            r    = r0;
    if (n <= (int64_t) __riscv_vsetvlmax_e32m4() && w->ne[1] == 1 && w->ne[2] == 1 && w->ne[3] == 1) {
        const size_t       vl = __riscv_vsetvl_e32m4(n);
        const vfloat32m4_t wv = __riscv_vle32_v_f32m4((const float *) w->data, vl);
        for (; r + 4 <= r1; r += 4) {
            int64_t       a1, a2, a3, b1, b2, b3, c1, c2, c3, d1, d2, d3;
            const float * xa = x_row(r + 0, a1, a2, a3);
            const float * xb = x_row(r + 1, b1, b2, b3);
            const float * xc = x_row(r + 2, c1, c2, c3);
            const float * xd = x_row(r + 3, d1, d2, d3);
            vfloat32m4_t  va = __riscv_vle32_v_f32m4(xa, vl), vb = __riscv_vle32_v_f32m4(xb, vl);
            vfloat32m4_t  vc = __riscv_vle32_v_f32m4(xc, vl), vd = __riscv_vle32_v_f32m4(xd, vl);
            vfloat32m1_t  sa = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(va, va, vl), zero, vl);
            vfloat32m1_t  sb = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(vb, vb, vl), zero, vl);
            vfloat32m1_t  sc = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(vc, vc, vl), zero, vl);
            vfloat32m1_t  sd = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(vd, vd, vl), zero, vl);
            const float   fa = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(sa) / n + eps);
            const float   fb = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(sb) / n + eps);
            const float   fc = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(sc) / n + eps);
            const float   fd = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(sd) / n + eps);
            __riscv_vse32_v_f32m4(y_row(a1, a2, a3), __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(va, fa, vl), wv, vl), vl);
            __riscv_vse32_v_f32m4(y_row(b1, b2, b3), __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(vb, fb, vl), wv, vl), vl);
            __riscv_vse32_v_f32m4(y_row(c1, c2, c3), __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(vc, fc, vl), wv, vl), vl);
            __riscv_vse32_v_f32m4(y_row(d1, d2, d3), __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(vd, fd, vl), wv, vl), vl);
        }
    }
    for (; r < r1; r++) {
        int64_t       i1, i2, i3;
        const float * x  = x_row(r, i1, i2, i3);
        float *       y  = y_row(i1, i2, i3);
        const float * wr = w_row(i1, i2, i3);
        size_t        vl = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t  acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (int64_t i = 0; i < n; i += vl) {
            vl                = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t v    = __riscv_vle32_v_f32m8(x + i, vl);
            acc               = __riscv_vfmacc_vv_f32m8_tu(acc, v, v, vl);
        }
        const float s =
            1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(acc, zero, __riscv_vsetvlmax_e32m8())) / n + eps);
        for (int64_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            __riscv_vse32_v_f32m8(
                y + i, __riscv_vfmul_vv_f32m8(__riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), s, vl),
                                              __riscv_vle32_v_f32m8(wr + i, vl), vl), vl);
        }
    }
}

static inline vfloat32m2_t sigmoid_contiguous(const float * src, size_t vl) {
    const auto x = __riscv_vle32_v_f32m2(src, vl);
    const auto e = rvv_expf_approx_f32m2(__riscv_vfneg_v_f32m2(x, vl), vl);
    return __riscv_vfrdiv_vf_f32m2(__riscv_vfadd_vf_f32m2(e, 1.0f, vl), 1.0f, vl);
}

void forward_hc_f32(ggml::spacemit::context & ctx, ggml_tensor * dst) {
    const bool pre = dst->op == GGML_OP_DSV4_HC_PRE;
    const auto * x = (const float *) dst->src[0]->data;
    const auto * y = (const float *) dst->src[1]->data;
    const auto * w = pre ? nullptr : (const float *) dst->src[2]->data;
    auto * out = (float *) dst->data;
    const int64_t n = dst->ne[0];
    const int64_t count = n * dst->src[1]->ne[2];
    const int64_t dr = (count + ctx.nth - 1) / ctx.nth;
    const int64_t end = std::min(count, dr * (ctx.ith + 1));
    const float scale = pre ? ggml_get_op_params_f32(dst, 0) : 0.0f;
    for (int64_t i = ctx.ith * dr; i < end;) {
        const int64_t token = i / n;
        const int64_t off = token * 4 * n + i % n;
        const int64_t len = std::min(end - i, n - i % n);
        if (pre) {
            const size_t vl = __riscv_vsetvl_e32m2(len);
            auto sum = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(x + off, vl), sigmoid_contiguous(y + off, vl), vl);
            for (int j = 1; j < 4; ++j) {
                const int64_t k = off + j * n;
                const auto v = __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(x + k, vl), sigmoid_contiguous(y + k, vl), vl);
                sum = __riscv_vfadd_vv_f32m2(sum, v, vl);
            }
            __riscv_vse32_v_f32m2(out + i, __riscv_vfmul_vf_f32m2(sum, scale, vl), vl);
            i += vl;
        } else {
            const size_t vl = __riscv_vsetvl_e32m4(len);
            const auto block = __riscv_vle32_v_f32m4(x + i, vl);
            for (int j = 0; j < 4; ++j) {
                const int64_t k = off + j * n;
                const auto v = __riscv_vfmul_vf_f32m4(block, w[4 * token + j], vl);
                __riscv_vse32_v_f32m4(out + k, __riscv_vfadd_vv_f32m4(__riscv_vle32_v_f32m4(y + k, vl), v, vl), vl);
            }
            i += vl;
        }
    }
}

void forward_hc_post_rms_f32(ggml::spacemit::context & ctx, ggml_tensor * post, const ggml_tensor * rms, ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const ggml_tensor * residual = post->src[1];
    const int64_t n = post->ne[0];
    const size_t vl = __riscv_vsetvlmax_e32m8();

    bool direct = ctx.shared.data && ctx.shared.size >= 6 * n * sizeof(float) && n % vl == 0;
    const ggml_tensor * inputs[] = { post, post->src[0], post->src[2], w };
    for (const ggml_tensor * t : inputs) {
        direct = direct && !gdn_state_ranges_overlap(mul->data, ggml_nbytes(mul), t->data, ggml_nbytes(t));
    }

    // When MUL reuses earlier residual rows, assign both visits to the same worker in increasing token order.
    const uintptr_t src = (uintptr_t) residual->data;
    const uintptr_t dst = (uintptr_t) mul->data;
    const bool overlap = src != dst && gdn_state_ranges_overlap(mul->data, ggml_nbytes(mul), residual->data, ggml_nbytes(residual));
    if (overlap) {
        direct = direct && dst < src && (src - dst) % (ctx.nth * residual->nb[2]) == 0;
    }
    if (!direct) {
        forward_hc_f32(ctx, post);
        ctx.sync();
        forward_rms_norm_mul_f32(ctx, rms, mul);
        return;
    }

    const int64_t tokens = post->ne[2];
    const int64_t per = (tokens + ctx.nth - 1) / ctx.nth;
    const int64_t start = overlap ? ctx.ith : ctx.ith * per;
    const int64_t end = overlap ? tokens : std::min(tokens, start + per);
    const int64_t step = overlap ? ctx.nth : 1;
    const float eps = ggml_get_op_params_f32(rms, 0);
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);

    float * tmp = (float *) ctx.shared.data;
    float * weights = tmp + n;
    float * block = weights + 4 * n;
    memcpy(weights, w->data, 4 * n * sizeof(float));
    for (int64_t token = start; token < end; token += step) {
        memcpy(block, (const float *) post->src[0]->data + token * n, n * sizeof(float));
        for (int j = 0; j < 4; ++j) {
            const int64_t r = token * 4 + j;
            const float * res   = (const float *) residual->data + r * n;
            const float   gate  = ((const float *) post->src[2]->data)[r];
            const float * gamma = weights + j * n;
            float * h = (float *) post->data + r * n;
            float * y = (float *) mul->data + r * n;
            auto acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            for (int64_t i = 0; i < n; i += vl) {
                const auto v = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(block + i, vl), gate, vl);
                const auto x = __riscv_vfadd_vv_f32m8(__riscv_vle32_v_f32m8(res + i, vl), v, vl);
                __riscv_vse32_v_f32m8(h + i, x, vl);
                __riscv_vse32_v_f32m8(tmp + i, x, vl);
                acc = __riscv_vfmacc_vv_f32m8_tu(acc, x, x, vl);
            }
            const float ss = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(acc, zero, vl));
            const float s = 1.0f / sqrtf(ss / n + eps);
            for (int64_t i = 0; i < n; i += vl) {
                const auto x = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(tmp + i, vl), s, vl);
                __riscv_vse32_v_f32m8(y + i, __riscv_vfmul_vv_f32m8(x, __riscv_vle32_v_f32m8(gamma + i, vl), vl), vl);
            }
        }
    }
}

void forward_add_streams_f32(ggml::spacemit::context & ctx, const ggml_tensor * first, ggml_tensor * dst) {
    const int64_t n = dst->ne[0];
    const int64_t count = ggml_nelements(dst);
    const int64_t dr = (count + ctx.nth - 1) / ctx.nth;
    const int64_t end = std::min(count, dr * (ctx.ith + 1));
    const auto * src = (const float *) first->src[0]->data;
    for (int64_t i = ctx.ith * dr; i < end;) {
        const size_t vl = __riscv_vsetvl_e32m4(std::min(end - i, n - i % n));
        const float * row = src + (i / n) * 8 * n + i % n;
        auto sum = __riscv_vle32_v_f32m4(row, vl);
        for (int j = 1; j < 8; ++j) {
            sum = __riscv_vfadd_vv_f32m4(sum, __riscv_vle32_v_f32m4(row + j * n, vl), vl);
        }
        __riscv_vse32_v_f32m4((float *) dst->data + i, sum, vl);
        i += vl;
    }
}

#if defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
// Match the K3 scalar expf rounding used by the strided sigmoid. Reduce in units of
// ln(2)/32, then scale the cubic by 2^(k/32) using the low five bits for the table.
static inline vfloat32m2_t gated_sigmoid(const float * z, size_t vl) {
    static constexpr double pow2[32] = {
        0x1.0000000000000p+0, 0x1.059b0d3158574p+0, 0x1.0b5586cf9890fp+0, 0x1.11301d0125b51p+0,
        0x1.172b83c7d517bp+0, 0x1.1d4873168b9aap+0, 0x1.2387a6e756238p+0, 0x1.29e9df51fdee1p+0,
        0x1.306fe0a31b715p+0, 0x1.371a7373aa9cbp+0, 0x1.3dea64c123422p+0, 0x1.44e086061892dp+0,
        0x1.4bfdad5362a27p+0, 0x1.5342b569d4f82p+0, 0x1.5ab07dd485429p+0, 0x1.6247eb03a5585p+0,
        0x1.6a09e667f3bcdp+0, 0x1.71f75e8ec5f74p+0, 0x1.7a11473eb0187p+0, 0x1.82589994cce13p+0,
        0x1.8ace5422aa0dbp+0, 0x1.93737b0cdc5e5p+0, 0x1.9c49182a3f090p+0, 0x1.a5503b23e255dp+0,
        0x1.ae89f995ad3adp+0, 0x1.b7f76f2fb5e47p+0, 0x1.c199bdd85529cp+0, 0x1.cb720dcef9069p+0,
        0x1.d5818dcfba487p+0, 0x1.dfc97337b9b5fp+0, 0x1.ea4afa2a490dap+0, 0x1.f50765b6e4540p+0,
    };
    const auto f = __riscv_vle32_v_f32m2(z, vl);
    if (__riscv_vcpop_m_b16(__riscv_vmfle_vf_f32m2_b16(__riscv_vfabs_v_f32m2(f, vl), 80.0f, vl), vl) != vl) {
        float tmp[64];
        ggml_vec_sigmoid_f32((int) vl, tmp, z);
        return __riscv_vle32_v_f32m2(tmp, vl);
    }

    constexpr double inv = -0x1.71547652b82fep+5;
    constexpr double bias = 0x1.8p52;
    const auto x = __riscv_vfwcvt_f_f_v_f64m4(f, vl);
    const auto kd = __riscv_vfmacc_vf_f64m4(__riscv_vfmv_v_f_f64m4(bias, vl), inv, x, vl);
    const auto k = __riscv_vreinterpret_v_f64m4_u64m4(kd);
    const auto r = __riscv_vfmsac_vf_f64m4(__riscv_vfsub_vf_f64m4(kd, bias, vl), inv, x, vl);
    const auto idx = __riscv_vsll_vx_u64m4(__riscv_vand_vx_u64m4(k, 31, vl), 3, vl);
    const auto frac = __riscv_vluxei64_v_f64m4(pow2, idx, vl);
    const auto exponent = __riscv_vsll_vx_u64m4(__riscv_vsrl_vx_u64m4(k, 5, vl), 52, vl);
    const auto scale = __riscv_vreinterpret_v_u64m4_f64m4(
        __riscv_vadd_vv_u64m4(__riscv_vreinterpret_v_f64m4_u64m4(frac), exponent, vl));
    const auto high = __riscv_vfmacc_vf_f64m4(__riscv_vfmv_v_f_f64m4(0x1.ebfce50fac4f3p-13, vl),
                                               0x1.c6af84b912394p-20, r, vl);
    const auto low = __riscv_vfmacc_vf_f64m4(__riscv_vfmv_v_f_f64m4(1.0, vl), 0x1.62e42ff0c52d6p-6, r, vl);
    const auto poly = __riscv_vfmacc_vv_f64m4(low, high, __riscv_vfmul_vv_f64m4(r, r, vl), vl);
    const auto exp = __riscv_vfncvt_f_f_w_f32m2(__riscv_vfmul_vv_f64m4(scale, poly, vl), vl);
    return __riscv_vfrdiv_vf_f32m2(__riscv_vfadd_vf_f32m2(exp, 1.0f, vl), 1.0f, vl);
}
#endif

void forward_gated_rms_f32(ggml::spacemit::context & ctx, const ggml_tensor * rms, ggml_tensor * mul,
                           ggml_tensor * gate, ggml_tensor * dst) {
#if defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
    if (__riscv_vsetvlmax_e32m4() == 128 && ggml_nrows(rms) % (4 * ctx.nth) == 0) {
        const auto * x = (const float *) rms->src[0]->data;
        const auto * w = (const float *) (mul->src[0] == rms ? mul->src[1] : mul->src[0])->data;
        const auto * z = gate->src[0];
        const int64_t rows = ggml_nrows(rms) / ctx.nth;
        const float eps = ggml_get_op_params_f32(rms, 0);
        const bool contiguous = ggml_is_contiguous(z);
        const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        const auto weight = __riscv_vle32_v_f32m4(w, 128);
        for (int64_t row = ctx.ith * rows; row < (ctx.ith + 1) * rows; ++row) {
            const auto v = __riscv_vle32_v_f32m4(x + row * 128, 128);
            const auto ss = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(v, v, 128), zero, 128);
            const float s = 1.0f / sqrtf(__riscv_vfmv_f_s_f32m1_f32(ss) / 128 + eps);
            const auto y = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vf_f32m4(v, s, 128), weight, 128);
            const int64_t p = row / z->ne[1];
            const auto * g = (const float *) ((const char *) z->data + (row % z->ne[1]) * z->nb[1] +
                                              (p % z->ne[2]) * z->nb[2] + (p / z->ne[2]) * z->nb[3]);
            float * out = (float *) dst->data + row * 128;
            const auto a = __riscv_vget_v_f32m4_f32m2(y, 0);
            const auto b = __riscv_vget_v_f32m4_f32m2(y, 1);
            __riscv_vse32_v_f32m2(out, __riscv_vfmul_vv_f32m2(a, (contiguous ? sigmoid_contiguous(g, 64) : gated_sigmoid(g, 64)), 64), 64);
            __riscv_vse32_v_f32m2(out + 64, __riscv_vfmul_vv_f32m2(b, (contiguous ? sigmoid_contiguous(g + 64, 64) : gated_sigmoid(g + 64, 64)), 64), 64);
        }
        return;
    }
#endif
    forward_rms_norm_mul_f32(ctx, rms, mul);
    ctx.sync();
    if (ggml_is_contiguous(gate->src[0])) {
        forward_unary_sigmoid_f32(ctx, gate);
    } else {
        forward_unary_strided_f32(ctx, gate);
    }
    ctx.sync();
    forward_binary<GGML_OP_MUL, float>(ctx, dst);
}

static inline vfloat32m2_t ssm_conv_four_taps(vfloat32m2_t x0, vfloat32m2_t x1, vfloat32m2_t x2,
                                              vfloat32m2_t x3, vfloat32m2x4_t weights, size_t vl) {
    vfloat32m2_t acc = __riscv_vfmul_vv_f32m2(x0, __riscv_vget_v_f32m2x4_f32m2(weights, 0), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, x1, __riscv_vget_v_f32m2x4_f32m2(weights, 1), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, x2, __riscv_vget_v_f32m2x4_f32m2(weights, 2), vl);
    acc = __riscv_vfmacc_vv_f32m2(acc, x3, __riscv_vget_v_f32m2x4_f32m2(weights, 3), vl);
    return acc;
}

static bool ssm_conv_concat_f32(ggml::spacemit::context & ctx, ggml_tensor * dst, float * state_output);

// ssm_conv fused with its concat(conv_states, transpose(qkv)) input: reads the conv state (d_conv - 1
// columns per channel) and the untransposed qkv rows directly, so every token is one contiguous load across
// channels instead of a strided gather. Same arithmetic order as forward_ssm_conv_f32 (bitwise identical).
void forward_ssm_conv_persistent(ggml::spacemit::context & ctx, ggml_tensor * ssm, ggml_tensor * copy) {
    ggml_tensor * cat = ssm->src[0];
    const ggml_tensor * q = cat->src[1];
    const ggml_tensor * w = ssm->src[1];
    const float * old = (const float *) cat->src[0]->data;
    const int64_t nr = ssm->ne[0];
    const size_t bytes = 3 * nr * sizeof(float);
    bool direct = old && old == copy->data && ggml_is_contiguous(copy) && ggml_nbytes(copy) == bytes &&
        q->nb[1] == sizeof(float) && w->nb[1] == 4 * sizeof(float);
    for (const ggml_tensor * t : {q, w, static_cast<const ggml_tensor *>(ssm)}) {
        direct = direct && t->data && !gdn_state_ranges_overlap(old, bytes, t->data, ggml_nbytes(t));
    }
    if (!direct) {
        // The CONCAT inputs remain allocated through the convolution for this fallback.
        if (!forward_concat_dim0_transposed_f32(ctx, cat, 0)) {
            GGML_ABORT("ssm persistent fallback: unsupported concat");
        }
        ctx.sync();
        forward_cpy_strided_f32(ctx, copy);
        ctx.sync();
        if (!forward_ssm_conv_f32(ctx, ssm)) {
            GGML_ABORT("ssm persistent fallback: unsupported convolution");
        }
        return;
    }
    if (ssm->ne[1] >= 128 && nr >= 8192 && ssm_conv_concat_f32(ctx, ssm, (float *) copy->data)) {
        return;
    }
    if (ssm->ne[1] > 1) {
        if (!forward_concat_dim0_transposed_f32(ctx, cat, ssm->ne[1]) ||
            !forward_ssm_conv_concat_f32(ctx, ssm)) {
            GGML_ABORT("ssm persistent prefill: unsupported layout");
        }
        ctx.sync();
        forward_cpy_strided_f32(ctx, copy);
        return;
    }
    const int64_t dr = (nr + (int64_t) ctx.nth - 1) / (int64_t) ctx.nth;
    const int64_t c0 = dr * (int64_t) ctx.ith;
    const int64_t c1 = std::min(c0 + dr, nr);
    for (int64_t c = c0; c < c1;) {
        const size_t vl = __riscv_vsetvl_e32m2(c1 - c);
        vfloat32m2x3_t state = __riscv_vlseg3e32_v_f32m2x3(old + 3 * c, vl);
        const vfloat32m2_t x0 = __riscv_vget_v_f32m2x3_f32m2(state, 0);
        const vfloat32m2_t x1 = __riscv_vget_v_f32m2x3_f32m2(state, 1);
        const vfloat32m2_t x2 = __riscv_vget_v_f32m2x3_f32m2(state, 2);
        const vfloat32m2_t x3 = __riscv_vle32_v_f32m2((const float *) q->data + c, vl);
        const vfloat32m2x4_t weights = __riscv_vlseg4e32_v_f32m2x4((const float *) w->data + 4 * c, vl);
        const auto acc = ssm_conv_four_taps(x0, x1, x2, x3, weights, vl);
        __riscv_vse32_v_f32m2((float *) ssm->data + c, acc, vl);
        // All three old values have reached registers before updating this channel.
        state = __riscv_vset_v_f32m2_f32m2x3(state, 0, x1);
        state = __riscv_vset_v_f32m2_f32m2x3(state, 1, x2);
        state = __riscv_vset_v_f32m2_f32m2x3(state, 2, x3);
        __riscv_vsseg3e32_v_f32m2x3((float *) copy->data + 3 * c, state, vl);
        c += vl;
    }
}

static bool ssm_conv_concat_f32(ggml::spacemit::context & ctx, ggml_tensor * dst, float * state_output) {
    const ggml_tensor * cat = dst->src[0];  // concat {d_conv - 1 + n_t, d_inner, n_s}
    const ggml_tensor * st  = cat->src[0];  // conv states {d_conv - 1, d_inner, n_s}
    const ggml_tensor * qk  = cat->src[1];  // transposed qkv view {n_t, d_inner, n_s}, channels contiguous
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight {d_conv, d_inner}

    const int64_t nc  = src1->ne[0];
    const int64_t nr  = cat->ne[1];
    const int64_t n_t = dst->ne[1];
    const int64_t n_s = dst->ne[2];

    if (cat->op != GGML_OP_CONCAT || nc != 4 || st->ne[0] != 3 || qk->ne[0] != n_t || src1->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || qk->type != GGML_TYPE_F32 ||
        st->nb[0] != sizeof(float) || qk->nb[1] != sizeof(float) || src1->nb[0] != sizeof(float) ||
        dst->nb[0] != sizeof(float) || dst->ne[0] != nr || st->ne[1] != nr || qk->ne[1] != nr ||
        st->ne[2] != n_s || qk->ne[2] != n_s) {
        return false;
    }

    const ptrdiff_t ss = st->nb[1];  // channel stride of the conv state
    const ptrdiff_t ts = qk->nb[0];  // token stride of qkv
    const ptrdiff_t ws = src1->nb[1];

    const int64_t dr  = (nr + (int64_t) ctx.nth - 1) / (int64_t) ctx.nth;
    const int64_t ir0 = dr * (int64_t) ctx.ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    if (n_t == 1 && ss == 3 * sizeof(float) && ws == 4 * sizeof(float)) {
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            for (int64_t c = ir0; c < ir1;) {
                const size_t vl = __riscv_vsetvl_e32m2(ir1 - c);
                const float * wp = (const float *) ((const char *) src1->data + c * ws);
                const vfloat32m2x4_t w = __riscv_vlseg4e32_v_f32m2x4(wp, vl);
                const float * sp = (const float *) ((const char *) st->data + c * ss + i3 * st->nb[2]);
                const vfloat32m2x3_t sx = __riscv_vlseg3e32_v_f32m2x3(sp, vl);
                const vfloat32m2_t x0 = __riscv_vget_v_f32m2x3_f32m2(sx, 0);
                const vfloat32m2_t x1 = __riscv_vget_v_f32m2x3_f32m2(sx, 1);
                const vfloat32m2_t x2 = __riscv_vget_v_f32m2x3_f32m2(sx, 2);
                const float * qp = (const float *) ((const char *) qk->data + c * sizeof(float) + i3 * qk->nb[2]);
                const vfloat32m2_t x3 = __riscv_vle32_v_f32m2(qp, vl);
                const auto acc = ssm_conv_four_taps(x0, x1, x2, x3, w, vl);
                float * yp = (float *) ((char *) dst->data + c * sizeof(float) + i3 * dst->nb[2]);
                __riscv_vse32_v_f32m2(yp, acc, vl);
                c += vl;
            }
        }
        return true;
    }

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        for (int64_t c = ir0; c < ir1;) {
            const size_t vl = __riscv_vsetvl_e32m4(ir1 - c);

            const char * wp = (const char *) src1->data + c * ws;
            const vfloat32m4_t w0 = __riscv_vlse32_v_f32m4((const float *) wp + 0, ws, vl);
            const vfloat32m4_t w1 = __riscv_vlse32_v_f32m4((const float *) wp + 1, ws, vl);
            const vfloat32m4_t w2 = __riscv_vlse32_v_f32m4((const float *) wp + 2, ws, vl);
            const vfloat32m4_t w3 = __riscv_vlse32_v_f32m4((const float *) wp + 3, ws, vl);

            const float * sp = (const float *) ((const char *) st->data + c * ss + i3 * st->nb[2]);
            vfloat32m4_t  x0 = __riscv_vlse32_v_f32m4(sp + 0, ss, vl);
            vfloat32m4_t  x1 = __riscv_vlse32_v_f32m4(sp + 1, ss, vl);
            vfloat32m4_t  x2 = __riscv_vlse32_v_f32m4(sp + 2, ss, vl);

            const char * qp = (const char *) qk->data + c * sizeof(float) + i3 * qk->nb[2];
            char *       yp = (char *) dst->data + c * sizeof(float) + i3 * dst->nb[2];

            for (int64_t t = 0; t < n_t; ++t) {
                const vfloat32m4_t x3 = __riscv_vle32_v_f32m4((const float *) (qp + t * ts), vl);

                vfloat32m4_t acc = __riscv_vfmul_vv_f32m4(x0, w0, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, x1, w1, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, x2, w2, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, x3, w3, vl);

                __riscv_vse32_v_f32m4((float *) (yp + t * dst->nb[1]), acc, vl);

                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
            if (state_output) {
                float * save = state_output + 3 * c;
                __riscv_vsse32_v_f32m4(save + 0, ss, x0, vl);
                __riscv_vsse32_v_f32m4(save + 1, ss, x1, vl);
                __riscv_vsse32_v_f32m4(save + 2, ss, x2, vl);
            }
            c += vl;
        }
    }
    return true;
}

bool forward_ssm_conv_concat_f32(ggml::spacemit::context & ctx, ggml_tensor * dst) {
    return ssm_conv_concat_f32(ctx, dst, nullptr);
}

// f32 concat along dim 0 where src1 is a transposed view (nb10 != 4, nb11 == 4), e.g. the delta-net
// conv_input = concat(conv_states, transpose(qkv_mixed)). Threads split dim 1 (channels); each token's run
// of channels is loaded contiguously and written to the dst channel rows with a strided store.
// Only columns >= col0 are written (col0 > 0 when SSM_CONV reads the inputs directly and only the
// trailing columns are read back through views).
bool forward_concat_dim0_transposed_f32(ggml::spacemit::context & ctx, ggml_tensor * op, int64_t col0) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * dst  = op;

    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_get_op_params_i32(op, 0) != 0 || op->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32 ||
        src1->type != GGML_TYPE_F32 || nb0 != sizeof(float) || nb00 != sizeof(float) ||
        nb11 != sizeof(float) || nb10 == sizeof(float) || ne01 != ne1 || ne11 != ne1 || ne02 != ne2 ||
        ne12 != ne2 || ne03 != ne3 || ne13 != ne3) {
        return false;
    }

    const int64_t dc = (ne1 + (int64_t) ctx.nth - 1) / (int64_t) ctx.nth;
    const int64_t c0 = dc * (int64_t) ctx.ith;
    const int64_t c1 = std::min(c0 + dc, ne1);

    // The existing channel-vectorized copy scatters each token over many dst
    // cache lines. Instead transpose small channel/token tiles: a vector loads
    // tokens with src1's token stride and writes them contiguously into one dst
    // channel. Adjacent channels reuse the same source cache lines before the
    // next token tile. A 32x32 tile copies 4 KiB of values from each side.
    // This also honors the partial materialization used by concat/SSM fusion.
    if (ne10 >= 64 && ne1 >= 32 && nb10 >= (size_t) ne1 * sizeof(float) &&
        nb10 % sizeof(float) == 0 && nb01 >= (size_t) ne00 * sizeof(float) &&
        nb1 >= (size_t) ne0 * sizeof(float)) {
        constexpr int64_t channel_tile = 32;
        constexpr int64_t token_tile = 32;
        const int64_t first_state = std::max<int64_t>(0, col0);
        const int64_t first_token = std::max<int64_t>(0, col0 - ne00);
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                const char * s0 = (const char *) src0->data + i2 * nb02 + i3 * nb03;
                const char * s1 = (const char *) src1->data + i2 * nb12 + i3 * nb13;
                char * d = (char *) op->data + i2 * nb2 + i3 * nb3;
                if (first_state < ne00) {
                    for (int64_t c = c0; c < c1; ++c) {
                        memcpy1d(d + c * nb1 + first_state * sizeof(float),
                                 s0 + c * nb01 + first_state * sizeof(float),
                                 (ne00 - first_state) * sizeof(float));
                    }
                }
                for (int64_t cb = c0; cb < c1; cb += channel_tile) {
                    const int64_t ce = std::min(cb + channel_tile, c1);
                    for (int64_t tb = first_token; tb < ne10; tb += token_tile) {
                        const int64_t te = std::min(tb + token_tile, ne10);
                        for (int64_t c = cb; c < ce; ++c) {
                            for (int64_t t = tb; t < te;) {
                                const size_t vl = __riscv_vsetvl_e32m1(te - t);
                                const vfloat32m1_t values = __riscv_vlse32_v_f32m1(
                                    (const float *) (s1 + c * nb11 + t * nb10), nb10, vl);
                                __riscv_vse32_v_f32m1(
                                    (float *) (d + c * nb1 + (ne00 + t) * sizeof(float)), values, vl);
                                t += vl;
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            const char * s0 = (const char *) src0->data + i2 * nb02 + i3 * nb03;
            const char * s1 = (const char *) src1->data + i2 * nb12 + i3 * nb13;
            char *       d  = (char *) op->data + i2 * nb2 + i3 * nb3;

            for (int64_t c = c0; c < c1;) {
                const size_t vl = __riscv_vsetvl_e32m4(c1 - c);
                for (int64_t i0 = col0; i0 < ne00; i0++) {
                    vfloat32m4_t v = __riscv_vlse32_v_f32m4((const float *) (s0 + i0 * nb00 + c * nb01), nb01, vl);
                    __riscv_vsse32_v_f32m4((float *) (d + i0 * nb0 + c * nb1), nb1, v, vl);
                }
                for (int64_t t = std::max<int64_t>(0, col0 - ne00); t < ne10; t++) {
                    vfloat32m4_t v = __riscv_vle32_v_f32m4((const float *) (s1 + t * nb10 + c * nb11), vl);
                    __riscv_vsse32_v_f32m4((float *) (d + (ne00 + t) * nb0 + c * nb1), nb1, v, vl);
                }
                c += vl;
            }
        }
    }
    return true;
}

// ssm_conv for d_conv == 4: dst[c, t] = sum_k x[c, t + k] * w[c, k]. Vectorized over channels with the
// 4-wide sliding window kept in registers (one strided load per token).
bool forward_ssm_conv_f32(ggml::spacemit::context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];  // conv_x {d_conv - 1 + n_t, d_inner, n_s}
    const ggml_tensor * src1 = dst->src[1];  // conv1d.weight {d_conv, d_inner}

    const int64_t nc  = src1->ne[0];
    const int64_t nr  = src0->ne[1];
    const int64_t n_t = dst->ne[1];
    const int64_t n_s = dst->ne[2];

    if (nc != 4 || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        dst->ne[0] != nr) {
        return false;
    }

    const ptrdiff_t xs = src0->nb[1];  // channel stride of x
    const ptrdiff_t ws = src1->nb[1];  // channel stride of w

    const int64_t dr  = (nr + (int64_t) ctx.nth - 1) / (int64_t) ctx.nth;
    const int64_t ir0 = dr * (int64_t) ctx.ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    if (n_t == 1 && xs == 4 * sizeof(float) && ws == 4 * sizeof(float)) {
        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            for (int64_t c = ir0; c < ir1;) {
                const size_t vl = __riscv_vsetvl_e32m2(ir1 - c);
                const float * wp = (const float *) ((const char *) src1->data + c * ws);
                const vfloat32m2x4_t w = __riscv_vlseg4e32_v_f32m2x4(wp, vl);
                const float * xp = (const float *) ((const char *) src0->data + c * xs + i3 * src0->nb[2]);
                const vfloat32m2x4_t sx = __riscv_vlseg4e32_v_f32m2x4(xp, vl);
                const vfloat32m2_t x0 = __riscv_vget_v_f32m2x4_f32m2(sx, 0);
                const vfloat32m2_t x1 = __riscv_vget_v_f32m2x4_f32m2(sx, 1);
                const vfloat32m2_t x2 = __riscv_vget_v_f32m2x4_f32m2(sx, 2);
                const vfloat32m2_t x3 = __riscv_vget_v_f32m2x4_f32m2(sx, 3);
                const auto acc = ssm_conv_four_taps(x0, x1, x2, x3, w, vl);
                float * yp = (float *) ((char *) dst->data + c * sizeof(float) + i3 * dst->nb[2]);
                __riscv_vse32_v_f32m2(yp, acc, vl);
                c += vl;
            }
        }
        return true;
    }

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        for (int64_t c = ir0; c < ir1;) {
            const size_t vl = __riscv_vsetvl_e32m4(ir1 - c);

            const char * wp = (const char *) src1->data + c * ws;
            const vfloat32m4_t w0 = __riscv_vlse32_v_f32m4((const float *) wp + 0, ws, vl);
            const vfloat32m4_t w1 = __riscv_vlse32_v_f32m4((const float *) wp + 1, ws, vl);
            const vfloat32m4_t w2 = __riscv_vlse32_v_f32m4((const float *) wp + 2, ws, vl);
            const vfloat32m4_t w3 = __riscv_vlse32_v_f32m4((const float *) wp + 3, ws, vl);

            const float * xp = (const float *) ((const char *) src0->data + c * xs + i3 * src0->nb[2]);
            vfloat32m4_t  x0 = __riscv_vlse32_v_f32m4(xp + 0, xs, vl);
            vfloat32m4_t  x1 = __riscv_vlse32_v_f32m4(xp + 1, xs, vl);
            vfloat32m4_t  x2 = __riscv_vlse32_v_f32m4(xp + 2, xs, vl);

            for (int64_t t = 0; t < n_t; ++t) {
                const vfloat32m4_t x3 = __riscv_vlse32_v_f32m4(xp + t + 3, xs, vl);

                vfloat32m4_t acc = __riscv_vfmul_vv_f32m4(x0, w0, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, x1, w1, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, x2, w2, vl);
                acc              = __riscv_vfmacc_vv_f32m4(acc, x3, w3, vl);

                float * y = (float *) ((char *) dst->data + c * sizeof(float) + t * dst->nb[1] + i3 * dst->nb[2]);
                __riscv_vse32_v_f32m4(y, acc, vl);

                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
            c += vl;
        }
    }
    return true;
}

template void forward_concat<int32_t>(ggml::spacemit::context & ctx, ggml_tensor * op);
template void forward_concat<int16_t>(ggml::spacemit::context & ctx, ggml_tensor * op);

}  // namespace spacemit_kernels::rvv

namespace spacemit_kernels::rvv {

// The symmetric M8 dot product reads four scales and four K32 rows, without row sums.
void quantize_q8_0_m4(const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t vl = 32;
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    auto scale = [&](vfloat32m1_t x) {
        const auto peak = __riscv_vfredmax_vs_f32m1_f32m1(__riscv_vfabs_v_f32m1(x, vl), zero, vl);
        return __riscv_vfmv_f_s_f32m1_f32(peak) / 127.0f;
    };
    auto pack = [&](int8_t * dst, vfloat32m1_t x, float inv) {
        const auto scaled = __riscv_vfmul_vf_f32m1(x, inv, vl);
        const auto quant  = __riscv_vfncvt_x_f_w_i16mf2(scaled, vl);
        __riscv_vse8_v_i8mf4(dst, __riscv_vncvt_x_x_w_i8mf4(quant, vl), vl);
    };

    // Keep independent row reductions in flight. Each row still has its own
    // scale per K32 and uses the same two FP32 divisions, including zero handling.
    for (size_t k = 0; k < count_k; k += vl, quant_a_ptr += q8_m4al_blk_size) {
        auto * scales = reinterpret_cast<float *>(quant_a_ptr);
        auto * values = reinterpret_cast<int8_t *>(quant_a_ptr + q8_m4al_hdr_size);
        const auto x0 = __riscv_vle32_v_f32m1(a_ptr + k, vl);
        const auto x1 = __riscv_vle32_v_f32m1(a_ptr + k + count_k, vl);
        const auto x2 = __riscv_vle32_v_f32m1(a_ptr + k + 2 * count_k, vl);
        const auto x3 = __riscv_vle32_v_f32m1(a_ptr + k + 3 * count_k, vl);
        const float d0 = scale(x0);
        const float d1 = scale(x1);
        const float d2 = scale(x2);
        const float d3 = scale(x3);
        scales[0] = d0;
        scales[1] = d1;
        scales[2] = d2;
        scales[3] = d3;
        const float i0 = d0 ? 1.0f / d0 : 0.0f;
        const float i1 = d1 ? 1.0f / d1 : 0.0f;
        const float i2 = d2 ? 1.0f / d2 : 0.0f;
        const float i3 = d3 ? 1.0f / d3 : 0.0f;
        pack(values, x0, i0);
        pack(values + vl, x1, i1);
        pack(values + 2 * vl, x2, i2);
        pack(values + 3 * vl, x3, i3);
    }
}

void quantize_a_i8_r4_al(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    GGML_ASSERT(blk_len == 32 && __riscv_vlenb() == 128);
    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_m4al_blk_size) {
        float *   scale_a_ptr = reinterpret_cast<float *>(quant_a_ptr);
        int16_t * a_sum_ptr   = reinterpret_cast<int16_t *>(quant_a_ptr + sizeof(float) * 4);
        int8_t *  quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + q8_m4al_hdr_size);

        for (size_t mi = 0; mi < 4; mi++) {
            size_t       vl      = __riscv_vsetvl_e32m1(blk_len);
            vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_ptr + mi * count_k + k, vl);
            vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

            vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
            float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

            float scale_a     = max_abs_a / ((1 << 7) - 1);
            float rep_scale_a = scale_a ? 1.0f / scale_a : 0.0f;
            scale_a_ptr[mi]   = scale_a;

            vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
            vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
            vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

            vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
            a_sum_ptr[mi]      = -__riscv_vmv_x_s_i16m1_i16(v_a_sum);

            __riscv_vse8_v_i8mf4(quant_a_blk + mi * blk_len, v_a_quant_i8, vl);
        }
    }
}

void quantize_a_i8_r4_hp_al(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    const float * rows[] = {a_ptr, a_ptr + count_k, a_ptr + 2 * count_k, a_ptr + 3 * count_k};
    quantize_a_i8_r4_hp_rows(blk_len, rows, count_k, quant_a_ptr);
}

void quantize_a_i8_r4_hp_rows(size_t blk_len, const float * const rows[4], size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    constexpr size_t subblk_count = 256 / k_subblk_len;
    constexpr size_t data_bytes   = subblk_count * 4 * k_subblk_len;
    constexpr size_t old_stride   = q8_hp_blk_size(256, true, true) * 4;
    constexpr size_t old_subblk   = q8_hp_blk_size(k_subblk_len, false, false) * 4;
    constexpr size_t trailer      = old_stride - subblk_count * old_subblk;
    static_assert(data_bytes + subblk_count * 8 == subblk_count * old_subblk, "trailer offset must not move");
    GGML_ASSERT(blk_len == 256);

    const float stable_factor = 0.1f;

    if (__riscv_vlenb() == 128) {
        float scale_temp[subblk_count];
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_hp_m4al_blk_size) {
            _Float16 * a_sum_ptr     = reinterpret_cast<_Float16 *>(quant_a_ptr + subblk_count * old_subblk);
            _Float16 * scale_avg_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + old_stride - sizeof(_Float16) * 4);
            float      scale_avg     = 0.0f;

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                size_t       vl = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_max_abs =
                    __riscv_vfabs_v_f32m1(__riscv_vle32_v_f32m1(rows[0] + k + kk * k_subblk_len, vl), vl);
                for (size_t r = 1; r < 4; ++r) {
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(rows[r] + k + kk * k_subblk_len, vl);
                    v_max_abs      = __riscv_vfmax_vv_f32m1(v_max_abs, __riscv_vfabs_v_f32m1(v, vl), vl);
                }
                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg += scale_temp[kk];
            }

            scale_avg /= subblk_count;
            const float scale_factor = scale_avg ? stable_factor / scale_avg : 0.0f;
            scale_avg_ptr[0]         = static_cast<_Float16>(scale_avg / stable_factor);

            for (size_t kk = 0; kk < subblk_count; ++kk) {
                _Float16 * scale_a_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + data_bytes + kk * 8);
                int8_t *   quant_a_blk = reinterpret_cast<int8_t *>(quant_a_ptr + kk * 4 * k_subblk_len);

                const float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
                scale_a_ptr[0]          = static_cast<_Float16>(scale_temp[kk] * scale_factor);

                for (size_t r = 0; r < 4; ++r) {
                    size_t       vl = __riscv_vsetvl_e32m1(k_subblk_len);
                    vfloat32m1_t v_a =
                        __riscv_vle32_v_f32m1(rows[r] + k + kk * k_subblk_len, vl);
                    vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                    vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                    vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                    vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                    vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                    a_sum_ptr[r * subblk_count + kk] =
                        static_cast<_Float16>(-__riscv_vmv_x_s_i16m1_i16(v_a_sum)) * static_cast<_Float16>(8.0f);

                    __riscv_vse8_v_i8mf4(quant_a_blk + r * k_subblk_len, v_a_quant_i8, vl);
                }
            }
        }
    } else {
        uint8_t tmp[old_stride];
        for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_hp_m4al_blk_size) {
            float a_blk[4 * 256];
            for (size_t r = 0; r < 4; ++r) {
                memcpy(a_blk + r * 256, rows[r] + k, 256 * sizeof(float));
            }
            quantize_a_i8_r4_hp(blk_len, a_blk, 256, tmp);
            for (size_t kk = 0; kk < subblk_count; ++kk) {
                memcpy(quant_a_ptr + kk * 128, tmp + kk * old_subblk + 8, 128);
                memcpy(quant_a_ptr + data_bytes + kk * 8, tmp + kk * old_subblk, 8);
            }
            memcpy(quant_a_ptr + subblk_count * old_subblk, tmp + subblk_count * old_subblk, trailer);
        }
    }
}

void quantize_a_i8_r8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    constexpr size_t subblk_count = 256 / k_subblk_len;
    constexpr size_t a_scale_off  = 8 * 8 * k_subblk_len;  // FP16 scales follow all eight K32 payloads.
    GGML_ASSERT(blk_len == 256);

    const float stable_factor = 0.1f;
    float       scale_temp[subblk_count];

    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += q8_hp_m8_blk_size) {
        _Float16 * scale_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_scale_off);
        float      scale_avg = 0.0f;

        for (size_t kk = 0; kk < subblk_count; ++kk) {
            const size_t vl        = __riscv_vsetvl_e32m1(k_subblk_len);
            vfloat32m1_t v_max_abs = __riscv_vfabs_v_f32m1(__riscv_vle32_v_f32m1(a_ptr + k + kk * k_subblk_len, vl), vl);
            for (size_t r = 1; r < 8; ++r) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(a_ptr + r * count_k + k + kk * k_subblk_len, vl);
                v_max_abs      = __riscv_vfmax_vv_f32m1(v_max_abs, __riscv_vfabs_v_f32m1(v, vl), vl);
            }
            vfloat32m1_t v_a_max = __riscv_vfredmax_vs_f32m1_f32m1(v_max_abs, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            scale_temp[kk]       = __riscv_vfmv_f_s_f32m1_f32(v_a_max) / ((1 << 7) - 1);
            scale_avg += scale_temp[kk];
        }

        scale_avg /= subblk_count;
        const float scale_factor = scale_avg ? stable_factor / scale_avg : 0.0f;
        scale_ptr[8]             = static_cast<_Float16>(scale_avg / stable_factor);

        for (size_t kk = 0; kk < subblk_count; ++kk) {
            const float rep_scale_a = scale_temp[kk] ? 1.0f / scale_temp[kk] : 0.0f;
            scale_ptr[kk]           = static_cast<_Float16>(scale_temp[kk] * scale_factor);
            uint8_t * lo            = quant_a_ptr + kk * 256;
            uint8_t * hi            = lo + 128;

            for (size_t r = 0; r < 8; ++r) {
                size_t       vl  = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a = __riscv_vfmul_vf_f32m1(
                    __riscv_vle32_v_f32m1(a_ptr + r * count_k + k + kk * k_subblk_len, vl), rep_scale_a, vl);
                vuint32mf2_t x = __riscv_vreinterpret_v_u16mf2_u32mf2(
                    __riscv_vreinterpret_v_i16mf2_u16mf2(__riscv_vfncvt_x_f_w_i16mf2(v_a, vl)));
                vl             = __riscv_vsetvl_e32mf2(k_subblk_len / 2);
                vuint32mf2_t l = __riscv_vor_vv_u32mf2(__riscv_vand_vx_u32mf2(x, 0xF, vl),
                                                       __riscv_vand_vx_u32mf2(__riscv_vsrl_vx_u32mf2(x, 12, vl), 0xF0, vl), vl);
                vuint32mf2_t h = __riscv_vor_vv_u32mf2(__riscv_vand_vx_u32mf2(__riscv_vsrl_vx_u32mf2(x, 4, vl), 0xF, vl),
                                                       __riscv_vand_vx_u32mf2(__riscv_vsrl_vx_u32mf2(x, 16, vl), 0xF0, vl), vl);
                __riscv_vse8_v_u8mf8(lo + r * 16, __riscv_vnsrl_wx_u8mf8(__riscv_vnsrl_wx_u16mf4(l, 0, vl), 0, vl), vl);
                __riscv_vse8_v_u8mf8(hi + r * 16, __riscv_vnsrl_wx_u8mf8(__riscv_vnsrl_wx_u16mf4(h, 0, vl), 0, vl), vl);
            }
        }
    }
}

}

