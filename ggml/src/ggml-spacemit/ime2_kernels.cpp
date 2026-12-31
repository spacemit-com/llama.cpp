#include "common.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "ime_kernels.h"
#include "repack.h"
#include "rvv_kernels.h"
#include "spe_kernels_core.h"
#include "string.h"

#include <algorithm>
#include <cmath>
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

#if defined(RISCV64_SPACEMIT_IME2)
#else
#    error "RISCV64_SPACEMIT_IME2 not defined"
#endif

#if defined(__GNUC__)
#    pragma GCC diagnostic ignored "-Woverlength-strings"
#    pragma GCC diagnostic ignored "-Wcast-qual"
#    pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

namespace spacemit_kernels {
namespace ime2 {

void gemm_kernel_i8i2k_m1(const uint8_t * quant_a_ptr,
                          const uint8_t * quant_b_data,
                          float *         c_ptr,
                          size_t          count_n,
                          size_t          k_blks) {
    constexpr size_t NB_COLS = 32;
    using blk_type           = nrow_block_q2_k<NB_COLS>;

    int64_t b_ncol_block_stride = sizeof(blk_type) * k_blks;

    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        uint8_t * b_data = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_ncol_block_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = (float *) c_ptr + ni;

        asm volatile(
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v31, v31, v31           \n\t"
            "mv             s1, %[BK]               \n\t"

            ".align 4                               \n\t"
            "BLK_LOOP%=:                            \n\t"
            // load scale A
            "flw            fa0, (%[A])             \n\t"
            "addi           %[A], %[A], 4           \n\t"

            "li             t1, 4                   \n\t"
            "addi           t2, %[B], 512           \n\t"  // B data addr
            "addi           t3, %[A], 32            \n\t"  // A data addr
            "addi           s3, %[B], 0             \n\t"
            "vxor.vv        v30, v29, v29           \n\t"  // tmp result

            "INNER_K_LOOP%=:                        \n\t"
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vxor.vv        v2, v2, v2              \n\t"
            "vxor.vv        v3, v3, v3              \n\t"
            "vxor.vv        v4, v4, v4              \n\t"
            "vxor.vv        v5, v5, v5              \n\t"
            "vxor.vv        v6, v6, v6              \n\t"
            "vxor.vv        v28, v28, v28           \n\t"
            "vxor.vv        v29, v29, v29           \n\t"

            // load scale  B
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vle8.v         v0, (%[B])              \n\t"
            "addi           %[B], %[B], 128         \n\t"

            // A data, 1x64@i8
            "vsetivli       t0, 16, e8, mf4         \n\t"
            "vle8.v         v2, (t3)                \n\t"
            "addi           t3, t3, 16              \n\t"

            "vsetivli       t0, 16, e8, mf4         \n\t"
            "vle8.v         v4, (t3)                \n\t"
            "addi           t3, t3, 16              \n\t"

            "vsetivli       t0, 16, e8, mf4         \n\t"
            "vle8.v         v5, (t3)                \n\t"
            "addi           t3, t3, 16              \n\t"

            "vsetivli       t0, 16, e8, mf4         \n\t"
            "vle8.v         v6, (t3)                \n\t"
            "addi           t3, t3, 16              \n\t"

            "vsetvli        t0, x0, e64, mf2        \n\t"
            "vslideup.vi    v3, v4, 2               \n\t"
            "vslideup.vi    v28, v5, 4              \n\t"
            "vslideup.vi    v29, v6, 6              \n\t"

            // init the accumu to zero
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v20, v18, v18           \n\t"
            "vxor.vv        v22, v18, v18           \n\t"
            "vxor.vv        v24, v18, v18           \n\t"
            "vxor.vv        v26, v18, v18           \n\t"

            // B data, 32x64@i2
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vl4r.v         v4, (t2)                \n\t"
            "addi           t2, t2, 512             \n\t"
            "vand.vi        v8, v4, 0x3             \n\t"  // 0-15
            "vsrl.vi        v9, v4, 2               \n\t"
            "vsrl.vi        v10, v4, 4              \n\t"
            "vsrl.vi        v11, v4, 6              \n\t"  // 48-63
            "vand.vi        v9, v9, 0x3             \n\t"  // 16-31
            "vand.vi        v10, v10, 0x3           \n\t"  // 32-47

            "vand.vi        v12, v5, 0x3            \n\t"  // 0-15
            "vsrl.vi        v13, v5, 2              \n\t"
            "vsrl.vi        v14, v5, 4              \n\t"
            "vsrl.vi        v15, v5, 6              \n\t"  // 48-63
            "vand.vi        v13, v13, 0x3           \n\t"  // 16-31
            "vand.vi        v14, v14, 0x3           \n\t"  // 32-47

            "vand.vi        v16, v6, 0x3            \n\t"  // 0-15
            "vsrl.vi        v17, v6, 2              \n\t"
            "vsrl.vi        v18, v6, 4              \n\t"
            "vsrl.vi        v19, v6, 6              \n\t"  // 48-63
            "vand.vi        v17, v17, 0x3           \n\t"  // 16-31
            "vand.vi        v18, v18, 0x3           \n\t"  // 32-47

            "vand.vi        v4, v7, 0x3             \n\t"  // 0-15
            "vsrl.vi        v5, v7, 2               \n\t"
            "vsrl.vi        v6, v7, 4               \n\t"
            "vsrl.vi        v7, v7, 6               \n\t"  // 48-63
            "vand.vi        v5, v5, 0x3             \n\t"  // 16-31
            "vand.vi        v6, v6, 0x3             \n\t"  // 32-47

            // i2 * i8 vmadot
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vmadotsu       v20, v2, v8, i8         \n\t"
            "vmadotsu       v22, v2, v12, i8        \n\t"
            "vmadotsu       v24, v2, v16, i8        \n\t"
            "vmadotsu       v26, v2, v4, i8         \n\t"

            "vmadotsu       v20, v3, v9, i8         \n\t"
            "vmadotsu       v22, v3, v13, i8        \n\t"
            "vmadotsu       v24, v3, v17, i8        \n\t"
            "vmadotsu       v26, v3, v5, i8         \n\t"

            "vmadotsu       v20, v28, v10, i8       \n\t"
            "vmadotsu       v22, v28, v14, i8       \n\t"
            "vmadotsu       v24, v28, v18, i8       \n\t"
            "vmadotsu       v26, v28, v6, i8        \n\t"

            "vmadotsu       v20, v29, v11, i8       \n\t"
            "vmadotsu       v22, v29, v15, i8       \n\t"
            "vmadotsu       v24, v29, v19, i8       \n\t"
            "vmadotsu       v26, v29, v7, i8        \n\t"

            "vand.vi        v10, v0, 0xf            \n\t"  // scale
            "vwadd.vx       v12, v10, x0            \n\t"
            "vsetvli        t0, x0, e16, m2         \n\t"
            "vwadd.vx       v16, v12, x0            \n\t"

            "vsetvli        t0, x0, e32, m1         \n\t"
            "vpack.vv       v2, v20, v22, 2         \n\t"
            "vpack.vv       v4, v24, v26, 2         \n\t"
            "vpack.vv       v6, v2, v4, 3           \n\t"  // 0,1
            "vpack.vv       v8, v3, v5, 3           \n\t"  // 2,3

            // mul scale
            "vmacc.vv       v30, v6, v16            \n\t"
            "vmacc.vv       v30, v7, v17            \n\t"
            "vmacc.vv       v30, v8, v18            \n\t"
            "vmacc.vv       v30, v9, v19            \n\t"

            "addi           t1, t1, -1              \n\t"
            "bgtz           t1, INNER_K_LOOP%=      \n\t"

            // load zp B
            "vsetvli        t0, x0, e8, m4          \n\t"
            "vle8.v         v4, (s3)                \n\t"
            "vsrl.vi        v8, v4, 4               \n\t"  // zp

            // asum * zp
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v20, v20, v20           \n\t"
            "vxor.vv        v22, v22, v22           \n\t"
            "vxor.vv        v24, v24, v24           \n\t"
            "vxor.vv        v26, v26, v26           \n\t"

            "vsetvli        t0, x0, e16, mf4        \n\t"
            "vle16.v        v2, (%[A])              \n\t"
            "vsetvli        t0, x0, e8, mf4         \n\t"
            "vnsrl.wi       v12, v2, 0              \n\t"  // low 8
            "vnsra.wi       v13, v2, 8              \n\t"  // high 8

            "vsetvli        t0, x0, e32, m1         \n\t"
            "vmadotsu       v20, v13, v8, i8        \n\t"
            "vmadotsu       v22, v13, v9, i8        \n\t"
            "vmadotsu       v24, v13, v10, i8       \n\t"
            "vmadotsu       v26, v13, v11, i8       \n\t"

            "vsll.vi        v20, v20, 8             \n\t"
            "vsll.vi        v22, v22, 8             \n\t"
            "vsll.vi        v24, v24, 8             \n\t"
            "vsll.vi        v26, v26, 8             \n\t"

            "vmadotu        v20, v12, v8, i8        \n\t"
            "vmadotu        v22, v12, v9, i8        \n\t"
            "vmadotu        v24, v12, v10, i8       \n\t"
            "vmadotu        v26, v12, v11, i8       \n\t"

            "vpack.vv       v2, v20, v22, 2         \n\t"
            "vpack.vv       v4, v24, v26, 2         \n\t"
            "vpack.vv       v28, v2, v4, 3          \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "vle16.v        v0, (t2)                \n\t"  // scale16
            "addi           t2, t2, 64              \n\t"
            "vle16.v        v1, (t2)                \n\t"  // zero16
            "vfwcvt.f.f.v   v2, v0                  \n\t"
            "vfwcvt.f.f.v   v4, v1                  \n\t"
            "vsetvli        t0, x0, e32, m1         \n\t"
            "vfcvt.f.x.v    v30, v30                \n\t"
            "vfcvt.f.x.v    v28, v28                \n\t"
            "addi           %[B], t2, 64            \n\t"
            "mv             %[A], t3                \n\t"

            "vfmul.vv       v30, v30, v2            \n\t"  // mul scale16
            "vfmacc.vv      v30, v28, v4            \n\t"  // + mul zero16
            "vfmacc.vf      v31, fa0, v30           \n\t"
            "addi           s1, s1, -1              \n\t"
            "bgtz           s1, BLK_LOOP%=          \n\t"

            // save
            "vsetvli        t0, x0, e32, m1         \n\t"
            "vse32.v        v31, (%[DST])           \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data)
            : [DST] "r"(dst_c), [BK] "r"(k_blks)
            : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "fa0", "t4", "t5", "t6", "s1", "s2", "s3");
    }
}

void gemm_kernel_i8i2k_m4(const uint8_t * quant_a_ptr,
                          const uint8_t * quant_b_data,
                          float *         c_ptr,
                          size_t          count_n,
                          size_t          k_blks,
                          size_t          ldc) {
    constexpr size_t NB_COLS = 32;
    using blk_type           = nrow_block_q2_k<NB_COLS>;

    int64_t  b_ncol_block_stride = sizeof(blk_type) * k_blks;
    _Float16 scale               = 0.0625f;
    _Float16 scale_1             = 16.0f;

    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        uint8_t * b_data = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_ncol_block_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = (float *) c_ptr + ni;

        asm volatile(
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v28, v31, v31           \n\t"  // init result
            "vxor.vv        v29, v31, v31           \n\t"
            "vxor.vv        v30, v31, v31           \n\t"
            "vxor.vv        v31, v31, v31           \n\t"
            "mv             s1, %[BK]               \n\t"

            ".align 4                               \n\t"
            "BLK_LOOP%=:                            \n\t"
            // load scale A
            "flw            fa0, (%[A])             \n\t"
            "flw            fa1, 4(%[A])            \n\t"
            "flw            fa2, 8(%[A])            \n\t"
            "flw            fa3, 12(%[A])           \n\t"
            "addi           %[A], %[A], 16          \n\t"

            "li             t1, 4                   \n\t"
            "addi           t2, %[B], 512           \n\t"  // B data addr
            "addi           t3, %[A], 128           \n\t"  // A data addr
            "addi           s4, t2, 1024            \n\t"  // scale16 addr
            "addi           s4, s4, 1024            \n\t"  // TODO
            "addi           s3, %[B], 0             \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "vle16.v        v1, (s4)                \n\t"  // load scale16
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vpack.vv       v22, v1, v1, 3          \n\t"

            "addi           s4, t3, 256             \n\t"  // addr 1
            "addi           s5, t3, 512             \n\t"  // addr 2
            "addi           s6, t3, 768             \n\t"  // addr 3

            // init the accu to 0
            "vxor.vv        v24, v24, v24           \n\t"
            "vxor.vv        v25, v25, v25           \n\t"
            "vxor.vv        v26, v26, v26           \n\t"
            "vxor.vv        v27, v27, v27           \n\t"

            "INNER_K_LOOP%=:                        \n\t"
            // load scale  B
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vle8.v         v1, (%[B])              \n\t"
            "addi           %[B], %[B], 128         \n\t"
            "vand.vi        v1, v1, 0xf             \n\t"

            "vfwcvt.f.x.v   v20, v1                 \n\t"  // f16 scale B
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vfmul.vv       v0, v20, v22            \n\t"  // mul scale16
            "vfmul.vv       v1, v21, v22            \n\t"  // mul scale16
            "vfmul.vf       v0, v0, %[SCALE]        \n\t"  // mul magic
            "vfmul.vf       v1, v1, %[SCALE]        \n\t"  // mul magic

            // A data, 4x64@i8
            "vsetvli        t0, x0, e8, mf2         \n\t"
            "vle8.v         v2, (t3)                \n\t"
            "addi           t3, t3, 64              \n\t"
            "vle8.v         v3, (s4)                \n\t"
            "addi           s4, s4, 64              \n\t"
            "vle8.v         v4, (s5)                \n\t"
            "addi           s5, s5, 64              \n\t"
            "vle8.v         v5, (s6)                \n\t"
            "addi           s6, s6, 64              \n\t"

            // 4x64 => 4x16x4
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vpack.vv       v6, v2, v3, 1           \n\t"
            "vpack.vv       v8, v4, v5, 1           \n\t"
            "vpack.vv       v2, v6, v8, 2           \n\t"  // 0, 2

            "vpack.vv       v20, v2, v2, 3          \n\t"  // 1
            "vor.vv         v23, v21, v21           \n\t"
            "vpack.vv       v20, v3, v3, 3          \n\t"  // 3

            // B data, 32x64@i2
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vl4r.v         v4, (t2)                \n\t"
            "addi           t2, t2, 512             \n\t"
            "vand.vi        v8, v4, 0x3             \n\t"  // 0-15
            "vsrl.vi        v9, v4, 2               \n\t"
            "vsrl.vi        v10, v4, 4              \n\t"
            "vsrl.vi        v11, v4, 6              \n\t"  // 48-63
            "vand.vi        v9, v9, 0x3             \n\t"  // 16-31
            "vand.vi        v10, v10, 0x3           \n\t"  // 32-47

            "vand.vi        v12, v5, 0x3            \n\t"  // 0-15
            "vsrl.vi        v13, v5, 2              \n\t"
            "vsrl.vi        v14, v5, 4              \n\t"
            "vsrl.vi        v15, v5, 6              \n\t"  // 48-63
            "vand.vi        v13, v13, 0x3           \n\t"  // 16-31
            "vand.vi        v14, v14, 0x3           \n\t"  // 32-47

            "vand.vi        v16, v6, 0x3            \n\t"  // 0-15
            "vsrl.vi        v17, v6, 2              \n\t"
            "vsrl.vi        v18, v6, 4              \n\t"
            "vsrl.vi        v19, v6, 6              \n\t"  // 48-63
            "vand.vi        v17, v17, 0x3           \n\t"  // 16-31
            "vand.vi        v18, v18, 0x3           \n\t"  // 32-47

            "vand.vi        v4, v7, 0x3             \n\t"  // 0-15
            "vsrl.vi        v5, v7, 2               \n\t"
            "vsrl.vi        v6, v7, 4               \n\t"
            "vsrl.vi        v7, v7, 6               \n\t"  // 48-63
            "vand.vi        v5, v5, 0x3             \n\t"  // 16-31
            "vand.vi        v6, v6, 0x3             \n\t"  // 32-47

            // i2 * i8 vmadot
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vmadotsu.hp    v24, v2, v8, v0, 0, i8  \n\t"
            "vmadotsu.hp    v25, v2, v12, v0, 1, i8 \n\t"
            "vmadotsu.hp    v26, v2, v16, v0, 2, i8 \n\t"
            "vmadotsu.hp    v27, v2, v4, v0, 3, i8  \n\t"

            "vmadotsu.hp    v24, v23, v9, v0, 4, i8 \n\t"
            "vmadotsu.hp    v25, v23, v13, v0, 5, i8\n\t"
            "vmadotsu.hp    v26, v23, v17, v0, 6, i8\n\t"
            "vmadotsu.hp    v27, v23, v5, v0, 7, i8 \n\t"

            "vmadotsu.hp    v24, v3, v10, v1, 0, i8 \n\t"
            "vmadotsu.hp    v25, v3, v14, v1, 1, i8 \n\t"
            "vmadotsu.hp    v26, v3, v18, v1, 2, i8 \n\t"
            "vmadotsu.hp    v27, v3, v6, v1, 3, i8  \n\t"

            "vmadotsu.hp    v24, v21, v11, v1, 4, i8\n\t"
            "vmadotsu.hp    v25, v21, v15, v1, 5, i8\n\t"
            "vmadotsu.hp    v26, v21, v19, v1, 6, i8\n\t"
            "vmadotsu.hp    v27, v21, v7, v1, 7, i8 \n\t"

            "addi           t1, t1, -1              \n\t"
            "bgtz           t1, INNER_K_LOOP%=      \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vpack.vv       v2, v24, v25, 1         \n\t"
            "vpack.vv       v4, v26, v27, 1         \n\t"
            "vpack.vv       v6, v2, v4, 2           \n\t"  // 0,1,2,3

            "vxor.vv        v18, v18, v18           \n\t"
            "vxor.vv        v20, v20, v20           \n\t"
            "vxor.vv        v22, v22, v22           \n\t"
            "vxor.vv        v24, v24, v24           \n\t"
            // load zp B, 16x8x4@int4
            "vsetvli        t0, x0, e8, m4          \n\t"
            "vle8.v         v0, (s3)                \n\t"
            "vsrl.vi        v0, v0, 4               \n\t"  // zp

            // 4x16@int16
            "vsetvli        t0, x0, e16, m1         \n\t"  // a sum
            "vle16.v         v12, (%[A])             \n\t"
            "vsetvli        t0, x0, e8, m1          \n\t"
            "vnsrl.wi       v10, v12, 0             \n\t"  // low 8
            "vnsra.wi       v11, v12, 8             \n\t"  // high 8

            // asum * zp
            "vsetvli        t0, x0, e32, m1          \n\t"
            "vmadotsu       v18, v11, v0, i8        \n\t"
            "vmadotsu       v20, v11, v1, i8        \n\t"
            "vmadotsu       v22, v11, v2, i8        \n\t"
            "vmadotsu       v24, v11, v3, i8        \n\t"
            "vsll.vi        v18, v18, 8             \n\t"
            "vsll.vi        v20, v20, 8             \n\t"
            "vsll.vi        v22, v22, 8             \n\t"
            "vsll.vi        v24, v24, 8             \n\t"
            "vmadotu        v18, v10, v0, i8        \n\t"
            "vmadotu        v20, v10, v1, i8        \n\t"
            "vmadotu        v22, v10, v2, i8        \n\t"
            "vmadotu        v24, v10, v3, i8        \n\t"

            "vpack.vv       v10, v18, v20, 2        \n\t"
            "vpack.vv       v12, v22, v24, 2        \n\t"
            "vpack.vv       v14, v10, v12, 3        \n\t"
            "vpack.vv       v16, v11, v13, 3        \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "addi           t2, t2, 64              \n\t"
            "vle16.v        v20, (t2)               \n\t"  // zero16
            "vfwcvt.f.f.v   v22, v20                \n\t"

            // mul 1/magic
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vfwmul.vf      v0, v6, %[SCALE_1]      \n\t"
            "vfwmul.vf      v2, v7, %[SCALE_1]      \n\t"

            "vsetvli        t0, x0, e32, m1         \n\t"
            "vfcvt.f.x.v    v14, v14                \n\t"
            "vfcvt.f.x.v    v15, v15                \n\t"
            "vfcvt.f.x.v    v16, v16                \n\t"
            "vfcvt.f.x.v    v17, v17                \n\t"

            "addi           %[B], t2, 64            \n\t"
            "mv             %[A], s6                \n\t"

            "vfmacc.vv      v0, v14, v22            \n\t"  // + mul zero16
            "vfmacc.vv      v1, v15, v22            \n\t"
            "vfmacc.vv      v2, v16, v22            \n\t"
            "vfmacc.vv      v3, v17, v22            \n\t"

            "vfmacc.vf      v28, fa0, v0            \n\t"  // mul a scale
            "vfmacc.vf      v29, fa1, v1            \n\t"
            "vfmacc.vf      v30, fa2, v2            \n\t"
            "vfmacc.vf      v31, fa3, v3            \n\t"

            "addi           s1, s1, -1              \n\t"
            "bgtz           s1, BLK_LOOP%=          \n\t"

            // save
            "vsetvli        t0, x0, e32, m1         \n\t"
            "add            t1, %[LDC], %[DST]      \n\t"
            "vse32.v        v28, (%[DST])           \n\t"
            "vse32.v        v29, (t1)               \n\t"
            "add            t1, t1, %[LDC]          \n\t"
            "vse32.v        v30, (t1)               \n\t"
            "add            t1, t1, %[LDC]          \n\t"
            "vse32.v        v31, (t1)               \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data)
            : [DST] "r"(dst_c), [BK] "r"(k_blks), [LDC] "r"(ldc * 4), [SCALE] "f"(scale), [SCALE_1] "f"(scale_1)
            : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "fa0", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6");
    }
}

void gemm_kernel_i8i3k_m1(const uint8_t * quant_a_ptr,
                          const uint8_t * quant_b_data,
                          float *         c_ptr,
                          size_t          count_n,
                          size_t          k_blks) {
    constexpr size_t NB_COLS = 32;  //only support 32 in ASM
    using blk_type           = nrow_block_q3_k<NB_COLS>;

    const blk_type * b_base = reinterpret_cast<const blk_type *>(quant_b_data);

    int64_t a_blk_stride        = q8k_blk_size(256);
    int64_t a_nrow_block_stride = a_blk_stride;
    int64_t b_ncol_block_stride = sizeof(blk_type);

    // Constants used by q3_k scaling in HP branch:
    // - k_q3k_scale_step: per-nibble scale factor (1/16).
    // - k_a_scale_post_mul: A_scale needs an extra *16 at the end (pairs with 1/16 above).
    const _Float16 k_q3k_scale_step   = (_Float16) 0.0625f;  // 1 / 16
    const float    k_a_scale_post_mul = 16.0f;

    for (size_t ni = 0; ni < count_n; ni += NB_COLS, c_ptr += NB_COLS) {
        size_t           nb_real          = std::min<size_t>(NB_COLS, count_n - ni);
        const blk_type * quant_b_blk_data = b_base + (ni / NB_COLS) * k_blks;
#if 0
        //------------------------------------------------------------------------------
        // A format
        // Ascale   fp32 * 1    32bit
        // Asum     int16 * 16  256bit
        // A M1K256 int8        2048bit
        //------------------------------------------------------------------------------
        // B format
        // B_scl    uint8*N32*16    4096bit
        // B_Hmask  N32K16*16 1bit  8192bit
        // B_Qs     N32K16*16 2bit  16384bit
        // B scl16  fp16 * N32      512bit;
        //------------------------------------------------------------------------------
        //bias always be nullptr
        __asm__ volatile(
            // t2 = k_blks (each is K256 superblock)
            "mv           t2, %[KBLKS]            \n\t"
            // t3 = 256/64 = 4 (K64 iterations per superblock)
            "li           t3, 4                   \n\t"
            "mv           s2, %[pA]               \n\t"  // s2 = pASCL
            "addi         s3, %[pA], 4+32         \n\t"  // s3 = pAData, (pA+AScl+ASum)

            // B block layout for nrow_block_q3_k<32>:
            // scales: 512B, hmask: 1024B, qs: 2048B, scales16: 64B
            "addi         s5, %[pB], 32*16        \n\t"  // s5 = pB_hmask
            "mv           s4, %[pB]               \n\t"  // s4 = pB_scales
            "addi         s6, s5, 1024            \n\t"  // s6 = pB_qs
            "mv           s7, %[pB]               \n\t"  // s7 = pB_base

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v31, v0, v0             \n\t"  // clear acc
            "vxor.vv      v30, v0, v0             \n\t"  // clear acc of K256

            // ordinary vmadot: vle*10 vecIns*78 vmadot*16
            ".align 4                             \n\t"
            "BLK_LPST%=:                          \n\t"
            "K64_LPST%=:                          \n\t"

            // K0-15
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vle8.v       v2, (s4)                \n\t"
            "addi         s4, s4, 128             \n\t"

            // load B qs chunk (128B per K16, 16 times => 2048B)
            "vle8.v       v4, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v5, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v6, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v7, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v1, (s3)                \n\t"
            "addi         s3, s3, 64              \n\t"

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vand.vi      v12, v4, 0x3            \n\t"
            "vand.vi      v13, v5, 0x3            \n\t"
            "vand.vi      v14, v6, 0x3            \n\t"
            "vand.vi      v15, v7, 0x3            \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v1, v12, i8        \n\t"
            "vmadot       v18, v1, v13, i8        \n\t"
            "vmadot       v20, v1, v14, i8        \n\t"
            "vmadot       v22, v1, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v24, v16, v18, 2        \n\t"
            "vpack.vv     v26, v20, v22, 2        \n\t"
            "vpack.vv     v16, v24, v26, 3        \n\t"  // N0-N31 in v16

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v18, v2, x0             \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v19, v18, x0            \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v30, v16, v19           \n\t"

            //K16-31
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v2, v2, 4             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, mf2        \n\t"
            "vslidedown.vi  v1, v1, 2             \n\t"

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsll.vi      v8, v4, 4               \n\t"
            "vsll.vi      v9, v5, 4               \n\t"
            "vsll.vi      v10, v6, 4              \n\t"
            "vsll.vi      v11, v7, 4              \n\t"
            "vnot.v       v0, v0                  \n\t"

            "vsrl.vi      v12, v8, 6              \n\t"
            "vsrl.vi      v13, v9, 6              \n\t"
            "vsrl.vi      v14, v10, 6             \n\t"
            "vsrl.vi      v15, v11, 6             \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v1, v12, i8        \n\t"
            "vmadot       v18, v1, v13, i8        \n\t"
            "vmadot       v20, v1, v14, i8        \n\t"
            "vmadot       v22, v1, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v24, v16, v18, 2        \n\t"
            "vpack.vv     v26, v20, v22, 2        \n\t"
            "vpack.vv     v16, v24, v26, 3        \n\t"  // N0-N31 in v16

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v18, v2, x0              \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v19, v18, x0              \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v30, v16, v19            \n\t"

            //K32-47
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v2, v2, 4             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, mf2        \n\t"
            "vslidedown.vi  v1, v1, 2             \n\t"

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsll.vi      v8, v4, 2               \n\t"
            "vsll.vi      v9, v5, 2               \n\t"
            "vsll.vi      v10, v6, 2              \n\t"
            "vsll.vi      v11, v7, 2              \n\t"
            "vnot.v       v0, v0                  \n\t"

            "vsrl.vi      v12, v8, 6              \n\t"
            "vsrl.vi      v13, v9, 6              \n\t"
            "vsrl.vi      v14, v10, 6             \n\t"
            "vsrl.vi      v15, v11, 6             \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v1, v12, i8        \n\t"
            "vmadot       v18, v1, v13, i8        \n\t"
            "vmadot       v20, v1, v14, i8        \n\t"
            "vmadot       v22, v1, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v24, v16, v18, 2        \n\t"
            "vpack.vv     v26, v20, v22, 2        \n\t"
            "vpack.vv     v16, v24, v26, 3        \n\t"

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v18, v2, x0              \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v19, v18, x0              \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v30, v16, v19            \n\t"

            // K48-63
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v2, v2, 4             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, mf2        \n\t"
            "vslidedown.vi  v1, v1, 2             \n\t"

            "vsetvli      t0, x0, e8, m1          \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vsrl.vi      v12, v4, 6              \n\t"
            "vsrl.vi      v13, v5, 6              \n\t"
            "vsrl.vi      v14, v6, 6              \n\t"
            "vsrl.vi      v15, v7, 6              \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v1, v12, i8        \n\t"
            "vmadot       v18, v1, v13, i8        \n\t"
            "vmadot       v20, v1, v14, i8        \n\t"
            "vmadot       v22, v1, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v24, v16, v18, 2        \n\t"
            "vpack.vv     v26, v20, v22, 2        \n\t"
            "vpack.vv     v16, v24, v26, 3        \n\t"

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v18, v2, x0             \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v19, v18, x0            \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v30, v16, v19           \n\t"

            "addi         t3, t3, -1              \n\t"
            "bgtz         t3, K64_LPST%=          \n\t"
            "K64_LPND%=:                          \n\t"

            // load A scale (fp32) and advance A to next superblock
            "flw          f0, (s2)                \n\t"
            "addi         s2, s2, 4+32+256        \n\t"
            "add          t4, s7, %[B_STR]        \n\t"  // t4 = next B blk base
            "addi         s3, s2, 4+32            \n\t"

            // load B scales16[32] (fp16) at end of qs region
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vle16.v      v2, (s6)                \n\t"

            // pointer modify
            "addi         s5, t4, 32*16           \n\t"
            "mv           s4, t4                  \n\t"
            "addi         s6, s5, 32*32           \n\t"
            "addi         s7, t4, 0               \n\t"

            // b_scale fp16 -> fp32
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vfwcvt.f.f.v v24, v2                 \n\t"

            // a_scale * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vfcvt.f.x.v v26, v30                 \n\t"
            "vfmul.vf     v1, v24, f0             \n\t"
            "vsetvli      t0, x0, e32, m1         \n\t"
            // static_cast<float>(qsum) * a_scale * b_scale;
            "vfmacc.vv    v31, v1, v26            \n\t"

            // next K-superblock
            "addi         t2, t2, -1              \n\t"
            "vxor.vv      v30, v0, v0             \n\t"  // clear acc of K256
            "li           t3, 4                   \n\t"
            "bgtz         t2, BLK_LPST%=          \n\t"

            "BLK_LPND%=:                          \n\t"
            "vsetvli      t0, %[NBLKS], e32, m1   \n\t"
            "vse32.v      v31, (%[pC])            \n\t"
            "FUNC_END%=:                          \n\t"

            :
            : [KBLKS] "r"(k_blks), [NBLKS] "r"(nb_real), [pA] "r"(quant_a_ptr), [pB] "r"(quant_b_blk_data),
              [pC] "r"(c_ptr), [B_STR] "r"(b_ncol_block_stride)
            : "cc", "memory", "t0", "t2", "t3", "t4", "t5", "f0", "s2", "s3", "s4", "s5", "s6", "s7");
#else

        __asm__ volatile(
            // =========================
            // Kernel overview (M1 x N32)
            // =========================
            // Process one output row (M=1) and 32 columns (N=32) per call.
            //
            // Loop structure:
            //   - Outer loop: K superblocks of size K=256 (k_blks times)
            //   - Each K256 superblock is broken into 4 x K64
            //   - Each K64 is processed as 4 x K16 "sub-blocks" (via unpack+dot)
            //
            // Data layout (high level):
            //   A (q8k K=256, per superblock):
            //     [ fp32 a_scale ][ int16 a_sum[16] ][ int8 a_qs[256] ]
            //   B (nrow_block_q3_k<32>, per superblock):
            //     [ int8  scales[32*16] ][ hmask[1024] ][ qs[2048] ][ fp16 scales16[32] ]
            //
            // Registers/pointers:
            //   s2: pA (points at A superblock header; used to load fp32 a_scale)
            //   s3: pA_qs (points at A int8 data within the current superblock)
            //   s4: pB_scales (points at B int8 per-K16 scales)
            //   s5: pB_hmask (points at B sign mask area)
            //   s6: pB_qs (points at B 2-bit packed qs area)
            //   s8: pB_scales16 (points at B fp16 scales16[32] at the end of block)
            //   s7: pB_base (base pointer to current B block; used for block-to-block stride)

            // t2 = number of K256 superblocks
            "mv           t2, %[KBLKS]            \n\t"
            // t3 = number of K64 chunks per K256 superblock (256 / 64)
            "li           t3, 4                   \n\t"

            // A pointers
            "mv           s2, %[pA]               \n\t"  // s2 = pA_superblock (a_scale at +0)
            "addi         s3, %[pA], 4+32         \n\t"  // s3 = pA_qs (skip a_scale + a_sum[16])

            // B pointers for nrow_block_q3_k<32>
            "addi         s5, %[pB], 32*16        \n\t"  // s5 = pB_hmask  (skip scales[32*16])
            "mv           s4, %[pB]               \n\t"  // s4 = pB_scales
            "addi         s6, s5, 1024            \n\t"  // s6 = pB_qs     (skip hmask)
            // scales16 is at the end of the block: qs(2048) after hmask
            "addi         s8, s6, 1024            \n\t"
            "addi         s8, s8, 1024            \n\t"  // s8 = pB_scales16 (fp16 scales16[32])
            "mv           s7, %[pB]               \n\t"  // s7 = pB_base (for next-block address calc)

            // v31: final FP32 accumulator for N=32
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v31, v0, v0             \n\t"

            // ---- Preload B scales16[32] and build FP16 scale vector used by vmadot.hp ----
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vle16.v      v1, (s8)                \n\t"  // load fp16 scales16[32]
            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v26, v1, v1, 3          \n\t"  // broadcast/pack to match lanes
            "vmv.v.v      v17, v26                \n\t"
            "vsetvli      t0, x0, e16, m1         \n\t"
            "vfmul.vf     v30, v17, %[q3_step]    \n\t"  // v30 = scales16 * (1/16)

            // v24-v27: fp16 partial accumulators for a K64 chunk (vmadot.hp outputs)
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v24, v16, v16           \n\t"
            "vxor.vv      v25, v16, v16           \n\t"
            "vxor.vv      v26, v16, v16           \n\t"
            "vxor.vv      v27, v16, v16           \n\t"

            // HP vmadot: vle*10 vecIns*38 vmadot.hp*16
            ".align 4                             \n\t"
            "BLK_LPST%=:                          \n\t"  // loop over K256 superblocks
            "K64_LPST%=:                          \n\t"  // loop over 4 x K64 chunks

            // ------------------------------------------------------------
            // K0-15: load B scales + {hmask, qs} + A data; unpack and dot
            // ------------------------------------------------------------
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vle8.v       v2, (s4)                \n\t"  // B int8 scales for this K16
            "addi         s4, s4, 128             \n\t"

            "vle8.v       v4, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v5, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v6, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v7, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"

            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"  // B hmask for this K16
            "addi         s5, s5, 64              \n\t"

            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v3, (s3)                \n\t"  // A int8 data for this K16
            "addi         s3, s3, 64              \n\t"

            // Convert B int8 scales to FP16 and apply scales16*(1/16)
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vfwcvt.f.x.v v28, v2                 \n\t"  // int8 -> fp16
            "vsetvli      t0, x0, e16, m1         \n\t"
            "vfmul.vv     v1, v28, v30            \n\t"  // v1: FP16 scale vector for vmadot.hp
            "vfmul.vv     v29, v29, v30           \n\t"

            // Unpack B 2-bit qs + hmask -> signed int8 in v12..v15
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vand.vi      v12, v4, 0x3            \n\t"
            "vand.vi      v13, v5, 0x3            \n\t"
            "vand.vi      v14, v6, 0x3            \n\t"
            "vand.vi      v15, v7, 0x3            \n\t"
            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            // (Next K16 unpack path uses a fresh hmask load)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // Prepare another group from packed qs (bit shifts) + apply sign from hmask
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsll.vi      v8, v4, 4               \n\t"
            "vsll.vi      v9, v5, 4               \n\t"
            "vsll.vi      v10, v6, 4              \n\t"
            "vsll.vi      v11, v7, 4              \n\t"
            "vsrl.vi      v16, v8, 6              \n\t"
            "vsrl.vi      v17, v9, 6              \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vsrl.vi      v18, v10, 6             \n\t"
            "vsrl.vi      v19, v11, 6             \n\t"
            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v16, v16, -4, v0.t      \n\t"

            // A shift for the second dot within this K64
            "vsetvli      t0, x0, e64, mf2        \n\t"
            "vslidedown.vi  v2, v3, 2             \n\t"

            // Dot products with FP16 scaling (accumulate into v24..v27)
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmadot.hp    v24, v3, v12, v1, 0, i8 \n\t"
            "vmadot.hp    v25, v3, v13, v1, 1, i8 \n\t"
            "vmadot.hp    v26, v3, v14, v1, 2, i8 \n\t"
            "vmadot.hp    v27, v3, v15, v1, 3, i8 \n\t"
            "vmadot.hp    v24, v2, v16, v1, 4, i8 \n\t"
            "vmadot.hp    v25, v2, v17, v1, 5, i8 \n\t"
            "vmadot.hp    v26, v2, v18, v1, 6, i8 \n\t"
            "vmadot.hp    v27, v2, v19, v1, 7, i8 \n\t"

            // (K32-47 / K48-63 blocks continue unchanged...)
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vmv.v.v      v1, v29                 \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, mf2        \n\t"
            "vslidedown.vi  v3, v3, 4             \n\t"

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsll.vi      v8, v4, 2               \n\t"
            "vsll.vi      v9, v5, 2               \n\t"
            "vsll.vi      v10, v6, 2              \n\t"
            "vsll.vi      v11, v7, 2              \n\t"

            "vsrl.vi      v20, v8, 6              \n\t"
            "vsrl.vi      v21, v9, 6              \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vsrl.vi      v22, v10, 6             \n\t"
            "vsrl.vi      v23, v11, 6             \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v20, v20, -4, v0.t      \n\t"

            // K48-63
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsrl.vi      v8, v4, 6               \n\t"
            "vsrl.vi      v9, v5, 6               \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vsrl.vi      v10, v6, 6              \n\t"
            "vsrl.vi      v11, v7, 6              \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v8, v8, -4, v0.t        \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, mf2        \n\t"
            "vslidedown.vi  v2, v3, 2             \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmadot.hp    v24, v3, v20, v1, 0, i8 \n\t"
            "vmadot.hp    v25, v3, v21, v1, 1, i8 \n\t"
            "vmadot.hp    v26, v3, v22, v1, 2, i8 \n\t"
            "vmadot.hp    v27, v3, v23, v1, 3, i8 \n\t"
            "vmadot.hp    v24, v2, v8, v1, 4, i8  \n\t"
            "vmadot.hp    v25, v2, v9, v1, 5, i8  \n\t"
            "vmadot.hp    v26, v2, v10, v1, 6, i8 \n\t"
            "vmadot.hp    v27, v2, v11, v1, 7, i8 \n\t"

            "addi         t3, t3, -1              \n\t"
            "bgtz         t3, K64_LPST%=          \n\t"
            "K64_LPND%=:                          \n\t"

            // ---- End of K64 chunk: reduce fp16 accumulators -> fp32 and scale by A ----
            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v12, v24, v25, 1        \n\t"
            "vpack.vv     v14, v26, v27, 1        \n\t"
            "vpack.vv     v16, v12, v14, 2        \n\t"
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vfwcvt.f.f.v v26, v16                \n\t"  // fp16 -> fp32 vector (qsum * b_scales)

            // Load A scale and advance A pointer to next K256 superblock
            "flw          f0, (s2)                \n\t"
            "addi         s2, s2, 4+32+256        \n\t"
            "add          t4, s7, %[B_STR]        \n\t"  // next B block base
            "addi         s3, s2, 4+32            \n\t"  // reset A data pointer for next block

            // Advance B pointers to next K256 superblock
            "addi         s5, t4, 32*16           \n\t"
            "mv           s4, t4                  \n\t"
            "addi         s6, s5, 32*32           \n\t"
            "addi         s8, s6, 1024            \n\t"
            "addi         s8, s8, 1024            \n\t"
            "addi         s7, t4, 0               \n\t"
            "addi         t2, t2, -1              \n\t"

            // Final per-block scaling: a_scale * 16.0f
            "fmul.s       f0, f0, %[a_post_mul]   \n\t"
            // acc += (qsum * b_scales) * (a_scale*16)
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vfmacc.vf    v31, f0, v26            \n\t"

            "beqz         t2, BLK_LPND%=          \n\t"

            // Preload next block's scales16 and rebuild v30 for vmadot.hp
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vle16.v      v1, (s8)                \n\t"
            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v26, v1, v1, 3          \n\t"
            "vmv.v.v      v17, v26                \n\t"
            "vsetvli      t0, x0, e16, m1         \n\t"
            "vfmul.vf     v30, v17, %[q3_step]    \n\t"

            // Reset fp16 partial accumulators for next K64 loop(s)
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v24, v16, v16           \n\t"
            "vxor.vv      v25, v16, v16           \n\t"
            "vxor.vv      v26, v16, v16           \n\t"
            "vxor.vv      v27, v16, v16           \n\t"

            "li           t3, 4                   \n\t"
            "bgtz         t2, BLK_LPST%=          \n\t"

            "BLK_LPND%=:                          \n\t"
            "vsetvli      t0, %[NBLKS], e32, m1   \n\t"
            "vse32.v      v31, (%[pC])            \n\t"

            :
            : [KBLKS] "r"(k_blks), [NBLKS] "r"(nb_real), [pA] "r"(quant_a_ptr), [pB] "r"(quant_b_blk_data),
              [pC] "r"(c_ptr), [B_STR] "r"(b_ncol_block_stride), [q3_step] "f"(k_q3k_scale_step),
              [a_post_mul] "f"(k_a_scale_post_mul)
            : "cc", "memory", "t0", "t2", "t3", "t4", "t5", "f0", "f1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
#endif
    }
}

void gemm_kernel_i8i3k_m4(const uint8_t * quant_a_ptr,
                          const uint8_t * quant_b_data,
                          float *         c_ptr,
                          size_t          count_n,
                          size_t          k_blks,
                          size_t          ldc) {
    using blk_type           = nrow_block_q3_k<32>;
    constexpr size_t NB_COLS = 32;  //only support 32 in ASM

    const blk_type * b_base = reinterpret_cast<const blk_type *>(quant_b_data);

    int64_t a_blk_stride        = q8k_blk_size(256);
    int64_t a_nrow_block_stride = a_blk_stride * 4;
    int64_t b_ncol_block_stride = sizeof(blk_type);

    for (size_t ni = 0; ni < count_n; ni += NB_COLS, c_ptr += NB_COLS) {
        size_t           nb_real          = std::min<size_t>(NB_COLS, count_n - ni);
        const blk_type * quant_b_blk_data = b_base + (ni / NB_COLS) * k_blks;

        //------------------------------------------------------------------------------
        // A format
        // Ascale   fp32 * 1* 4row    128bit
        // Asum     int16 * 16 4row  1024bit
        // A M1K256 int8 4row        8192bit
        //------------------------------------------------------------------------------
        // B format
        // B_scl    uint8*N32*16    4096bit
        // B_Hmask  N32K16*16 1bit  8192bit
        // B_Qs     N32K16*16 2bit  16384bit
        // B scl16  fp16 * N32      512bit;
        //------------------------------------------------------------------------------
        //bias always be nullptr
        __asm__ volatile(
            // t2 = k_blks (each is K256 superblock)
            "mv           t2, %[KBLKS]            \n\t"
            // t3 = 256/64 = 4 (K64 iterations per superblock)
            "li           t3, 4                   \n\t"
            "mv           s2, %[pA]               \n\t"  // s2 = pASCL
            "addi         s3, %[pA], 16+128       \n\t"  // s3 = pAData, (pA+AScl+ASum)

            // B block layout for nrow_block_q3_k<32>:
            // scales: 512B, hmask: 1024B, qs: 2048B, scales16: 64B
            "addi         s5, %[pB], 32*16        \n\t"  // s5 = pB_hmask (skip scales)
            "mv           s4, %[pB]               \n\t"  // s4 = pB_scales
            "addi         s6, s5, 1024            \n\t"  // s6 = pB_qs (skip hmask)
            "mv           s7, %[pB]               \n\t"  // s7 = pB_base

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v24, v0, v0             \n\t"  // v24-v27: K256 temp accumulator
            "vxor.vv      v25, v0, v0             \n\t"
            "vxor.vv      v26, v0, v0             \n\t"
            "vxor.vv      v27, v0, v0             \n\t"
            "vxor.vv      v28, v0, v0             \n\t"  // v28-v31: final accumulator
            "vxor.vv      v29, v0, v0             \n\t"
            "vxor.vv      v30, v0, v0             \n\t"
            "vxor.vv      v31, v0, v0             \n\t"

            // ordinary vmadot: vle*13 vecIns*96 vmadot*16
            ".align 4                             \n\t"
            "BLK_LPST%=:                          \n\t"
            "K64_LPST%=:                          \n\t"

            // ========== K0-15: First K16 sub-block ==========
            // Load B INT8 scale factors (32 cols × 16 K16 blocks)
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vle8.v       v8, (s4)                \n\t"
            "addi         s4, s4, 128             \n\t"

            // Load B quantized data (32 cols × 16 elements × 2bit, stored in 4 groups)
            "vle8.v       v4, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v5, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v6, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"
            "vle8.v       v7, (s6)                \n\t"
            "addi         s6, s6, 128             \n\t"

            // Load B hmask (32 cols × 16bit sign mask)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // Load A data (4 rows × 16 elements × INT8)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v12, (s3)               \n\t"
            "addi         s3, s3, 256             \n\t"  // Jump to next row
            "vle8.v       v13, (s3)               \n\t"
            "addi         s3, s3, 256             \n\t"
            "vle8.v       v14, (s3)               \n\t"
            "addi         s3, s3, 256             \n\t"
            "vle8.v       v15, (s3)               \n\t"
            "addi         s3, s3, -768+64         \n\t"  // Back to first row, advance 16 elements

            // Pack A data: merge 4 rows into 2 vectors
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vpack.vv     v16, v12, v13, 1        \n\t"
            "vpack.vv     v18, v14, v15, 1        \n\t"
            "vpack.vv     v2, v16, v18, 2         \n\t"

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vand.vi      v12, v4, 0x3            \n\t"
            "vand.vi      v13, v5, 0x3            \n\t"
            "vand.vi      v14, v6, 0x3            \n\t"
            "vand.vi      v15, v7, 0x3            \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v2, v12, i8        \n\t"  // 4 rows × cols 0-7
            "vmadot       v18, v2, v13, i8        \n\t"  // 4 rows × cols 8-15
            "vmadot       v20, v2, v14, i8        \n\t"  // 4 rows × cols 16-23
            "vmadot       v22, v2, v15, i8        \n\t"  // 4 rows × cols 24-31

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v12, v16, v18, 2        \n\t"  // Merge cols 0-15
            "vpack.vv     v14, v20, v22, 2        \n\t"  // Merge cols 16-31
            "vpack.vv     v16, v12, v14, 3        \n\t"  // Inter-row results (INT16)
            "vpack.vv     v18, v13, v15, 3        \n\t"

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v21, v8, x0             \n\t"  // INT8 → INT16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v23, v21, x0            \n\t"  // INT16 → INT32

            // Accumulate to K256 accumulator: qsum * b_scale
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v24, v16, v23           \n\t"  // Row 0
            "vmacc.vv     v25, v17, v23           \n\t"  // Row 1
            "vmacc.vv     v26, v18, v23           \n\t"  // Row 2
            "vmacc.vv     v27, v19, v23           \n\t"

            // ========== K16-31, K32-47, K48-63: Similar processing ==========
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v8, v8, 4             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v2, v2, 8             \n\t"

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsll.vi      v12, v4, 4              \n\t"
            "vsll.vi      v13, v5, 4              \n\t"
            "vsll.vi      v14, v6, 4              \n\t"
            "vsll.vi      v15, v7, 4              \n\t"
            "vnot.v       v0, v0                  \n\t"

            "vsrl.vi      v12, v12, 6             \n\t"
            "vsrl.vi      v13, v13, 6             \n\t"
            "vsrl.vi      v14, v14, 6             \n\t"
            "vsrl.vi      v15, v15, 6             \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v2, v12, i8        \n\t"
            "vmadot       v18, v2, v13, i8        \n\t"
            "vmadot       v20, v2, v14, i8        \n\t"
            "vmadot       v22, v2, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v12, v16, v18, 2        \n\t"
            "vpack.vv     v14, v20, v22, 2        \n\t"
            "vpack.vv     v16, v12, v14, 3        \n\t"  // N0-N31 in v16
            "vpack.vv     v18, v13, v15, 3        \n\t"

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v21, v8, x0             \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v23, v21, x0            \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v24, v16, v23           \n\t"
            "vmacc.vv     v25, v17, v23           \n\t"
            "vmacc.vv     v26, v18, v23           \n\t"
            "vmacc.vv     v27, v19, v23           \n\t"

            //K32-47
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v8, v8, 4             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)

            // unpack 2-bit qs + hmask -> signed values
            "vsetvli      t0, x0, e8, m1          \n\t"
            "vsll.vi      v12, v4, 2              \n\t"
            "vsll.vi      v13, v5, 2              \n\t"
            "vsll.vi      v14, v6, 2              \n\t"
            "vsll.vi      v15, v7, 2              \n\t"
            "vnot.v       v0, v0                  \n\t"

            "vsrl.vi      v12, v12, 6             \n\t"
            "vsrl.vi      v13, v13, 6             \n\t"
            "vsrl.vi      v14, v14, 6             \n\t"
            "vsrl.vi      v15, v15, 6             \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v3, v12, i8        \n\t"
            "vmadot       v18, v3, v13, i8        \n\t"
            "vmadot       v20, v3, v14, i8        \n\t"
            "vmadot       v22, v3, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v12, v16, v18, 2        \n\t"
            "vpack.vv     v14, v20, v22, 2        \n\t"
            "vpack.vv     v16, v12, v14, 3        \n\t"  // N0-N31 in v16
            "vpack.vv     v18, v13, v15, 3        \n\t"

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v21, v8, x0             \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v23, v21, x0            \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v24, v16, v23           \n\t"
            "vmacc.vv     v25, v17, v23           \n\t"
            "vmacc.vv     v26, v18, v23           \n\t"
            "vmacc.vv     v27, v19, v23           \n\t"

            // K48-63
            // load B scales (32 bytes per K16, 16 times => 512B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v8, v8, 4             \n\t"

            // load B hmask chunk (64B per K16, 16 times => 1024B)
            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s5)                \n\t"
            "addi         s5, s5, 64              \n\t"

            // load A data (16 bytes per K16, 16 times => 256B)
            "vsetvli      t0, x0, e64, m1         \n\t"
            "vslidedown.vi  v3, v3, 8             \n\t"

            "vsetvli      t0, x0, e8, m1          \n\t"
            "vnot.v       v0, v0                  \n\t"
            "vsrl.vi      v12, v4, 6              \n\t"
            "vsrl.vi      v13, v5, 6              \n\t"
            "vsrl.vi      v14, v6, 6              \n\t"
            "vsrl.vi      v15, v7, 6              \n\t"

            "vsetvli      t0, x0, e8, m4          \n\t"
            "vadd.vi      v12, v12, -4, v0.t      \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v3, v12, i8        \n\t"
            "vmadot       v18, v3, v13, i8        \n\t"
            "vmadot       v20, v3, v14, i8        \n\t"
            "vmadot       v22, v3, v15, i8        \n\t"

            "vsetvli      t0, x0, e16, m1         \n\t"
            "vpack.vv     v12, v16, v18, 2        \n\t"
            "vpack.vv     v14, v20, v22, 2        \n\t"
            "vpack.vv     v16, v12, v14, 3        \n\t"  // N0-N31 in v16
            "vpack.vv     v18, v13, v15, 3        \n\t"

            // apply B int8 scales (-32 bias has been applyed)
            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vwadd.vx     v21, v8, x0             \n\t"  // int8 -> int16

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vwadd.vx     v23, v21, x0            \n\t"  // int8 -> int16

            // static_cast<int32_t>(qsum) * b_scale;
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vmacc.vv     v24, v16, v23           \n\t"
            "vmacc.vv     v25, v17, v23           \n\t"
            "vmacc.vv     v26, v18, v23           \n\t"
            "vmacc.vv     v27, v19, v23           \n\t"

            "addi         t3, t3, -1              \n\t"
            "bgtz         t3, K64_LPST%=          \n\t"
            "K64_LPND%=:                          \n\t"

            // ========== K256 superblock complete, apply scale factors ==========
            // Load A's 4 row scale factors (FP32)
            "flw          f0, (s2)                \n\t"
            "flw          f1, 4(s2)               \n\t"
            "flw          f2, 8(s2)               \n\t"
            "flw          f3, 12(s2)              \n\t"
            "add          s2, s2, %[A_STR]        \n\t"  // Advance to next superblock
            "add          t4, s7, %[B_STR]        \n\t"  // t4 = next B block address
            "addi         s3, s2, (4+32)*4        \n\t"

            // Load B FP16 global scale factors (32 cols)
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vle16.v      v8, (s6)                \n\t"

            // Update B pointers to next block
            "addi         s5, t4, 32*16           \n\t"
            "mv           s4, t4                  \n\t"
            "addi         s6, s5, 32*32           \n\t"
            "addi         s7, t4, 0               \n\t"

            // ========== Type conversion and final scaling ==========
            // FP16 → FP32
            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vfwcvt.f.f.v v9, v8                 \n\t"

            // INT32 → FP32
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vfcvt.f.x.v  v24, v24                \n\t"
            "vfcvt.f.x.v  v25, v25                \n\t"
            "vfcvt.f.x.v  v26, v26                \n\t"
            "vfcvt.f.x.v  v27, v27                \n\t"

            // Compute a_scale * b_scale (4 rows)
            "vfmul.vf     v12, v9, f0             \n\t"
            "vfmul.vf     v13, v9, f1             \n\t"
            "vfmul.vf     v14, v9, f2             \n\t"
            "vfmul.vf     v15, v9, f3             \n\t"

            // Final accumulation: result += qsum * a_scale * b_scale
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vfmacc.vv    v28, v12, v24           \n\t"
            "vfmacc.vv    v29, v13, v25           \n\t"
            "vfmacc.vv    v30, v14, v26           \n\t"
            "vfmacc.vv    v31, v15, v27           \n\t"

            // Prepare for next K superblock
            "addi         t2, t2, -1              \n\t"
            "vxor.vv      v24, v0, v0             \n\t"  // Clear K256 accumulator
            "vxor.vv      v25, v0, v0             \n\t"
            "vxor.vv      v26, v0, v0             \n\t"
            "vxor.vv      v27, v0, v0             \n\t"
            "li           t3, 4                   \n\t"
            "bgtz         t2, BLK_LPST%=          \n\t"

            "BLK_LPND%=:                          \n\t"

            // ========== Store results (4 rows × 32 cols) ==========
            "mv           t5, %[pC]               \n\t"
            "vsetvli      t0, %[NBLKS], e32, m1   \n\t"
            "vse32.v      v28, (%[pC])            \n\t"
            "add          t5, t5, %[LDC]          \n\t"
            "vse32.v      v29, (t5)               \n\t"
            "add          t5, t5, %[LDC]          \n\t"
            "vse32.v      v30, (t5)               \n\t"
            "add          t5, t5, %[LDC]          \n\t"
            "vse32.v      v31, (t5)               \n\t"
            "add          t5, t5, %[LDC]          \n\t"
            "FUNC_END%=:                          \n\t"

            :
            : [KBLKS] "r"(k_blks), [NBLKS] "r"(nb_real), [pA] "r"(quant_a_ptr), [pB] "r"(quant_b_blk_data),
              [pC] "r"(c_ptr), [B_STR] "r"(b_ncol_block_stride), [A_STR] "r"(a_nrow_block_stride), [LDC] "r"(ldc * 4)
            : "cc", "memory", "t0", "t2", "t3", "t4", "t5", "f0", "f1", "f2", "f3", "s2", "s3", "s4", "s5", "s6", "s7");
    }
}

void gemm_kernel_i8i4_m1(const uint8_t * quant_a_ptr,
                         const uint8_t * quant_b_data,
                         const uint8_t * quant_b_zp,
                         float *         c_ptr,
                         size_t          count_n,
                         size_t          k_blks) {
    constexpr size_t blk_len = 32;
    if (quant_b_zp == NULL) {
        for (size_t n = 0; n < count_n; n += 32) {
            size_t    nblks         = (count_n - n) > 32 ? 32 : count_n - n;
            uint8_t * QuantBDataPtr = (uint8_t *) quant_b_data +      //
                                      n * k_blks * blk_len / 2 +      // b data
                                      n * k_blks * sizeof(_Float16);  // scale
            float * CPtr = c_ptr + n;
            size_t  cnt  = k_blks;

            // A format Version_1 (FP32 SCALE FOR Normal VMADOTins of IME2)
            // A M1K32 int8    256bit
            // Ascale fp32 * 1  32bit
            // || scl*1(fp32) | Asum(int16) | blk0 || scl*1(fp32) | Asum(int16) | blk0 || ...
            // || Element                          || Element                          || ...
            // B format
            // B N8K32 int4    1024bit
            //   4VRF, N32K32, 4096bit
            // Bscale fp16 * N32 512bit;
            // || scl*32..(fp16) | blk0 blk1 ... blk31 || scl*32..(fp16) | blk0 blk1 ... blk31 || ...
            // || Element                              || Element                              || ...
#if 0
            //bias always be nullptr
            __asm__ volatile(

                // t3 = k/32
                "mv           t3, %[BCK]              \n\t"
                "mv           t4, %[NBLKS]            \n\t"
                "mv           s2, %[pA]               \n\t"  // s2 = pASCL
                "addi         s3, %[pA], 4+2          \n\t"  // s3 = pAData, (pA+AScl+ASum)
                "mv           s4, %[pB]               \n\t"  // s4 = pBSCL
                "addi         s5, %[pB], 32*2         \n\t"  // s5 = pBdata;
                "mv           s6, %[pC]               \n\t"

                "vsetvli      t0, x0, e32, m1         \n\t"
                "vxor.vv      v2, v0, v0              \n\t"  // clear acc

                // ordinary vmadot: vle*6 flw*1 vecIns*21 vmadot*8
                ".align 4                             \n\t"
                "_K_LPST%=:                           \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vl4r.v       v4, (s5)                \n\t"  // B Data 4VRF * 8Row * 32
                "addi         s5, s5, 128*4+64        \n\t"  // 1024bit

                "vsetvli      t0, x0, e8, mf2         \n\t"
                "vle8.v       v0, (s4)                \n\t"  // B Scale 4VRF*8Row*FP16 = 512bit
                "addi         s4, s4, 64+128*4        \n\t"

                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vle8.v       v3, (s3)                \n\t"  // A Data M1*K32*int8 = 256bit
                "addi         s3, s3, 32+6            \n\t"

                "flw          f0, (s2)                \n\t"  // A Scale fp32
                "lh           t2, 4(s2)               \n\t"  // A sum of int16
                "addi         s2, s2, 6+32            \n\t"

                "vsetvli      t0, zero, e8, m1        \n\t"
                "vsrl.vi      v24, v3, 4              \n\t"

                "vnpack4.vv   v8, v3, v3, 3           \n\t"  // lo4 of A
                "vnpack4.vv   v10, v24, v24, 3        \n\t"  // hi4 of A

                "vsetvli      t0, x0, e32, m1         \n\t"
                "vxor.vv      v16, v16, v16           \n\t"
                "vxor.vv      v18, v16, v16           \n\t"
                "vxor.vv      v20, v16, v16           \n\t"
                "vxor.vv      v22, v16, v16           \n\t"

                "vmadotsu     v16, v10, v4, i4        \n\t"  // M0 N0 - N7 INT32(256bit)
                "vmadotsu     v18, v10, v5, i4        \n\t"  // M0 N8 - N15
                "vmadotsu     v20, v10, v6, i4        \n\t"  // M0 N16 - N23
                "vmadotsu     v22, v10, v7, i4        \n\t"  // M0 N24 - N31

                "vsll.vi      v16, v16, 4             \n\t"
                "vsll.vi      v18, v18, 4             \n\t"
                "vsll.vi      v20, v20, 4             \n\t"
                "vsll.vi      v22, v22, 4             \n\t"

                "vmadotu      v16, v8, v4, i4         \n\t"
                "vmadotu      v18, v8, v5, i4         \n\t"
                "vmadotu      v20, v8, v6, i4         \n\t"
                "vmadotu      v22, v8, v7, i4         \n\t"

                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmv.v.i      v28, 8                  \n\t"
                "vpack.vv     v24, v16, v18, 2        \n\t"
                "vpack.vv     v26, v20, v22, 2        \n\t"
                "vpack.vv     v16, v24, v26, 3        \n\t"

                "vwmul.vx     v24, v28, t2            \n\t"
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vadd.vv      v16, v16, v24           \n\t"

                // b_scale fp16 -> fp32
                "vsetvli      t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v v24, v0                 \n\t"
                // mac result i32 -> fp32
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vfcvt.f.x.v  v26, v16                \n\t"
                // a_scale * b_scale;
                "vfmul.vf     v1, v24, f0             \n\t"
                // static_cast<float>(qsum) * a_scale * b_scale;
                "vfmacc.vv    v2, v1, v26             \n\t"

                "addi         t3, t3, -1              \n\t"
                "bgtz         t3, _K_LPST%=           \n\t"
                "_K_LPND%=:                           \n\t"

                //-----------------------------------------
                // STORE Equal 32N-------------------------
                "_ST32%=:                             \n\t"
                "vsetvli      t0, t4, e32, m1         \n\t"
                "vse32.v      v2, (s6)                \n\t"  // M0 [N0 : N32]; FP32(1024bit)

                "_FUNC_END%=:                         \n\t"

                :
                : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
                : "cc", "t0", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6");
#else
            __asm__ volatile(

                // t3 = k/32
                "mv           t3, %[BCK]              \n\t"
                "mv           t4, %[NBLKS]            \n\t"
                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmv.v.i      v0, 1                   \n\t"  // init the scale
                "mv           s2, %[pA]               \n\t"  // s2 = pASCL
                "addi         s3, %[pA], 4+2          \n\t"  // s3 = pAData, (pA+AScl+ASum)
                "mv           s4, %[pB]               \n\t"  // s4 = pBSCL
                "addi         s5, %[pB], 32*2         \n\t"  // s5 = pBdata;
                "mv           s6, %[pC]               \n\t"

                "vsll.vi      v1, v0, 4               \n\t"
                "vxor.vv      v2, v0, v0              \n\t"  // clear acc
                "vfcvt.f.x.v  v0, v0                  \n\t"
                "vfcvt.f.x.v  v1, v1                  \n\t"

                // vmadot hp: vle*7 flw*1 vecIns*14 vmadot*8
                ".align 4                             \n\t"
                "_K_LPST%=:                           \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vl4r.v       v4, (s5)                \n\t"  // B Data 4VRF * 8Row * 32
                "addi         s5, s5, 128*4+64        \n\t"  // 1024bit

                "vsetvli      t0, x0, e8, mf2         \n\t"
                "vle8.v       v30, (s4)               \n\t"  // B Scale 4VRF*8Row*FP16 = 512bit
                "addi         s4, s4, 64+128*4        \n\t"

                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vle8.v       v3, (s3)                \n\t"  // A Data M1*K32*int8 = 256bit
                "addi         s3, s3, 32+6            \n\t"

                "flw          f0, (s2)                \n\t"  // A Scale fp32
                "lh           t2, 4(s2)               \n\t"  // A sum of int16
                "addi         s2, s2, 6+32            \n\t"

                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmv.v.i      v28, 8                  \n\t"  // Bzp u8 -> u16
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vsrl.vi      v24, v3, 4              \n\t"

                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmul.vx      v26, v28, t2            \n\t"  // asum*zp i16*i16
                "vnpack4.vv   v8, v3, v3, 3           \n\t"  // lo4 of A
                "vnpack4.vv   v10, v24, v24, 3        \n\t"  // hi4 of A

                "vfcvt.f.x.v  v16, v26                \n\t"  // zp i16 -> fp16
                "vadd.vi      v18, v16, 0             \n\t"
                "vadd.vi      v20, v16, 0             \n\t"
                "vadd.vi      v22, v16, 0             \n\t"

                "vmadotsu.hp  v16, v10, v4, v1, 0, i4 \n\t"  // high 4
                "vmadotsu.hp  v18, v10, v5, v1, 0, i4 \n\t"
                "vmadotsu.hp  v20, v10, v6, v1, 0, i4 \n\t"
                "vmadotsu.hp  v22, v10, v7, v1, 0, i4 \n\t"
                "vmadotu.hp   v16, v8, v4, v0, 0, i4  \n\t"  // low 4
                "vmadotu.hp   v18, v8, v5, v0, 0, i4  \n\t"
                "vmadotu.hp   v20, v8, v6, v0, 0, i4  \n\t"
                "vmadotu.hp   v22, v8, v7, v0, 0, i4  \n\t"

                "vpack.vv     v24, v16, v18, 1        \n\t"
                "vpack.vv     v26, v20, v22, 1        \n\t"
                "vpack.vv     v16, v24, v26, 2        \n\t"

                "vsetvli      t0, x0, e16, mf2        \n\t"
                // mac result * b_scale; f16*f16->f32
                "vfwmul.vv     v31, v30, v16          \n\t"

                "vsetvli      t0, x0, e32, m1         \n\t"
                // static_cast<float>(qsum * b_scale) * a_scale;
                "vfmacc.vf    v2, f0, v31             \n\t"

                "addi         t3, t3, -1              \n\t"
                "bgtz         t3, _K_LPST%=           \n\t"
                "_K_LPND%=:                           \n\t"

                //-----------------------------------------
                // STORE Equal 32N-------------------------
                "_ST32%=:                             \n\t"
                "vsetvli      t0, t4, e32, m1         \n\t"
                "vse32.v      v2, (s6)                \n\t"  // M0 [N0 : N32]; FP32(1024bit)

                "_FUNC_END%=:                         \n\t"

                :
                : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
                : "cc", "t0", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6");

#endif
        }
    } else {
        for (size_t n = 0; n < count_n; n += 32) {
            size_t    nblks         = (count_n - n) > 32 ? 32 : count_n - n;
            uint8_t * QuantBDataPtr = (uint8_t *) quant_b_data +      //
                                      n * k_blks * blk_len / 2 +      // b data
                                      n * k_blks * sizeof(uint8_t) +  // b zp
                                      n * k_blks * sizeof(_Float16);  // scale
            float * CPtr = c_ptr + n;
            size_t  cnt  = k_blks;

            // A format Version_1 (FP32 SCALE FOR Normal VMADOTins of IME2)
            // A M1K32 int8    256bit
            // Ascale fp32 * 1  32bit
            // || scl*1(fp32) | Asum(int16) | blk0 || scl*1(fp32) | Asum(int16) | blk0 || ...
            // || Element                          || Element                          || ...
            // B format
            // B N8K32 int4    1024bit
            //   4VRF, N32K32, 4096bit
            // Bscale fp16 * N32 512bit;
            // Bzp uint8_t * N32 256bit;
            // || scl*32..(fp16) | zp*32(uint8) | blk0 blk1 ... blk31 || scl*32..(fp16)  ...
            // || Element                                             || Element         ...

            //bias always be nullptr
#if 0
            __asm__ volatile(

                // t3 = k/32
                "mv           t3, %[BCK]              \n\t"
                "mv           t4, %[NBLKS]            \n\t"
                "mv           s2, %[pA]               \n\t"  // s2 = pASCL
                "addi         s3, %[pA], 4+2          \n\t"  // s3 = pAData, (pA+AScl+ASum)
                "mv           s4, %[pB]               \n\t"  // s4 = pBSCL
                "addi         s5, %[pB], 32*3         \n\t"  // s5 = pBdata, (pB+BScl+Bzp)
                "mv           s6, %[pC]               \n\t"

                "vsetvli      t0, x0, e32, m1         \n\t"
                "vxor.vv      v2, v0, v0              \n\t"  // clear acc

                // ordinary vmadot: vle*6 flw*1 vecIns*21 vmadot*8
                ".align 4                             \n\t"
                "_K_LPST%=:                           \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vl4r.v       v4, (s5)                \n\t"  // B Data 4VRF * 8Row * 32
                "addi         s5, s5, 128*4+96        \n\t"  // 1024bit

                "vsetvli      t0, x0, e8, mf2         \n\t"
                "vle8.v       v0, (s4)                \n\t"  // B Scale 4VRF*8Row*FP16 = 512bit
                "addi         s4, s4, 64              \n\t"

                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vle8.v       v3, (s3)                \n\t"  // A Data M1*K32*int8 = 256bit
                "addi         s3, s3, 32+6            \n\t"

                "flw          f0, (s2)                \n\t"  // A Scale fp32
                "lh           t2, 4(s2)               \n\t"  // A sum of int16
                "addi         s2, s2, 6+32            \n\t"

                "vsetvli      t0, zero, e8, m1        \n\t"
                "vsrl.vi      v24, v3, 4              \n\t"

                "vnpack4.vv   v8, v3, v3, 3           \n\t"  // lo4 of A
                "vnpack4.vv   v10, v24, v24, 3        \n\t"  // hi4 of A

                "vsetvli      t0, x0, e32, m1         \n\t"
                "vxor.vv      v16, v16, v16           \n\t"
                "vxor.vv      v18, v16, v16           \n\t"
                "vxor.vv      v20, v16, v16           \n\t"
                "vxor.vv      v22, v16, v16           \n\t"

                "vmadotsu     v16, v10, v4, i4        \n\t"  // M0 N0 - N7 INT32(256bit)
                "vmadotsu     v18, v10, v5, i4        \n\t"  // M0 N8 - N15
                "vmadotsu     v20, v10, v6, i4        \n\t"  // M0 N16 - N23
                "vmadotsu     v22, v10, v7, i4        \n\t"  // M0 N24 - N31

                "vsll.vi      v16, v16, 4             \n\t"
                "vsll.vi      v18, v18, 4             \n\t"
                "vsll.vi      v20, v20, 4             \n\t"
                "vsll.vi      v22, v22, 4             \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vle8.v       v1, (s4)                \n\t"  // Bzp
                "addi         s4, s4, 32+128*4        \n\t"

                "vmadotu      v16, v8, v4, i4         \n\t"
                "vmadotu      v18, v8, v5, i4         \n\t"
                "vmadotu      v20, v8, v6, i4         \n\t"
                "vmadotu      v22, v8, v7, i4         \n\t"

                "vwaddu.vx    v28, v1, x0             \n\t"  // uint8 -> uint16
                "vpack.vv     v24, v16, v18, 2        \n\t"
                "vpack.vv     v26, v20, v22, 2        \n\t"
                "vpack.vv     v16, v24, v26, 3        \n\t"

                "vsetvli      t0, x0, e16, m1         \n\t"
                "vwmul.vx     v24, v28, t2            \n\t"
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vadd.vv      v16, v16, v24           \n\t"

                // b_scale fp16 -> fp32
                "vsetvli      t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v v24, v0                 \n\t"
                // mac result i32 -> fp32
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vfcvt.f.x.v  v26, v16                \n\t"
                // a_scale * b_scale;
                "vfmul.vf     v1, v24, f0             \n\t"
                // static_cast<float>(qsum) * a_scale * b_scale;
                "vfmacc.vv    v2, v1, v26             \n\t"

                "addi         t3, t3, -1              \n\t"
                "bgtz         t3, _K_LPST%=           \n\t"
                "_K_LPND%=:                           \n\t"

                //-----------------------------------------
                // STORE Equal 32N-------------------------
                "_ST32%=:                             \n\t"
                "vsetvli      t0, t4, e32, m1         \n\t"
                "vse32.v      v2, (s6)                \n\t"  // M0 [N0 : N32]; FP32(1024bit)

                "_FUNC_END%=:                         \n\t"

                :
                : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
                : "cc", "t0", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6");
#else
            __asm__ volatile(

                // t3 = k/32
                "mv           t3, %[BCK]              \n\t"
                "mv           t4, %[NBLKS]            \n\t"
                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmv.v.i      v0, 1                   \n\t"  // init the scale
                "mv           s2, %[pA]               \n\t"  // s2 = pASCL
                "addi         s3, %[pA], 4+2          \n\t"  // s3 = pAData, (pA+AScl+ASum)
                "mv           s4, %[pB]               \n\t"  // s4 = pBSCL
                "addi         s5, %[pB], 32*3         \n\t"  // s5 = pBdata, (pB+BScl+Bzp)
                "mv           s6, %[pC]               \n\t"

                "vsll.vi      v1, v0, 4               \n\t"
                "vxor.vv      v2, v0, v0              \n\t"  // clear acc
                "vfcvt.f.x.v  v0, v0                  \n\t"
                "vfcvt.f.x.v  v1, v1                  \n\t"

                // vmadot hp: vle*6 flw*1 vecIns*14 vmadot*8
                ".align 4                             \n\t"
                "_K_LPST%=:                           \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vl4r.v       v4, (s5)                \n\t"  // B Data 4VRF * 8Row * 32
                "addi         s5, s5, 128*4+96        \n\t"  // 1024bit

                "vsetvli      t0, x0, e8, mf2         \n\t"
                "vle8.v       v30, (s4)               \n\t"  // B Scale 4VRF*8Row*FP16 = 512bit
                "addi         s4, s4, 64              \n\t"

                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vle8.v       v31, (s4)               \n\t"  // B zp 32Row*uint8 = 256bit
                "addi         s4, s4, 32+128*4        \n\t"

                "vle8.v       v3, (s3)                \n\t"  // A Data M1*K32*int8 = 256bit
                "addi         s3, s3, 32+6            \n\t"

                "flw          f0, (s2)                \n\t"  // A Scale fp32
                "lh           t2, 4(s2)               \n\t"  // A sum of int16
                "addi         s2, s2, 6+32            \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vsrl.vi      v24, v3, 4              \n\t"

                "vsetvli      t0, x0, e16, m1         \n\t"
                "vnpack4.vv   v8, v3, v3, 3           \n\t"  // lo4 of A
                "vnpack4.vv   v10, v24, v24, 3        \n\t"  // hi4 of A

                "vxor.vv      v16, v16, v16           \n\t"
                "vxor.vv      v18, v16, v16           \n\t"
                "vxor.vv      v20, v16, v16           \n\t"
                "vxor.vv      v22, v16, v16           \n\t"

                "vmadotsu.hp  v16, v10, v4, v1, 0, i4 \n\t"  // high 4
                "vmadotsu.hp  v18, v10, v5, v1, 0, i4 \n\t"
                "vmadotsu.hp  v20, v10, v6, v1, 0, i4 \n\t"
                "vmadotsu.hp  v22, v10, v7, v1, 0, i4 \n\t"
                "vmadotu.hp   v16, v8, v4, v0, 0, i4  \n\t"  // low 4
                "vmadotu.hp   v18, v8, v5, v0, 0, i4  \n\t"
                "vmadotu.hp   v20, v8, v6, v0, 0, i4  \n\t"
                "vmadotu.hp   v22, v8, v7, v0, 0, i4  \n\t"

                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vwaddu.vx    v28, v31, x0            \n\t"  // Bzp u8 -> u16

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vpack.vv     v24, v16, v18, 1        \n\t"
                "vpack.vv     v26, v20, v22, 1        \n\t"
                "vpack.vv     v16, v24, v26, 2        \n\t"

                "vsetvli      t0, x0, e16, mf2        \n\t"
                "vmul.vx      v26, v28, t2            \n\t"  // asum*zp i16*i16
                "vfwcvt.f.f.v v22, v30                \n\t"  // b_scale fp16 -> fp32
                "vfcvt.f.x.v  v18, v26                \n\t"  // zp i16 -> fp16
                "vsetvli      t0, x0, e16, m1         \n\t"
                "vfwadd.vv    v20, v18, v16           \n\t"

                "vsetvli      t0, x0, e32, m1         \n\t"
                // mac result * b_scale; f32*f32->f32
                "vfmul.vv     v31, v22, v20           \n\t"

                "vsetvli      t0, x0, e32, m1         \n\t"
                // static_cast<float>(qsum * b_scale) * a_scale;
                "vfmacc.vf    v2, f0, v31             \n\t"

                "addi         t3, t3, -1              \n\t"
                "bgtz         t3, _K_LPST%=           \n\t"
                "_K_LPND%=:                           \n\t"

                //-----------------------------------------
                // STORE Equal 32N-------------------------
                "_ST32%=:                             \n\t"
                "vsetvli      t0, t4, e32, m1         \n\t"
                "vse32.v      v2, (s6)                \n\t"  // M0 [N0 : N32]; FP32(1024bit)

                "_FUNC_END%=:                         \n\t"

                :
                : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
                : "cc", "t0", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6");
#endif
        }
    }
}

// A stores (dA, -sum(qA), qA); B has a uint8 zero point per row and K32 block.
// Compute dot(qA,qB) - zpB*sum(qA) in INT32 before applying FP32 scales.
template <bool fixed_8, bool expanded_a = false>
static void gemm_kernel_i8i4_m1_q4(const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           float *         c_ptr,
                           size_t          count_n,
                           size_t          k_blks,
                           const uint8_t * expanded = nullptr) {
    using block_type = ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>;
    constexpr size_t a_sum_off     = sizeof(float);
    constexpr size_t a_data_off    = a_sum_off + sizeof(int16_t);
    constexpr size_t a_block_bytes = a_data_off + 32 * sizeof(int8_t);
    for (size_t n = 0; n < count_n; n += 32) {
        const size_t nblks = std::min<size_t>(count_n - n, 32);
        const uint8_t * b = quant_b_data + (n / 32) * k_blks * sizeof(block_type);
        float * c = c_ptr + n;
        // clang-format off
        __asm__ volatile(
            "mv t3, %[BCK]\n\t"
            "mv t4, %[NBLKS]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "mv s2, %[pA]\n\t"
            ".if %[expanded_a]\n\t"
            "mv s3, %[pExpanded]\n\t"
            ".else\n\t"
            "addi s3, %[pA], %[a_data_off]\n\t"
            ".endif\n\t"
            "mv s5, %[pB]\n\t"
            "mv s6, %[pC]\n\t"
            "vxor.vv v2, v0, v0\n\t"
            ".align 4\n\t"
            "Q4_AFFINE_GEMV_K%=:\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl4r.v v4, (s5)\n\t"
            ".if %[expanded_a]\n\t"
            "vl4r.v v8, (s3)\n\t"
            "addi s3, s3, 512\n\t"
            ".else\n\t"
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v3, (s3)\n\t"
            "addi s3, s3, %[a_block_bytes]\n\t"
            ".endif\n\t"
            "flw f0, (s2)\n\t"
            "lh t2, %[a_sum_off](s2)\n\t"
            "addi s2, s2, %[a_block_bytes]\n\t"
            ".if !%[expanded_a]\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v24, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v24, v24, 3\n\t"
            ".endif\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v10, v4, i4\n\t"
            "vmadotsu v18, v10, v5, i4\n\t"
            "vmadotsu v20, v10, v6, i4\n\t"
            "vmadotsu v22, v10, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v8, v4, i4\n\t"
            "vmadotu v18, v8, v5, i4\n\t"
            "vmadotu v20, v8, v6, i4\n\t"
            "vmadotu v22, v8, v7, i4\n\t"
            "vsetvli t0, x0, e16, m1\n\t"
            "vpack.vv v24, v16, v18, 2\n\t"
            "vpack.vv v26, v20, v22, 2\n\t"
            "vpack.vv v16, v24, v26, 3\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            ".if %[fixed_8]\n\t"
            "vmv.v.i v26, 8\n\t"
            ".else\n\t"
            "addi s4, s5, 512\n\t"
            "vle8.v v28, (s4)\n\t"
            "vzext.vf2 v26, v28\n\t"
            ".endif\n\t"
            "vwmacc.vx v16, t2, v26\n\t"
            "addi s4, s5, %[b_scale_off]\n\t"
            "vle16.v v30, (s4)\n\t"
            "vfwcvt.f.f.v v22, v30\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfcvt.f.x.v v20, v16\n\t"
            "vfmul.vv v20, v20, v22\n\t"
            "vfmacc.vf v2, f0, v20\n\t"
            "addi s5, s5, %[block_bytes]\n\t"
            "addi t3, t3, -1\n\t"
            "bgtz t3, Q4_AFFINE_GEMV_K%=\n\t"
            "vsetvli t0, t4, e32, m1\n\t"
            "vse32.v v2, (s6)\n\t"
            :
            : [BCK] "r"(k_blks), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(b), [pC] "r"(c),
              [expanded_a] "i"(expanded_a), [pExpanded] "r"(expanded),
              [block_bytes] "i"(sizeof(block_type)), [fixed_8] "i"(fixed_8),
              [b_scale_off] "i"(offsetof(block_type, scale)), [a_sum_off] "i"(a_sum_off),
              [a_data_off] "i"(a_data_off), [a_block_bytes] "i"(a_block_bytes)
            : "cc", "memory", "t0", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6");
        // clang-format on
    }
}

void gemm_kernel_i8i4_m1_q41(const uint8_t * a, const uint8_t * b, float * c, size_t n, size_t k) {
    gemm_kernel_i8i4_m1_q4<false>(a, b, c, n, k);
}

void gemm_kernel_i8i4_m1_q40(const uint8_t * a, const uint8_t * b, float * c, size_t n, size_t k) {
    gemm_kernel_i8i4_m1_q4<true>(a, b, c, n, k);
}

void expand_q8_gemv_a(const uint8_t * a, uint8_t * expanded, size_t k_blks) {
    for (size_t k = 0; k < k_blks; ++k) {
        const uint8_t * q = a + k * 38 + 6;
        uint8_t * out = expanded + k * 512;
        __asm__ volatile(
            "vsetvli t0, x0, e8, mf4\n\t"
            "vle8.v v3, (%[q])\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vsrl.vi v24, v3, 4\n\t"
            "vnpack4.vv v8, v3, v3, 3\n\t"
            "vnpack4.vv v10, v24, v24, 3\n\t"
            "vs4r.v v8, (%[out])\n\t"
            : : [q] "r"(q), [out] "r"(out) : "t0", "memory");
    }
}

void gemm_kernel_i8i4_m1_q40_expanded(const uint8_t * a, const uint8_t * b, float * c,
                                    size_t n, size_t k, const uint8_t * expanded) {
    gemm_kernel_i8i4_m1_q4<true, true>(a, b, c, n, k, expanded);
}

void gemm_kernel_i8i4_m1_q41_expanded(const uint8_t * a, const uint8_t * b, float * c,
                                    size_t n, size_t k, const uint8_t * expanded) {
    gemm_kernel_i8i4_m1_q4<false, true>(a, b, c, n, k, expanded);
}

// Interleave existing GEMV blocks rather than quantizing a second time. Each
// K32 block is [4 x f32 scale][4 x i16 negative sum][4 x 32 i8].
void pack_q8_rows_m4(const uint8_t * quant_a_rows,
                     size_t          quant_row_stride,
                     size_t          count_m,
                     size_t          k_blks,
                     uint8_t *       quant_a_m4) {
    GGML_ASSERT(count_m >= 1 && count_m <= 4);
    constexpr size_t row_block_bytes = sizeof(float) + sizeof(int16_t) + 32;
    constexpr size_t tile_block_bytes = 4 * row_block_bytes;
    for (size_t kb = 0; kb < k_blks; ++kb) {
        auto * dst = quant_a_m4 + kb * tile_block_bytes;
        // Zero scales, sums and values in all padded rows.
        memset(dst, 0, tile_block_bytes);
        for (size_t row = 0; row < count_m; ++row) {
            const auto * src = quant_a_rows + row * quant_row_stride + kb * row_block_bytes;
            memcpy(dst + row * sizeof(float), src, sizeof(float));
            memcpy(dst + 4 * sizeof(float) + row * sizeof(int16_t), src + sizeof(float), sizeof(int16_t));
            memcpy(dst + 4 * (sizeof(float) + sizeof(int16_t)) + row * 32,
                   src + sizeof(float) + sizeof(int16_t), 32);
        }
    }
}

// Four A rows share each B load and IME2 dot. Match M1 by applying the
// fixed or per-column zero point before scaling and accumulating in FP32.
template <bool fixed_8>
static void gemm_kernel_i8i4_m4_q4(const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           float *         c_ptr,
                           size_t          count_m,
                           size_t          count_n,
                           size_t          k_blks,
                           size_t          ldc) {
    using block_type = ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>;
    GGML_ASSERT(count_m >= 1 && count_m <= 4);
    GGML_ASSERT(k_blks > 0);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const auto * b = quant_b_data + (ni / 32) * k_blks * sizeof(block_type);
        auto * c = c_ptr + ni;
        const size_t nb_real = std::min<size_t>(32, count_n - ni);
        // The payload nibble order is identical to the legacy integer M4 B
        // layout: adjacent K values, with each group of eight N rows contiguous.
        // clang-format off
        __asm__ volatile(
            "mv s1, %[BK]\n\t"
            "mv s2, %[A]\n\t"
            "mv s5, %[B]\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v28, v28, v28\n\t"
            "vxor.vv v29, v29, v29\n\t"
            "vxor.vv v30, v30, v30\n\t"
            "vxor.vv v31, v31, v31\n\t"
            ".align 4\n\t"
            "Q40_M4_K%=:\n\t"
            "flw fa0, 0(s2)\n\t"
            "flw fa1, 4(s2)\n\t"
            "flw fa2, 8(s2)\n\t"
            "flw fa3, 12(s2)\n\t"
            "lh t1, 16(s2)\n\t"
            "lh t2, 18(s2)\n\t"
            "lh t3, 20(s2)\n\t"
            "lh t4, 22(s2)\n\t"
            "addi s3, s2, 24\n\t"
            "addi s2, s2, 152\n\t"
            "vsetvli t0, x0, e8, m1\n\t"
            "vl1r.v v0, (s3)\n\t"
            "vl4r.v v4, (s5)\n\t"
            "vsrl.vi v1, v0, 4\n\t"
            "vnpack4.vv v12, v0, v1, 3\n\t"
            "vupack.vv v2, v12, v12, 2\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vxor.vv v16, v16, v16\n\t"
            "vxor.vv v18, v18, v18\n\t"
            "vxor.vv v20, v20, v20\n\t"
            "vxor.vv v22, v22, v22\n\t"
            "vmadotsu v16, v3, v4, i4\n\t"
            "vmadotsu v18, v3, v5, i4\n\t"
            "vmadotsu v20, v3, v6, i4\n\t"
            "vmadotsu v22, v3, v7, i4\n\t"
            "vsll.vi v16, v16, 4\n\t"
            "vsll.vi v18, v18, 4\n\t"
            "vsll.vi v20, v20, 4\n\t"
            "vsll.vi v22, v22, 4\n\t"
            "vmadotu v16, v2, v4, i4\n\t"
            "vmadotu v18, v2, v5, i4\n\t"
            "vmadotu v20, v2, v6, i4\n\t"
            "vmadotu v22, v2, v7, i4\n\t"
            "vpack.vv v0, v16, v18, 2\n\t"
            "vpack.vv v2, v20, v22, 2\n\t"
            "vpack.vv v16, v0, v2, 3\n\t"
            "vpack.vv v18, v1, v3, 3\n\t"
            "vsetvli t0, x0, e16, mf2\n\t"
            ".if %[fixed_8]\n\t"
            "vmv.v.i v26, 8\n\t"
            ".else\n\t"
            "addi s4, s5, %[zp_off]\n\t"
            "vle8.v v12, (s4)\n\t"
            "vzext.vf2 v26, v12\n\t"
            ".endif\n\t"
            "vwmacc.vx v16, t1, v26\n\t"
            "vwmacc.vx v17, t2, v26\n\t"
            "vwmacc.vx v18, t3, v26\n\t"
            "vwmacc.vx v19, t4, v26\n\t"
            "addi s4, s5, %[scale_off]\n\t"
            "vle16.v v12, (s4)\n\t"
            "vfwcvt.f.f.v v14, v12\n\t"
            "vsetvli t0, x0, e32, m1\n\t"
            "vfcvt.f.x.v v16, v16\n\t"
            "vfcvt.f.x.v v17, v17\n\t"
            "vfcvt.f.x.v v18, v18\n\t"
            "vfcvt.f.x.v v19, v19\n\t"
            "vfmul.vv v16, v16, v14\n\t"
            "vfmul.vv v17, v17, v14\n\t"
            "vfmul.vv v18, v18, v14\n\t"
            "vfmul.vv v19, v19, v14\n\t"
            "vfmacc.vf v28, fa0, v16\n\t"
            "vfmacc.vf v29, fa1, v17\n\t"
            "vfmacc.vf v30, fa2, v18\n\t"
            "vfmacc.vf v31, fa3, v19\n\t"
            "addi s5, s5, %[block_bytes]\n\t"
            "addi s1, s1, -1\n\t"
            "bgtz s1, Q40_M4_K%=\n\t"
            "mv s6, %[C]\n\t"
            "mv t5, %[M]\n\t"
            "vsetvli t0, %[N], e32, m1\n\t"
            "vse32.v v28, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q40_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v29, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q40_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v30, (s6)\n\t"
            "addi t5, t5, -1\n\t"
            "beqz t5, Q40_M4_END%=\n\t"
            "add s6, s6, %[LDC]\n\t"
            "vse32.v v31, (s6)\n\t"
            "Q40_M4_END%=:\n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b), [C] "r"(c), [BK] "r"(k_blks),
              [M] "r"(count_m), [N] "r"(nb_real), [LDC] "r"(ldc * sizeof(float)),
              [fixed_8] "i"(fixed_8), [zp_off] "i"(offsetof(block_type, zp)),
              [scale_off] "i"(offsetof(block_type, scale)), [block_bytes] "i"(sizeof(block_type))
            : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "s1", "s2", "s3", "s4", "s5", "s6",
              "fa0", "fa1", "fa2", "fa3",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
              "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        // clang-format on
    }
}

void gemm_kernel_i8i4_m4_q40(const uint8_t * a, const uint8_t * b, float * c,
                             size_t m, size_t n, size_t k, size_t ldc) {
    gemm_kernel_i8i4_m4_q4<true>(a, b, c, m, n, k, ldc);
}

void gemm_kernel_i8i4_m4_q41(const uint8_t * a, const uint8_t * b, float * c,
                             size_t m, size_t n, size_t k, size_t ldc) {
    gemm_kernel_i8i4_m4_q4<false>(a, b, c, m, n, k, ldc);
}

void gemm_kernel_i8i4_m4(const uint8_t * quant_a_ptr,
                         const uint8_t * quant_b_data,
                         const uint8_t * quant_b_zp,
                         float *         c_ptr,
                         size_t          count_n,
                         size_t          k_blks,
                         size_t          ldc) {
    int64_t b_data_stride =
        k_blks * (sizeof(ggml_fp16_t) + 16 * sizeof(int8_t) + (quant_b_zp != NULL ? sizeof(int8_t) : 0));
    if (quant_b_zp == NULL) {
        for (size_t ni = 0; ni < count_n; ni += 32) {
            uint8_t * b_data = (uint8_t *) quant_b_data + ni * b_data_stride;
            int8_t *  a_data = (int8_t *) quant_a_ptr;
            float *   dst_c  = c_ptr + ni;
#if 0
            asm volatile(
                "li             t1,  8              \n\t"
                "vsetvli        t0, x0, e32, m1     \n\t"
                "vxor.vv        v28, v28, v28       \n\t"
                "vxor.vv        v29, v29, v29       \n\t"
                "vxor.vv        v30, v30, v30       \n\t"
                "vxor.vv        v31, v31, v31       \n\t"
                "mv             t4, %[BK]           \n\t"

                ".align 4                           \n\t"
                "BLK_LOOP%=:                        \n\t"
                // load scale A
                "flw            fa0, (%[A])         \n\t"
                "flw            fa1, 4(%[A])        \n\t"
                "flw            fa2, 8(%[A])        \n\t"
                "flw            fa3, 12(%[A])       \n\t"
                "addi           %[A], %[A], 16      \n\t"

                // load scale B
                "vsetvli        t0, x0, e16, mf2    \n\t"
                "vle16.v        v12, (%[B])         \n\t"
                "addi           %[B], %[B], 64      \n\t"
                "vfwcvt.f.f.v   v14, v12            \n\t"

                "vsetivli       t0, 4, e16, mf2     \n\t"
                "vle16.v        v8, (%[A])          \n\t"  // asum
                "addi           %[A], %[A], 8       \n\t"
                "vwmul.vx       v10, v8, t1         \n\t"  // 8*asum

                "vsetvli        t0, x0, e8, m1      \n\t"
                "vl1r.v         v0, (%[A])          \n\t"
                "addi           %[A], %[A], 128     \n\t"  // 4*32@i8
                "vl4r.v         v4, (%[B])          \n\t"  // 32*32@i4
                "addi           %[B], %[B], 512     \n\t"
                "vsrl.vi        v1, v0, 4           \n\t"
                "vnpack4.vv     v12, v0, v1, 3      \n\t"  // A low  u4
                "vupack.vv      v2, v12, v12, 2     \n\t"

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e32, m1     \n\t"
                "vxor.vv        v16, v16, v16       \n\t"
                "vxor.vv        v18, v16, v16       \n\t"
                "vxor.vv        v20, v16, v16       \n\t"
                "vxor.vv        v22, v16, v16       \n\t"

                // i4 * i4 vmadot
                "vsetvli        t0, x0, e32, m1     \n\t"
                "vmadotsu       v16, v3, v4, i4     \n\t"   // high 4
                "vmadotsu       v18, v3, v5, i4     \n\t"
                "vmadotsu       v20, v3, v6, i4     \n\t"
                "vmadotsu       v22, v3, v7, i4     \n\t"
                "vsll.vi        v16, v16, 4         \n\t"
                "vsll.vi        v18, v18, 4         \n\t"
                "vsll.vi        v20, v20, 4         \n\t"
                "vsll.vi        v22, v22, 4         \n\t"
                "vmadotu        v16, v2, v4, i4     \n\t"   // low 4
                "vmadotu        v18, v2, v5, i4     \n\t"
                "vmadotu        v20, v2, v6, i4     \n\t"
                "vmadotu        v22, v2, v7, i4     \n\t"

                "vpack.vv       v0, v16, v18, 2     \n\t"
                "vpack.vv       v2, v20, v22, 2     \n\t"
                "vpack.vv       v16, v0, v2, 3      \n\t"
                "vpack.vv       v18, v1, v3, 3      \n\t"

                "vrgather.vi    v0, v10, 0          \n\t"
                "vrgather.vi    v1, v10, 1          \n\t"
                "vrgather.vi    v2, v10, 2          \n\t"
                "vrgather.vi    v3, v10, 3          \n\t"

                "vadd.vv        v16, v16, v0        \n\t"
                "vadd.vv        v17, v17, v1        \n\t"
                "vadd.vv        v18, v18, v2        \n\t"
                "vadd.vv        v19, v19, v3        \n\t"

                "vfcvt.f.x.v    v16, v16            \n\t"
                "vfcvt.f.x.v    v17, v17            \n\t"
                "vfcvt.f.x.v    v18, v18            \n\t"
                "vfcvt.f.x.v    v19, v19            \n\t"

                // mul scale
                "vfmul.vv       v16, v16, v14       \n\t"
                "vfmul.vv       v17, v17, v14       \n\t"
                "vfmul.vv       v18, v18, v14       \n\t"
                "vfmul.vv       v19, v19, v14       \n\t"

                "addi           t4, t4, -1          \n\t"
                "vfmacc.vf      v28, fa0, v16       \n\t"
                "vfmacc.vf      v29, fa1, v17       \n\t"
                "vfmacc.vf      v30, fa2, v18       \n\t"
                "vfmacc.vf      v31, fa3, v19       \n\t"

                "bgtz           t4, BLK_LOOP%=      \n\t"

                // save
                "vsetvli        t0, x0, e32, m1     \n\t"
                "add            t2, %[LDC], %[DST]  \n\t"
                "vse32.v        v28, (%[DST])       \n\t"
                "add            t3, %[LDC], t2      \n\t"
                "vse32.v        v29, (t2)           \n\t"
                "add            t2, %[LDC], t3      \n\t"
                "vse32.v        v30, (t3)           \n\t"
                "vse32.v        v31, (t2)           \n\t"
                : [A] "+r"(a_data), [B] "+r"(b_data)
                : [DST] "r"(dst_c), [LDC] "r"(ldc*4), [BK] "r"(k_blks)
                : "t0", "t1", "t2", "t3", "t4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                  "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3");
#else
            asm volatile(
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vxor.vv        v28, v28, v28           \n\t"
                "vxor.vv        v29, v29, v29           \n\t"
                "vxor.vv        v30, v30, v30           \n\t"
                "vxor.vv        v31, v31, v31           \n\t"
                "vmv.v.i        v0, 1                   \n\t"  // init the scale
                "vsll.vi        v1, v0, 4               \n\t"
                "vfcvt.f.x.v    v0, v0                  \n\t"
                "vfcvt.f.x.v    v1, v1                  \n\t"
                "mv             t4, %[BK]               \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // load scale A
                "flw            fa0, (%[A])             \n\t"
                "flw            fa1, 4(%[A])            \n\t"
                "flw            fa2, 8(%[A])            \n\t"
                "flw            fa3, 12(%[A])           \n\t"
                "addi           %[A], %[A], 16          \n\t"

                // load scale B
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vle16.v        v12, (%[B])             \n\t"
                "addi           %[B], %[B], 64          \n\t"
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vpack.vv       v14, v12, v12, 3        \n\t"

                "vsetivli       t0, 4, e16, mf2         \n\t"
                "vle16.v        v8, (%[A])              \n\t"  // asum
                "addi           %[A], %[A], 8           \n\t"
                "vsll.vi        v8, v8, 3               \n\t"  // asum * 8
                "vfcvt.f.x.v    v9, v8                  \n\t"
                "vsetvli        t0, x0, e64, m1         \n\t"
                "vrgather.vi    v10, v9, 0              \n\t"

                "vsetvli        t0, x0, e8, m1          \n\t"
                "vl1r.v         v16, (%[A])             \n\t"
                "addi           %[A], %[A], 128         \n\t"  // 4*32@i8
                "vl4r.v         v4, (%[B])              \n\t"  // 32*32@i4
                "addi           %[B], %[B], 512         \n\t"
                "vsrl.vi        v17, v16, 4             \n\t"
                "vnpack4.vv     v12, v16, v17, 3        \n\t"  // A low  u4
                "vupack.vv      v2, v12, v12, 2         \n\t"

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vpack.vv       v16, v10, v10,0         \n\t"
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vpack.vv       v20, v16, v16,0         \n\t"
                "vsetvli        t0, x0, e64, m1         \n\t"
                "vpack.vv       v18, v20, v20, 0        \n\t"
                "vor.vv         v20, v18, v18           \n\t"
                "vor.vv         v21, v18, v18           \n\t"

                // i4 * i4 vmadot
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vmadotsu.hp    v18, v3, v4, v1, 0, i4  \n\t"  // high 4
                "vmadotsu.hp    v19, v3, v5, v1, 0, i4  \n\t"
                "vmadotsu.hp    v20, v3, v6, v1, 0, i4  \n\t"
                "vmadotsu.hp    v21, v3, v7, v1, 0, i4  \n\t"
                "vmadotu.hp     v18, v2, v4, v0, 0, i4  \n\t"  // low 4
                "vmadotu.hp     v19, v2, v5, v0, 0, i4  \n\t"
                "vmadotu.hp     v20, v2, v6, v0, 0, i4  \n\t"
                "vmadotu.hp     v21, v2, v7, v0, 0, i4  \n\t"

                "vpack.vv       v8, v18, v19, 1         \n\t"
                "vpack.vv       v12, v20, v21, 1        \n\t"
                "vpack.vv       v20, v8, v12, 2         \n\t"

                "vfwmul.vv      v16, v20, v14           \n\t"
                "vfwmul.vv      v18, v21, v14           \n\t"

                "vsetvli        t0, x0, e32, m1         \n\t"

                "addi           t4, t4, -1              \n\t"
                "vfmacc.vf      v28, fa0, v16           \n\t"
                "vfmacc.vf      v29, fa1, v17           \n\t"
                "vfmacc.vf      v30, fa2, v18           \n\t"
                "vfmacc.vf      v31, fa3, v19           \n\t"

                "bgtz           t4, BLK_LOOP%=          \n\t"

                // save
                "vsetvli        t0, x0, e32, m1         \n\t"
                "add            t2, %[LDC], %[DST]      \n\t"
                "vse32.v        v28, (%[DST])           \n\t"
                "add            t3, %[LDC], t2          \n\t"
                "vse32.v        v29, (t2)               \n\t"
                "add            t2, %[LDC], t3          \n\t"
                "vse32.v        v30, (t3)               \n\t"
                "vse32.v        v31, (t2)               \n\t"
                : [A] "+r"(a_data), [B] "+r"(b_data)
                : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks)
                : "t0", "t1", "t2", "t3", "t4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
                  "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
                  "v25", "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3");
#endif
        }
    } else {
        for (size_t ni = 0; ni < count_n; ni += 32) {
            uint8_t * b_data = (uint8_t *) quant_b_data + ni * b_data_stride;
            int8_t *  a_data = (int8_t *) quant_a_ptr;
            float *   dst_c  = c_ptr + ni;

            asm volatile(
                "li             t1,  8          \n\t"
                "vsetvli        t0, x0, e32, m1 \n\t"
                "vxor.vv        v28, v28, v28   \n\t"
                "vxor.vv        v29, v29, v29   \n\t"
                "vxor.vv        v30, v30, v30   \n\t"
                "vxor.vv        v31, v31, v31   \n\t"
                "mv             t4, %[BK]       \n\t"

                ".align 4                        \n\t"
                "BLK_LOOP%=:                     \n\t"
                // load scale A
                "flw            fa0, (%[A])     \n\t"
                "flw            fa1, 4(%[A])    \n\t"
                "flw            fa2, 8(%[A])    \n\t"
                "flw            fa3, 12(%[A])   \n\t"
                "addi           %[A], %[A], 16  \n\t"

                // load scale B
                "vsetvli        t0, x0, e16, mf2\n\t"
                "vle16.v        v12, (%[B])     \n\t"
                "addi           %[B], %[B], 64  \n\t"
                "vfwcvt.f.f.v   v14, v12        \n\t"

                // load zp
                "vsetvli        t0, x0, e8, mf4 \n\t"
                "vle8.v         v8, (%[B])      \n\t"
                "addi           %[B], %[B], 32  \n\t"
                "vwaddu.vx      v10, v8, x0     \n\t"

                // load a sum
                "lh             s1, (%[A])      \n\t"
                "lh             s2, 2(%[A])     \n\t"
                "lh             s3, 4(%[A])     \n\t"
                "lh             s4, 6(%[A])     \n\t"
                "addi           %[A], %[A], 8   \n\t"

                "vsetvli        t0, x0, e8, m1  \n\t"
                "vl1r.v         v0, (%[A])      \n\t"
                "addi           %[A], %[A], 128 \n\t"  // 4*32@i8
                "vl4r.v         v4, (%[B])      \n\t"  // 32*32@i4
                "addi           %[B], %[B], 512 \n\t"
                "vsrl.vi        v1, v0, 4       \n\t"
                "vnpack4.vv     v12, v0, v1, 3  \n\t"  // A low  u4
                "vupack.vv      v2, v12, v12, 2 \n\t"

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e32, m1 \n\t"
                "vxor.vv        v16, v16, v16   \n\t"
                "vxor.vv        v18, v16, v16   \n\t"
                "vxor.vv        v20, v16, v16   \n\t"
                "vxor.vv        v22, v16, v16   \n\t"

                // i4 * i4 vmadot
                "vsetvli        t0, x0, e32, m1 \n\t"
                "vmadotsu       v16, v3, v4, i4 \n\t"  // high 4
                "vmadotsu       v18, v3, v5, i4 \n\t"
                "vmadotsu       v20, v3, v6, i4 \n\t"
                "vmadotsu       v22, v3, v7, i4 \n\t"
                "vsll.vi        v16, v16, 4     \n\t"
                "vsll.vi        v18, v18, 4     \n\t"
                "vsll.vi        v20, v20, 4     \n\t"
                "vsll.vi        v22, v22, 4     \n\t"
                "vmadotu        v16, v2, v4, i4 \n\t"  // low 4
                "vmadotu        v18, v2, v5, i4 \n\t"
                "vmadotu        v20, v2, v6, i4 \n\t"
                "vmadotu        v22, v2, v7, i4 \n\t"

                "vpack.vv       v0, v16, v18, 2 \n\t"
                "vpack.vv       v2, v20, v22, 2 \n\t"
                "vpack.vv       v16, v0, v2, 3  \n\t"
                "vpack.vv       v18, v1, v3, 3  \n\t"

                "vsetvli        t0, x0, e16, m1 \n\t"
                "vwmul.vx       v0, v10, s1     \n\t"
                "vwmul.vx       v2, v10, s2     \n\t"
                "vwmul.vx       v4, v10, s3     \n\t"
                "vwmul.vx       v6, v10, s4     \n\t"

                "vsetvli        t0, x0, e32, m1 \n\t"
                "vadd.vv        v16, v16, v0    \n\t"
                "vadd.vv        v17, v17, v2    \n\t"
                "vadd.vv        v18, v18, v4    \n\t"
                "vadd.vv        v19, v19, v6    \n\t"

                "vfcvt.f.x.v    v16, v16        \n\t"
                "vfcvt.f.x.v    v17, v17        \n\t"
                "vfcvt.f.x.v    v18, v18        \n\t"
                "vfcvt.f.x.v    v19, v19        \n\t"

                // mul scale
                "vfmul.vv       v16, v16, v14   \n\t"
                "vfmul.vv       v17, v17, v14   \n\t"
                "vfmul.vv       v18, v18, v14   \n\t"
                "vfmul.vv       v19, v19, v14   \n\t"

                "addi           t4, t4, -1      \n\t"
                "vfmacc.vf      v28, fa0, v16   \n\t"
                "vfmacc.vf      v29, fa1, v17   \n\t"
                "vfmacc.vf      v30, fa2, v18   \n\t"
                "vfmacc.vf      v31, fa3, v19   \n\t"

                "bgtz           t4, BLK_LOOP%=  \n\t"

                // save
                "vsetvli        t0, x0, e32, m1 \n\t"
                "add            t2, %[LDC], %[DST]\n\t"
                "vse32.v        v28, (%[DST])   \n\t"
                "add            t3, %[LDC], t2  \n\t"
                "vse32.v        v29, (t2)       \n\t"
                "add            t2, %[LDC], t3  \n\t"
                "vse32.v        v30, (t3)       \n\t"
                "vse32.v        v31, (t2)       \n\t"
                : [A] "+r"(a_data), [B] "+r"(b_data)
                : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks)
                : "t0", "t1", "t2", "t3", "t4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
                  "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
                  "v25", "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3", "s1", "s2", "s3", "s4");
        }
    }
}

#define HP_AL_MM8(H0, H1, H2, H3, L0, L1, L2, L3, AH, AL, B0, B1, B2, B3, S) \
    "vmadot.hp      " H0 ", " AH ", " B0 ", " S ", 0, i4 \n\t"             \
    "vmadot.hp      " H1 ", " AH ", " B1 ", " S ", 1, i4 \n\t"             \
    "vmadot.hp      " H2 ", " AH ", " B2 ", " S ", 2, i4 \n\t"             \
    "vmadot.hp      " H3 ", " AH ", " B3 ", " S ", 3, i4 \n\t"             \
    "vmadotus.hp    " L0 ", " AL ", " B0 ", " S ", 4, i4 \n\t"             \
    "vmadotus.hp    " L1 ", " AL ", " B1 ", " S ", 5, i4 \n\t"             \
    "vmadotus.hp    " L2 ", " AL ", " B2 ", " S ", 6, i4 \n\t"             \
    "vmadotus.hp    " L3 ", " AL ", " B3 ", " S ", 7, i4 \n\t"

#define HP_AL_LOAD_Y                                   \
    "flh            fa3, 8(t2)                \n\t"    \
    "addi           t3, s5, %[B_SUBBLK_STRIDE]            \n\t"    \
    "vsetvli        t0, x0, e16, mf2          \n\t"    \
    "vle16.v        v13, (t3)                 \n\t"    \
    "addi           t3, t6, %[A_SUBBLK_STRIDE]            \n\t"   \
    "vl1r.v         v25, (t3)                 \n\t"    \
    "addi           t3, s5, %[B_N1_PAYLOAD]  \n\t"    \
    "vl4r.v         v8, (t3)                  \n\t"

#define HP_AL_LOAD_X_NEXT                              \
    "flh            fa0, 16(t2)               \n\t"    \
    "addi           t3, s5, %[B_2SUBBLK_STRIDE] \n\t"  \
    "vsetvli        t0, x0, e16, mf2          \n\t"    \
    "vle16.v        v12, (t3)                 \n\t"    \
    "addi           t3, t6, %[A_LOOP_STEP] \n\t"  \
    "vl1r.v         v24, (t3)                 \n\t"    \
    "addi           t3, s5, %[B_N3_PAYLOAD]   \n\t"    \
    "vl4r.v         v4, (t3)                  \n\t"

#define HP_AL_COMPUTE(FA, FT, BS, AR, NP, NL, NH, B0, B1, B2, B3)                                            \
    "fmul.h         " FT ", " FA ", %[HP16]   \n\t"                                                          \
    "vfmul.vf       v16, " BS ", " FA "       \n\t"                                                          \
    "vfmul.vf       v17, " BS ", " FT "       \n\t"                                                          \
    "vsetvli        t0, x0, e8, m1            \n\t"                                                          \
    "vsrl.vi        v1, " AR ", 4             \n\t"                                                          \
    "vnpack4.vv     " NP ", " AR ", v1, 3     \n\t"                                                          \
    "vpack.vv       v0, v17, v16, 3           \n\t"                                                          \
    "vupack.vv      " NL ", " NP ", " NP ", 2 \n\t"                                                          \
    "vsetvli        t0, x0, e32, m1           \n\t"                                                          \
    HP_AL_MM8("v18", "v19", "v20", "v21", "v22", "v23", "v26", "v27", NH, NL, B0, B1, B2, B3, "v0")

#define HP_AL_COMPUTE_X HP_AL_COMPUTE("fa0", "fa2", "v12", "v24", "v12", "v2", "v3", "v4", "v5", "v6", "v7")
#define HP_AL_COMPUTE_Y HP_AL_COMPUTE("fa3", "fa4", "v13", "v25", "v13", "v14", "v15", "v8", "v9", "v10", "v11")

void gemm_kernel_i8i4_hp_al_m4(const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               float *         c_ptr,
                               size_t          count_n,
                               size_t          k_blks,
                               size_t          ldc) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t NB_ROWS                = 4;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_stride      = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // A group order: K32 data lanes, subblock scales, a_sum[row][subblock], average scales.
    constexpr size_t a_data_bytes           = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_scale_bytes          = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * sizeof(_Float16);
    constexpr size_t a_sum_bytes            = NB_ROWS * K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_scale_avg_bytes      = NB_ROWS * sizeof(_Float16);
    constexpr size_t a_scale_off            = a_data_bytes;
    constexpr size_t a_sum_off              = a_scale_off + a_scale_bytes;
    constexpr size_t a_scale_avg_off        = a_sum_off + a_sum_bytes - a_scale_off;
    constexpr size_t a_group_alignment      = 64;
    constexpr size_t a_group_bytes          = a_data_bytes + a_scale_bytes + a_sum_bytes + a_scale_avg_bytes;
    static_assert(q8_hp_m4al_blk_size ==
                  (a_group_bytes + a_group_alignment - 1) / a_group_alignment * a_group_alignment,
                  "A payload, scales/sums and average scales with alignment padding");
    constexpr size_t b_2subblk_stride       = 2 * b_subblk_stride;
    constexpr size_t b_next_payload         = b_subblk_stride + b_scale_bytes;
    constexpr size_t b_3rd_payload          = 2 * b_subblk_stride + b_scale_bytes;
    constexpr size_t a_subblk_stride        = NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_loop_step            = 2 * a_subblk_stride;
    constexpr size_t a_grp_tail_step        = q8_hp_m4al_blk_size - (K_SUBBLKS_PER_SUPERBLK / 2 - 1) * a_loop_step;

    const size_t   b_tile_stride = k_blks * b_superblk_stride;
    const _Float16 hp_scale_16   = (_Float16) 16.0f;

    for (size_t ni = 0; ni + NB_COLS <= count_n; ni += NB_COLS) {
        const uint8_t * b_tile = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        float *         dst_c  = c_ptr + ni;

        asm volatile(
            "mv             t5, %[BK]                 \n\t"
            "mv             t6, %[A]                  \n\t"
            "mv             s5, %[B]                  \n\t"
            "vsetvli        t0, x0, e32, m1           \n\t"
            "vmv.v.i        v28, 0                    \n\t"
            "vmv.v.i        v29, 0                    \n\t"
            "vmv.v.i        v30, 0                    \n\t"
            "vmv.v.i        v31, 0                    \n\t"

            ".align 4                                 \n\t"
            "_HPAL_BLK%=:                             \n\t"
            "addi           t2, t6, %[A_SCALE_OFF]       \n\t"
            "flh            fa1, %[A_SCALE_AVG_OFF](t2) \n\t"
            "vsetvli        t0, x0, e32, m1           \n\t"
            "vmv.v.i        v18, 0                    \n\t"
            "vmv.v.i        v19, 0                    \n\t"
            "vmv.v.i        v20, 0                    \n\t"
            "vmv.v.i        v21, 0                    \n\t"
            "vmv.v.i        v22, 0                    \n\t"
            "vmv.v.i        v23, 0                    \n\t"
            "vmv.v.i        v26, 0                    \n\t"
            "vmv.v.i        v27, 0                    \n\t"
            "li             t4, 3                     \n\t"
            "flh            fa0, 0(t2)                \n\t"
            "vsetvli        t0, x0, e16, mf2          \n\t"
            "vle16.v        v12, (s5)                 \n\t"
            "vl1r.v         v24, (t6)                 \n\t"
            "addi           t3, s5, %[B_SCALE_BYTES]  \n\t"
            "vl4r.v         v4, (t3)                  \n\t"

            "_HPAL_SUB%=:                             \n\t"
            HP_AL_LOAD_Y
            HP_AL_COMPUTE_X
            HP_AL_LOAD_X_NEXT
            HP_AL_COMPUTE_Y
            "addi           t6, t6, 256               \n\t"
            "addi           t2, t2, 16                \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "addi           t4, t4, -1                \n\t"
            "bgtz           t4, _HPAL_SUB%=           \n\t"

            HP_AL_LOAD_Y
            HP_AL_COMPUTE_X
            "vsetvli        t0, x0, e16, mf2          \n\t"
            HP_AL_COMPUTE_Y
            "addi           t6, t6, %[A_GRP_TAIL_STEP] \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"

            "vsetvli        t0, x0, e16, m1           \n\t"
            "vfadd.vv       v18, v18, v22             \n\t"
            "vfadd.vv       v19, v19, v23             \n\t"
            "vfadd.vv       v20, v20, v26             \n\t"
            "vfadd.vv       v21, v21, v27             \n\t"
            "vpack.vv       v8, v18, v19, 1           \n\t"
            "vpack.vv       v12, v20, v21, 1          \n\t"
            "vpack.vv       v26, v8, v12, 2           \n\t"
            "vfwmacc.vf     v28, fa1, v26             \n\t"
            "vfwmacc.vf     v30, fa1, v27             \n\t"

            "addi           t5, t5, -1                \n\t"
            "bgtz           t5, _HPAL_BLK%=           \n\t"

            "vsetvli        t0, x0, e32, m1           \n\t"
            "add            t2, %[LDC], %[DST]        \n\t"
            "vse32.v        v28, (%[DST])             \n\t"
            "add            t3, %[LDC], t2            \n\t"
            "vse32.v        v29, (t2)                 \n\t"
            "add            t2, %[LDC], t3            \n\t"
            "vse32.v        v30, (t3)                 \n\t"
            "vse32.v        v31, (t2)                 \n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b_tile), [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks),
              [HP16] "f"(hp_scale_16), [A_SCALE_OFF] "i"(a_scale_off), [A_SCALE_AVG_OFF] "i"(a_scale_avg_off),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_SUBBLK_STRIDE] "i"(b_subblk_stride),
              [B_2SUBBLK_STRIDE] "i"(b_2subblk_stride), [B_N1_PAYLOAD] "i"(b_next_payload),
              [B_N3_PAYLOAD] "i"(b_3rd_payload), [A_SUBBLK_STRIDE] "i"(a_subblk_stride),
              [A_LOOP_STEP] "i"(a_loop_step), [A_GRP_TAIL_STEP] "i"(a_grp_tail_step)
            : "t0", "t2", "t3", "t4", "t5", "t6", "s5", "fa0", "fa1", "fa2", "fa3", "fa4", "v0", "v1", "v2", "v3",
              "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
    }
}

#undef HP_AL_COMPUTE_Y
#undef HP_AL_COMPUTE_X
#undef HP_AL_COMPUTE
#undef HP_AL_LOAD_X_NEXT
#undef HP_AL_LOAD_Y
#undef HP_AL_MM8

#define M8_SCALE(OFF_T2, OFF_S5)                              \
    "flh            fa0, " OFF_T2 "(t2)       \n\t"           \
    "fmul.h         fa2, fa0, %[HP16]         \n\t"           \
    "addi           t3, s5, " OFF_S5 "        \n\t"           \
    "vsetvli        t0, x0, e16, mf2          \n\t"           \
    "vle16.v        v1, (t3)                  \n\t"           \
    "vfmul.vf       v2, v1, fa0               \n\t"           \
    "vfmul.vf       v3, v1, fa2               \n\t"           \
    "vsetvli        t0, x0, e8, m1            \n\t"           \
    "vpack.vv       v0, v3, v2, 3             \n\t"           \
    "vsetvli        t0, x0, e32, m1           \n\t"
#define M8_MM(AL, AH, B0, B1, B2, B3)                         \
    "vmadot.hp      v16, " AH ", " B0 ", v0, 0, i4 \n\t"      \
    "vmadot.hp      v17, " AH ", " B1 ", v0, 1, i4 \n\t"      \
    "vmadot.hp      v18, " AH ", " B2 ", v0, 2, i4 \n\t"      \
    "vmadot.hp      v19, " AH ", " B3 ", v0, 3, i4 \n\t"      \
    "vmadotus.hp    v20, " AL ", " B0 ", v0, 4, i4 \n\t"      \
    "vmadotus.hp    v21, " AL ", " B1 ", v0, 5, i4 \n\t"      \
    "vmadotus.hp    v22, " AL ", " B2 ", v0, 6, i4 \n\t"      \
    "vmadotus.hp    v23, " AL ", " B3 ", v0, 7, i4 \n\t"
#define M8_LOAD(OA, OA2, OB, AL, AH, B0)                      \
    "addi           t3, t6, " OA "            \n\t"           \
    "vl1r.v         " AL ", (t3)              \n\t"           \
    "addi           t3, t6, " OA2 "           \n\t"           \
    "vl1r.v         " AH ", (t3)              \n\t"           \
    "addi           t3, s5, " OB "            \n\t"           \
    "vl4r.v         " B0 ", (t3)              \n\t"

void gemm_kernel_i8i4_hp_al_m8(const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               float *         c_ptr,
                               size_t          count_n,
                               size_t          k_blks,
                               size_t          ldc) {
    constexpr size_t NB_COLS                 = 32;
    constexpr size_t NB_ROWS                 = 8;
    constexpr size_t k_subblk_len            = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK  = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes           = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload        = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride         = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_stride       = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t a_data_bytes            = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_scale_bytes           = K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_scale_avg_bytes       = sizeof(_Float16);
    constexpr size_t a_scale_off             = a_data_bytes;
    constexpr size_t b_2subblk_stride        = 2 * b_subblk_stride;
    constexpr size_t b_next_payload          = b_subblk_stride + b_scale_bytes;
    constexpr size_t b_3rd_payload           = 2 * b_subblk_stride + b_scale_bytes;
    // A stores eight 16-byte low-nibble lanes, then eight high-nibble lanes per K32 block.
    constexpr size_t a_hi_lane_off           = NB_ROWS * (k_subblk_len / 2) * sizeof(uint8_t);
    constexpr size_t a_subblk_stride         = 2 * a_hi_lane_off;
    constexpr size_t a_subblk_stride_plus_hi = a_subblk_stride + a_hi_lane_off;
    constexpr size_t a_loop_step             = 2 * a_subblk_stride;
    constexpr size_t a_grp_tail_step         = q8_hp_m8_blk_size - (K_SUBBLKS_PER_SUPERBLK / 2 - 1) * a_loop_step;
    constexpr size_t a_loop_step_plus_hi     = a_loop_step + a_hi_lane_off;
    constexpr size_t a_group_alignment       = 128;
    constexpr size_t a_group_bytes           = a_data_bytes + a_scale_bytes + a_scale_avg_bytes;
    static_assert(q8_hp_m8_blk_size ==
                  (a_group_bytes + a_group_alignment - 1) / a_group_alignment * a_group_alignment,
                  "A payload, shared subblock scales and average scale with alignment padding");

    const size_t   b_tile_stride = k_blks * b_superblk_stride;
    const _Float16 hp_scale_16   = (_Float16) 16.0f;
    alignas(128) float acc[4][64];

    for (size_t ni = 0; ni + NB_COLS <= count_n; ni += NB_COLS) {
        const uint8_t * b_tile = quant_b_data + (ni / NB_COLS) * b_tile_stride;

        asm volatile(
            "mv             t5, %[BK]                 \n\t"
            "mv             t6, %[A]                  \n\t"
            "mv             s5, %[B]                  \n\t"
            "vsetvli        t0, x0, e32, m2           \n\t"
            "vmv.v.i        v8, 0                     \n\t"
            "vmv.v.i        v10, 0                    \n\t"
            "vmv.v.i        v12, 0                    \n\t"
            "vmv.v.i        v14, 0                    \n\t"
            ".align 4                                 \n\t"
            "_HPM8_BLK%=:                             \n\t"
            "addi           t2, t6, %[A_SCALE_OFF] - 1   \n\t"  // Split +2048 to fit signed 12-bit immediates.
            "addi           t2, t2, 1                 \n\t"
            "flh            fa1, 16(t2)               \n\t"  // scale[8]: group average.
            "vsetvli        t0, x0, e16, m1           \n\t"
            "vmv.v.i        v16, 0                    \n\t"
            "vmv.v.i        v17, 0                    \n\t"
            "vmv.v.i        v18, 0                    \n\t"
            "vmv.v.i        v19, 0                    \n\t"
            "vmv.v.i        v20, 0                    \n\t"
            "vmv.v.i        v21, 0                    \n\t"
            "vmv.v.i        v22, 0                    \n\t"
            "vmv.v.i        v23, 0                    \n\t"
            "li             t4, 3                     \n\t"
            M8_LOAD("0", "%[A_HI_LANE_OFF]", "%[B_SCALE_BYTES]", "v24", "v25", "v4")
            "_HPM8_SUB%=:                             \n\t"
            M8_LOAD("%[A_SUBBLK_STRIDE]", "%[A_SUBBLK_STRIDE_PLUS_HI]", "%[B_NEXT_PAYLOAD]", "v26", "v27", "v28")
            M8_SCALE("0", "0")
            M8_MM("v24", "v25", "v4", "v5", "v6", "v7")
            M8_LOAD("%[A_LOOP_STEP]", "%[A_LOOP_STEP_PLUS_HI]", "%[B_3RD_PAYLOAD]", "v24", "v25", "v4")
            M8_SCALE("2", "%[B_SUBBLK_STRIDE]")
            M8_MM("v26", "v27", "v28", "v29", "v30", "v31")
            "addi           t6, t6, %[A_LOOP_STEP]   \n\t"
            "addi           t2, t2, 4                 \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "addi           t4, t4, -1                \n\t"
            "bgtz           t4, _HPM8_SUB%=           \n\t"
            M8_LOAD("%[A_SUBBLK_STRIDE]", "%[A_SUBBLK_STRIDE_PLUS_HI]", "%[B_NEXT_PAYLOAD]", "v26", "v27", "v28")
            M8_SCALE("0", "0")
            M8_MM("v24", "v25", "v4", "v5", "v6", "v7")
            M8_SCALE("2", "%[B_SUBBLK_STRIDE]")
            M8_MM("v26", "v27", "v28", "v29", "v30", "v31")
            "addi           t6, t6, %[A_GRP_TAIL_STEP] \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "vsetvli        t0, x0, e16, m1           \n\t"
            "vfadd.vv       v16, v16, v20             \n\t"
            "vfadd.vv       v17, v17, v21             \n\t"
            "vfadd.vv       v18, v18, v22             \n\t"
            "vfadd.vv       v19, v19, v23             \n\t"
            "vfwmacc.vf     v8, fa1, v16              \n\t"
            "vfwmacc.vf     v10, fa1, v17             \n\t"
            "vfwmacc.vf     v12, fa1, v18             \n\t"
            "vfwmacc.vf     v14, fa1, v19             \n\t"
            "addi           t5, t5, -1                \n\t"
            "bgtz           t5, _HPM8_BLK%=           \n\t"
            "vsetvli        t0, x0, e32, m2           \n\t"
            "vse32.v        v8, (%[ACC])              \n\t"
            "addi           t3, %[ACC], 256           \n\t"
            "vse32.v        v10, (t3)                 \n\t"
            "addi           t3, %[ACC], 512           \n\t"
            "vse32.v        v12, (t3)                 \n\t"
            "addi           t3, %[ACC], 768           \n\t"
            "vse32.v        v14, (t3)                 \n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b_tile), [BK] "r"(k_blks), [HP16] "f"(hp_scale_16), [ACC] "r"(&acc[0][0]),
              [A_SCALE_OFF] "i"(a_scale_off), [A_HI_LANE_OFF] "i"(a_hi_lane_off), [A_GRP_TAIL_STEP] "i"(a_grp_tail_step),
              [A_LOOP_STEP] "i"(a_loop_step), [A_LOOP_STEP_PLUS_HI] "i"(a_loop_step_plus_hi),
              [A_SUBBLK_STRIDE] "i"(a_subblk_stride), [A_SUBBLK_STRIDE_PLUS_HI] "i"(a_subblk_stride_plus_hi),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_SUBBLK_STRIDE] "i"(b_subblk_stride),
              [B_NEXT_PAYLOAD] "i"(b_next_payload), [B_3RD_PAYLOAD] "i"(b_3rd_payload),
              [B_2SUBBLK_STRIDE] "i"(b_2subblk_stride)
            : "t0", "t2", "t3", "t4", "t5", "t6", "s5", "fa0", "fa1", "fa2", "v0", "v1", "v2", "v3", "v4", "v5",
              "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
              "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");

        for (size_t r = 0; r < 8; ++r) {
            float * c_row = c_ptr + r * ldc + ni;
            for (size_t g = 0; g < 4; ++g)
                for (size_t i = 0; i < 8; ++i)
                    c_row[g * 8 + i] = *(const volatile float *) &acc[g][r * 8 + i];
        }
    }
}

#undef M8_LOAD
#undef M8_MM
#undef M8_SCALE

void gemm_kernel_i8i4_hp_al_m1(const uint8_t * quant_a_ptr,
                               const uint8_t * quant_b_data,
                               float *         c_ptr,
                               size_t          count_n,
                               size_t          k_blks) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_stride      = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // A K256 row: 8 x [FP16 scale, 32-byte data], FP16 a_sum[8], FP16 average scale.
    constexpr size_t a_sum_off              = K_SUBBLKS_PER_SUPERBLK * (sizeof(_Float16) + k_subblk_len * sizeof(int8_t));
    constexpr size_t a_scale_avg_off        = a_sum_off + K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_row_blk_stride       = a_scale_avg_off + sizeof(_Float16);

    const size_t b_tile_stride = k_blks * b_superblk_stride;

    for (size_t ni = 0; ni < count_n; ni += 32) {
        uint8_t * b_data = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = c_ptr + ni;

        asm volatile(
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v31, v31, v31           \n\t"
            "mv             t4, %[BK]               \n\t"
            "li             t0, 0x4c00              \n\t"
            "fmv.h.x        fa0, t0                 \n\t"

            ".align 4                               \n\t"
            "BLK_LOOP%=:                            \n\t"
            "li             t5, 8                   \n\t"
            "flh            ft1, %[A_SCALE_AVG_OFF](%[A])          \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v16, v18, v18           \n\t"
            "vxor.vv        v17, v18, v18           \n\t"
            "vxor.vv        v18, v18, v18           \n\t"
            "vxor.vv        v19, v18, v18           \n\t"

            "INNER_BLK_LOOP%=:                      \n\t"
            "flh            ft0, (%[A])             \n\t"
            "addi           %[A], %[A], 2           \n\t"
            "vsetvli        t0, x0, e8, mf4         \n\t"
            "vle8.v         v3, (%[A])              \n\t"
            "addi           %[A], %[A], 32          \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "vle16.v        v8, (%[B])              \n\t"
            "addi           %[B], %[B], %[B_SCALE_BYTES] \n\t"
            "vl4r.v         v4, (%[B])              \n\t"
            "addi           %[B], %[B], %[B_PAYLOAD] \n\t"
            "vfmul.vf       v8, v8, ft0             \n\t"
            "vfmul.vf       v9, v8, fa0             \n\t"

            "vsetvli        t0, x0, e8, m1          \n\t"
            "vpack.vv       v0, v8, v9, 3           \n\t"
            "vsrl.vi        v28, v3, 4              \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vnpack4.vv     v2, v3, v3, 3           \n\t"
            "vnpack4.vv     v3, v28, v28, 3         \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vmadot.hp      v16, v3, v4, v0, 4, i4  \n\t"
            "vmadot.hp      v17, v3, v5, v0, 5, i4  \n\t"
            "vmadot.hp      v18, v3, v6, v0, 6, i4  \n\t"
            "vmadot.hp      v19, v3, v7, v0, 7, i4  \n\t"
            "vmadotus.hp    v16, v2, v4, v0, 0, i4  \n\t"
            "vmadotus.hp    v17, v2, v5, v0, 1, i4  \n\t"
            "vmadotus.hp    v18, v2, v6, v0, 2, i4  \n\t"
            "vmadotus.hp    v19, v2, v7, v0, 3, i4  \n\t"

            "addi           t5, t5, -1              \n\t"
            "bgtz           t5, INNER_BLK_LOOP%=    \n\t"

            "vpack.vv       v8, v16, v17, 1         \n\t"
            "vpack.vv       v12, v18, v19, 1        \n\t"
            "vpack.vv       v20, v8, v12, 2         \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "addi           t4, t4, -1              \n\t"
            "vfwmacc.vf     v31, ft1, v20           \n\t"

            "addi           %[A], %[A], %[A_ROW_TAIL] \n\t"

            "bgtz           t4, BLK_LOOP%=          \n\t"

            "vsetvli        t0, x0, e32, m1         \n\t"
            "vse32.v        v31, (%[DST])           \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data)
            : [DST] "r"(dst_c), [BK] "r"(k_blks), [A_SCALE_AVG_OFF] "i"(a_scale_avg_off),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_PAYLOAD] "i"(b_subblk_payload),
              [A_ROW_TAIL] "i"(a_row_blk_stride - a_sum_off)
            : "t0", "t4", "t5", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
              "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
              "v29", "v30", "v31", "fa0", "ft0", "ft1", "memory");
    }
}

// B retains unsigned nibbles and a separate zp; A stores a_sum = -8*sum(qA).
// The zp correction therefore uses scale_avg/8 before accumulating in FP32.

#define HPZP_MM8(H0, H1, H2, H3, L0, L1, L2, L3, AH, AL, B0, B1, B2, B3, S) \
    "vmadotsu.hp   " H0 ", " AH ", " B0 ", " S ", 0, i4 \n\t"             \
    "vmadotsu.hp   " H1 ", " AH ", " B1 ", " S ", 1, i4 \n\t"             \
    "vmadotsu.hp   " H2 ", " AH ", " B2 ", " S ", 2, i4 \n\t"             \
    "vmadotsu.hp   " H3 ", " AH ", " B3 ", " S ", 3, i4 \n\t"             \
    "vmadotu.hp    " L0 ", " AL ", " B0 ", " S ", 4, i4 \n\t"             \
    "vmadotu.hp    " L1 ", " AL ", " B1 ", " S ", 5, i4 \n\t"             \
    "vmadotu.hp    " L2 ", " AL ", " B2 ", " S ", 6, i4 \n\t"             \
    "vmadotu.hp    " L3 ", " AL ", " B3 ", " S ", 7, i4 \n\t"

#define HPZP_LOAD_Y                                   \
    "flh            fa3, 8(t2)                \n\t"    \
    "addi           t3, s5, %[B_SUBBLK_STRIDE]            \n\t"    \
    "vsetvli        t0, x0, e16, mf2          \n\t"    \
    "vle16.v        v13, (t3)                 \n\t"    \
    "addi           t3, t6, %[A_SUBBLK_STRIDE]            \n\t"   \
    "vl1r.v         v25, (t3)                 \n\t"    \
    "addi           t3, s5, %[B_N1_PAYLOAD]  \n\t"    \
    "vl4r.v         v8, (t3)                  \n\t"

#define HPZP_LOAD_X_NEXT                              \
    "flh            fa0, 16(t2)               \n\t"    \
    "addi           t3, s5, %[B_2SUBBLK_STRIDE] \n\t"  \
    "vsetvli        t0, x0, e16, mf2          \n\t"    \
    "vle16.v        v12, (t3)                 \n\t"    \
    "addi           t3, t6, %[A_LOOP_STEP] \n\t"  \
    "vl1r.v         v24, (t3)                 \n\t"    \
    "addi           t3, s5, %[B_N3_PAYLOAD]   \n\t"    \
    "vl4r.v         v4, (t3)                  \n\t"

#define HPZP_COMPUTE(FA, FT, BS, AR, NP, NL, NH, B0, B1, B2, B3)                                            \
    "fmul.h         " FT ", " FA ", %[HP16]   \n\t"                                                          \
    "vfmul.vf       v16, " BS ", " FA "       \n\t"                                                          \
    "vfmul.vf       v17, " BS ", " FT "       \n\t"                                                          \
    "vsetvli        t0, x0, e8, m1            \n\t"                                                          \
    "vsrl.vi        v1, " AR ", 4             \n\t"                                                          \
    "vnpack4.vv     " NP ", " AR ", v1, 3     \n\t"                                                          \
    "vpack.vv       v0, v17, v16, 3           \n\t"                                                          \
    "vupack.vv      " NL ", " NP ", " NP ", 2 \n\t"                                                          \
    "vsetvli        t0, x0, e32, m1           \n\t"                                                          \
    HPZP_MM8("v18", "v19", "v20", "v21", "v22", "v23", "v26", "v27", NH, NL, B0, B1, B2, B3, "v0")

#define HPZP_COMPUTE_X HPZP_COMPUTE("fa0", "fa2", "v12", "v24", "v12", "v2", "v3", "v4", "v5", "v6", "v7")
#define HPZP_COMPUTE_Y HPZP_COMPUTE("fa3", "fa4", "v13", "v25", "v13", "v14", "v15", "v8", "v9", "v10", "v11")

void gemm_kernel_i8i4_hpzp_al_m4(const uint8_t * quant_a_ptr,
                                 const uint8_t * quant_b_data,
                                 float *         c_ptr,
                                 size_t          count_n,
                                 size_t          k_blks,
                                 size_t          ldc) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t NB_ROWS                = 4;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_data_stride = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // B stores K32 scale/payload subblocks, followed by zp[subblock][column].
    constexpr size_t b_zp_subblk_stride     = NB_COLS * sizeof(uint8_t);
    constexpr size_t b_zp_area_bytes        = b_zp_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t b_superblk_stride      = b_superblk_data_stride + b_zp_area_bytes;
    // A group order: data lanes, subblock scales, a_sum[4][8], average scales.
    constexpr size_t a_data_bytes           = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_scale_bytes          = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * sizeof(_Float16);
    constexpr size_t a_sum_bytes            = NB_ROWS * K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_scale_avg_bytes      = NB_ROWS * sizeof(_Float16);
    constexpr size_t a_scale_off            = a_data_bytes;
    constexpr size_t a_sum_off              = a_scale_off + a_scale_bytes;
    constexpr size_t a_scale_avg_abs_off    = a_sum_off + a_sum_bytes;
    constexpr size_t a_scale_avg_off        = a_scale_avg_abs_off - a_scale_off;  // Relative to t2.
    constexpr size_t b_2subblk_stride       = 2 * b_subblk_stride;
    constexpr size_t b_next_payload         = b_subblk_stride + b_scale_bytes;
    constexpr size_t b_3rd_payload          = 2 * b_subblk_stride + b_scale_bytes;
    constexpr size_t a_subblk_stride        = NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_loop_step            = 2 * a_subblk_stride;
    constexpr size_t a_grp_tail_step        = q8_hp_m4al_blk_size - (K_SUBBLKS_PER_SUPERBLK / 2 - 1) * a_loop_step;
    constexpr size_t a_group_alignment      = 64;
    constexpr size_t a_group_bytes          = a_data_bytes + a_scale_bytes + a_sum_bytes + a_scale_avg_bytes;
    static_assert(q8_hp_m4al_blk_size ==
                  (a_group_bytes + a_group_alignment - 1) / a_group_alignment * a_group_alignment,
                  "A payload, scales/sums and average scales with alignment padding");

    const size_t   b_tile_stride = k_blks * b_superblk_stride;
    const _Float16 hp_scale_16   = (_Float16) 16.0f;
    const _Float16 hp_scale_0125 = (_Float16) 0.125f;

    for (size_t ni = 0; ni + NB_COLS <= count_n; ni += NB_COLS) {
        const uint8_t * b_tile = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        float *         dst_c  = c_ptr + ni;

        asm volatile(
            "mv             t5, %[BK]                 \n\t"
            "mv             t6, %[A]                  \n\t"
            "mv             s7, %[B]                  \n\t"
            "li             t1, %[B_SUPERBLK_DATA_STRIDE] \n\t"
            "vsetvli        t0, x0, e32, m1           \n\t"
            "vmv.v.i        v28, 0                    \n\t"
            "vmv.v.i        v29, 0                    \n\t"
            "vmv.v.i        v30, 0                    \n\t"
            "vmv.v.i        v31, 0                    \n\t"

            ".align 4                                 \n\t"
            "_HPZP_BLK%=:                             \n\t"
            // Apply the zp correction before the dot loop reuses these registers.
            "mv             s5, s7                    \n\t"
            "add            s6, s7, t1                \n\t"
            "addi           t2, t6, %[A_SUM_OFF]      \n\t"
            "addi           t3, t6, %[A_SCALE_OFF]    \n\t"
            "flh            fa3, %[A_SCALE_AVG_ABS](t6) \n\t"
            "fmul.h         fa3, fa3, %[HP0125]       \n\t"
            "li             t4, 8                     \n\t"
            "_HPZP_ZP%=:                              \n\t"
            "flh            fa0, 0(t3)                \n\t"
            "vsetvli        t0, x0, e16, mf2          \n\t"
            "vle16.v        v12, (s5)                 \n\t"
            "vsetvli        t0, x0, e8, mf4           \n\t"
            "vle8.v         v8, (s6)                  \n\t"
            "vfwcvt.f.xu.v  v10, v8                   \n\t"
            "vsetvli        t0, x0, e16, mf2          \n\t"
            "vfmul.vf       v16, v12, fa0             \n\t"
            "flh            ft1, 0(t2)                \n\t"
            "flh            ft2, 16(t2)               \n\t"
            "flh            ft3, 32(t2)               \n\t"
            "flh            ft4, 48(t2)               \n\t"
            "vfmul.vv       v10, v10, v16             \n\t"
            "vsetvli        t0, x0, e16, m1           \n\t"
            "vfmul.vf       v12, v10, ft1             \n\t"
            "vfmul.vf       v13, v10, ft2             \n\t"
            "vfmul.vf       v24, v10, ft3             \n\t"
            "vfmul.vf       v25, v10, ft4             \n\t"
            "vsetvli        t0, x0, e16, mf2          \n\t"
            "vfwmacc.vf     v28, fa3, v12             \n\t"
            "vfwmacc.vf     v29, fa3, v13             \n\t"
            "vfwmacc.vf     v30, fa3, v24             \n\t"
            "vfwmacc.vf     v31, fa3, v25             \n\t"
            "addi           t3, t3, 8                 \n\t"
            "addi           t2, t2, 2                 \n\t"
            "addi           s5, s5, %[B_SUBBLK_STRIDE] \n\t"
            "addi           s6, s6, %[B_ZP_SUBBLK_STRIDE] \n\t"
            "addi           t4, t4, -1                \n\t"
            "bgtz           t4, _HPZP_ZP%=            \n\t"
            "mv             s5, s7                    \n\t"

            "addi           t2, t6, %[A_SCALE_OFF]    \n\t"
            "flh            fa1, %[A_SCALE_AVG_OFF](t2) \n\t"
            "vsetvli        t0, x0, e32, m1           \n\t"
            "vmv.v.i        v18, 0                    \n\t"
            "vmv.v.i        v19, 0                    \n\t"
            "vmv.v.i        v20, 0                    \n\t"
            "vmv.v.i        v21, 0                    \n\t"
            "vmv.v.i        v22, 0                    \n\t"
            "vmv.v.i        v23, 0                    \n\t"
            "vmv.v.i        v26, 0                    \n\t"
            "vmv.v.i        v27, 0                    \n\t"
            "li             t4, 3                     \n\t"
            "flh            fa0, 0(t2)                \n\t"
            "vsetvli        t0, x0, e16, mf2          \n\t"
            "vle16.v        v12, (s5)                 \n\t"
            "vl1r.v         v24, (t6)                 \n\t"
            "addi           t3, s5, %[B_SCALE_BYTES]  \n\t"
            "vl4r.v         v4, (t3)                  \n\t"

            "_HPZP_SUB%=:                             \n\t"
            HPZP_LOAD_Y
            HPZP_COMPUTE_X
            HPZP_LOAD_X_NEXT
            HPZP_COMPUTE_Y
            "addi           t6, t6, 256               \n\t"
            "addi           t2, t2, 16                \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"
            "addi           t4, t4, -1                \n\t"
            "bgtz           t4, _HPZP_SUB%=           \n\t"

            HPZP_LOAD_Y
            HPZP_COMPUTE_X
            "vsetvli        t0, x0, e16, mf2          \n\t"
            HPZP_COMPUTE_Y
            "addi           t6, t6, %[A_GRP_TAIL_STEP] \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE] \n\t"

            "vsetvli        t0, x0, e16, m1           \n\t"
            "vfadd.vv       v18, v18, v22             \n\t"
            "vfadd.vv       v19, v19, v23             \n\t"
            "vfadd.vv       v20, v20, v26             \n\t"
            "vfadd.vv       v21, v21, v27             \n\t"
            "vpack.vv       v8, v18, v19, 1           \n\t"
            "vpack.vv       v12, v20, v21, 1          \n\t"
            "vpack.vv       v26, v8, v12, 2           \n\t"
            "vfwmacc.vf     v28, fa1, v26             \n\t"
            "vfwmacc.vf     v30, fa1, v27             \n\t"

            "addi           s5, s5, %[B_ZP_AREA_BYTES] \n\t"
            "mv             s7, s5                    \n\t"
            "addi           t5, t5, -1                \n\t"
            "bgtz           t5, _HPZP_BLK%=           \n\t"

            "vsetvli        t0, x0, e32, m1           \n\t"
            "add            t2, %[LDC], %[DST]        \n\t"
            "vse32.v        v28, (%[DST])             \n\t"
            "add            t3, %[LDC], t2            \n\t"
            "vse32.v        v29, (t2)                 \n\t"
            "add            t2, %[LDC], t3            \n\t"
            "vse32.v        v30, (t3)                 \n\t"
            "vse32.v        v31, (t2)                 \n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b_tile), [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks),
              [HP16] "f"(hp_scale_16), [HP0125] "f"(hp_scale_0125), [A_SCALE_OFF] "i"(a_scale_off),
              [A_SUM_OFF] "i"(a_sum_off), [A_SCALE_AVG_ABS] "i"(a_scale_avg_abs_off),
              [A_SCALE_AVG_OFF] "i"(a_scale_avg_off), [B_SUPERBLK_DATA_STRIDE] "i"(b_superblk_data_stride),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_SUBBLK_STRIDE] "i"(b_subblk_stride),
              [B_ZP_SUBBLK_STRIDE] "i"(b_zp_subblk_stride), [B_ZP_AREA_BYTES] "i"(b_zp_area_bytes),
              [B_2SUBBLK_STRIDE] "i"(b_2subblk_stride), [B_N1_PAYLOAD] "i"(b_next_payload),
              [B_N3_PAYLOAD] "i"(b_3rd_payload), [A_SUBBLK_STRIDE] "i"(a_subblk_stride),
              [A_LOOP_STEP] "i"(a_loop_step), [A_GRP_TAIL_STEP] "i"(a_grp_tail_step)
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s5", "s6", "s7", "fa0", "fa1", "fa2", "fa3", "fa4",
              "ft1", "ft2", "ft3", "ft4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31", "memory");
    }
}

#undef HPZP_COMPUTE_Y
#undef HPZP_COMPUTE_X
#undef HPZP_COMPUTE
#undef HPZP_LOAD_X_NEXT
#undef HPZP_LOAD_Y
#undef HPZP_MM8

void gemm_kernel_i8i4_hpzp_m1(const uint8_t * quant_a_ptr,
                              const uint8_t * quant_b_data,
                              float *         c_ptr,
                              size_t          count_n,
                              size_t          k_blks) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_data_stride = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // B stores K32 scale/payload subblocks, followed by zp[subblock][column].
    constexpr size_t b_zp_subblk_stride     = NB_COLS * sizeof(uint8_t);
    constexpr size_t b_zp_area_bytes        = b_zp_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t b_superblk_stride      = b_superblk_data_stride + b_zp_area_bytes;
    // A K256 row: 8 x [FP16 scale, 32-byte data], FP16 a_sum[8], FP16 average scale.
    constexpr size_t a_sum_off              = K_SUBBLKS_PER_SUPERBLK * (sizeof(_Float16) + k_subblk_len * sizeof(int8_t));
    constexpr size_t a_scale_avg_off        = a_sum_off + K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_row_blk_stride       = a_scale_avg_off + sizeof(_Float16);

    const size_t   b_tile_stride   = k_blks * b_superblk_stride;
    const _Float16 hp_scale_0125   = (_Float16) 0.125f;

    for (size_t ni = 0; ni < count_n; ni += 32) {
        uint8_t * b_data = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = c_ptr + ni;

        asm volatile(
            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v31, v31, v31           \n\t"
            "mv             t4, %[BK]               \n\t"
            "li             t1, %[B_SUPERBLK_DATA_STRIDE] \n\t"
            "add            s6, %[B], t1            \n\t"
            "li             t0, 0x4c00              \n\t"  // FP16 16.
            "fmv.h.x        fa0, t0                 \n\t"

            ".align 4                               \n\t"
            "BLK_LOOP%=:                            \n\t"
            "li             t5, 8                   \n\t"
            "flh            ft1, %[A_SCALE_AVG_OFF](%[A]) \n\t"
            "fmul.h         ft2, ft1, %[HP0125]     \n\t"
            "addi           t6, %[A], %[A_SUM_OFF]  \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vxor.vv        v16, v18, v18           \n\t"
            "vxor.vv        v17, v18, v18           \n\t"
            "vxor.vv        v18, v18, v18           \n\t"
            "vxor.vv        v19, v18, v18           \n\t"

            "INNER_BLK_LOOP%=:                      \n\t"
            "flh            fa1, (t6)               \n\t"
            "addi           t6, t6, 2               \n\t"
            "flh            ft0, (%[A])             \n\t"
            "addi           %[A], %[A], 2           \n\t"
            "vsetvli        t0, x0, e8, mf4         \n\t"
            "vle8.v         v3, (%[A])              \n\t"
            "addi           %[A], %[A], 32          \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "vle16.v        v8, (%[B])              \n\t"
            "addi           %[B], %[B], %[B_SCALE_BYTES] \n\t"
            "vl4r.v         v4, (%[B])              \n\t"
            "addi           %[B], %[B], %[B_PAYLOAD] \n\t"
            "vfmul.vf       v8, v8, ft0             \n\t"
            "vfmul.vf       v9, v8, fa0             \n\t"

            "vsetvli        t0, x0, e8, mf4         \n\t"
            "vle8.v         v10, (s6)               \n\t"
            "addi           s6, s6, %[B_ZP_SUBBLK_STRIDE] \n\t"
            "vfwcvt.f.xu.v  v12, v10                \n\t"
            "vsetvli        t0, x0, e16, mf2        \n\t"
            "vfmul.vv       v12, v12, v8            \n\t"
            "vfmul.vf       v12, v12, fa1           \n\t"
            "vfwmacc.vf     v31, ft2, v12           \n\t"

            "vsetvli        t0, x0, e8, m1          \n\t"
            "vpack.vv       v0, v8, v9, 3           \n\t"
            "vsrl.vi        v28, v3, 4              \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vnpack4.vv     v2, v3, v3, 3           \n\t"
            "vnpack4.vv     v3, v28, v28, 3         \n\t"

            "vsetvli        t0, x0, e16, m1         \n\t"
            "vmadotsu.hp    v16, v3, v4, v0, 4, i4  \n\t"
            "vmadotsu.hp    v17, v3, v5, v0, 5, i4  \n\t"
            "vmadotsu.hp    v18, v3, v6, v0, 6, i4  \n\t"
            "vmadotsu.hp    v19, v3, v7, v0, 7, i4  \n\t"
            "vmadotu.hp     v16, v2, v4, v0, 0, i4  \n\t"
            "vmadotu.hp     v17, v2, v5, v0, 1, i4  \n\t"
            "vmadotu.hp     v18, v2, v6, v0, 2, i4  \n\t"
            "vmadotu.hp     v19, v2, v7, v0, 3, i4  \n\t"

            "addi           t5, t5, -1              \n\t"
            "bgtz           t5, INNER_BLK_LOOP%=    \n\t"

            "vpack.vv       v8, v16, v17, 1         \n\t"
            "vpack.vv       v12, v18, v19, 1        \n\t"
            "vpack.vv       v20, v8, v12, 2         \n\t"

            "vsetvli        t0, x0, e16, mf2        \n\t"
            "addi           t4, t4, -1              \n\t"
            "vfwmacc.vf     v31, ft1, v20           \n\t"

            "addi           %[A], t6, %[A_ROW_TAIL]  \n\t"
            "addi           %[B], %[B], %[B_ZP_AREA_BYTES] \n\t"
            "add            s6, %[B], t1            \n\t"

            "bgtz           t4, BLK_LOOP%=          \n\t"

            "vsetvli        t0, x0, e32, m1         \n\t"
            "vse32.v        v31, (%[DST])           \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data)
            : [DST] "r"(dst_c), [BK] "r"(k_blks), [HP0125] "f"(hp_scale_0125),
              [A_SUM_OFF] "i"(a_sum_off), [A_SCALE_AVG_OFF] "i"(a_scale_avg_off), [A_ROW_TAIL] "i"(a_row_blk_stride - a_scale_avg_off),
              [B_SUPERBLK_DATA_STRIDE] "i"(b_superblk_data_stride), [B_SCALE_BYTES] "i"(b_scale_bytes),
              [B_PAYLOAD] "i"(b_subblk_payload), [B_ZP_SUBBLK_STRIDE] "i"(b_zp_subblk_stride),
              [B_ZP_AREA_BYTES] "i"(b_zp_area_bytes)
            : "t0", "t1", "t4", "t5", "t6", "s6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "ft0", "ft1", "ft2", "memory");
    }
}

// Each K32 holds four rows of 32 bytes. Split the low and high nibbles
// once for all N32 panels. Scales and row sums follow the eight payloads.
void pack_q4k_m4(uint8_t * data, size_t k_blks) {
    constexpr size_t payload = 4 * 32;
    for (size_t k = 0; k < k_blks; ++k, data += q8_hp_m4al_blk_size) {
        for (size_t sb = 0; sb < 8; sb += 2) {
            uint8_t * ptr = data + sb * payload;
            asm volatile(
                "vsetvli    t0, zero, e8, m1    \n\t"
                "vl1r.v     v8, (%0)            \n\t"
                "vl1r.v     v9, (%1)            \n\t"
                "vsrl.vi    v10, v8, 4          \n\t"
                "vsrl.vi    v11, v9, 4          \n\t"
                "vnpack4.vv v12, v8, v10, 3     \n\t"
                "vnpack4.vv v13, v9, v11, 3     \n\t"
                "vs1r.v     v12, (%0)           \n\t"
                "vs1r.v     v13, (%1)           \n\t"
                :
                : "r"(ptr), "r"(ptr + payload)
                : "t0", "v8", "v9", "v10", "v11", "v12", "v13", "memory");
        }
    }
}

static void gemm_q4k_m4(const uint8_t * quant_a_ptr,
                        const uint8_t * quant_b_data,
                        float *         c_ptr,
                        size_t          count_n,
                        size_t          k_blks,
                        size_t          ldc) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t NB_ROWS                = 4;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_data_stride = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // B stores K32 scale/payload subblocks, followed by zp[subblock][column].
    constexpr size_t b_zp_subblk_stride     = NB_COLS * sizeof(uint8_t);
    constexpr size_t b_zp_area_bytes        = b_zp_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t b_superblk_stride      = b_superblk_data_stride + b_zp_area_bytes;
    // A group order: data lanes, subblock scales, a_sum[4][8], average scales.
    constexpr size_t a_data_bytes           = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_scale_bytes          = K_SUBBLKS_PER_SUPERBLK * NB_ROWS * sizeof(_Float16);
    constexpr size_t a_sum_bytes            = NB_ROWS * K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_scale_avg_bytes      = NB_ROWS * sizeof(_Float16);
    constexpr size_t a_scale_off            = a_data_bytes;
    constexpr size_t a_sum_off              = a_scale_off + a_scale_bytes;
    constexpr size_t a_scale_avg_abs_off    = a_sum_off + a_sum_bytes;
    constexpr size_t a_scale_avg_off        = a_scale_avg_abs_off - a_scale_off;  // Relative to t2.
    constexpr size_t b_2subblk_stride       = 2 * b_subblk_stride;
    constexpr size_t b_next_payload         = b_subblk_stride + b_scale_bytes;
    constexpr size_t b_3rd_payload          = 2 * b_subblk_stride + b_scale_bytes;
    constexpr size_t a_subblk_stride        = NB_ROWS * k_subblk_len * sizeof(int8_t);
    constexpr size_t a_loop_step            = 2 * a_subblk_stride;
    constexpr size_t a_grp_tail_step        = q8_hp_m4al_blk_size - a_data_bytes;
    constexpr size_t a_group_alignment      = 64;
    constexpr size_t a_group_bytes          = a_data_bytes + a_scale_bytes + a_sum_bytes + a_scale_avg_bytes;
    static_assert(q8_hp_m4al_blk_size ==
                  (a_group_bytes + a_group_alignment - 1) / a_group_alignment * a_group_alignment,
                  "A payload, scales/sums and average scales with alignment padding");

    const size_t   b_tile_stride = k_blks * b_superblk_stride;
    const _Float16 hp_scale_16   = (_Float16) 16.0f;
    const _Float16 hp_scale_0125 = (_Float16) 0.125f;

    for (size_t ni = 0; ni + NB_COLS <= count_n; ni += NB_COLS) {
        const uint8_t * b_tile = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        float *         dst_c  = c_ptr + ni;

        asm volatile(
            "mv             t5, %[BK]                        \n\t"
            "mv             t6, %[A]                         \n\t"
            "mv             s7, %[B]                         \n\t"
            "li             t1, %[B_SUPERBLK_DATA_STRIDE]    \n\t"
            "vsetvli        t0, x0, e32, m1                  \n\t"
            "vmv.v.i        v28, 0                           \n\t"
            "vmv.v.i        v29, 0                           \n\t"
            "vmv.v.i        v30, 0                           \n\t"
            "vmv.v.i        v31, 0                           \n\t"

            ".align 4                                        \n\t"
            "_Q4K_BLK%=:                                     \n\t"
            // Batch four K32 zero-point conversions. Keep the per-row FP32 additions in K order.
            "mv             s5, s7                           \n\t"
            "add            s6, s7, t1                       \n\t"
            "addi           t2, t6, %[A_SUM_OFF]             \n\t"
            "addi           t3, t6, %[A_SCALE_OFF]           \n\t"
            "flh            fa3, %[A_SCALE_AVG_ABS](t6)      \n\t"
            "fmul.h         fa3, fa3, %[HP0125]              \n\t"
            "li             t4, 2                            \n\t"
            "_Q4K_ZP%=:                                      \n\t"
            "vsetvli        t0, x0, e8, mf4                  \n\t"
            "vle8.v         v0, (s6)                         \n\t"
            "addi           s6, s6, 32                       \n\t"
            "vle8.v         v1, (s6)                         \n\t"
            "addi           s6, s6, 32                       \n\t"
            "vle8.v         v2, (s6)                         \n\t"
            "addi           s6, s6, 32                       \n\t"
            "vle8.v         v3, (s6)                         \n\t"
            "addi           s6, s6, 32                       \n\t"
            "vfwcvt.f.xu.v  v4, v0                           \n\t"
            "vfwcvt.f.xu.v  v5, v1                           \n\t"
            "vfwcvt.f.xu.v  v6, v2                           \n\t"
            "vfwcvt.f.xu.v  v7, v3                           \n\t"
            "vsetvli        t0, x0, e16, mf2                 \n\t"
            "flh            fa4, 0(t3)                       \n\t"
            "vle16.v        v8, (s5)                         \n\t"
            "addi           s5, s5, %[B_SUBBLK_STRIDE]       \n\t"
            "flh            fa5, 8(t3)                       \n\t"
            "vle16.v        v9, (s5)                         \n\t"
            "addi           s5, s5, %[B_SUBBLK_STRIDE]       \n\t"
            "flh            fa6, 16(t3)                      \n\t"
            "vle16.v        v10, (s5)                        \n\t"
            "addi           s5, s5, %[B_SUBBLK_STRIDE]       \n\t"
            "flh            fa7, 24(t3)                      \n\t"
            "vle16.v        v11, (s5)                        \n\t"
            "addi           s5, s5, %[B_SUBBLK_STRIDE]       \n\t"
            "vfmul.vf       v8, v8, fa4                      \n\t"
            "vfmul.vf       v9, v9, fa5                      \n\t"
            "vfmul.vf       v10, v10, fa6                    \n\t"
            "vfmul.vf       v11, v11, fa7                    \n\t"
            "vfmul.vv       v4, v4, v8                       \n\t"
            "vfmul.vv       v5, v5, v9                       \n\t"
            "vfmul.vv       v6, v6, v10                      \n\t"
            "vfmul.vv       v7, v7, v11                      \n\t"
            "flh            ft1, 0(t2)                       \n\t"
            "flh            ft2, 16(t2)                      \n\t"
            "flh            ft3, 32(t2)                      \n\t"
            "flh            ft4, 48(t2)                      \n\t"
            "vfmul.vf       v12, v4, ft1                     \n\t"
            "vfmul.vf       v13, v4, ft2                     \n\t"
            "vfmul.vf       v14, v4, ft3                     \n\t"
            "vfmul.vf       v15, v4, ft4                     \n\t"
            "flh            ft1, 2(t2)                       \n\t"
            "flh            ft2, 18(t2)                      \n\t"
            "flh            ft3, 34(t2)                      \n\t"
            "flh            ft4, 50(t2)                      \n\t"
            "vfmul.vf       v16, v5, ft1                     \n\t"
            "vfmul.vf       v17, v5, ft2                     \n\t"
            "vfmul.vf       v18, v5, ft3                     \n\t"
            "vfmul.vf       v19, v5, ft4                     \n\t"
            "flh            ft1, 4(t2)                       \n\t"
            "flh            ft2, 20(t2)                      \n\t"
            "flh            ft3, 36(t2)                      \n\t"
            "flh            ft4, 52(t2)                      \n\t"
            "vfmul.vf       v20, v6, ft1                     \n\t"
            "vfmul.vf       v21, v6, ft2                     \n\t"
            "vfmul.vf       v22, v6, ft3                     \n\t"
            "vfmul.vf       v23, v6, ft4                     \n\t"
            "flh            ft1, 6(t2)                       \n\t"
            "flh            ft2, 22(t2)                      \n\t"
            "flh            ft3, 38(t2)                      \n\t"
            "flh            ft4, 54(t2)                      \n\t"
            "vfmul.vf       v24, v7, ft1                     \n\t"
            "vfmul.vf       v25, v7, ft2                     \n\t"
            "vfmul.vf       v26, v7, ft3                     \n\t"
            "vfmul.vf       v27, v7, ft4                     \n\t"
            "vfwmacc.vf     v28, fa3, v12                    \n\t"
            "vfwmacc.vf     v29, fa3, v13                    \n\t"
            "vfwmacc.vf     v30, fa3, v14                    \n\t"
            "vfwmacc.vf     v31, fa3, v15                    \n\t"
            "vfwmacc.vf     v28, fa3, v16                    \n\t"
            "vfwmacc.vf     v29, fa3, v17                    \n\t"
            "vfwmacc.vf     v30, fa3, v18                    \n\t"
            "vfwmacc.vf     v31, fa3, v19                    \n\t"
            "vfwmacc.vf     v28, fa3, v20                    \n\t"
            "vfwmacc.vf     v29, fa3, v21                    \n\t"
            "vfwmacc.vf     v30, fa3, v22                    \n\t"
            "vfwmacc.vf     v31, fa3, v23                    \n\t"
            "vfwmacc.vf     v28, fa3, v24                    \n\t"
            "vfwmacc.vf     v29, fa3, v25                    \n\t"
            "vfwmacc.vf     v30, fa3, v26                    \n\t"
            "vfwmacc.vf     v31, fa3, v27                    \n\t"
            "addi           t3, t3, 32                       \n\t"
            "addi           t2, t2, 8                        \n\t"
            "addi           t4, t4, -1                       \n\t"
            "bgtz           t4, _Q4K_ZP%=                    \n\t"
            "mv             s5, s7                           \n\t"

            "addi           t2, t6, %[A_SCALE_OFF]           \n\t"
            "flh            fa1, %[A_SCALE_AVG_OFF](t2)      \n\t"
            "vsetvli        t0, x0, e32, m1                  \n\t"
            "vmv.v.i        v18, 0                           \n\t"
            "vmv.v.i        v19, 0                           \n\t"
            "vmv.v.i        v20, 0                           \n\t"
            "vmv.v.i        v21, 0                           \n\t"
            "vmv.v.i        v22, 0                           \n\t"
            "vmv.v.i        v23, 0                           \n\t"
            "vmv.v.i        v26, 0                           \n\t"
            "vmv.v.i        v27, 0                           \n\t"
            "li             t4, 4                            \n\t"
            // Pair adjacent K32 blocks, with independent packed scales in v0 and v1.
            "_Q4K_SUB%=:                                     \n\t"
            "flh            fa0, 0(t2)                       \n\t"
            "flh            fa3, 8(t2)                       \n\t"
            "addi           t2, t2, 16                       \n\t"
            "vsetvli        t0, x0, e16, mf2                 \n\t"
            "vle16.v        v12, (s5)                        \n\t"
            "addi           t3, s5, %[B_SUBBLK_STRIDE]       \n\t"
            "vle16.v        v13, (t3)                        \n\t"
            "vl2r.v         v24, (t6)                        \n\t"
            "addi           t6, t6, 256                      \n\t"
            "fmul.h         fa2, fa0, %[HP16]                \n\t"
            "fmul.h         fa4, fa3, %[HP16]                \n\t"
            "vfmul.vf       v16, v12, fa0                    \n\t"
            "vfmul.vf       v17, v13, fa3                    \n\t"
            "vfmul.vf       v12, v12, fa2                    \n\t"
            "vfmul.vf       v13, v13, fa4                    \n\t"
            "vsetvli        t0, x0, e8, m1                   \n\t"
            "vpack.vv       v0, v12, v16, 3                  \n\t"
            "vpack.vv       v2, v13, v17, 3                  \n\t"
            "addi           t3, s5, 64                       \n\t"
            "vl4r.v         v4, (t3)                         \n\t"
            "addi           t3, s5, %[B_N1_PAYLOAD]          \n\t"
            "vl4r.v         v8, (t3)                         \n\t"
            "addi           s5, s5, %[B_2SUBBLK_STRIDE]      \n\t"
            "vupack.vv      v12, v24, v24, 2                 \n\t"
            "vupack.vv      v14, v25, v25, 2                 \n\t"
            "vmv1r.v        v1, v2                           \n\t"
            "vsetvli        t0, x0, e32, m1                  \n\t"
            "vmadotsu.hp    v18, v13, v4, v0, 0, i4          \n\t"
            "vmadotsu.hp    v19, v13, v5, v0, 1, i4          \n\t"
            "vmadotsu.hp    v20, v13, v6, v0, 2, i4          \n\t"
            "vmadotsu.hp    v21, v13, v7, v0, 3, i4          \n\t"
            "vmadotu.hp     v22, v12, v4, v0, 4, i4          \n\t"
            "vmadotu.hp     v23, v12, v5, v0, 5, i4          \n\t"
            "vmadotu.hp     v26, v12, v6, v0, 6, i4          \n\t"
            "vmadotu.hp     v27, v12, v7, v0, 7, i4          \n\t"
            "vmadotsu.hp    v18, v15, v8, v1, 0, i4          \n\t"
            "vmadotsu.hp    v19, v15, v9, v1, 1, i4          \n\t"
            "vmadotsu.hp    v20, v15, v10, v1, 2, i4         \n\t"
            "vmadotsu.hp    v21, v15, v11, v1, 3, i4         \n\t"
            "vmadotu.hp     v22, v14, v8, v1, 4, i4          \n\t"
            "vmadotu.hp     v23, v14, v9, v1, 5, i4          \n\t"
            "vmadotu.hp     v26, v14, v10, v1, 6, i4         \n\t"
            "vmadotu.hp     v27, v14, v11, v1, 7, i4         \n\t"
            "addi           t4, t4, -1                       \n\t"
            "bgtz           t4, _Q4K_SUB%=                   \n\t"
            "addi           t6, t6, %[A_GRP_TAIL_STEP]       \n\t"
            "vsetvli        t0, x0, e16, m1                  \n\t"
            "vfadd.vv       v18, v18, v22                    \n\t"
            "vfadd.vv       v19, v19, v23                    \n\t"
            "vfadd.vv       v20, v20, v26                    \n\t"
            "vfadd.vv       v21, v21, v27                    \n\t"
            "vpack.vv       v8, v18, v19, 1                  \n\t"
            "vpack.vv       v12, v20, v21, 1                 \n\t"
            "vpack.vv       v26, v8, v12, 2                  \n\t"
            "vfwmacc.vf     v28, fa1, v26                    \n\t"
            "vfwmacc.vf     v30, fa1, v27                    \n\t"

            "addi           s5, s5, %[B_ZP_AREA_BYTES]       \n\t"
            "mv             s7, s5                           \n\t"
            "addi           t5, t5, -1                       \n\t"
            "bgtz           t5, _Q4K_BLK%=                   \n\t"

            "vsetvli        t0, x0, e32, m1                  \n\t"
            "add            t2, %[LDC], %[DST]               \n\t"
            "vse32.v        v28, (%[DST])                    \n\t"
            "add            t3, %[LDC], t2                   \n\t"
            "vse32.v        v29, (t2)                        \n\t"
            "add            t2, %[LDC], t3                   \n\t"
            "vse32.v        v30, (t3)                        \n\t"
            "vse32.v        v31, (t2)                        \n\t"
            :
            : [A] "r"(quant_a_ptr), [B] "r"(b_tile), [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [BK] "r"(k_blks),
              [HP16] "f"(hp_scale_16), [HP0125] "f"(hp_scale_0125), [A_SCALE_OFF] "i"(a_scale_off),
              [A_SUM_OFF] "i"(a_sum_off), [A_SCALE_AVG_ABS] "i"(a_scale_avg_abs_off),
              [A_SCALE_AVG_OFF] "i"(a_scale_avg_off), [B_SUPERBLK_DATA_STRIDE] "i"(b_superblk_data_stride),
              [B_SCALE_BYTES] "i"(b_scale_bytes), [B_SUBBLK_STRIDE] "i"(b_subblk_stride),
              [B_ZP_SUBBLK_STRIDE] "i"(b_zp_subblk_stride), [B_ZP_AREA_BYTES] "i"(b_zp_area_bytes),
              [B_2SUBBLK_STRIDE] "i"(b_2subblk_stride), [B_N1_PAYLOAD] "i"(b_next_payload),
              [B_N3_PAYLOAD] "i"(b_3rd_payload), [A_SUBBLK_STRIDE] "i"(a_subblk_stride),
              [A_LOOP_STEP] "i"(a_loop_step), [A_GRP_TAIL_STEP] "i"(a_grp_tail_step)
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s5", "s6", "s7", "fa0", "fa1", "fa2", "fa3", "fa4",
              "fa5", "fa6", "fa7", "ft1", "ft2", "ft3", "ft4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
              "v27", "v28", "v29", "v30", "v31", "memory");
    }
}


static void gemm_q4k_m1(const uint8_t * quant_a_ptr,
                        const uint8_t * quant_b_data,
                        float *         c_ptr,
                        size_t          count_n,
                        size_t          k_blks) {
    constexpr size_t NB_COLS                = 32;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_data_stride = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // B stores K32 scale/payload subblocks, followed by zp[subblock][column].
    constexpr size_t b_zp_subblk_stride     = NB_COLS * sizeof(uint8_t);
    constexpr size_t b_zp_area_bytes        = b_zp_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t b_superblk_stride      = b_superblk_data_stride + b_zp_area_bytes;
    // A K256 row: 8 x [FP16 scale, 32-byte data], FP16 a_sum[8], FP16 average scale.
    constexpr size_t a_sum_off              = K_SUBBLKS_PER_SUPERBLK * (sizeof(_Float16) + k_subblk_len * sizeof(int8_t));
    constexpr size_t a_scale_avg_off        = a_sum_off + K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);
    constexpr size_t a_row_blk_stride       = a_scale_avg_off + sizeof(_Float16);

    const size_t   b_tile_stride   = k_blks * b_superblk_stride;
    const _Float16 hp_scale_0125   = (_Float16) 0.125f;

    for (size_t ni = 0; ni < count_n; ni += 32) {
        uint8_t * b_data = (uint8_t *) quant_b_data + (ni / NB_COLS) * b_tile_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = c_ptr + ni;

        asm volatile(
            "vsetvli        t0, x0, e16, m1                  \n\t"
            "vxor.vv        v31, v31, v31                    \n\t"
            "mv             t4, %[BK]                        \n\t"
            "li             t1, %[B_SUPERBLK_DATA_STRIDE]    \n\t"
            "add            s6, %[B], t1                     \n\t"
            "li             t0, 0x4c00 \n\t"  // FP16 16.
            "fmv.h.x        fa0, t0                          \n\t"

            ".align 4                                        \n\t"
            "BLK_LOOP%=:                                     \n\t"
            "li             t5, 4                            \n\t"
            "flh            ft1, %[A_SCALE_AVG_OFF](%[A])    \n\t"
            "fmul.h         ft2, ft1, %[HP0125]              \n\t"
            "addi           t6, %[A], %[A_SUM_OFF]           \n\t"

            "vsetvli        t0, x0, e16, m1                  \n\t"
            "vxor.vv        v16, v18, v18                    \n\t"
            "vxor.vv        v17, v18, v18                    \n\t"
            "vxor.vv        v18, v18, v18                    \n\t"
            "vxor.vv        v19, v18, v18                    \n\t"

            // Load two K32 payloads before issuing high and low nibble dots in the original order.
            "Q4K_INNER%=:                                    \n\t"
            "vsetvli        t0, x0, e16, mf2                 \n\t"
            "vle16.v        v8, (%[B])                       \n\t"
            "addi           %[B], %[B], 64                   \n\t"
            "vl4r.v         v4, (%[B])                       \n\t"
            "addi           %[B], %[B], 512                  \n\t"
            "vle16.v        v24, (%[B])                      \n\t"
            "addi           %[B], %[B], 64                   \n\t"
            "vl4r.v         v20, (%[B])                      \n\t"
            "addi           %[B], %[B], 512                  \n\t"
            "flh            fa1, 0(t6)                       \n\t"
            "flh            fa2, 2(t6)                       \n\t"
            "flh            ft0, 0(%[A])                     \n\t"
            "flh            ft3, 34(%[A])                    \n\t"
            "addi           t6, t6, 4                        \n\t"
            "addi           t2, %[A], 2                      \n\t"
            "addi           t3, %[A], 36                     \n\t"
            "addi           %[A], %[A], 68                   \n\t"
            "vsetvli        t0, x0, e8, mf4                  \n\t"
            "vle8.v         v3, (t2)                         \n\t"
            "vle8.v         v27, (t3)                        \n\t"
            "vle8.v         v10, (s6)                        \n\t"
            "addi           s6, s6, 32                       \n\t"
            "vle8.v         v11, (s6)                        \n\t"
            "addi           s6, s6, 32                       \n\t"
            "vfwcvt.f.xu.v  v12, v10                         \n\t"
            "vfwcvt.f.xu.v  v13, v11                         \n\t"
            "vsetvli        t0, x0, e16, mf2                 \n\t"
            "vfmul.vf       v8, v8, ft0                      \n\t"
            "vfmul.vf       v24, v24, ft3                    \n\t"
            "vfmul.vf       v9, v8, fa0                      \n\t"
            "vfmul.vf       v25, v24, fa0                    \n\t"
            "vfmul.vv       v12, v12, v8                     \n\t"
            "vfmul.vv       v13, v13, v24                    \n\t"
            "vfmul.vf       v12, v12, fa1                    \n\t"
            "vfmul.vf       v13, v13, fa2                    \n\t"
            "vsetvli        t0, x0, e8, m1                   \n\t"
            "vpack.vv       v0, v8, v9, 3                    \n\t"
            "vpack.vv       v14, v24, v25, 3                 \n\t"
            "vmv1r.v        v1, v14                          \n\t"
            "vsrl.vi        v28, v3, 4                       \n\t"
            "vsrl.vi        v29, v27, 4                      \n\t"
            "vsetvli        t0, x0, e16, m1                  \n\t"
            "vnpack4.vv     v2, v3, v3, 3                    \n\t"
            "vnpack4.vv     v26, v27, v27, 3                 \n\t"
            "vnpack4.vv     v3, v28, v28, 3                  \n\t"
            "vnpack4.vv     v27, v29, v29, 3                 \n\t"
            "vmadotsu.hp    v16, v3, v4, v0, 4, i4           \n\t"
            "vmadotsu.hp    v17, v3, v5, v0, 5, i4           \n\t"
            "vmadotsu.hp    v18, v3, v6, v0, 6, i4           \n\t"
            "vmadotsu.hp    v19, v3, v7, v0, 7, i4           \n\t"
            "vmadotu.hp     v16, v2, v4, v0, 0, i4           \n\t"
            "vmadotu.hp     v17, v2, v5, v0, 1, i4           \n\t"
            "vmadotu.hp     v18, v2, v6, v0, 2, i4           \n\t"
            "vmadotu.hp     v19, v2, v7, v0, 3, i4           \n\t"
            "vmadotsu.hp    v16, v27, v20, v1, 4, i4         \n\t"
            "vmadotsu.hp    v17, v27, v21, v1, 5, i4         \n\t"
            "vmadotsu.hp    v18, v27, v22, v1, 6, i4         \n\t"
            "vmadotsu.hp    v19, v27, v23, v1, 7, i4         \n\t"
            "vmadotu.hp     v16, v26, v20, v1, 0, i4         \n\t"
            "vmadotu.hp     v17, v26, v21, v1, 1, i4         \n\t"
            "vmadotu.hp     v18, v26, v22, v1, 2, i4         \n\t"
            "vmadotu.hp     v19, v26, v23, v1, 3, i4         \n\t"
            "vsetvli        t0, x0, e16, mf2                 \n\t"
            "vfwmacc.vf     v31, ft2, v12                    \n\t"
            "vfwmacc.vf     v31, ft2, v13                    \n\t"
            "vsetvli        t0, x0, e16, m1                  \n\t"
            "addi           t5, t5, -1                       \n\t"
            "bgtz           t5, Q4K_INNER%=                  \n\t"

            "vpack.vv       v8, v16, v17, 1                  \n\t"
            "vpack.vv       v12, v18, v19, 1                 \n\t"
            "vpack.vv       v20, v8, v12, 2                  \n\t"

            "vsetvli        t0, x0, e16, mf2                 \n\t"
            "addi           t4, t4, -1                       \n\t"
            "vfwmacc.vf     v31, ft1, v20                    \n\t"

            "addi           %[A], t6, %[A_ROW_TAIL]          \n\t"
            "addi           %[B], %[B], %[B_ZP_AREA_BYTES]   \n\t"
            "add            s6, %[B], t1                     \n\t"

            "bgtz           t4, BLK_LOOP%=                   \n\t"

            "vsetvli        t0, x0, e32, m1                  \n\t"
            "vse32.v        v31, (%[DST])                    \n\t"
            : [A] "+&r"(a_data), [B] "+&r"(b_data)
            : [DST] "r"(dst_c), [BK] "r"(k_blks), [HP0125] "f"(hp_scale_0125),
              [A_SUM_OFF] "i"(a_sum_off), [A_SCALE_AVG_OFF] "i"(a_scale_avg_off), [A_ROW_TAIL] "i"(a_row_blk_stride - a_scale_avg_off),
              [B_SUPERBLK_DATA_STRIDE] "i"(b_superblk_data_stride), [B_SCALE_BYTES] "i"(b_scale_bytes),
              [B_PAYLOAD] "i"(b_subblk_payload), [B_ZP_SUBBLK_STRIDE] "i"(b_zp_subblk_stride),
              [B_ZP_AREA_BYTES] "i"(b_zp_area_bytes)
            : "t0", "t1", "t2", "t3", "ft3", "fa2", "t4", "t5", "t6", "s6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
              "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
              "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "ft0", "ft1", "ft2", "memory");
    }
}

size_t gemm_q4k_k256(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc) {
    GGML_ASSERT(blk_len == 256 && quant_b_zp && count_n % 32 == 0);
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4_al);
        gemm_q4k_m4(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    GGML_ASSERT(ap == a_pack::r1);
    gemm_q4k_m1(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks);
    return 1;
}

// K256 Q4_K tails keep the two independent r1 scales and FP32 sums.
// Load each B panel and its zero points once for both rows. Retain M1's
// signed high nibble then unsigned low nibble accumulation order.
size_t gemm_i8i4_k256_rows(a_pack           ap,
                          size_t           blk_len,
                          const uint8_t ** quant_a_ptr,
                          const uint8_t *  quant_b_data,
                          const uint8_t *  quant_b_zp,
                          float **         c_ptr,
                          size_t           count_m,
                          size_t           count_n,
                          size_t           k_blks,
                          size_t           ldc) {
    GGML_ASSERT(ap == a_pack::r1 && blk_len == 256 && quant_b_zp && count_n % 32 == 0);

    constexpr size_t NB_COLS                = 32;
    constexpr size_t k_subblk_len           = 32;
    constexpr size_t K_SUBBLKS_PER_SUPERBLK = BLOCK_QNK_LEN / k_subblk_len;
    constexpr size_t b_scale_bytes          = NB_COLS * sizeof(_Float16);
    constexpr size_t b_subblk_payload       = NB_COLS * k_subblk_len / 2 * sizeof(uint8_t);
    constexpr size_t b_subblk_stride        = b_scale_bytes + b_subblk_payload;
    constexpr size_t b_superblk_data_stride = b_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    // B stores K32 scale/payload subblocks, followed by zp[subblock][column].
    constexpr size_t b_zp_subblk_stride     = NB_COLS * sizeof(uint8_t);
    constexpr size_t b_zp_area_bytes        = b_zp_subblk_stride * K_SUBBLKS_PER_SUPERBLK;
    constexpr size_t b_superblk_stride      = b_superblk_data_stride + b_zp_area_bytes;
    // A K256 row: 8 x [FP16 scale, 32-byte data], FP16 a_sum[8], FP16 average scale.
    constexpr size_t a_sum_off              = K_SUBBLKS_PER_SUPERBLK * (sizeof(_Float16) + k_subblk_len * sizeof(int8_t));
    constexpr size_t a_scale_avg_off        = a_sum_off + K_SUBBLKS_PER_SUPERBLK * sizeof(_Float16);

    const size_t   b_tile_stride   = k_blks * b_superblk_stride;
    const _Float16 hp_scale_0125   = (_Float16) 0.125f;

    for (size_t ni = 0; ni < count_n; ni += 32) {
        const uint8_t * b = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        const uint8_t * a0 = quant_a_ptr[0];
        const uint8_t * a1 = quant_a_ptr[1];
        asm volatile(
            "vsetvli        t0, x0, e32, m1                \n\t"
            "vmv.v.i        v30, 0                         \n\t"
            "vmv.v.i        v31, 0                         \n\t"
            "mv             t4, %[BK]                      \n\t"
            "li             t1, %[DATA]                    \n\t"
            "li             t0, 0x4c00                     \n\t"
            "fmv.h.x        fa0, t0                        \n\t"
            ".align         4                              \n\t"
            ".Lpair_blk%=:                                 \n\t"
            "add            s6, %[B], t1                   \n\t"
            "li             t5, 8                          \n\t"
            "flh            ft1, %[AVG](%[A])              \n\t"
            "flh            ft3, %[AVG](%[C])              \n\t"
            "fmul.h         ft2, ft1, %[S]                 \n\t"
            "fmul.h         ft4, ft3, %[S]                 \n\t"
            "addi           t6, %[A], %[SUM]               \n\t"
            "addi           t3, %[C], %[SUM]               \n\t"
            "vsetvli        t0, x0, e16, m1                \n\t"
            "vmv.v.i        v16, 0                         \n\t"
            "vmv.v.i        v17, 0                         \n\t"
            "vmv.v.i        v18, 0                         \n\t"
            "vmv.v.i        v19, 0                         \n\t"
            "vmv.v.i        v20, 0                         \n\t"
            "vmv.v.i        v21, 0                         \n\t"
            "vmv.v.i        v22, 0                         \n\t"
            "vmv.v.i        v23, 0                         \n\t"
            ".Lpair_k%=:                                   \n\t"
            "flh            ft0, (%[A])                    \n\t"
            "flh            ft5, (%[C])                    \n\t"
            "flh            fa1, (t6)                      \n\t"
            "flh            fa2, (t3)                      \n\t"
            "addi           t6, t6, 2                      \n\t"
            "addi           t3, t3, 2                      \n\t"
            "addi           %[A], %[A], 2                  \n\t"
            "addi           %[C], %[C], 2                  \n\t"
            "vsetvli        t0, x0, e16, mf2               \n\t"
            "vle16.v        v8, (%[B])                     \n\t"
            "addi           %[B], %[B], 64                 \n\t"
            "vl4r.v         v4, (%[B])                     \n\t"
            "addi           %[B], %[B], 512                \n\t"
            "vfmul.vf       v9, v8, ft0                    \n\t"
            "vfmul.vf       v10, v8, ft5                   \n\t"
            "vsetvli        t0, x0, e8, mf4                \n\t"
            "vle8.v         v11, (s6)                      \n\t"
            "addi           s6, s6, 32                     \n\t"
            "vle8.v         v3, (%[A])                     \n\t"
            "vle8.v         v27, (%[C])                    \n\t"
            "vfwcvt.f.xu.v  v12, v11                       \n\t"
            "addi           %[A], %[A], 32                 \n\t"
            "addi           %[C], %[C], 32                 \n\t"
            "vsetvli        t0, x0, e16, mf2               \n\t"
            "vfmul.vv       v13, v12, v9                   \n\t"
            "vfmul.vv       v14, v12, v10                  \n\t"
            "vfmul.vf       v8, v9, fa0                    \n\t"
            "vfmul.vf       v11, v10, fa0                  \n\t"
            "vfmul.vf       v13, v13, fa1                  \n\t"
            "vfmul.vf       v14, v14, fa2                  \n\t"
            "vfwmacc.vf     v30, ft2, v13                  \n\t"
            "vfwmacc.vf     v31, ft4, v14                  \n\t"
            "vsetvli        t0, x0, e8, m1                 \n\t"
            "vpack.vv       v0, v9, v8, 3                  \n\t"
            "vpack.vv       v24, v10, v11, 3               \n\t"
            "vmv1r.v        v1, v24                        \n\t"
            "vsrl.vi        v28, v3, 4                     \n\t"
            "vsrl.vi        v29, v27, 4                    \n\t"
            "vsetvli        t0, x0, e16, m1                \n\t"
            "vnpack4.vv     v2, v3, v3, 3                  \n\t"
            "vnpack4.vv     v3, v28, v28, 3                \n\t"
            "vnpack4.vv     v26, v27, v27, 3               \n\t"
            "vnpack4.vv     v27, v29, v29, 3               \n\t"
            "vmadotsu.hp    v16, v3, v4, v0, 4, i4         \n\t"
            "vmadotsu.hp    v17, v3, v5, v0, 5, i4         \n\t"
            "vmadotsu.hp    v18, v3, v6, v0, 6, i4         \n\t"
            "vmadotsu.hp    v19, v3, v7, v0, 7, i4         \n\t"
            "vmadotsu.hp    v20, v27, v4, v1, 4, i4        \n\t"
            "vmadotsu.hp    v21, v27, v5, v1, 5, i4        \n\t"
            "vmadotsu.hp    v22, v27, v6, v1, 6, i4        \n\t"
            "vmadotsu.hp    v23, v27, v7, v1, 7, i4        \n\t"
            "vmadotu.hp     v16, v2, v4, v0, 0, i4         \n\t"
            "vmadotu.hp     v17, v2, v5, v0, 1, i4         \n\t"
            "vmadotu.hp     v18, v2, v6, v0, 2, i4         \n\t"
            "vmadotu.hp     v19, v2, v7, v0, 3, i4         \n\t"
            "vmadotu.hp     v20, v26, v4, v1, 0, i4        \n\t"
            "vmadotu.hp     v21, v26, v5, v1, 1, i4        \n\t"
            "vmadotu.hp     v22, v26, v6, v1, 2, i4        \n\t"
            "vmadotu.hp     v23, v26, v7, v1, 3, i4        \n\t"
            "addi           t5, t5, -1                     \n\t"
            "bgtz           t5, .Lpair_k%=                 \n\t"
            "vpack.vv       v8, v16, v17, 1                \n\t"
            "vpack.vv       v12, v18, v19, 1               \n\t"
            "vpack.vv       v16, v20, v21, 1               \n\t"
            "vpack.vv       v18, v22, v23, 1               \n\t"
            "vpack.vv       v20, v8, v12, 2                \n\t"
            "vpack.vv       v24, v16, v18, 2               \n\t"
            "vsetvli        t0, x0, e16, mf2               \n\t"
            "vfwmacc.vf     v30, ft1, v20                  \n\t"
            "vfwmacc.vf     v31, ft3, v24                  \n\t"
            "addi           %[A], t6, 2                    \n\t"
            "addi           %[C], t3, 2                    \n\t"
            "addi           %[B], %[B], %[ZP]              \n\t"
            "addi           t4, t4, -1                     \n\t"
            "bgtz           t4, .Lpair_blk%=               \n\t"
            "vsetvli        t0, x0, e32, m1                \n\t"
            "vse32.v        v30, (%[D0])                   \n\t"
            "vse32.v        v31, (%[D1])                   \n\t"
            : [A] "+&r"(a0), [C] "+&r"(a1), [B] "+&r"(b)
            : [D0] "r"(c_ptr[0] + ni), [D1] "r"(c_ptr[1] + ni), [BK] "r"(k_blks), [S] "f"(hp_scale_0125),
              [DATA] "i"(b_superblk_data_stride), [SUM] "i"(a_sum_off), [AVG] "i"(a_scale_avg_off),
              [ZP] "i"(b_zp_area_bytes)
            : "t0", "t1", "t3", "t4", "t5", "t6", "s6", "fa0", "fa1", "fa2", "ft0", "ft1", "ft2", "ft3",
              "ft4", "ft5", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
              "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
              "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
    }
    return 2;
}

void gemm_kernel_i8i5_m1(const uint8_t * quant_a_ptr,
                         const uint8_t * quant_b_data,
                         const uint8_t * quant_b_zp,
                         float *         c_ptr,
                         size_t          count_n,
                         size_t          k_blks) {
    constexpr size_t blk_len = 32;
    // =========================================================================
    // i8i5: 8-bit activation × 5-bit weight (4-bit low + 1-bit high mask)
    //
    // B layout per N32K32 k-block (no-zp):
    //   [0  .. 63 ] : scale_fp16 × 32              (64B)
    //   [64 .. 191] : Bh i1-high-bit  × 32N × 32K  (128B = 1 VRF)
    //   [192.. 703] : Bs i4-low-nibble × 32N × 32K (512B = 4 VRF)
    //   Total: 704B per k-block stride
    //
    // B layout per N32K32 k-block (with-zp):
    //   [0  .. 63 ] : scale_fp16 × 32              (64B)
    //   [64 .. 95 ] : zp_uint8 × 32                (32B)
    //   [96 .. 223] : Bh i1-high-bit  × 32N × 32K  (128B = 1 VRF)
    //   [224.. 735] : Bs i4-low-nibble × 32N × 32K (512B = 4 VRF)
    //   Total: 736B per k-block stride
    //
    // Bh format per N8K32 sub-block (32B):
    //   K rows × N cols × 1bit packed as bytes (8 cols per byte, K groups of 4B)
    //   Byte k gives 8 mask bits for columns N7..N0 at k-th K-element.
    //
    // Computation:
    //   B5bit_signed = (Bs | (Bh << 4)) - zp
    //   dot(A, B5) = dot(A, Bs_u4) + 16*dot(A, Bh_u1) - zp*asum
    //   No-zp: implicit zp = 16 (unsigned [0..31] centered at 16)
    //   With-zp: explicit zp from data
    //
    // =========================================================================

    if (quant_b_zp == NULL) {
        for (size_t n = 0; n < count_n; n += 32) {
            size_t    nblks         = (count_n - n) > 32 ? 32 : count_n - n;
            // i8i5 no-zp: per column per k-block stride = fp16(2B) + i4(16B) + i1(4B) = 22B
            uint8_t * QuantBDataPtr = (uint8_t *) quant_b_data +      //
                                      n * k_blks * (blk_len / 8) +    // Bh i1 mask: n×k_blks×4
                                      n * k_blks * blk_len / 2 +      // Bs i4 data: n×k_blks×16
                                      n * k_blks * sizeof(_Float16);  // scale: n×k_blks×2
            float * CPtr = c_ptr + n;
            size_t  cnt  = k_blks;

            // A format (same as i8i4):
            //   || scl(fp32,4B) | asum(int16,2B) | data(int8,32B) || × k_blks
            //
            // Register map:
            //   t3 = k_blks loop counter   t4 = nblks (tail)
            //   t2 = A asum (int16) << 4   f0 = A scale (fp32)
            //   s2 = pA (scale/asum)       s3 = pA data
            //   s4 = pB scales (fp16×32)
            //   s5 = pB Bh (i1 mask, 128B)
            //   s6 = pB Bs (i4 packed, 512B)
            //   s7 = pC
            //   v3  = fp32 accumulator (N32)
            //   v2  = B scales fp16 (loaded as bytes; later widened)
            //   v0  = Bh mask bytes (also used as v0.t mask after load)
            //   v1  = A int8 (K32)
            //   v8..v15 / v16..v23 = Bs unpack/pack temporaries (build b5bit bytes)
            //   v24/v26/v28/v30    = int32 dot accumulators & packing temps

            __asm__ volatile(
                "mv           t3, %[BCK]              \n\t"  // t3 = k_blks
                "mv           t4, %[NBLKS]            \n\t"  // t4 = nblks (tail guard)

                // ---- pre-loop: init fp16 constants in e16 m1 context ----
                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmv.v.i      v0, 1                   \n\t"  // v0 = int16(1)
                "vfcvt.f.x.v  v0, v0                  \n\t"  // v0  = 1.0_fp16
                "vxor.vv      v3, v16, v16            \n\t"

                // ---- pointer setup ----
                "mv           s2, %[pA]               \n\t"  // s2 = pA (scale, fp32)
                "addi         s3, %[pA], 4+2          \n\t"  // s3 = pA data (skip scale+asum)
                "mv           s4, %[pB]               \n\t"  // s4 = pBSCL
                "addi         s5, %[pB], 32*2         \n\t"  // s5 = pBh  (pB + 64B scale)
                "addi         s6, %[pB], 32*2+128     \n\t"  // s6 = pBs  (pB + 64 + 128 = pB+192)
                "mv           s7, %[pC]               \n\t"  // s7 = pC

                // =====================================================================
                // K-block loop: each iteration processes one N32×K32 block
                // Stride per k-block = 704B = 64(scl) + 512(Bs) + 128(Bh)
                // =====================================================================
                ".align 4                             \n\t"
                "BLK_LPST%=:                          \n\t"

                // ---- load Bs (512B = 4 VRF) from s6, advance s6 by 704 ----
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vl4r.v       v8, (s6)                \n\t"  // v8..v11 = Bs N32K32 i4
                "addi         s6, s6, 128*4+128+64    \n\t"  // s6 += 704 (512+128+64)

                // ---- load B scale (64B = 32×fp16) from s4, advance s4 by 704 ----
                "vsetvli      t0, x0, e8, mf2         \n\t"
                "vle8.v       v2, (s4)                \n\t"  // v2 = scale_fp16 × 32
                "addi         s4, s4, 64+128*4+128    \n\t"  // s4 += 704 (64+512+128)

                // ---- load Bh (128B = 1 VRF) from s5, advance s5 by 704 ----
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vle8.v       v0, (s5)                \n\t"  // v0 = Bh N32K32 1-bit packed
                "addi         s5, s5, 128+64+128*4    \n\t"  // s5 += 704 (128+64+512)

                // ---- load A data (32B = K32 int8) from s3 ----
                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vle8.v       v1, (s3)                \n\t"  // v1 = A M1K32 int8
                "addi         s3, s3, 32+6            \n\t"  // s3 += 38 (data + scl + asum)

                // ---- load A scale (fp32) and asum (int16) from s2 ----
                "flw          f0, (s2)                \n\t"  // f0 = A scale (fp32)
                "lh           t2, 4(s2)               \n\t"  // t2 = A asum (int16)
                "addi         s2, s2, 6+32            \n\t"  // s2 += 38

                //// ---- A nibble unpacking ----
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vand.vi      v12, v8, 0xF            \n\t"  //8bit(lo4) //[8*32]
                "vand.vi      v13, v9, 0xF            \n\t"
                "vand.vi      v14, v10, 0xF           \n\t"
                "vand.vi      v15, v11, 0xF           \n\t"
                "vsrl.vi      v8, v8, 4               \n\t"  //8bit(hi4)
                "vsrl.vi      v9, v9, 4               \n\t"
                "vsrl.vi      v10, v10, 4             \n\t"
                "vsrl.vi      v11, v11, 4             \n\t"

                "slli         t2, t2, 4               \n\t"  // a_sum * 16;
                // [4*32]*2
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vpack.vv     v16, v12, v8, 0         \n\t"
                "vpack.vv     v18, v13, v9, 0         \n\t"
                "vpack.vv     v20, v14, v10, 0        \n\t"
                "vpack.vv     v22, v15, v11, 0        \n\t"

                "li           t1, 16                  \n\t"
                "vsetvli      t0, x0, e8, m8          \n\t"
                "vadd.vx      v16, v16, t1, v0.t      \n\t"

                // [4*32]*2 -> [8*16]
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vupack.vv    v8, v16, v17, 1         \n\t"
                "vupack.vv    v10, v18, v19, 1        \n\t"
                "vupack.vv    v12, v20, v21, 1        \n\t"
                "vupack.vv    v14, v22, v23, 1        \n\t"

                "vsetvli      t0, x0, e64, m1         \n\t"
                "vslidedown.vi  v16, v1, 2            \n\t"

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e32, m1 \n\t"
                "vxor.vv        v24, v16, v16   \n\t"
                "vxor.vv        v26, v16, v16   \n\t"
                "vxor.vv        v28, v16, v16   \n\t"
                "vxor.vv        v30, v16, v16   \n\t"

                // ---- i8 main dot products ----
                // vmadot: A × unsigned Bh × 16 → fp16 accumulate
                "vmadot       v24, v1, v8, i8         \n\t"  // N0..7
                "vmadot       v26, v1, v10, i8        \n\t"  // N8..15
                "vmadot       v28, v1, v12, i8        \n\t"  // N16..23
                "vmadot       v30, v1, v14, i8        \n\t"  // N24..31
                //// vmadot: A × unsigned Bh × 1 → fp16 accumulate
                "vmadot       v24, v16, v9, i8        \n\t"  // N0..7
                "vmadot       v26, v16, v11, i8       \n\t"  // N8..15
                "vmadot       v28, v16, v13, i8       \n\t"  // N16..23
                "vmadot       v30, v16, v15, i8       \n\t"  // N24..31

                "vsetvli      t0, x0, e32, m1         \n\t"
                "vpack.vv     v16, v24, v26, 2        \n\t"  // v16 = N0..15
                "vpack.vv     v18, v28, v30, 2        \n\t"  // v18 = N16..31
                "vpack.vv     v24, v16, v18, 3        \n\t"  // v24 = N0..31

                "vadd.vx      v24, v24, t2            \n\t"
                // b_scale fp16 -> fp32
                "vsetvli      t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v v28, v2                 \n\t"

                // a_scale * b_scale;
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vfcvt.f.x.v  v26, v24                \n\t"
                "vfmul.vf     v30, v28, f0            \n\t"
                "vsetvli      t0, x0, e32, m1         \n\t"
                // static_cast<float>(qsum) * a_scale * b_scale;
                "vfmacc.vv    v3, v30, v26            \n\t"

                "addi         t3, t3, -1              \n\t"
                "bgtz         t3, BLK_LPST%=          \n\t"
                "BLK_LPND%=:                          \n\t"
                "vsetvli      t0, %[NBLKS], e32, m1   \n\t"
                "vse32.v      v3, (%[pC])             \n\t"
                "FUNC_END%=:                          \n\t"

                :
                : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
                : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6", "s7", "v0", "v1",
                  "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v16", "v17", "v18", "v19",
                  "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        }
    } else {
        for (size_t n = 0; n < count_n; n += 32) {
            size_t    nblks         = (count_n - n) > 32 ? 32 : count_n - n;
            // i8i5 with-zp: per column per k-block stride = fp16(2B)+zp(1B)+i4(16B)+i1(4B)=23B
            uint8_t * QuantBDataPtr = (uint8_t *) quant_b_data +      //
                                      n * k_blks * blk_len / 2 +      // Bs i4: n×k_blks×16
                                      n * k_blks * (blk_len / 8) +    // Bh i1: n×k_blks×4
                                      n * k_blks * sizeof(uint8_t) +  // zp: n×k_blks×1
                                      n * k_blks * sizeof(_Float16);  // scale: n×k_blks×2
            float * CPtr = c_ptr + n;
            size_t  cnt  = k_blks;

            // A format (same as i8i4):
            //   || scl(fp32,4B) | asum(int16,2B) | data(int8,32B) || × k_blks
            //
            // Register map:
            //   t3 = k_blks loop counter   t4 = nblks (tail)
            //   t2 = A asum (int16) << 4   f0 = A scale (fp32)
            //   s2 = pA (scale/asum)       s3 = pA data
            //   s4 = pB scales (fp16×32); 每个 k-block 先 +64 指向 zp，再 +672 到下一个 block
            //   s5 = pB Bh (i1 mask, 128B) (offset +96)
            //   s6 = pB Bs (i4 packed, 512B) (offset +224)
            //   s7 = pC
            //   v3  = fp32 accumulator (N32)
            //   v2  = B scales fp16 (loaded as bytes; later widened)
            //   v0  = Bh mask bytes (also used as v0.t mask after load)
            //   v1  = A int8 (K32) / later reused to hold Bzp bytes
            //   v8..v15 / v16..v23 = Bs unpack/pack temporaries (build b5bit bytes)
            //   v24/v26/v28/v30    = int32 dot accumulators & packing temps

            __asm__ volatile(
                "mv           t3, %[BCK]              \n\t"  // t3 = k_blks
                "mv           t4, %[NBLKS]            \n\t"  // t4 = nblks (tail guard)

                // ---- pre-loop: init fp16 constants in e16 m1 context ----
                "vsetvli      t0, x0, e16, m1         \n\t"
                "vmv.v.i      v0, 1                   \n\t"  // v0 = int16(1)
                "vfcvt.f.x.v  v0, v0                  \n\t"  // v0  = 1.0_fp16
                "vxor.vv      v3, v16, v16            \n\t"

                // ---- pointer setup ----
                "mv           s2, %[pA]               \n\t"  // s2 = pA (scale, fp32)
                "addi         s3, %[pA], 4+2          \n\t"  // s3 = pA data (skip scale+asum)
                "mv           s4, %[pB]               \n\t"  // s4 = pBSCL
                "addi         s5, %[pB], 32*3         \n\t"  // s5 = pBh  (pB + 64B scale + 32B zp = pB+96)
                "addi         s6, %[pB], 32*3+128     \n\t"  // s6 = pBs  (pB + 96 + 128 = pB+224)
                "mv           s7, %[pC]               \n\t"  // s7 = pC

                // =====================================================================
                // K-block loop: each iteration processes one N32×K32 block
                // Stride per k-block = 736B = 64(scale) + 32(zp) + 128(Bh) + 512(Bs)
                // =====================================================================
                ".align 4                             \n\t"
                "BLK_LPST%=:                          \n\t"

                // ---- load Bs (512B = 4 VRF) from s6, advance s6 by 736 ----
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vl4r.v       v8, (s6)                \n\t"  // v8..v11 = Bs N32K32 i4
                "addi         s6, s6, 128*4+128+96    \n\t"  // s6 += 736 (512+128+96)

                // ---- load B scale (64B = 32×fp16) from s4; then s4 points to zp[32] ----
                "vsetvli      t0, x0, e8, mf2         \n\t"
                "vle8.v       v2, (s4)                \n\t"  // v2 = scale_fp16 × 32
                "addi         s4, s4, 64              \n\t"  // s4 += 64 (now points to zp)

                // ---- load Bh (128B = 1 VRF) from s5, advance s5 by 736 ----
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vle8.v       v0, (s5)                \n\t"  // v0 = Bh N32K32 1-bit packed
                "addi         s5, s5, 128+96+128*4    \n\t"  // s5 += 736 (128+96+512)

                // ---- load A data (32B = K32 int8) from s3 ----
                "vsetvli      t0, x0, e8, mf4         \n\t"
                "vle8.v       v1, (s3)                \n\t"  // v1 = A M1K32 int8
                "addi         s3, s3, 32+6            \n\t"  // s3 += 38 (data + scl + asum)

                // ---- load A scale (fp32) and asum (int16) from s2 ----
                "flw          f0, (s2)                \n\t"  // f0 = A scale (fp32)
                "lh           t2, 4(s2)               \n\t"  // t2 = A asum (int16)
                "addi         s2, s2, 6+32            \n\t"  // s2 += 38

                //// ---- A nibble unpacking ----
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vand.vi      v12, v8, 0xF            \n\t"  //8bit(lo4) //[8*32]
                "vand.vi      v13, v9, 0xF            \n\t"
                "vand.vi      v14, v10, 0xF           \n\t"
                "vand.vi      v15, v11, 0xF           \n\t"
                "vsrl.vi      v8, v8, 4               \n\t"  //8bit(hi4)
                "vsrl.vi      v9, v9, 4               \n\t"
                "vsrl.vi      v10, v10, 4             \n\t"
                "vsrl.vi      v11, v11, 4             \n\t"

                // [4*32]*2
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vpack.vv     v16, v12, v8, 0         \n\t"
                "vpack.vv     v18, v13, v9, 0         \n\t"
                "vpack.vv     v20, v14, v10, 0        \n\t"
                "vpack.vv     v22, v15, v11, 0        \n\t"

                "li           t1, 16                  \n\t"
                "vsetvli      t0, x0, e8, m8          \n\t"
                "vadd.vx      v16, v16, t1, v0.t      \n\t"

                // [4*32]*2 -> [8*16]
                "vsetvli      t0, x0, e8, m1          \n\t"
                "vupack.vv    v8, v16, v17, 1         \n\t"
                "vupack.vv    v10, v18, v19, 1        \n\t"
                "vupack.vv    v12, v20, v21, 1        \n\t"
                "vupack.vv    v14, v22, v23, 1        \n\t"

                "vsetvli      t0, x0, e64, m1         \n\t"
                "vslidedown.vi  v16, v1, 2            \n\t"

                "vsetvli      t0, x0, e32, m1         \n\t"
                "vxor.vv      v24, v16, v16           \n\t"
                "vxor.vv      v26, v16, v16           \n\t"
                "vxor.vv      v28, v16, v16           \n\t"
                "vxor.vv      v30, v16, v16           \n\t"

                // ---- i8 main dot products ----
                // vmadot: A × unsigned Bh × 16 → fp16 accumulate
                "vmadot       v24, v1, v8, i8         \n\t"  // N0..7
                "vmadot       v26, v1, v10, i8        \n\t"  // N8..15
                "vmadot       v28, v1, v12, i8        \n\t"  // N16..23
                "vmadot       v30, v1, v14, i8        \n\t"  // N24..31
                // vmadot: A × unsigned Bh × 1 → fp16 accumulate
                "vmadot       v24, v16, v9, i8        \n\t"  // N0..7
                "vmadot       v26, v16, v11, i8       \n\t"  // N8..15
                "vmadot       v28, v16, v13, i8       \n\t"  // N16..23
                "vmadot       v30, v16, v15, i8       \n\t"  // N24..31

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vle8.v       v1, (s4)                \n\t"  // Bzp
                "addi         s4, s4, 32+128*4+128    \n\t"

                "vsetvli      t0, x0, e8, m1          \n\t"
                "vpack.vv     v16, v24, v26, 2        \n\t"  // v16 = N0..15
                "vpack.vv     v18, v28, v30, 2        \n\t"  // v18 = N16..31
                "vpack.vv     v24, v16, v18, 3        \n\t"  // v24 = N0..31

                "vwaddu.vx    v28, v1, x0             \n\t"  // uint8 -> uint16

                "vsetvli      t0, x0, e16, m1         \n\t"
                "vwmul.vx     v30, v28, t2            \n\t"

                // b_scale fp16 -> fp32
                "vsetvli      t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v v28, v2                 \n\t"
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vadd.vv      v24, v24, v30           \n\t"

                // a_scale * b_scale;
                "vsetvli      t0, x0, e32, m1         \n\t"
                "vfmul.vf     v30, v28, f0            \n\t"
                "vfcvt.f.x.v  v26, v24                \n\t"
                "vsetvli      t0, x0, e32, m1         \n\t"
                // static_cast<float>(qsum) * a_scale * b_scale;
                "vfmacc.vv    v3, v30, v26            \n\t"

                "addi         t3, t3, -1              \n\t"
                "bgtz         t3, BLK_LPST%=          \n\t"
                "BLK_LPND%=:                          \n\t"
                "vsetvli      t0, %[NBLKS], e32, m1   \n\t"
                "vse32.v      v3, (%[pC])             \n\t"
                "FUNC_END%=:                          \n\t"
                :
                : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
                : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6", "s7", "v0", "v1",
                  "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v16", "v17", "v18", "v19",
                  "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
        }
    }
}

void gemm_kernel_i8i5_m4(const uint8_t * quant_a_ptr,
                         const uint8_t * quant_b_data,
                         const uint8_t * quant_b_zp,
                         float *         c_ptr,
                         size_t          count_n,
                         size_t          k_blks,
                         size_t          ldc) {
    constexpr size_t K_BLK_LEN        = 32;
    constexpr size_t NB_COLS          = 32;

    // This kernel computes a 4x32 output tile. For each K32 block we decode the
    // packed Q5 weights once and reuse the decoded vectors across the 4 A rows.
    constexpr size_t B_SCALE_BYTES    = NB_COLS * sizeof(_Float16);
    constexpr size_t B_ZP_BYTES       = NB_COLS * sizeof(uint8_t);
    constexpr size_t B_QH_BYTES       = NB_COLS * K_BLK_LEN / 8 * sizeof(uint8_t);
    constexpr size_t B_QS_BYTES       = NB_COLS * K_BLK_LEN / 2 * sizeof(uint8_t);
    constexpr size_t B_Q50_BLK_STRIDE = B_SCALE_BYTES + B_QH_BYTES + B_QS_BYTES;
    constexpr size_t B_Q51_BLK_STRIDE = B_SCALE_BYTES + B_ZP_BYTES + B_QH_BYTES + B_QS_BYTES;
    constexpr size_t A_DATA_OFF       = 4 * (sizeof(float) + sizeof(int16_t));
    constexpr size_t A_BLK_STRIDE     = A_DATA_OFF + 4 * K_BLK_LEN * sizeof(int8_t);
    static_assert(B_Q50_BLK_STRIDE == sizeof(nrow_block_q5_0<NB_COLS>) &&
                  B_Q51_BLK_STRIDE == sizeof(nrow_block_q5_1<NB_COLS>), "Q5 packed block layout");

    if (quant_b_zp) {
        // Q5_1 block layout per K32/N32 tile:
        //   [scale_fp16 x 32][zp_u8 x 32][qh high-bit mask x 128B][qs low nibbles x 512B]
        for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
            size_t    nb_real = std::min<size_t>(NB_COLS, count_n - ni);
            uint8_t * b_data  = (uint8_t *) quant_b_data + (ni / NB_COLS) * k_blks * B_Q51_BLK_STRIDE;
            uint8_t * a_data  = (uint8_t *) quant_a_ptr;
            float *   dst_c   = c_ptr + ni;
            size_t    cnt     = k_blks;

            asm volatile(
                // v4-v7 are the fp32 accumulators for rows 0..3 of the current N32 tile.
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v4, v4, v4              \n\t"
                "vxor.vv        v5, v5, v5              \n\t"
                "vxor.vv        v6, v6, v6              \n\t"
                "vxor.vv        v7, v7, v7              \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // Load the 4 A-row scales/sums for this K32 block and build row data pointers.
                "flw            fa0, 0(%[A])            \n\t"
                "flw            fa1, 4(%[A])            \n\t"
                "flw            fa2, 8(%[A])            \n\t"
                "flw            fa3, 12(%[A])           \n\t"
                "lh             s1, 16(%[A])            \n\t"
                "lh             s2, 18(%[A])            \n\t"
                "lh             s3, 20(%[A])            \n\t"
                "lh             s4, 22(%[A])            \n\t"
                "addi           t3, %[A], %[A_DATA_OFF]            \n\t"
                "addi           t4, t3, 32              \n\t"
                "addi           t5, t3, 64              \n\t"
                "addi           t6, t3, 96              \n\t"
                "addi           %[A], %[A], %[A_BLK_STRIDE]         \n\t"

                // B-side pointers:
                //   t1 -> zp stream, t2 -> qh bitmask stream, s5 -> qs low-nibble stream.
                "addi           t1, %[B], %[B_SCALE_BYTES]            \n\t"
                "addi           t2, %[B], %[B_Q51_QH_OFF]            \n\t"
                "addi           s5, %[B], %[B_Q51_QS_OFF]           \n\t"
                "vsetvli        t0, x0, e8, mf2         \n\t"
                "vle8.v         v2, (%[B])              \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vle8.v         v0, (t2)                \n\t"
                "vl4r.v         v8, (s5)                \n\t"
                "addi           %[B], %[B], %[B_BLK_STRIDE]         \n\t"

                // Decode Q5 payload once for the whole tile:
                //   1) split `qs` low/high nibbles,
                //   2) repack into bytes,
                //   3) use the `qh` mask to inject bit4 (+16) where needed,
                //   4) expand into the vmadot-friendly layout reused by all 4 rows.
                "vand.vi        v12, v8, 0xF            \n\t"
                "vand.vi        v13, v9, 0xF            \n\t"
                "vand.vi        v14, v10, 0xF           \n\t"
                "vand.vi        v15, v11, 0xF           \n\t"
                "vsrl.vi        v8, v8, 4               \n\t"
                "vsrl.vi        v9, v9, 4               \n\t"
                "vsrl.vi        v10, v10, 4             \n\t"
                "vsrl.vi        v11, v11, 4             \n\t"

                "vpack.vv       v16, v12, v8, 0         \n\t"
                "vpack.vv       v18, v13, v9, 0         \n\t"
                "li             t2, 16                  \n\t"
                "vpack.vv       v20, v14, v10, 0        \n\t"
                "vpack.vv       v22, v15, v11, 0        \n\t"

                "vsetvli        t0, x0, e8, m8          \n\t"
                "vadd.vx        v16, v16, t2, v0.t      \n\t"

                "vsetvli        t0, x0, e8, m1          \n\t"
                "vupack.vv      v8, v16, v17, 1         \n\t"
                "vupack.vv      v10, v18, v19, 1        \n\t"
                "vupack.vv      v12, v20, v21, 1        \n\t"
                "vupack.vv      v14, v22, v23, 1        \n\t"

                // Convert per-column fp16 scales once; the same scale vector is shared by all 4 rows.
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v   v18, v2                 \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vle8.v         v3, (t1)                \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"

                // Row 0: dot(A0, decoded_q5) + a_sum0 * zp, then scale by A/B scales.
                // The widen/mul correction sequence intentionally matches the proven m1 Q5_1 path.
                "vle8.v         v1, (t3)                \n\t"
                "vsetvli        t0, x0, e64, m1         \n\t"
                "vupack.vv      v16, v1, v2, 1          \n\t"
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v24, v24, v24           \n\t"
                "vxor.vv        v26, v26, v26           \n\t"
                "vxor.vv        v28, v28, v28           \n\t"
                "vxor.vv        v30, v30, v30           \n\t"
                "vmadot         v24, v16, v8, i8        \n\t"
                "vmadot         v26, v16, v10, i8       \n\t"
                "vmadot         v28, v16, v12, i8       \n\t"
                "vmadot         v30, v16, v14, i8       \n\t"
                "vmadot         v24, v17, v9, i8        \n\t"
                "vmadot         v26, v17, v11, i8       \n\t"
                "vmadot         v28, v17, v13, i8       \n\t"
                "vmadot         v30, v17, v15, i8       \n\t"
                "vpack.vv       v16, v24, v26, 2        \n\t"
                "vpack.vv       v20, v28, v30, 2        \n\t"
                "vpack.vv       v24, v16, v20, 3        \n\t"
                "vpack.vv       v26, v17, v21, 3        \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vwaddu.vx      v28, v3, x0             \n\t"
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vwmul.vx       v12, v28, s1            \n\t"
                "vwmul.vx       v14, v28, s2            \n\t"
                "vwmul.vx       v20, v28, s3            \n\t"
                "vwmul.vx       v22, v28, s4            \n\t"
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vadd.vv        v24, v24, v12           \n\t"
                "vadd.vv        v25, v25, v14           \n\t"
                "vadd.vv        v26, v26, v20           \n\t"
                "vadd.vv        v27, v27, v22           \n\t"
                "vfcvt.f.x.v    v12, v24                \n\t"
                "vfcvt.f.x.v    v14, v25                \n\t"
                "vfcvt.f.x.v    v20, v26                \n\t"
                "vfcvt.f.x.v    v22, v27                \n\t"
                // Match m1: round A*B scale before fusing the integer dot into the sum.
                "vfmul.vf       v24, v18, fa0           \n\t"
                "vfmul.vf       v25, v18, fa1           \n\t"
                "vfmul.vf       v26, v18, fa2           \n\t"
                "vfmul.vf       v27, v18, fa3           \n\t"
                "vfmacc.vv      v4, v24, v12            \n\t"
                "vfmacc.vv      v5, v25, v14            \n\t"
                "vfmacc.vv      v6, v26, v20            \n\t"
                "vfmacc.vv      v7, v27, v22            \n\t"

                "addi           %[BK], %[BK], -1        \n\t"
                "bgtz           %[BK], BLK_LOOP%=       \n\t"

                // Tail-aware store for the final N tile (`nb_real` may be < 32).
                "vsetvli        t0, %[NBLKS], e32, m1   \n\t"
                "add            t1, %[LDC], %[DST]      \n\t"
                "vse32.v        v4, (%[DST])            \n\t"
                "vse32.v        v5, (t1)                \n\t"
                "add            t2, t1, %[LDC]          \n\t"
                "vse32.v        v6, (t2)                \n\t"
                "add            t3, t2, %[LDC]          \n\t"
                "vse32.v        v7, (t3)                \n\t"
                : [A] "+r"(a_data), [B] "+r"(b_data), [BK] "+r"(cnt)
                : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [A_DATA_OFF] "i"(A_DATA_OFF), [A_BLK_STRIDE] "i"(A_BLK_STRIDE),
                  [B_SCALE_BYTES] "i"(B_SCALE_BYTES), [B_BLK_STRIDE] "i"(B_Q51_BLK_STRIDE),
                  [B_Q51_QH_OFF] "i"(B_SCALE_BYTES + B_ZP_BYTES),
                  [B_Q51_QS_OFF] "i"(B_SCALE_BYTES + B_ZP_BYTES + B_QH_BYTES), [NBLKS] "r"(nb_real)
                : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "v0", "v1",
                  "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
                  "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
                  "v31", "fa0", "fa1", "fa2", "fa3");
        }
    } else {
        // Q5_0 block layout per K32/N32 tile:
        //   [scale_fp16 x 32][qh high-bit mask x 128B][qs low nibbles x 512B]
        // There is no explicit zp stream; the implicit midpoint correction is +16.
        for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
            size_t    nb_real = std::min<size_t>(NB_COLS, count_n - ni);
            uint8_t * b_data  = (uint8_t *) quant_b_data + (ni / NB_COLS) * k_blks * B_Q50_BLK_STRIDE;
            uint8_t * a_data  = (uint8_t *) quant_a_ptr;
            float *   dst_c   = c_ptr + ni;
            size_t    cnt     = k_blks;

            asm volatile(
                // v4-v7 are the fp32 accumulators for rows 0..3 of the current N32 tile.
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v4, v4, v4              \n\t"
                "vxor.vv        v5, v5, v5              \n\t"
                "vxor.vv        v6, v6, v6              \n\t"
                "vxor.vv        v7, v7, v7              \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // Load the 4 A-row scales/sums for this K32 block and build row data pointers.
                "flw            fa0, 0(%[A])            \n\t"
                "flw            fa1, 4(%[A])            \n\t"
                "flw            fa2, 8(%[A])            \n\t"
                "flw            fa3, 12(%[A])           \n\t"
                "lh             s1, 16(%[A])            \n\t"
                "lh             s2, 18(%[A])            \n\t"
                "lh             s3, 20(%[A])            \n\t"
                "lh             s4, 22(%[A])            \n\t"
                "addi           t3, %[A], %[A_DATA_OFF]            \n\t"
                "addi           t4, t3, 32              \n\t"
                "addi           t5, t3, 64              \n\t"
                "addi           t6, t3, 96              \n\t"
                "addi           %[A], %[A], %[A_BLK_STRIDE]         \n\t"

                // B-side pointers:
                //   t1 -> qh bitmask stream, t2 -> qs low-nibble stream.
                "addi           t1, %[B], %[B_SCALE_BYTES]            \n\t"
                "addi           t2, %[B], %[B_Q50_QS_OFF]           \n\t"
                "vsetvli        t0, x0, e8, mf2         \n\t"
                "vle8.v         v2, (%[B])              \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vle8.v         v0, (t1)                \n\t"
                "vl4r.v         v8, (t2)                \n\t"
                "addi           %[B], %[B], %[B_BLK_STRIDE]         \n\t"

                // Decode Q5 payload once for the whole tile and expand it into the vmadot layout.
                "vand.vi        v12, v8, 0xF            \n\t"
                "vand.vi        v13, v9, 0xF            \n\t"
                "vand.vi        v14, v10, 0xF           \n\t"
                "vand.vi        v15, v11, 0xF           \n\t"
                "vsrl.vi        v8, v8, 4               \n\t"
                "vsrl.vi        v9, v9, 4               \n\t"
                "vsrl.vi        v10, v10, 4             \n\t"
                "vsrl.vi        v11, v11, 4             \n\t"

                "vpack.vv       v16, v12, v8, 0         \n\t"
                "vpack.vv       v18, v13, v9, 0         \n\t"
                "li             t2, 16                  \n\t"
                "vpack.vv       v20, v14, v10, 0        \n\t"
                "vpack.vv       v22, v15, v11, 0        \n\t"

                "vsetvli        t0, x0, e8, m8          \n\t"
                "vadd.vx        v16, v16, t2, v0.t      \n\t"

                "vsetvli        t0, x0, e8, m1          \n\t"
                "vupack.vv      v8, v16, v17, 1         \n\t"
                "vupack.vv      v10, v18, v19, 1        \n\t"
                "vupack.vv      v12, v20, v21, 1        \n\t"
                "vupack.vv      v14, v22, v23, 1        \n\t"

                // Convert per-column fp16 scales once; the same scale vector is shared by all 4 rows.
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v   v18, v2                 \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"

                // Row 0: dot(A0, decoded_q5) + a_sum0 * 16 (implicit Q5_0 midpoint correction).
                "vle8.v         v1, (t3)                \n\t"
                "vsetvli        t0, x0, e64, m1         \n\t"
                "vupack.vv      v16, v1, v2, 1          \n\t"
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v24, v24, v24           \n\t"
                "vxor.vv        v26, v26, v26           \n\t"
                "vxor.vv        v28, v28, v28           \n\t"
                "vxor.vv        v30, v30, v30           \n\t"
                "vmadot         v24, v16, v8, i8        \n\t"
                "vmadot         v26, v16, v10, i8       \n\t"
                "vmadot         v28, v16, v12, i8       \n\t"
                "vmadot         v30, v16, v14, i8       \n\t"
                "vmadot         v24, v17, v9, i8        \n\t"
                "vmadot         v26, v17, v11, i8       \n\t"
                "vmadot         v28, v17, v13, i8       \n\t"
                "vmadot         v30, v17, v15, i8       \n\t"
                "vpack.vv       v16, v24, v26, 2        \n\t"
                "slli           s1, s1, 4               \n\t"
                "vpack.vv       v20, v28, v30, 2        \n\t"
                "slli           s2, s2, 4               \n\t"
                "vpack.vv       v24, v16, v20, 3        \n\t"
                "slli           s3, s3, 4               \n\t"
                "vpack.vv       v26, v17, v21, 3        \n\t"
                "slli           s4, s4, 4               \n\t"
                "vadd.vx        v24, v24, s1            \n\t"
                "vadd.vx        v25, v25, s2            \n\t"
                "vadd.vx        v26, v26, s3            \n\t"
                "vadd.vx        v27, v27, s4            \n\t"
                "vfcvt.f.x.v    v24, v24                \n\t"
                "vfcvt.f.x.v    v25, v25                \n\t"
                "vfcvt.f.x.v    v26, v26                \n\t"
                "vfcvt.f.x.v    v27, v27                \n\t"
                // Match m1: round A*B scale before fusing the integer dot into the sum.
                "vfmul.vf       v12, v18, fa0           \n\t"
                "vfmul.vf       v14, v18, fa1           \n\t"
                "vfmul.vf       v20, v18, fa2           \n\t"
                "vfmul.vf       v22, v18, fa3           \n\t"
                "vfmacc.vv      v4, v12, v24            \n\t"
                "vfmacc.vv      v5, v14, v25            \n\t"
                "vfmacc.vv      v6, v20, v26            \n\t"
                "vfmacc.vv      v7, v22, v27            \n\t"

                "addi           %[BK], %[BK], -1        \n\t"
                "bgtz           %[BK], BLK_LOOP%=       \n\t"

                "vsetvli        t0, %[NBLKS], e32, m1   \n\t"
                "add            t1, %[LDC], %[DST]      \n\t"
                "vse32.v        v4, (%[DST])            \n\t"
                "vse32.v        v5, (t1)                \n\t"
                "add            t2, t1, %[LDC]          \n\t"
                "vse32.v        v6, (t2)                \n\t"
                "add            t3, t2, %[LDC]          \n\t"
                "vse32.v        v7, (t3)                \n\t"
                : [A] "+r"(a_data), [B] "+r"(b_data), [BK] "+r"(cnt)
                : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [A_DATA_OFF] "i"(A_DATA_OFF), [A_BLK_STRIDE] "i"(A_BLK_STRIDE),
                  [B_SCALE_BYTES] "i"(B_SCALE_BYTES), [B_BLK_STRIDE] "i"(B_Q50_BLK_STRIDE),
                  [B_Q50_QS_OFF] "i"(B_SCALE_BYTES + B_QH_BYTES), [NBLKS] "r"(nb_real)
                : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "v0", "v1", "v2",
                  "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",
                  "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
                  "fa0", "fa1", "fa2", "fa3");
        }
    }
}

static void gemm_kernel_i8i8_m4(const uint8_t * quant_a_ptr,
                                const uint8_t * quant_b_data,
                                float *         c_ptr,
                                size_t          count_n,
                                size_t          k_blks,
                                size_t          ldc) {
    constexpr size_t blk_len = 32;
    int64_t b_data_stride = k_blks * sizeof(ggml_fp16_t) + k_blks * blk_len;
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const size_t nb_real = std::min<size_t>(count_n - ni, 32);
        uint8_t * b_data = (uint8_t *) quant_b_data + ni * b_data_stride;
        int8_t *  a_data = (int8_t *) quant_a_ptr;
        float *   dst_c  = c_ptr + ni;
        size_t    bk     = k_blks;

        asm volatile(
            "vsetvli        t0, x0, e32, m1       \n\t"
            "vxor.vv        v28, v28, v28         \n\t"
            "vxor.vv        v29, v29, v29         \n\t"
            "vxor.vv        v30, v30, v30         \n\t"
            "vxor.vv        v31, v31, v31         \n\t"

            ".align 4                             \n\t"
            "BLK_LOOP%=:                          \n\t"
            "flw            fa0, (%[A])           \n\t"
            "flw            fa1, 4(%[A])          \n\t"
            "flw            fa2, 8(%[A])          \n\t"
            "flw            fa3, 12(%[A])         \n\t"
            "addi           %[A], %[A], %[AHDR]   \n\t"

            "vsetvli        t0, x0, e16, mf2      \n\t"
            "vle16.v        v12, (%[B])           \n\t"
            "addi           %[B], %[B], 64        \n\t"
            "vfwcvt.f.f.v   v14, v12              \n\t"

            "vsetvli        t0, x0, e8, m1        \n\t"
            "vl1r.v         v0, (%[A])            \n\t"
            "addi           %[A], %[A], 128       \n\t"
            "vl4r.v         v24, (%[B])           \n\t"
            "addi           %[B], %[B], 512       \n\t"
            "vl4r.v         v4, (%[B])            \n\t"
            "addi           %[B], %[B], 512       \n\t"

            "vsetvli        t0, zero, e32, m1     \n\t"
            "vupack.vv      v2, v0, v0, 1         \n\t"

            "vxor.vv        v16, v16, v16         \n\t"
            "vxor.vv        v18, v16, v16         \n\t"
            "vxor.vv        v20, v16, v16         \n\t"
            "vxor.vv        v22, v16, v16         \n\t"

            "vmadot         v16, v2, v24, i8      \n\t"
            "vmadot         v18, v2, v26, i8      \n\t"
            "vmadot         v20, v2, v4, i8       \n\t"
            "vmadot         v22, v2, v6, i8       \n\t"
            "vmadot         v16, v3, v25, i8      \n\t"
            "vmadot         v18, v3, v27, i8      \n\t"
            "vmadot         v20, v3, v5, i8       \n\t"
            "vmadot         v22, v3, v7, i8       \n\t"

            "vpack.vv       v0, v16, v18, 2       \n\t"
            "vpack.vv       v2, v20, v22, 2       \n\t"
            "vpack.vv       v16, v0, v2, 3        \n\t"
            "vpack.vv       v18, v1, v3, 3        \n\t"

            "vfcvt.f.x.v    v16, v16              \n\t"
            "vfcvt.f.x.v    v17, v17              \n\t"
            "vfcvt.f.x.v    v18, v18              \n\t"
            "vfcvt.f.x.v    v19, v19              \n\t"

            // Match M1's FP32 rounding: scale = sB*sA, then fma(scale, intdot, acc).
            // Scaling intdot first changes logits at the four-row verification boundary.
            // v0-v3 are dead after vpack and can hold the four per-row scales.
            "vfmul.vf       v0, v14, fa0          \n\t"
            "vfmul.vf       v1, v14, fa1          \n\t"
            "vfmul.vf       v2, v14, fa2          \n\t"
            "vfmul.vf       v3, v14, fa3          \n\t"

            "addi           %[BK], %[BK], -1      \n\t"
            "vfmacc.vv      v28, v0, v16         \n\t"
            "vfmacc.vv      v29, v1, v17         \n\t"
            "vfmacc.vv      v30, v2, v18         \n\t"
            "vfmacc.vv      v31, v3, v19         \n\t"

            "bgtz           %[BK], BLK_LOOP%=     \n\t"

            "vsetvli        t0, %[NBLKS], e32, m1 \n\t"
            "add            t2, %[LDC], %[DST]    \n\t"
            "vse32.v        v28, (%[DST])         \n\t"
            "add            t3, %[LDC], t2        \n\t"
            "vse32.v        v29, (t2)             \n\t"
            "add            t2, %[LDC], t3        \n\t"
            "vse32.v        v30, (t3)             \n\t"
            "vse32.v        v31, (t2)             \n\t"
            : [A] "+r"(a_data), [B] "+r"(b_data), [BK] "+r"(bk)
            : [DST] "r"(dst_c), [LDC] "r"(ldc * 4), [AHDR] "i"(64), [NBLKS] "r"(nb_real)
            : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3", "memory");
    }
}

void gemm_i8i8_m8_k32(const uint8_t * quant_a_ptr,
                      const uint8_t * quant_b_data,
                      float *         c_ptr,
                      size_t          count_n,
                      size_t          k_blks,
                      size_t          ldc) {
    const size_t b_stride = k_blks * (sizeof(ggml_fp16_t) + 32);
    for (size_t ni = 0; ni < count_n; ni += 32) {
        const size_t    nb_real = std::min<size_t>(count_n - ni, 32);
        const uint8_t * b_data  = quant_b_data + ni * b_stride;
        const uint8_t * a_data  = quant_a_ptr;
        const uint8_t * a_data2 = a_data + q8_m4al_blk_size * k_blks;
        float *         dst_c   = c_ptr + ni;
        size_t          bk      = k_blks;

        // Pair two packed M4 groups. Each vmadot produces both halves of an 8x8 tile in adjacent registers.
        asm volatile(
            "vsetvli        t0, zero, e32, m8, ta, ma\n\t"
            "vmv.v.i        v24, 0                 \n\t"
            "vsetvli        t0, zero, e32, m1, ta, ma\n\t"
            "vmv.v.i        v12, 0                 \n\t"
            "vmv.v.i        v13, 0                 \n\t"

            ".align         4                      \n\t"
            "1:                                    \n\t"
            "vle16.v        v15, (%[B])            \n\t"
            "addi           t1, %[A], %[AHDR]      \n\t"
            "addi           t2, %[A2], %[AHDR]     \n\t"
            "vl1r.v         v0, (t1)               \n\t"
            "vl1r.v         v1, (t2)               \n\t"
            "vupack.vv      v2, v0, v1, 1          \n\t"
            "addi           t1, %[B], 64           \n\t"
            "addi           t2, %[B], 576          \n\t"
            "vl4r.v         v4, (t1)               \n\t"
            "vl4r.v         v8, (t2)               \n\t"
            "flw            fa0, 0(%[A])           \n\t"
            "flw            fa1, 4(%[A])           \n\t"
            "flw            fa2, 8(%[A])           \n\t"
            "flw            fa3, 12(%[A])          \n\t"

            "vmv2r.v        v16, v12               \n\t"
            "vmv2r.v        v18, v12               \n\t"
            "vmv2r.v        v20, v12               \n\t"
            "vmv2r.v        v22, v12               \n\t"
            "vmadot         v16, v2, v4, i8        \n\t"
            "vmadot         v18, v2, v6, i8        \n\t"
            "vmadot         v20, v2, v8, i8        \n\t"
            "vmadot         v22, v2, v10, i8       \n\t"
            "flw            fa4, 0(%[A2])          \n\t"
            "flw            fa5, 4(%[A2])          \n\t"
            "flw            fa6, 8(%[A2])          \n\t"
            "flw            fa7, 12(%[A2])         \n\t"
            "vmadot         v16, v3, v5, i8        \n\t"
            "vmadot         v18, v3, v7, i8        \n\t"
            "vmadot         v20, v3, v9, i8        \n\t"
            "vmadot         v22, v3, v11, i8       \n\t"

            "vsetvli        t0, zero, e16, mf2, ta, ma\n\t"
            "vfwcvt.f.f.v   v14, v15               \n\t"
            "vsetvli        t0, zero, e32, m1, ta, ma\n\t"

            "vpack.vv       v0, v16, v18, 2        \n\t"
            "vpack.vv       v2, v20, v22, 2        \n\t"
            "vpack.vv       v4, v17, v19, 2        \n\t"
            "vpack.vv       v6, v21, v23, 2        \n\t"
            "vpack.vv       v16, v0, v2, 3         \n\t"
            "vpack.vv       v18, v1, v3, 3         \n\t"
            "vpack.vv       v20, v4, v6, 3         \n\t"
            "vpack.vv       v22, v5, v7, 3         \n\t"

            "vfcvt.f.x.v    v16, v16               \n\t"
            "vfcvt.f.x.v    v17, v17               \n\t"
            "vfcvt.f.x.v    v18, v18               \n\t"
            "vfcvt.f.x.v    v19, v19               \n\t"
            "vfcvt.f.x.v    v20, v20               \n\t"
            "vfcvt.f.x.v    v21, v21               \n\t"
            "vfcvt.f.x.v    v22, v22               \n\t"
            "vfcvt.f.x.v    v23, v23               \n\t"
            "addi           %[A], %[A], %[ASTEP]   \n\t"
            "addi           %[B], %[B], 1088       \n\t"
            "addi           %[A2], %[A2], %[ASTEP] \n\t"
            "addi           %[BK], %[BK], -1       \n\t"

            // Reuse v0-v7 after packing to round the combined scales before the FMA, as in M4.
            "vfmul.vf       v0, v14, fa0           \n\t"
            "vfmul.vf       v1, v14, fa1           \n\t"
            "vfmul.vf       v2, v14, fa2           \n\t"
            "vfmul.vf       v3, v14, fa3           \n\t"
            "vfmul.vf       v4, v14, fa4           \n\t"
            "vfmul.vf       v5, v14, fa5           \n\t"
            "vfmul.vf       v6, v14, fa6           \n\t"
            "vfmul.vf       v7, v14, fa7           \n\t"

            "vfmacc.vv      v24, v0, v16           \n\t"
            "vfmacc.vv      v25, v1, v17           \n\t"
            "vfmacc.vv      v26, v2, v18           \n\t"
            "vfmacc.vv      v27, v3, v19           \n\t"
            "vfmacc.vv      v28, v4, v20           \n\t"
            "vfmacc.vv      v29, v5, v21           \n\t"
            "vfmacc.vv      v30, v6, v22           \n\t"
            "vfmacc.vv      v31, v7, v23           \n\t"
            "bnez           %[BK], 1b              \n\t"

            "vsetvli        t0, %[NBLKS], e32, m1, ta, ma\n\t"
            "vse32.v        v24, (%[DST])          \n\t"
            "add            t2, %[DST], %[LDC]     \n\t"
            "vse32.v        v25, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v26, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v27, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v28, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v29, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v30, (t2)              \n\t"
            "add            t2, t2, %[LDC]         \n\t"
            "vse32.v        v31, (t2)              \n\t"
            : [A] "+&r"(a_data), [A2] "+&r"(a_data2), [B] "+&r"(b_data), [BK] "+&r"(bk)
            : [DST] "r"(dst_c), [LDC] "r"(ldc * sizeof(float)), [NBLKS] "r"(nb_real),
              [AHDR] "i"(q8_m4al_hdr_size), [ASTEP] "i"(q8_m4al_blk_size)
            : "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
              "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "memory");
    }
}

#if defined(RISCV64_SPACEMIT_IME2)
// Fold the signed K16 scale into w exactly: w = 128 * hi + lo, 0 <= lo < 128.
void pack_q6k_to_i8x2_k256(const uint8_t * packed_b,
                           uint8_t *       expanded_b,
                           size_t          k_blks) {
    using layout = ggml::cpu::riscv64_spacemit::q6_compact_layout;
    const auto lane = __riscv_vsrl_vx_u8m1(__riscv_vid_v_u8m1(128), 4, 128);
    for (size_t k = 0; k < k_blks; ++k, packed_b += layout::tile_bytes, expanded_b += 2 * q6_b16_bytes) {
        for (int j = 0; j < 2; ++j) {
            auto d = __riscv_vle16_v_f16mf2(reinterpret_cast<const _Float16 *>(packed_b) + 16 * j, 16);
            __riscv_vse32_v_f32m1(reinterpret_cast<float *>(expanded_b + j * q6_b16_bytes), __riscv_vfwcvt_f_f_v_f32m1(d, 16), 16);
        }
        for (size_t g = 0; g < 16; ++g) {
            const int8_t * p = reinterpret_cast<const int8_t *>(packed_b + layout::payload_offset + g * layout::payload_stride);
            const auto p0 = __riscv_vle8_v_i8m1(p, 128);
            const auto p1 = __riscv_vle8_v_i8m1(p + 128, 128);
            const auto p2 = __riscv_vle8_v_i8m1(p + 256, 128);
            const auto q3 = __riscv_vmadd_vx_i8m1(__riscv_vmadd_vx_i8m1(p2, 4, p1, 128), 4, p0, 128);
            auto expand = [&](int j, vint8m1_t bits) {
                const auto * s = reinterpret_cast<const int8_t *>(packed_b + 64 + g * layout::scale_stride + 8 * j);
                const auto scale = __riscv_vrgather_vv_i8m1(__riscv_vle8_v_i8m1(s, 8), lane, 128);
                const auto w = __riscv_vwmul_vv_i16m2(__riscv_vsra_vx_i8m1(bits, 2, 128), scale, 128);
                auto * out = reinterpret_cast<int8_t *>(expanded_b + (j / 2) * q6_b16_bytes + 128 + g * 512 + (j % 2) * 256);
                __riscv_vse8_v_i8m1(out, __riscv_vand_vx_i8m1(__riscv_vnsra_wx_i8m1(w, 0, 128), 127, 128), 128);
                __riscv_vse8_v_i8m1(out + 128, __riscv_vnsra_wx_i8m1(w, 7, 128), 128);
            };
            expand(0, p0);
            expand(1, p1);
            expand(2, p2);
            expand(3, __riscv_vsll_vx_i8m1(q3, 2, 128));
        }
    }
}

void gemm_i8i6k_m16_k256(const uint8_t * quant_a,
                         const uint8_t * expanded_b,
                         float *         output,
                         size_t          k_blks,
                         size_t          ldc,
                         size_t          cols) {
    // Each vpack produces two registers with two adjacent N16 rows each.
#define Q6_STORE_PAIR(V)                                    \
    "vslidedown.vi  v8, " V ", 16                   \n\t"   \
    "vse32.v        " V ", (%[dst])                 \n\t"   \
    "add            %[dst], %[dst], %[stride]       \n\t"   \
    "vse32.v        v8, (%[dst])                    \n\t"   \
    "add            %[dst], %[dst], %[stride]       \n\t"
    asm volatile(
        "vsetvli        t0, zero, e32, m8, ta, ma       \n\t"
        "vmv.v.i        v8, 0                           \n\t"
        "1:                                             \n\t"
        "vmv.v.i        v16, 0                          \n\t"
        "vmv.v.i        v24, 0                          \n\t"
        "addi           t1, %[a], 128                   \n\t"
        "addi           t2, %[b], 128                   \n\t"
        "li             t3, 16                          \n\t"
        "vsetvli        t0, zero, e32, m1, ta, ma       \n\t"
        "2:                                             \n\t"
        "vl2r.v         v0, (t1)                        \n\t"
        "vl4r.v         v4, (t2)                        \n\t"
        "addi           t1, t1, 256                     \n\t"
        "addi           t2, t2, 512                     \n\t"
        "vmadot         v16, v0, v4, i8                 \n\t"
        "vmadot         v24, v0, v5, i8                 \n\t"
        "vmadot         v18, v0, v6, i8                 \n\t"
        "vmadot         v26, v0, v7, i8                 \n\t"
        "vmadot         v20, v1, v4, i8                 \n\t"
        "vmadot         v28, v1, v5, i8                 \n\t"
        "vmadot         v22, v1, v6, i8                 \n\t"
        "vmadot         v30, v1, v7, i8                 \n\t"
        "addi           t3, t3, -1                      \n\t"
        "bnez           t3, 2b                          \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma       \n\t"
        "vsll.vi        v24, v24, 7                     \n\t"
        "vadd.vv        v16, v16, v24                   \n\t"
        "vfcvt.f.x.v    v16, v16                        \n\t"
        "vsetivli       t0, 16, e32, m2, ta, ma         \n\t"
        "vle32.v        v4, (%[a])                      \n\t"
        "vle32.v        v6, (%[b])                      \n\t"
        "vsetvli        t0, zero, e32, m2, ta, ma       \n\t"
        "vid.v          v0                              \n\t"
        "vand.vi        v2, v0, 7                       \n\t"
        "vsrl.vi        v0, v0, 3                       \n\t"
        "vrgather.vv    v24, v4, v0                     \n\t"
        "vrgather.vv    v26, v6, v2                     \n\t"
        "vadd.vi        v0, v0, 8                       \n\t"
        "vadd.vi        v2, v2, 8                       \n\t"
        "vrgather.vv    v28, v4, v0                     \n\t"
        "vrgather.vv    v30, v6, v2                     \n\t"
        "vfmul.vv       v0, v24, v26                    \n\t"
        "vfmul.vv       v2, v24, v30                    \n\t"
        "vfmul.vv       v4, v28, v26                    \n\t"
        "vfmul.vv       v6, v28, v30                    \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma       \n\t"
        "vfmacc.vv      v8, v16, v0                     \n\t"
        "mv             %[a], t1                        \n\t"
        "add            %[b], t2, %[skip]               \n\t"
        "addi           %[blocks], %[blocks], -1        \n\t"
        "bnez           %[blocks], 1b                   \n\t"
        "vsetvli        t0, zero, e32, m1, ta, ma       \n\t"
        "vpack.vv       v0, v8, v10, 2                  \n\t"
        "vpack.vv       v2, v9, v11, 2                  \n\t"
        "vpack.vv       v4, v12, v14, 2                 \n\t"
        "vpack.vv       v6, v13, v15, 2                 \n\t"
        "vsetvli        t0, %[cols], e32, m1, ta, ma    \n\t"
        Q6_STORE_PAIR("v0")
        Q6_STORE_PAIR("v1")
        Q6_STORE_PAIR("v2")
        Q6_STORE_PAIR("v3")
        Q6_STORE_PAIR("v4")
        Q6_STORE_PAIR("v5")
        Q6_STORE_PAIR("v6")
        Q6_STORE_PAIR("v7")
        : [a] "+&r"(quant_a), [b] "+&r"(expanded_b), [blocks] "+&r"(k_blks), [dst] "+&r"(output)
        : [cols] "r"(cols), [stride] "r"(ldc * sizeof(float)), [skip] "r"(q6_b16_bytes)
        : "memory", "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
#undef Q6_STORE_PAIR
}

#define Q6_LOAD_PLANE(V)                                    \
    "vl1r.v         " V ", (t3)                     \n\t"   \
    "addi           t3, t3, 128                     \n\t"

#define Q6_UNPACK                                           \
    "vsetvli        t0, zero, e8, m1, ta, ma        \n\t"   \
    "vsra.vi        v10, v14, 2                     \n\t"   \
    "vmadd.vx       v14, t4, v13                    \n\t"   \
    "vsra.vi        v9, v13, 2                      \n\t"   \
    "vmadd.vx       v14, t4, v12                    \n\t"   \
    "vsra.vi        v8, v12, 2                      \n\t"   \
    "vsll.vi        v11, v14, 2                     \n\t"   \
    "vsra.vi        v11, v11, 2                     \n\t"   \
    "vsetvli        t0, zero, e32, m1, ta, ma       \n\t"   \
    "vle8.v         v5, (%[b])                      \n\t"   \
    "addi           %[b], %[b], 32                  \n\t"   \
    "vxor.vv        v16, v16, v16                   \n\t"   \
    "vxor.vv        v18, v16, v16                   \n\t"   \
    "vxor.vv        v20, v16, v16                   \n\t"   \
    "vxor.vv        v22, v16, v16                   \n\t"

#define Q6_DOT(NEXT0, NEXT1, NEXT2)                         \
    "vmadot         v16, v3, v8, i8                 \n\t"   \
    NEXT0                                                   \
    "vmadot         v18, v3, v9, i8                 \n\t"   \
    NEXT1                                                   \
    "vmadot         v20, v3, v10, i8                \n\t"   \
    NEXT2                                                   \
    "vmadot         v22, v3, v11, i8                \n\t"

#define Q6_ACCUMULATE_M4                                    \
    "vsext.vf4      v6, v5                          \n\t"   \
    "vpack.vv       v0, v16, v18, 2                 \n\t"   \
    "vpack.vv       v8, v20, v22, 2                 \n\t"   \
    "vpack.vv       v16, v0, v8, 3                  \n\t"   \
    "vpack.vv       v18, v1, v9, 3                  \n\t"   \
    "vmacc.vv       v24, v16, v6                    \n\t"   \
    "vmacc.vv       v25, v17, v6                    \n\t"   \
    "vmacc.vv       v26, v18, v6                    \n\t"   \
    "vmacc.vv       v27, v19, v6                    \n\t"

void gemm_i8i6k_m1_k256(const uint8_t * quant_a,
                        const uint8_t * packed_b,
                        float *         output,
                        size_t          k_blks,
                        size_t          cols) {
    assert(k_blks > 0);
    asm volatile(
        "li             t4, 4                           \n\t"
        "vsetvli        t0, zero, e32, m1, ta, ma       \n\t"
        "vmv.v.i        v2, 0                           \n\t"
        "1:                                             \n\t"
        "vsetvli        t0, zero, e16, mf2, ta, ma      \n\t"
        "vle16.v        v28, (%[b])                     \n\t"
        "vfwcvt.f.f.v   v30, v28                        \n\t"
        "addi           %[b], %[b], 64                  \n\t"
        "addi           t3, %[b], 576                   \n\t"
        "flw            ft0, (%[a])                     \n\t"
        "addi           %[a], %[a], 4                   \n\t"
        "vsetvli        t0, zero, e32, m1, ta, ma       \n\t"
        "vmv.v.i        v7, 0                           \n\t"
        "li             t2, 16                          \n\t"
        "2:                                             \n\t"
        "vsetivli       t0, 16, e8, m1, ta, ma          \n\t"
        "vle8.v         v3, (%[a])                      \n\t"
        "addi           %[a], %[a], 16                  \n\t"
        Q6_LOAD_PLANE("v12")
        Q6_LOAD_PLANE("v13")
        Q6_LOAD_PLANE("v14")
        Q6_UNPACK
        Q6_DOT("", "", "")
        "vpack.vv       v12, v16, v18, 2                \n\t"
        "vpack.vv       v14, v20, v22, 2                \n\t"
        "vpack.vv       v16, v12, v14, 3                \n\t"
        "vsext.vf4      v6, v5                          \n\t"
        "vmacc.vv       v7, v16, v6                     \n\t"
        "addi           t2, t2, -1                      \n\t"
        "bnez           t2, 2b                          \n\t"
        "vfcvt.f.x.v    v7, v7                          \n\t"
        "vfmul.vf       v1, v30, ft0                    \n\t"
        "vfmacc.vv      v2, v1, v7                      \n\t"
        "mv             %[b], t3                        \n\t"
        "addi           %[n], %[n], -1                  \n\t"
        "bnez           %[n], 1b                        \n\t"
        "vsetvli        t0, %[cols], e32, m1, ta, ma    \n\t"
        "vse32.v        v2, (%[out])                    \n\t"
        : [a] "+&r"(quant_a), [b] "+&r"(packed_b), [n] "+&r"(k_blks)
        : [out] "r"(output), [cols] "r"(cols)
        : "memory", "t0", "t1", "t2", "t3", "t4", "ft0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v30");
}

void gemm_i8i6k_m4_k256(const uint8_t * quant_a,
                        const uint8_t * packed_b,
                        float *         output,
                        size_t          k_blks,
                        size_t          ldc,
                        size_t          cols) {
    assert(k_blks > 0 && cols > 0 && cols <= 32);
    asm volatile(
        "li             t4, 4                           \n\t"
        "vsetvli        t0, zero, e32, m1, ta, ma       \n\t"
        "vmv.v.i        v28, 0                          \n\t"
        "vmv.v.i        v29, 0                          \n\t"
        "vmv.v.i        v30, 0                          \n\t"
        "vmv.v.i        v31, 0                          \n\t"
        "1:                                             \n\t"
        "vsetvli        t0, zero, e16, mf2, ta, ma      \n\t"
        "vle16.v        v5, (%[b])                      \n\t"
        "vfwcvt.f.f.v   v4, v5                          \n\t"
        "addi           %[b], %[b], 64                  \n\t"
        "addi           t3, %[b], 576                   \n\t"
        "flw            ft0, 0(%[a])                    \n\t"
        "flw            ft1, 4(%[a])                    \n\t"
        "flw            ft2, 8(%[a])                    \n\t"
        "flw            ft3, 12(%[a])                   \n\t"
        "addi           %[a], %[a], 16                  \n\t"
        "vsetvli        t0, zero, e32, m4, ta, ma       \n\t"
        "vmv.v.i        v24, 0                          \n\t"
        "li             t2, 15                          \n\t"
        "vsetvli        t0, zero, e8, mf2, ta, ma       \n\t"
        "vle8.v         v3, (%[a])                      \n\t"
        "addi           %[a], %[a], 64                  \n\t"
        Q6_LOAD_PLANE("v12")
        Q6_LOAD_PLANE("v13")
        Q6_LOAD_PLANE("v14")
        "2:                                             \n\t"
        Q6_UNPACK
        Q6_DOT(Q6_LOAD_PLANE("v12"), Q6_LOAD_PLANE("v13"), Q6_LOAD_PLANE("v14"))
        Q6_ACCUMULATE_M4
        "vsetvli        t0, zero, e8, mf2, ta, ma       \n\t"
        "vle8.v         v3, (%[a])                      \n\t"
        "addi           %[a], %[a], 64                  \n\t"
        "addi           t2, t2, -1                      \n\t"
        "bnez           t2, 2b                          \n\t"
        Q6_UNPACK
        Q6_DOT("", "", "")
        Q6_ACCUMULATE_M4
        "vfcvt.f.x.v    v24, v24                        \n\t"
        "vfcvt.f.x.v    v25, v25                        \n\t"
        "vfcvt.f.x.v    v26, v26                        \n\t"
        "vfcvt.f.x.v    v27, v27                        \n\t"
        "vfmul.vf       v0, v4, ft0                     \n\t"
        "vfmul.vf       v1, v4, ft1                     \n\t"
        "vfmul.vf       v2, v4, ft2                     \n\t"
        "vfmul.vf       v3, v4, ft3                     \n\t"
        "vfmacc.vv      v28, v0, v24                    \n\t"
        "vfmacc.vv      v29, v1, v25                    \n\t"
        "vfmacc.vv      v30, v2, v26                    \n\t"
        "vfmacc.vv      v31, v3, v27                    \n\t"
        "mv             %[b], t3                        \n\t"
        "addi           %[n], %[n], -1                  \n\t"
        "bnez           %[n], 1b                        \n\t"
        "vsetvli        t0, %[cols], e32, m1, ta, ma    \n\t"
        "vse32.v        v28, (%[out])                   \n\t"
        "add            t1, %[out], %[stride]           \n\t"
        "vse32.v        v29, (t1)                       \n\t"
        "add            t1, t1, %[stride]               \n\t"
        "vse32.v        v30, (t1)                       \n\t"
        "add            t1, t1, %[stride]               \n\t"
        "vse32.v        v31, (t1)                       \n\t"
        : [a] "+&r"(quant_a), [b] "+&r"(packed_b), [n] "+&r"(k_blks)
        : [out] "r"(output), [stride] "r"(ldc * sizeof(float)), [cols] "r"(cols)
        : "memory", "t0", "t1", "t2", "t3", "t4", "ft0", "ft1", "ft2", "ft3",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
#undef Q6_ACCUMULATE_M4
#undef Q6_DOT
#undef Q6_UNPACK
#undef Q6_LOAD_PLANE
#endif

static void gemm_kernel_i8i8_m1(const uint8_t * quant_a_ptr,
                                const uint8_t * quant_b_data,
                                float *         c_ptr,
                                size_t          count_n,
                                size_t          k_blks) {
    constexpr size_t blk_len = 32;
    for (size_t n = 0; n < count_n; n += 32) {
        size_t    nblks         = (count_n - n) > 32 ? 32 : count_n - n;
        uint8_t * QuantBDataPtr = (uint8_t *) quant_b_data + n * k_blks * blk_len + n * k_blks * sizeof(_Float16);
        float *   CPtr          = c_ptr + n;
        size_t    cnt           = k_blks;

        __asm__ volatile(
            "mv           t3, %[BCK]              \n\t"
            "mv           t4, %[NBLKS]            \n\t"
            "mv           s2, %[pA]               \n\t"
            "addi         s3, %[pA], 4+2          \n\t"
            "mv           s4, %[pB]               \n\t"
            "addi         s5, %[pB], 32*2         \n\t"
            "mv           s6, %[pC]               \n\t"

            "vsetvli      t0, x0, e32, m1         \n\t"
            "vxor.vv      v2, v0, v0              \n\t"

            ".align 4                             \n\t"
            "_K_LPST%=:                           \n\t"

            "vsetvli      t0, x0, e8, m1          \n\t"
            "vl4r.v       v24, (s5)               \n\t"
            "addi         s5, s5, 128*4           \n\t"
            "vl4r.v       v28, (s5)               \n\t"
            "addi         s5, s5, 128*4+64        \n\t"

            "vsetvli      t0, x0, e8, mf2         \n\t"
            "vle8.v       v0, (s4)                \n\t"
            "addi         s4, s4, 64+128*8        \n\t"

            "vsetvli      t0, x0, e8, mf4         \n\t"
            "vle8.v       v3, (s3)                \n\t"
            "addi         s3, s3, 32+6            \n\t"

            "flw          f0, (s2)                \n\t"
            "addi         s2, s2, 6+32            \n\t"

            "vsetvli      t0, zero, e32, m1       \n\t"
            "vslidedown.vi  v4, v3, 4             \n\t"

            "vxor.vv      v16, v16, v16           \n\t"
            "vxor.vv      v18, v16, v16           \n\t"
            "vxor.vv      v20, v16, v16           \n\t"
            "vxor.vv      v22, v16, v16           \n\t"

            "vmadot       v16, v3, v24, i8         \n\t"
            "vmadot       v18, v3, v26, i8         \n\t"
            "vmadot       v20, v3, v28, i8         \n\t"
            "vmadot       v22, v3, v30, i8         \n\t"

            "vmadot       v16, v4, v25, i8         \n\t"
            "vmadot       v18, v4, v27, i8         \n\t"
            "vmadot       v20, v4, v29, i8         \n\t"
            "vmadot       v22, v4, v31, i8         \n\t"

            "vpack.vv     v24, v16, v18, 2        \n\t"
            "vpack.vv     v26, v20, v22, 2        \n\t"
            "vpack.vv     v16, v24, v26, 3        \n\t"

            "vsetvli      t0, x0, e16, mf2        \n\t"
            "vfwcvt.f.f.v v24, v0                 \n\t"
            "vsetvli      t0, x0, e32, m1         \n\t"
            "vfcvt.f.x.v  v26, v16                \n\t"
            "vfmul.vf     v1, v24, f0             \n\t"
            "vfmacc.vv    v2, v1, v26             \n\t"

            "addi         t3, t3, -1              \n\t"
            "bgtz         t3, _K_LPST%=           \n\t"

            "vsetvli      t0, t4, e32, m1         \n\t"
            "vse32.v      v2, (s6)                \n\t"
            :
            : [BCK] "r"(cnt), [NBLKS] "r"(nblks), [pA] "r"(quant_a_ptr), [pB] "r"(QuantBDataPtr), [pC] "r"(CPtr)
            : "cc", "t0", "t3", "t4", "f0", "s2", "s3", "s4", "s5", "s6", "v0", "v1", "v2", "v3", "v4", "v16", "v17",
              "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
              "memory");
    }
}

size_t gemm_i8i8_k32(a_pack          ap,
                     size_t          blk_len,
                     const uint8_t * quant_a_ptr,
                     const uint8_t * quant_b_data,
                     const uint8_t * quant_b_zp,
                     float *         c_ptr,
                     size_t          count_m,
                     size_t          count_n,
                     size_t          k_blks,
                     size_t          ldc) {
    GGML_UNUSED(quant_b_zp);
    GGML_ASSERT(blk_len == 32);
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4_al);
        gemm_kernel_i8i8_m4(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    gemm_kernel_i8i8_m1(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks);
    return 1;
}

void moe_gemm_kernel_i8i4_m2_impl(const uint8_t ** quant_a_ptr,
                                  const uint8_t *  quant_b_data,
                                  const uint8_t *  quant_b_zp,
                                  float **         c_ptr,
                                  size_t           count_n,
                                  size_t           k_blks) {
    int64_t b_data_stride =
        k_blks * (sizeof(ggml_fp16_t) + 16 * sizeof(int8_t) + (quant_b_zp != NULL ? sizeof(int8_t) : 0));
    if (quant_b_zp == NULL) {
        for (size_t ni = 0; ni < count_n; ni += 32) {
            uint8_t * b_data  = (uint8_t *) quant_b_data + ni * b_data_stride;
            int8_t *  a_data0 = (int8_t *) quant_a_ptr[0];
            int8_t *  a_data1 = (int8_t *) quant_a_ptr[1];
            float *   dst_c0  = (float *) c_ptr[0] + ni;
            float *   dst_c1  = (float *) c_ptr[1] + ni;

            asm volatile(
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vxor.vv        v28, v28, v28           \n\t"
                "vxor.vv        v29, v29, v29           \n\t"
                "vmv.v.i        v0, 1                   \n\t"  // init the scale
                "vsll.vi        v1, v0, 4               \n\t"
                "vfcvt.f.x.v    v0, v0                  \n\t"
                "vfcvt.f.x.v    v1, v1                  \n\t"
                "mv             t3, %[BK]               \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // load scale A0
                "flw            fa0, (%[A0])            \n\t"  // A0 scale
                "lh             t1, 4(%[A0])            \n\t"  // A0 asum
                "addi           %[A0], %[A0], 6         \n\t"

                // load scale B
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vle16.v        v12, (%[B])             \n\t"
                "addi           %[B], %[B], 64          \n\t"
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vpack.vv       v14, v12, v12, 3        \n\t"

                // load scale A1
                "flw            fa1, (%[A1])            \n\t"  // A1 scale
                "lh             t2, 4(%[A1])            \n\t"  // A1 asum
                "addi           %[A1], %[A1], 6         \n\t"
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vmv.v.x        v10, t1                 \n\t"
                "vmv.v.x        v11, t2                 \n\t"

                "vpack.vv       v18, v10, v11, 1        \n\t"
                "vsll.vi        v18, v18, 3             \n\t"  // mul 8
                "vfcvt.f.x.v    v18, v18                \n\t"

                "vsetvli        t0, x0, e8, mf4         \n\t"  // A0 data
                "vle8.v         v16, (%[A0])            \n\t"
                "addi           %[A0], %[A0], 32        \n\t"  // 1*32@i8
                "vle8.v         v20, (%[A1])            \n\t"
                "addi           %[A1], %[A1], 32        \n\t"  // 1*32@i8

                "vl4r.v         v4, (%[B])              \n\t"  // 32*32@i4
                "addi           %[B], %[B], 512         \n\t"

                "vsrl.vi        v17, v16, 4             \n\t"
                "vsrl.vi        v21, v20, 4             \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vnpack4.vv     v2, v16, v20, 2         \n\t"  // low  u4
                "vnpack4.vv     v3, v17, v21, 2         \n\t"  // high s4

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vor.vv         v19, v18, v18           \n\t"
                "vor.vv         v20, v18, v18           \n\t"
                "vor.vv         v21, v18, v18           \n\t"

                // i4 * i4 vmadot
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vmadotsu.hp    v18, v3, v4, v1, 0, i4  \n\t"  // high 4
                "vmadotsu.hp    v19, v3, v5, v1, 0, i4  \n\t"
                "vmadotsu.hp    v20, v3, v6, v1, 0, i4  \n\t"
                "vmadotsu.hp    v21, v3, v7, v1, 0, i4  \n\t"
                "vmadotu.hp     v18, v2, v4, v0, 0, i4  \n\t"  // low 4
                "vmadotu.hp     v19, v2, v5, v0, 0, i4  \n\t"
                "vmadotu.hp     v20, v2, v6, v0, 0, i4  \n\t"
                "vmadotu.hp     v21, v2, v7, v0, 0, i4  \n\t"

                "vpack.vv       v8, v18, v19, 1         \n\t"
                "vpack.vv       v12, v20, v21, 1        \n\t"
                "vpack.vv       v20, v8, v12, 2         \n\t"

                "vfwmul.vv      v16, v20, v14           \n\t"

                "vsetvli        t0, x0, e32, m1         \n\t"

                "addi           t3, t3, -1              \n\t"
                "vfmacc.vf      v28, fa0, v16           \n\t"
                "vfmacc.vf      v29, fa1, v17           \n\t"

                "bgtz           t3, BLK_LOOP%=          \n\t"

                // save
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vse32.v        v28, (%[DST0])          \n\t"
                "vse32.v        v29, (%[DST1])          \n\t"
                : [A0] "+r"(a_data0), [A1] "+r"(a_data1), [B] "+r"(b_data)
                : [DST0] "r"(dst_c0), [DST1] "r"(dst_c1), [BK] "r"(k_blks)
                : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                  "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3");
        }
    } else {
        for (size_t ni = 0; ni < count_n; ni += 32) {
            uint8_t * b_data  = (uint8_t *) quant_b_data + ni * b_data_stride;
            int8_t *  a_data0 = (int8_t *) quant_a_ptr[0];
            int8_t *  a_data1 = (int8_t *) quant_a_ptr[1];
            float *   dst_c0  = (float *) c_ptr[0] + ni;
            float *   dst_c1  = (float *) c_ptr[1] + ni;

            asm volatile(
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vxor.vv        v28, v28, v28           \n\t"
                "vxor.vv        v29, v29, v29           \n\t"
                "vmv.v.i        v0, 1                   \n\t"  // init the scale
                "vsll.vi        v1, v0, 4               \n\t"
                "vfcvt.f.x.v    v0, v0                  \n\t"
                "vfcvt.f.x.v    v1, v1                  \n\t"
                "mv             t3, %[BK]               \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // load scale A0
                "flw            fa0, (%[A0])            \n\t"  // A0 scale
                "lh             t1, 4(%[A0])            \n\t"  // A0 asum
                "addi           %[A0], %[A0], 6         \n\t"

                // load scale B
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vle16.v        v12, (%[B])             \n\t"
                "addi           %[B], %[B], 64          \n\t"
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vpack.vv       v14, v12, v12, 3        \n\t"

                // load scale A1
                "flw            fa1, (%[A1])            \n\t"  // A1 scale
                "lh             t2, 4(%[A1])            \n\t"  // A1 asum
                "addi           %[A1], %[A1], 6         \n\t"

                // load zp
                "vsetvli        t0, x0, e8, mf4         \n\t"
                "vle8.v         v8, (%[B])              \n\t"
                "addi           %[B], %[B], 32          \n\t"
                "vwaddu.vx      v10, v8, x0             \n\t"

                "vsetvli        t0, x0, e8, mf4         \n\t"  // A0 data
                "vle8.v         v16, (%[A0])            \n\t"
                "addi           %[A0], %[A0], 32        \n\t"  // 1*32@i8
                "vle8.v         v20, (%[A1])            \n\t"
                "addi           %[A1], %[A1], 32        \n\t"  // 1*32@i8

                "vl4r.v         v4, (%[B])              \n\t"  // 32*32@i4
                "addi           %[B], %[B], 512         \n\t"

                "vsrl.vi        v17, v16, 4             \n\t"
                "vsrl.vi        v21, v20, 4             \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vnpack4.vv     v2, v16, v20, 2         \n\t"  // low  u4
                "vnpack4.vv     v3, v17, v21, 2         \n\t"  // high s4

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vxor.vv        v18, v18, v18           \n\t"
                "vxor.vv        v19, v19, v19           \n\t"
                "vxor.vv        v20, v20, v20           \n\t"
                "vxor.vv        v21, v21, v21           \n\t"

                // i4 * i4 vmadot
                "vsetvli        t0, x0, e16, m1         \n\t"
                "vmadotsu.hp    v18, v3, v4, v1, 0, i4  \n\t"  // high 4
                "vmadotsu.hp    v19, v3, v5, v1, 0, i4  \n\t"
                "vmadotsu.hp    v20, v3, v6, v1, 0, i4  \n\t"
                "vmadotsu.hp    v21, v3, v7, v1, 0, i4  \n\t"
                "vmadotu.hp     v18, v2, v4, v0, 0, i4  \n\t"  // low 4
                "vmadotu.hp     v19, v2, v5, v0, 0, i4  \n\t"
                "vmadotu.hp     v20, v2, v6, v0, 0, i4  \n\t"
                "vmadotu.hp     v21, v2, v7, v0, 0, i4  \n\t"

                "vpack.vv       v8, v18, v19, 1         \n\t"
                "vpack.vv       v12, v20, v21, 1        \n\t"
                "vpack.vv       v20, v8, v12, 2         \n\t"
                // asum*zp
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vwmul.vx       v2, v10, t1             \n\t"
                "vwmul.vx       v4, v10, t2             \n\t"

                "vsetvli        t0, x0, e32, m1         \n\t"

                "vfcvt.f.x.v    v2, v2                  \n\t"
                "vfcvt.f.x.v    v4, v4                  \n\t"

                "vsetvli        t0, x0, e16, m1         \n\t"
                "vfwcvt.f.f.v   v16, v20                \n\t"

                "vfwcvt.f.f.v   v18, v14                \n\t"

                // +asum*zp
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vfadd.vv       v16, v16, v2            \n\t"
                "vfadd.vv       v17, v17, v4            \n\t"
                "vfmul.vv       v16, v16, v18           \n\t"
                "vfmul.vv       v17, v17, v18           \n\t"

                "addi           t3, t3, -1              \n\t"
                "vfmacc.vf      v28, fa0, v16           \n\t"
                "vfmacc.vf      v29, fa1, v17           \n\t"

                "bgtz           t3, BLK_LOOP%=          \n\t"

                // save
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vse32.v        v28, (%[DST0])          \n\t"
                "vse32.v        v29, (%[DST1])          \n\t"
                : [A0] "+r"(a_data0), [A1] "+r"(a_data1), [B] "+r"(b_data)
                : [DST0] "r"(dst_c0), [DST1] "r"(dst_c1), [BK] "r"(k_blks)
                : "t0", "t1", "t2", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                  "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
                  "v26", "v27", "v28", "v29", "v30", "v31", "fa0", "fa1", "fa2", "fa3");
        }
    }
}

void moe_gemm_kernel_i8i5_m2_impl(const uint8_t ** quant_a_ptr,
                                  const uint8_t *  quant_b_data,
                                  const uint8_t *  quant_b_zp,
                                  float **         c_ptr,
                                  size_t           count_n,
                                  size_t           k_blks) {
    constexpr size_t K_BLK_LEN        = 32;
    constexpr size_t NB_COLS          = 32;
    constexpr size_t B_SCALE_BYTES    = NB_COLS * sizeof(_Float16);
    constexpr size_t B_ZP_BYTES       = NB_COLS * sizeof(uint8_t);
    constexpr size_t B_QH_BYTES       = NB_COLS * K_BLK_LEN / 8 * sizeof(uint8_t);
    constexpr size_t B_QS_BYTES       = NB_COLS * K_BLK_LEN / 2 * sizeof(uint8_t);
    constexpr size_t B_Q50_BLK_STRIDE = B_SCALE_BYTES + B_QH_BYTES + B_QS_BYTES;
    constexpr size_t B_Q51_BLK_STRIDE = B_SCALE_BYTES + B_ZP_BYTES + B_QH_BYTES + B_QS_BYTES;
    static_assert(B_Q50_BLK_STRIDE == sizeof(nrow_block_q5_0<NB_COLS>) &&
                  B_Q51_BLK_STRIDE == sizeof(nrow_block_q5_1<NB_COLS>), "Q5 packed block layout");

    if (quant_b_zp == NULL) {
        for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
            size_t    nb_real = std::min<size_t>(NB_COLS, count_n - ni);
            uint8_t * b_data  = (uint8_t *) quant_b_data + (ni / NB_COLS) * k_blks * B_Q50_BLK_STRIDE;
            int8_t *  a_data0 = (int8_t *) quant_a_ptr[0];
            int8_t *  a_data1 = (int8_t *) quant_a_ptr[1];
            float *   dst_c0  = (float *) c_ptr[0] + ni;
            float *   dst_c1  = (float *) c_ptr[1] + ni;

            asm volatile(
                "mv             t4, %[BK]               \n\t"
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v2, v0, v0              \n\t"
                "vxor.vv        v3, v0, v0              \n\t"

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // ---- load B scale/Bh/Bs and advance to the next q5_0 k-block ----
                "vsetvli        t0, x0, e8, mf2         \n\t"
                "vle8.v         v1, (%[B])              \n\t"  // v1 = scale_fp16 × 32
                "addi           %[B], %[B], 64          \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vle8.v         v0, (%[B])              \n\t"  // v0 = Bh N32K32 1-bit packed
                "addi           %[B], %[B], 128         \n\t"
                "vl4r.v         v8, (%[B])              \n\t"  // v8..v11 = Bs N32K32 i4
                "addi           %[B], %[B], 512         \n\t"

                // ---- load A0/A1 header then payload, each block stride = 38B ----
                "flw            f0, (%[A0])             \n\t"  // f0 = A0 scale (fp32)
                "lh             t2, 4(%[A0])            \n\t"  // t2 = A0 asum (int16)
                "addi           %[A0], %[A0], 6         \n\t"
                "flw            f1, (%[A1])             \n\t"  // f1 = A1 scale (fp32)
                "lh             t3, 4(%[A1])            \n\t"  // t3 = A1 asum (int16)
                "addi           %[A1], %[A1], 6         \n\t"
                "vsetvli        t0, x0, e8, mf4         \n\t"
                "vle8.v         v4, (%[A0])             \n\t"  // v4 = A0 M1K32 int8
                "addi           %[A0], %[A0], 32        \n\t"
                "vle8.v         v5, (%[A1])             \n\t"  // v5 = A1 M1K32 int8
                "addi           %[A1], %[A1], 32        \n\t"

                //// ---- A nibble unpacking ----
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vand.vi        v12, v8, 0xF            \n\t"  //8bit(lo4) //[8*32]
                "vand.vi        v13, v9, 0xF            \n\t"
                "vand.vi        v14, v10, 0xF           \n\t"
                "vand.vi        v15, v11, 0xF           \n\t"
                "vsrl.vi        v8, v8, 4               \n\t"  //8bit(hi4)
                "vsrl.vi        v9, v9, 4               \n\t"
                "vsrl.vi        v10, v10, 4             \n\t"
                "vsrl.vi        v11, v11, 4             \n\t"

                "slli           t2, t2, 4               \n\t"  // a_sum * 16;
                "slli           t3, t3, 4               \n\t"
                // [4*32]*2
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vpack.vv       v16, v12, v8, 0         \n\t"
                "vpack.vv       v18, v13, v9, 0         \n\t"
                "vpack.vv       v20, v14, v10, 0        \n\t"
                "vpack.vv       v22, v15, v11, 0        \n\t"

                "li             t1, 16                  \n\t"
                "vsetvli        t0, x0, e8, m8          \n\t"
                "vadd.vx        v16, v16, t1, v0.t      \n\t"

                // [4*32]*2 -> [8*16]
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vupack.vv      v8, v16, v17, 1         \n\t"
                "vupack.vv      v10, v18, v19, 1        \n\t"
                "vupack.vv      v12, v20, v21, 1        \n\t"
                "vupack.vv      v14, v22, v23, 1        \n\t"

                "vpack.vv       v6, v4, v5, 2           \n\t"

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v24, v16, v16           \n\t"
                "vxor.vv        v26, v16, v16           \n\t"
                "vupack.vv      v4, v6, v7, 1           \n\t"
                "vxor.vv        v28, v16, v16           \n\t"
                "vxor.vv        v30, v16, v16           \n\t"

                // ---- i8 main dot products ----
                // vmadot: A × unsigned Bh × 16 → fp16 accumulate
                "vmadot         v24, v4, v8, i8         \n\t"  // N0..7
                "vmadot         v26, v4, v10, i8        \n\t"  // N8..15
                "vmadot         v28, v4, v12, i8        \n\t"  // N16..23
                "vmadot         v30, v4, v14, i8        \n\t"  // N24..31
                // vmadot: A × unsigned Bh × 1 → fp16 accumulate
                "vmadot         v24, v5, v9, i8         \n\t"  // N0..7
                "vmadot         v26, v5, v11, i8        \n\t"  // N8..15
                "vmadot         v28, v5, v13, i8        \n\t"  // N16..23
                "vmadot         v30, v5, v15, i8        \n\t"  // N24..31

                "vpack.vv       v16, v24, v26, 2        \n\t"  // v16 = N0..15
                "vpack.vv       v18, v28, v30, 2        \n\t"  // v18 = N16..31
                "vpack.vv       v24, v16, v18, 3        \n\t"  // v24 = N0..31

                "vadd.vx        v24, v24, t2            \n\t"
                "vadd.vx        v25, v25, t3            \n\t"
                // b_scale fp16 -> fp32
                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vfwcvt.f.f.v   v28, v1                 \n\t"

                // a_scale * b_scale;
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vfcvt.f.x.v    v26, v24                \n\t"
                "vfcvt.f.x.v    v27, v25                \n\t"
                "vfmul.vf       v30, v28, f0            \n\t"
                "vfmul.vf       v31, v28, f1            \n\t"
                // static_cast<float>(qsum) * a_scale * b_scale;
                "vfmacc.vv      v2, v30, v26            \n\t"
                "vfmacc.vv      v3, v31, v27            \n\t"

                "addi           t4, t4, -1              \n\t"
                "bgtz           t4, BLK_LOOP%=          \n\t"

                "vsetvli        t0, %[NR], e32, m1      \n\t"
                "vse32.v        v2, (%[DST0])           \n\t"
                "vse32.v        v3, (%[DST1])           \n\t"
                : [A0] "+r"(a_data0), [A1] "+r"(a_data1), [B] "+r"(b_data)
                : [DST0] "r"(dst_c0), [DST1] "r"(dst_c1), [BK] "r"(k_blks), [NR] "r"(nb_real)
                : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                  "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                  "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "f0", "f1");
        }
    } else {
        for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
            size_t    nb_real = std::min<size_t>(NB_COLS, count_n - ni);
            uint8_t * b_data  = (uint8_t *) quant_b_data + (ni / NB_COLS) * k_blks * B_Q51_BLK_STRIDE;
            int8_t *  a_data0 = (int8_t *) quant_a_ptr[0];
            int8_t *  a_data1 = (int8_t *) quant_a_ptr[1];
            float *   dst_c0  = (float *) c_ptr[0] + ni;
            float *   dst_c1  = (float *) c_ptr[1] + ni;

            asm volatile(
                "mv             t4, %[BK]               \n\t"
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v2, v0, v0              \n\t"
                "vxor.vv        v3, v0, v0              \n\t"
                "addi           t5, %[B], %[B_SCALE_BYTES]            \n\t"  // t5 = zp   (32B)
                "addi           t6, %[B], %[B_QH_OFF]            \n\t"  // t6 = qh   (128B)
                "addi           s1, %[B], %[B_QS_OFF]           \n\t"  // s1 = qs   (512B)

                ".align 4                               \n\t"
                "BLK_LOOP%=:                            \n\t"
                // ---- load B scale/zp/Bh/Bs and advance to the next q5_1 k-block ----
                "vsetvli        t0, x0, e8, mf2         \n\t"
                "vle8.v         v1, (%[B])              \n\t"  // v1 = scale_fp16 × 32
                "addi           %[B], %[B], %[B_BLK_STRIDE]         \n\t"
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vle8.v         v0, (t6)                \n\t"  // v0 = Bh N32K32 1-bit packed
                "addi           t6, t6, %[B_BLK_STRIDE]             \n\t"
                "vl4r.v         v8, (s1)                \n\t"  // v8..v11 = Bs N32K32 i4
                "addi           s1, s1, %[B_BLK_STRIDE]             \n\t"

                // ---- load A0/A1 header then payload, each block stride = 38B ----
                "flw            f0, (%[A0])             \n\t"  // f0 = A0 scale (fp32)
                "lh             t2, 4(%[A0])            \n\t"  // t2 = A0 asum (int16)
                "addi           %[A0], %[A0], 6         \n\t"
                "flw            f1, (%[A1])             \n\t"  // f1 = A1 scale (fp32)
                "lh             t3, 4(%[A1])            \n\t"  // t3 = A1 asum (int16)
                "addi           %[A1], %[A1], 6         \n\t"
                "vsetvli        t0, x0, e8, mf4         \n\t"
                "vle8.v         v4, (%[A0])             \n\t"  // v4 = A0 M1K32 int8
                "addi           %[A0], %[A0], 32        \n\t"
                "vle8.v         v5, (%[A1])             \n\t"  // v5 = A1 M1K32 int8
                "addi           %[A1], %[A1], 32        \n\t"

                //// ---- A nibble unpacking ----
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vand.vi        v12, v8, 0xF            \n\t"  //8bit(lo4) //[8*32]
                "vand.vi        v13, v9, 0xF            \n\t"
                "vand.vi        v14, v10, 0xF           \n\t"
                "vand.vi        v15, v11, 0xF           \n\t"
                "vsrl.vi        v8, v8, 4               \n\t"  //8bit(hi4)
                "vsrl.vi        v9, v9, 4               \n\t"
                "vsrl.vi        v10, v10, 4             \n\t"
                "vsrl.vi        v11, v11, 4             \n\t"

                // q5_1 uses explicit zp, so keep a_sum unshifted here.
                // [4*32]*2
                "vpack.vv       v16, v12, v8, 0         \n\t"
                "vpack.vv       v18, v13, v9, 0         \n\t"
                "vpack.vv       v20, v14, v10, 0        \n\t"
                "vpack.vv       v22, v15, v11, 0        \n\t"

                "li             t1, 16                  \n\t"
                "vsetvli        t0, x0, e8, m8          \n\t"
                "vadd.vx        v16, v16, t1, v0.t      \n\t"

                // [4*32]*2 -> [8*16]
                "vsetvli        t0, x0, e8, m1          \n\t"
                "vupack.vv      v8, v16, v17, 1         \n\t"
                "vupack.vv      v10, v18, v19, 1        \n\t"
                "vupack.vv      v12, v20, v21, 1        \n\t"
                "vupack.vv      v14, v22, v23, 1        \n\t"

                "vpack.vv       v6, v4, v5, 2           \n\t"

                // init the accumu to asum * zp
                "vsetvli        t0, x0, e32, m1         \n\t"
                "vxor.vv        v24, v16, v16           \n\t"
                "vxor.vv        v26, v16, v16           \n\t"
                "vupack.vv      v4, v6, v7, 1           \n\t"
                "vxor.vv        v28, v16, v16           \n\t"
                "vxor.vv        v30, v16, v16           \n\t"

                // ---- i8 main dot products ----
                // vmadot: A × unsigned Bh × 16 → fp16 accumulate
                "vmadot         v24, v4, v8, i8         \n\t"  // N0..7
                "vmadot         v26, v4, v10, i8        \n\t"  // N8..15
                "vmadot         v28, v4, v12, i8        \n\t"  // N16..23
                "vmadot         v30, v4, v14, i8        \n\t"  // N24..31
                // vmadot: A × unsigned Bh × 1 → fp16 accumulate
                "vmadot         v24, v5, v9, i8         \n\t"  // N0..7
                "vmadot         v26, v5, v11, i8        \n\t"  // N8..15
                "vmadot         v28, v5, v13, i8        \n\t"  // N16..23
                "vmadot         v30, v5, v15, i8        \n\t"  // N24..31

                "vsetvli        t0, x0, e8, mf4         \n\t"
                "vle8.v         v4, (t5)                \n\t"  // v4 = Bzp N32 uint8
                "addi           t5, t5, %[B_BLK_STRIDE]             \n\t"

                "vsetvli        t0, x0, e8, m1          \n\t"
                "vpack.vv       v16, v24, v26, 2        \n\t"  // v16 = N0..15
                "vpack.vv       v18, v28, v30, 2        \n\t"  // v18 = N16..31
                "vpack.vv       v24, v16, v18, 3        \n\t"  // v24 = N0..31

                "vsetvli        t0, x0, e8, mf4         \n\t"
                "vwaddu.vx      v28, v4, x0             \n\t"

                "vsetvli        t0, x0, e16, mf2        \n\t"
                "vwmul.vx       v30, v28, t2            \n\t"
                "vwmul.vx       v31, v28, t3            \n\t"

                // b_scale fp16 -> fp32
                "vfwcvt.f.f.v   v28, v1                 \n\t"

                "vsetvli        t0, x0, e32, m1         \n\t"
                "vadd.vv        v24, v24, v30           \n\t"
                "vadd.vv        v25, v25, v31           \n\t"

                // a_scale * b_scale;
                "vfcvt.f.x.v    v26, v24                \n\t"
                "vfcvt.f.x.v    v27, v25                \n\t"
                "vfmul.vf       v30, v28, f0            \n\t"
                "vfmul.vf       v31, v28, f1            \n\t"
                // static_cast<float>(qsum) * a_scale * b_scale;
                "vfmacc.vv      v2, v30, v26            \n\t"
                "vfmacc.vv      v3, v31, v27            \n\t"

                "addi           t4, t4, -1              \n\t"
                "bgtz           t4, BLK_LOOP%=          \n\t"

                "vsetvli        t0, %[NR], e32, m1      \n\t"
                "vse32.v        v2, (%[DST0])           \n\t"
                "vse32.v        v3, (%[DST1])           \n\t"
                : [A0] "+r"(a_data0), [A1] "+r"(a_data1), [B] "+r"(b_data)
                : [DST0] "r"(dst_c0), [DST1] "r"(dst_c1), [BK] "r"(k_blks), [NR] "r"(nb_real),
                  [B_SCALE_BYTES] "i"(B_SCALE_BYTES), [B_BLK_STRIDE] "i"(B_Q51_BLK_STRIDE),
                  [B_QH_OFF] "i"(B_SCALE_BYTES + B_ZP_BYTES),
                  [B_QS_OFF] "i"(B_SCALE_BYTES + B_ZP_BYTES + B_QH_BYTES)
                : "cc", "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "v0", "v1", "v2", "v3", "v4", "v5",
                  "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
                  "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "f0", "f1");
        }
    }
}

size_t gemm_i8i2k_k256(a_pack          ap,
                              size_t          blk_len,
                              const uint8_t * quant_a_ptr,
                              const uint8_t * quant_b_data,
                              const uint8_t * quant_b_zp,
                              float *         c_ptr,
                              size_t          count_m,
                              size_t          count_n,
                              size_t          k_blks,
                              size_t          ldc) {
    GGML_ASSERT(blk_len == 256);
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4);
        gemm_kernel_i8i2k_m4(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    gemm_kernel_i8i2k_m1(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks);
    return 1;
}

size_t gemm_i8i3k_k256(a_pack          ap,
                              size_t          blk_len,
                              const uint8_t * quant_a_ptr,
                              const uint8_t * quant_b_data,
                              const uint8_t * quant_b_zp,
                              float *         c_ptr,
                              size_t          count_m,
                              size_t          count_n,
                              size_t          k_blks,
                              size_t          ldc) {
    GGML_ASSERT(blk_len == 256);
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4);
        gemm_kernel_i8i3k_m4(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    gemm_kernel_i8i3k_m1(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks);
    return 1;
}

size_t gemm_i8i4_k32(a_pack          ap,
                            size_t          blk_len,
                            const uint8_t * quant_a_ptr,
                            const uint8_t * quant_b_data,
                            const uint8_t * quant_b_zp,
                            float *         c_ptr,
                            size_t          count_m,
                            size_t          count_n,
                            size_t          k_blks,
                            size_t          ldc) {
    GGML_ASSERT(blk_len == 32);
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4);
        gemm_kernel_i8i4_m4(quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    gemm_kernel_i8i4_m1(quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_n, k_blks);
    return 1;
}

size_t gemm_i8i4_k256(a_pack          ap,
                      size_t          blk_len,
                      const uint8_t * quant_a_ptr,
                      const uint8_t * quant_b_data,
                      const uint8_t * quant_b_zp,
                      float *         c_ptr,
                      size_t          count_m,
                      size_t          count_n,
                      size_t          k_blks,
                      size_t          ldc) {
    GGML_ASSERT(blk_len == 256);
    if (quant_b_zp != nullptr) {
        // Q4_1/Q4_K store unsigned nibbles with a separate zp area.
        if (count_m >= 4) {
            GGML_ASSERT(ap == a_pack::r4_al);
            gemm_kernel_i8i4_hpzp_al_m4(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
            return 4;
        }
        gemm_kernel_i8i4_hpzp_m1(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks);
        return 1;
    }
    // Q4_0 folds its zero point into the nibble encoding.
    if (count_m >= 8) {
        GGML_ASSERT(ap == a_pack::r8);
        gemm_kernel_i8i4_hp_al_m8(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
        return 8;
    }
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4_al);
        gemm_kernel_i8i4_hp_al_m4(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    gemm_kernel_i8i4_hp_al_m1(quant_a_ptr, quant_b_data, c_ptr, count_n, k_blks);
    return 1;
}

size_t gemm_i8i4_k32_rows(a_pack           ap,
                                 size_t           blk_len,
                                 const uint8_t ** quant_a_ptr,
                                 const uint8_t *  quant_b_data,
                                 const uint8_t *  quant_b_zp,
                                 float **         c_ptr,
                                 size_t           count_m,
                                 size_t           count_n,
                                 size_t           k_blks,
                                 size_t           ldc) {
    GGML_ASSERT(ap == a_pack::r1);
    GGML_ASSERT(blk_len == 32);
    moe_gemm_kernel_i8i4_m2_impl(quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_n, k_blks);
    return 2;
}
size_t gemm_i8i5_k32(a_pack          ap,
                            size_t          blk_len,
                            const uint8_t * quant_a_ptr,
                            const uint8_t * quant_b_data,
                            const uint8_t * quant_b_zp,
                            float *         c_ptr,
                            size_t          count_m,
                            size_t          count_n,
                            size_t          k_blks,
                            size_t          ldc) {
    GGML_ASSERT(blk_len == 32);
    if (count_m >= 4) {
        GGML_ASSERT(ap == a_pack::r4);
        gemm_kernel_i8i5_m4(quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_n, k_blks, ldc);
        return 4;
    }
    gemm_kernel_i8i5_m1(quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_n, k_blks);
    return 1;
}

size_t gemm_i8i5_k32_rows(a_pack           ap,
                                 size_t           blk_len,
                                 const uint8_t ** quant_a_ptr,
                                 const uint8_t *  quant_b_data,
                                 const uint8_t *  quant_b_zp,
                                 float **         c_ptr,
                                 size_t           count_m,
                                 size_t           count_n,
                                 size_t           k_blks,
                                 size_t           ldc) {
    GGML_ASSERT(ap == a_pack::r1);
    GGML_ASSERT(blk_len == 32);
    moe_gemm_kernel_i8i5_m2_impl(quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_n, k_blks);
    return 2;
}

// A/B use [K/8][M16|N32][K8]; the output is row-major FP32.
template <bool FA_DIRECT_ACCUMULATE>
static void gemm_kernel_f16f16f32_m16_vfwmadot_impl(size_t           gemm_k,
                                        const _Float16 * b_f16_k8,
                                        const _Float16 * a_f16_k8,
                                        float *          c_ptr,
                                        size_t           count_m,
                                        size_t          count_n,
                                        size_t           ldc,
                                        bool             accumulate) {
    GGML_ASSERT(count_m > 0 && count_m <= 16);
    GGML_ASSERT(count_n > 0 && count_n <= 32);
    GGML_ASSERT(gemm_k > 0 && gemm_k % 8 == 0);
    // count_n < 32 with a partial-M accumulate seed is not supported (every
    // call site gates on N % 32 == 0, so tiles are always full N32).
    GGML_ASSERT(count_m == 16 || count_n == 32 || !accumulate);

    alignas(128) float tile[16 * 32];
    const _Float16 *   a0            = a_f16_k8;
    const _Float16 *   a1            = a_f16_k8 + 64;
    const _Float16 *   b0            = b_f16_k8;
    const _Float16 *   b1            = b_f16_k8 + 64;
    const _Float16 *   b2            = b_f16_k8 + 128;
    const _Float16 *   b3            = b_f16_k8 + 192;
    size_t             kc_left       = gemm_k / 8;
    // Accumulator register pairs are not row-major; add existing C only after unpacking.
    // The local tile also avoids writing beyond a partial-M output.
    const bool       via_tile      = !FA_DIRECT_ACCUMULATE && (accumulate || count_m != 16);
    const bool       store_vs8r    = count_m == 16 && count_n == 32 && ldc == 32 && !accumulate;
    float *          out           = via_tile ? tile : c_ptr;
    const size_t     out_row_bytes = (via_tile ? size_t{ 32 } : ldc) * sizeof(float);

#define GGML_IME2_PV_LOAD(VREG)                             \
    "vle32.v         " #VREG ", (t1)                \n\t"   \
    "add             t1, t1, %[out_stride]          \n\t"

#define GGML_IME2_PV_STORE(VREG)                            \
    "vse32.v         " #VREG ", (%[out])            \n\t"   \
    "add             %[out], %[out], %[out_stride]  \n\t"

#define GGML_IME2_PV_ACCUMULATE_ROW(VREG)                   \
    "vle32.v         v0, (%[out])                   \n\t"   \
    "vfadd.vv        " #VREG ", v0, " #VREG "       \n\t"   \
    "vse32.v         " #VREG ", (%[out])            \n\t"   \
    "addi            t1, t1, -1                     \n\t"   \
    "beqz            t1, .L_f16_store_done_%=       \n\t"   \
    "add             %[out], %[out], %[out_stride]  \n\t"

    asm volatile(
        "vsetvli         t0, zero, e32, m4, tu, mu                      \n\t"
        "vxor.vv         v12, v12, v12                                  \n\t"
        "vxor.vv         v16, v16, v16                                  \n\t"
        "vxor.vv         v20, v20, v20                                  \n\t"
        "vxor.vv         v24, v24, v24                                  \n\t"
        "vsetvli         t0, zero, e16, m1, tu, mu                      \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_single_%=                     \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vle16.v         v2, (%[b0])                                    \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vle16.v         v8, (%[b0])                                    \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vle16.v         v3, (%[b1])                                    \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vle16.v         v9, (%[b1])                                    \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vle16.v         v4, (%[b2])                                    \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vle16.v         v10, (%[b2])                                   \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vle16.v         v5, (%[b3])                                    \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vle16.v         v11, (%[b3])                                   \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_0_%=                     \n\t"
        ".L_f16_l2_loop_%=:                                             \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vfwmadot        v12, v0, v2                                    \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vfwmadot        v20, v1, v2                                    \n\t"
        "vle16.v         v28, (%[b0])                                   \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vfwmadot        v14, v0, v3                                    \n\t"
        "vfwmadot        v22, v1, v3                                    \n\t"
        "vle16.v         v29, (%[b1])                                   \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vfwmadot        v16, v0, v4                                    \n\t"
        "vfwmadot        v24, v1, v4                                    \n\t"
        "vle16.v         v30, (%[b2])                                   \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vfwmadot        v18, v0, v5                                    \n\t"
        "vle16.v         v31, (%[b3])                                   \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vfwmadot        v26, v1, v5                                    \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_1_%=                     \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vfwmadot        v12, v6, v8                                    \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vfwmadot        v20, v7, v8                                    \n\t"
        "vle16.v         v2, (%[b0])                                    \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vfwmadot        v14, v6, v9                                    \n\t"
        "vfwmadot        v22, v7, v9                                    \n\t"
        "vle16.v         v3, (%[b1])                                    \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vfwmadot        v16, v6, v10                                   \n\t"
        "vfwmadot        v24, v7, v10                                   \n\t"
        "vle16.v         v4, (%[b2])                                    \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vfwmadot        v18, v6, v11                                   \n\t"
        "vle16.v         v5, (%[b3])                                    \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vfwmadot        v26, v7, v11                                   \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_2_%=                     \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vfwmadot        v12, v0, v28                                   \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vfwmadot        v20, v1, v28                                   \n\t"
        "vle16.v         v8, (%[b0])                                    \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vfwmadot        v14, v0, v29                                   \n\t"
        "vfwmadot        v22, v1, v29                                   \n\t"
        "vle16.v         v9, (%[b1])                                    \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vfwmadot        v16, v0, v30                                   \n\t"
        "vfwmadot        v24, v1, v30                                   \n\t"
        "vle16.v         v10, (%[b2])                                   \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vfwmadot        v18, v0, v31                                   \n\t"
        "vle16.v         v11, (%[b3])                                   \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vfwmadot        v26, v1, v31                                   \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_3_%=                     \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vfwmadot        v12, v6, v2                                    \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vfwmadot        v20, v7, v2                                    \n\t"
        "vle16.v         v28, (%[b0])                                   \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vfwmadot        v14, v6, v3                                    \n\t"
        "vfwmadot        v22, v7, v3                                    \n\t"
        "vle16.v         v29, (%[b1])                                   \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vfwmadot        v16, v6, v4                                    \n\t"
        "vfwmadot        v24, v7, v4                                    \n\t"
        "vle16.v         v30, (%[b2])                                   \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vfwmadot        v18, v6, v5                                    \n\t"
        "vle16.v         v31, (%[b3])                                   \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vfwmadot        v26, v7, v5                                    \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_4_%=                     \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vfwmadot        v12, v0, v8                                    \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vfwmadot        v20, v1, v8                                    \n\t"
        "vle16.v         v2, (%[b0])                                    \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vfwmadot        v14, v0, v9                                    \n\t"
        "vfwmadot        v22, v1, v9                                    \n\t"
        "vle16.v         v3, (%[b1])                                    \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vfwmadot        v16, v0, v10                                   \n\t"
        "vfwmadot        v24, v1, v10                                   \n\t"
        "vle16.v         v4, (%[b2])                                    \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vfwmadot        v18, v0, v11                                   \n\t"
        "vle16.v         v5, (%[b3])                                    \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vfwmadot        v26, v1, v11                                   \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_5_%=                     \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "addi            %[a0], %[a0], 256                              \n\t"
        "vfwmadot        v12, v6, v28                                   \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "addi            %[a1], %[a1], 256                              \n\t"
        "vfwmadot        v20, v7, v28                                   \n\t"
        "vle16.v         v8, (%[b0])                                    \n\t"
        "addi            %[b0], %[b0], 512                              \n\t"
        "vfwmadot        v14, v6, v29                                   \n\t"
        "vfwmadot        v22, v7, v29                                   \n\t"
        "vle16.v         v9, (%[b1])                                    \n\t"
        "addi            %[b1], %[b1], 512                              \n\t"
        "vfwmadot        v16, v6, v30                                   \n\t"
        "vfwmadot        v24, v7, v30                                   \n\t"
        "vle16.v         v10, (%[b2])                                   \n\t"
        "addi            %[b2], %[b2], 512                              \n\t"
        "vfwmadot        v18, v6, v31                                   \n\t"
        "vle16.v         v11, (%[b3])                                   \n\t"
        "addi            %[b3], %[b3], 512                              \n\t"
        "vfwmadot        v26, v7, v31                                   \n\t"
        "addi            %[kc], %[kc], -1                               \n\t"
        "beqz            %[kc], .L_f16_l2_tail_0_%=                     \n\t"
        "j               .L_f16_l2_loop_%=                              \n\t"
        ".L_f16_l2_tail_0_%=:                                           \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "vfwmadot        v12, v0, v2                                    \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "vfwmadot        v20, v1, v2                                    \n\t"
        "vfwmadot        v14, v0, v3                                    \n\t"
        "vfwmadot        v22, v1, v3                                    \n\t"
        "vfwmadot        v16, v0, v4                                    \n\t"
        "vfwmadot        v24, v1, v4                                    \n\t"
        "vfwmadot        v18, v0, v5                                    \n\t"
        "vfwmadot        v26, v1, v5                                    \n\t"
        "vfwmadot        v12, v6, v8                                    \n\t"
        "vfwmadot        v20, v7, v8                                    \n\t"
        "vfwmadot        v14, v6, v9                                    \n\t"
        "vfwmadot        v22, v7, v9                                    \n\t"
        "vfwmadot        v16, v6, v10                                   \n\t"
        "vfwmadot        v24, v7, v10                                   \n\t"
        "vfwmadot        v18, v6, v11                                   \n\t"
        "vfwmadot        v26, v7, v11                                   \n\t"
        "j               .L_f16_l2_pack_%=                              \n\t"
        ".L_f16_l2_tail_1_%=:                                           \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "vfwmadot        v12, v6, v8                                    \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "vfwmadot        v20, v7, v8                                    \n\t"
        "vfwmadot        v14, v6, v9                                    \n\t"
        "vfwmadot        v22, v7, v9                                    \n\t"
        "vfwmadot        v16, v6, v10                                   \n\t"
        "vfwmadot        v24, v7, v10                                   \n\t"
        "vfwmadot        v18, v6, v11                                   \n\t"
        "vfwmadot        v26, v7, v11                                   \n\t"
        "vfwmadot        v12, v0, v28                                   \n\t"
        "vfwmadot        v20, v1, v28                                   \n\t"
        "vfwmadot        v14, v0, v29                                   \n\t"
        "vfwmadot        v22, v1, v29                                   \n\t"
        "vfwmadot        v16, v0, v30                                   \n\t"
        "vfwmadot        v24, v1, v30                                   \n\t"
        "vfwmadot        v18, v0, v31                                   \n\t"
        "vfwmadot        v26, v1, v31                                   \n\t"
        "j               .L_f16_l2_pack_%=                              \n\t"
        ".L_f16_l2_tail_2_%=:                                           \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "vfwmadot        v12, v0, v28                                   \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "vfwmadot        v20, v1, v28                                   \n\t"
        "vfwmadot        v14, v0, v29                                   \n\t"
        "vfwmadot        v22, v1, v29                                   \n\t"
        "vfwmadot        v16, v0, v30                                   \n\t"
        "vfwmadot        v24, v1, v30                                   \n\t"
        "vfwmadot        v18, v0, v31                                   \n\t"
        "vfwmadot        v26, v1, v31                                   \n\t"
        "vfwmadot        v12, v6, v2                                    \n\t"
        "vfwmadot        v20, v7, v2                                    \n\t"
        "vfwmadot        v14, v6, v3                                    \n\t"
        "vfwmadot        v22, v7, v3                                    \n\t"
        "vfwmadot        v16, v6, v4                                    \n\t"
        "vfwmadot        v24, v7, v4                                    \n\t"
        "vfwmadot        v18, v6, v5                                    \n\t"
        "vfwmadot        v26, v7, v5                                    \n\t"
        "j               .L_f16_l2_pack_%=                              \n\t"
        ".L_f16_l2_tail_3_%=:                                           \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "vfwmadot        v12, v6, v2                                    \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "vfwmadot        v20, v7, v2                                    \n\t"
        "vfwmadot        v14, v6, v3                                    \n\t"
        "vfwmadot        v22, v7, v3                                    \n\t"
        "vfwmadot        v16, v6, v4                                    \n\t"
        "vfwmadot        v24, v7, v4                                    \n\t"
        "vfwmadot        v18, v6, v5                                    \n\t"
        "vfwmadot        v26, v7, v5                                    \n\t"
        "vfwmadot        v12, v0, v8                                    \n\t"
        "vfwmadot        v20, v1, v8                                    \n\t"
        "vfwmadot        v14, v0, v9                                    \n\t"
        "vfwmadot        v22, v1, v9                                    \n\t"
        "vfwmadot        v16, v0, v10                                   \n\t"
        "vfwmadot        v24, v1, v10                                   \n\t"
        "vfwmadot        v18, v0, v11                                   \n\t"
        "vfwmadot        v26, v1, v11                                   \n\t"
        "j               .L_f16_l2_pack_%=                              \n\t"
        ".L_f16_l2_tail_4_%=:                                           \n\t"
        "vle16.v         v6, (%[a0])                                    \n\t"
        "vfwmadot        v12, v0, v8                                    \n\t"
        "vle16.v         v7, (%[a1])                                    \n\t"
        "vfwmadot        v20, v1, v8                                    \n\t"
        "vfwmadot        v14, v0, v9                                    \n\t"
        "vfwmadot        v22, v1, v9                                    \n\t"
        "vfwmadot        v16, v0, v10                                   \n\t"
        "vfwmadot        v24, v1, v10                                   \n\t"
        "vfwmadot        v18, v0, v11                                   \n\t"
        "vfwmadot        v26, v1, v11                                   \n\t"
        "vfwmadot        v12, v6, v28                                   \n\t"
        "vfwmadot        v20, v7, v28                                   \n\t"
        "vfwmadot        v14, v6, v29                                   \n\t"
        "vfwmadot        v22, v7, v29                                   \n\t"
        "vfwmadot        v16, v6, v30                                   \n\t"
        "vfwmadot        v24, v7, v30                                   \n\t"
        "vfwmadot        v18, v6, v31                                   \n\t"
        "vfwmadot        v26, v7, v31                                   \n\t"
        "j               .L_f16_l2_pack_%=                              \n\t"
        ".L_f16_l2_tail_5_%=:                                           \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "vfwmadot        v12, v6, v28                                   \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "vfwmadot        v20, v7, v28                                   \n\t"
        "vfwmadot        v14, v6, v29                                   \n\t"
        "vfwmadot        v22, v7, v29                                   \n\t"
        "vfwmadot        v16, v6, v30                                   \n\t"
        "vfwmadot        v24, v7, v30                                   \n\t"
        "vfwmadot        v18, v6, v31                                   \n\t"
        "vfwmadot        v26, v7, v31                                   \n\t"
        "vfwmadot        v12, v0, v2                                    \n\t"
        "vfwmadot        v20, v1, v2                                    \n\t"
        "vfwmadot        v14, v0, v3                                    \n\t"
        "vfwmadot        v22, v1, v3                                    \n\t"
        "vfwmadot        v16, v0, v4                                    \n\t"
        "vfwmadot        v24, v1, v4                                    \n\t"
        "vfwmadot        v18, v0, v5                                    \n\t"
        "vfwmadot        v26, v1, v5                                    \n\t"
        "j               .L_f16_l2_pack_%=                              \n\t"
        ".L_f16_l2_single_%=:                                           \n\t"
        "vle16.v         v0, (%[a0])                                    \n\t"
        "vle16.v         v1, (%[a1])                                    \n\t"
        "vle16.v         v2, (%[b0])                                    \n\t"
        "vle16.v         v3, (%[b1])                                    \n\t"
        "vle16.v         v4, (%[b2])                                    \n\t"
        "vle16.v         v5, (%[b3])                                    \n\t"
        "vfwmadot        v12, v0, v2                                    \n\t"
        "vfwmadot        v20, v1, v2                                    \n\t"
        "vfwmadot        v14, v0, v3                                    \n\t"
        "vfwmadot        v22, v1, v3                                    \n\t"
        "vfwmadot        v16, v0, v4                                    \n\t"
        "vfwmadot        v24, v1, v4                                    \n\t"
        "vfwmadot        v18, v0, v5                                    \n\t"
        "vfwmadot        v26, v1, v5                                    \n\t"
        ".L_f16_l2_pack_%=:                                             \n\t"
        "vsetvli         t0, zero, e32, m1, tu, mu                      \n\t"
        "vpack.vv        v0, v12, v14, 2                                \n\t"
        "vpack.vv        v2, v16, v18, 2                                \n\t"
        "vpack.vv        v4, v13, v15, 2                                \n\t"
        "vpack.vv        v6, v17, v19, 2                                \n\t"
        "vpack.vv        v8, v20, v22, 2                                \n\t"
        "vpack.vv        v10, v24, v26, 2                               \n\t"
        "vpack.vv        v12, v21, v23, 2                               \n\t"
        "vpack.vv        v14, v25, v27, 2                               \n\t"
        "vpack.vv        v16, v0, v2, 3                                 \n\t"
        "vpack.vv        v18, v1, v3, 3                                 \n\t"
        "vpack.vv        v20, v4, v6, 3                                 \n\t"
        "vpack.vv        v22, v5, v7, 3                                 \n\t"
        "vpack.vv        v24, v8, v10, 3                                \n\t"
        "vpack.vv        v26, v9, v11, 3                                \n\t"
        "vpack.vv        v28, v12, v14, 3                               \n\t"
        "vpack.vv        v30, v13, v15, 3                               \n\t"
        ".if             %[fa_direct_accumulate]                        \n\t"
        "vsetvli         t0, %[count_n], e32, m1, tu, mu                \n\t"
        "li              t1, 16                                         \n\t"
        "bne             %[count_m], t1, .L_f16_partial_%=              \n\t"
        "li              t1, 32                                         \n\t"
        "bne             %[count_n], t1, .L_f16_partial_%=              \n\t"
        "mv              t1, %[out]                                     \n\t"
        GGML_IME2_PV_LOAD(v0)
        GGML_IME2_PV_LOAD(v1)
        GGML_IME2_PV_LOAD(v2)
        GGML_IME2_PV_LOAD(v3)
        GGML_IME2_PV_LOAD(v4)
        GGML_IME2_PV_LOAD(v5)
        GGML_IME2_PV_LOAD(v6)
        GGML_IME2_PV_LOAD(v7)
        GGML_IME2_PV_LOAD(v8)
        GGML_IME2_PV_LOAD(v9)
        GGML_IME2_PV_LOAD(v10)
        GGML_IME2_PV_LOAD(v11)
        GGML_IME2_PV_LOAD(v12)
        GGML_IME2_PV_LOAD(v13)
        GGML_IME2_PV_LOAD(v14)
        GGML_IME2_PV_LOAD(v15)
        "vsetvli         t0, zero, e32, m8, ta, ma                      \n\t"
        "vfadd.vv        v16, v0, v16                                   \n\t"
        "vfadd.vv        v24, v8, v24                                   \n\t"
        "vsetvli         t0, zero, e32, m1, ta, ma                      \n\t"
        GGML_IME2_PV_STORE(v16)
        GGML_IME2_PV_STORE(v17)
        GGML_IME2_PV_STORE(v18)
        GGML_IME2_PV_STORE(v19)
        GGML_IME2_PV_STORE(v20)
        GGML_IME2_PV_STORE(v21)
        GGML_IME2_PV_STORE(v22)
        GGML_IME2_PV_STORE(v23)
        GGML_IME2_PV_STORE(v24)
        GGML_IME2_PV_STORE(v25)
        GGML_IME2_PV_STORE(v26)
        GGML_IME2_PV_STORE(v27)
        GGML_IME2_PV_STORE(v28)
        GGML_IME2_PV_STORE(v29)
        GGML_IME2_PV_STORE(v30)
        GGML_IME2_PV_STORE(v31)
        "j               .L_f16_store_done_%=                           \n\t"
        ".L_f16_partial_%=:                                             \n\t"
        "mv              t1, %[count_m]                                 \n\t"
        GGML_IME2_PV_ACCUMULATE_ROW(v16)
        GGML_IME2_PV_ACCUMULATE_ROW(v17)
        GGML_IME2_PV_ACCUMULATE_ROW(v18)
        GGML_IME2_PV_ACCUMULATE_ROW(v19)
        GGML_IME2_PV_ACCUMULATE_ROW(v20)
        GGML_IME2_PV_ACCUMULATE_ROW(v21)
        GGML_IME2_PV_ACCUMULATE_ROW(v22)
        GGML_IME2_PV_ACCUMULATE_ROW(v23)
        GGML_IME2_PV_ACCUMULATE_ROW(v24)
        GGML_IME2_PV_ACCUMULATE_ROW(v25)
        GGML_IME2_PV_ACCUMULATE_ROW(v26)
        GGML_IME2_PV_ACCUMULATE_ROW(v27)
        GGML_IME2_PV_ACCUMULATE_ROW(v28)
        GGML_IME2_PV_ACCUMULATE_ROW(v29)
        GGML_IME2_PV_ACCUMULATE_ROW(v30)
        GGML_IME2_PV_ACCUMULATE_ROW(v31)
        ".else                                                          \n\t"
        "bnez            %[store_vs8r], .L_f16_store_whole_registers_%= \n\t"
        "vsetvli         t0, %[count_n], e32, m1, tu, mu                \n\t"
        "vse32.v         v16, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v17, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v18, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v19, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v20, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v21, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v22, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v23, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v24, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v25, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v26, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v27, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v28, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v29, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v30, (%[out])                                  \n\t"
        "add             %[out], %[out], %[out_stride]                  \n\t"
        "vse32.v         v31, (%[out])                                  \n\t"
        "j               .L_f16_store_done_%=                           \n\t"
        ".L_f16_store_whole_registers_%=:                               \n\t"
        "vs8r.v          v16, (%[out])                                  \n\t"
        "addi            %[out], %[out], 1024                           \n\t"
        "vs8r.v          v24, (%[out])                                  \n\t"
        ".endif                                                         \n\t"
        ".L_f16_store_done_%=:                                          \n\t"
        : [a0] "+&r"(a0), [a1] "+&r"(a1), [b0] "+&r"(b0), [b1] "+&r"(b1),
          [b2] "+&r"(b2), [b3] "+&r"(b3), [kc] "+&r"(kc_left), [out] "+&r"(out)
        : [count_n] "r"(count_n), [out_stride] "r"(out_row_bytes), [store_vs8r] "r"(store_vs8r),
          [count_m] "r"(count_m), [fa_direct_accumulate] "i"(FA_DIRECT_ACCUMULATE)
        : "cc", "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
#undef GGML_IME2_PV_LOAD
#undef GGML_IME2_PV_STORE
#undef GGML_IME2_PV_ACCUMULATE_ROW

    if (via_tile) {
        for (size_t m = 0; m < count_m; ++m) {
            for (size_t n = 0; n < count_n; ++n) {
                c_ptr[m * ldc + n] = accumulate ? c_ptr[m * ldc + n] + tile[m * 32 + n] : tile[m * 32 + n];
            }
        }
    }
}

void gemm_kernel_f16f16f32_m16_vfwmadot(size_t           gemm_k,
                                        const _Float16 * b_f16_k8,
                                        _Float16 *       a_f16_k8,
                                        float *          c_ptr,
                                        size_t           count_m,
                                        size_t           count_n,
                                        size_t           ldc,
                                        bool             accumulate) {
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<false>(gemm_k, b_f16_k8, a_f16_k8, c_ptr,
                                                 count_m, count_n, ldc, accumulate);
}

// Decode QK: A is [K/8][8][8], B is [K/8][32][8].
// Only the eight useful query heads are evaluated. Paired K8 panels keep
// the same ascending depth order as the M16 kernel, without unused rows.
void fa_qk_f16f16f32_m8n32(size_t depth, const _Float16 * b, const _Float16 * a,
                           float * out, size_t ldc) {
    GGML_ASSERT(depth > 0 && depth % 8 == 0 && ldc >= 32);
    const _Float16 * b0 = b;
    const _Float16 * b1 = b + 64;
    const _Float16 * b2 = b + 128;
    const _Float16 * b3 = b + 192;
    size_t kc = depth / 8;
    const size_t stride = ldc * sizeof(float);
    __asm__ volatile(
        "vsetvli t0, zero, e32, m8, tu, mu\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "vsetvli t0, zero, e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[a])\n\t"
        "addi %[a], %[a], 128\n\t"
        "vle16.v v2, (%[b0])\n\t"
        "addi %[b0], %[b0], 512\n\t"
        "vle16.v v3, (%[b1])\n\t"
        "addi %[b1], %[b1], 512\n\t"
        "vle16.v v4, (%[b2])\n\t"
        "addi %[b2], %[b2], 512\n\t"
        "vle16.v v5, (%[b3])\n\t"
        "addi %[b3], %[b3], 512\n\t"
        "addi %[kc], %[kc], -1\n\t"
        "beqz %[kc], .L_qk8_cur_%=\n\t"
        ".L_qk8_loop_%=:\n\t"
        "vle16.v v1, (%[a])\n\t"
        "addi %[a], %[a], 128\n\t"
        "vle16.v v6, (%[b0])\n\t"
        "addi %[b0], %[b0], 512\n\t"
        "vfwmadot v16, v0, v2\n\t"
        "vle16.v v7, (%[b1])\n\t"
        "addi %[b1], %[b1], 512\n\t"
        "vfwmadot v18, v0, v3\n\t"
        "vle16.v v8, (%[b2])\n\t"
        "addi %[b2], %[b2], 512\n\t"
        "vfwmadot v20, v0, v4\n\t"
        "vle16.v v9, (%[b3])\n\t"
        "addi %[b3], %[b3], 512\n\t"
        "vfwmadot v22, v0, v5\n\t"
        "addi %[kc], %[kc], -1\n\t"
        "beqz %[kc], .L_qk8_next_%=\n\t"
        "vle16.v v0, (%[a])\n\t"
        "addi %[a], %[a], 128\n\t"
        "vle16.v v2, (%[b0])\n\t"
        "addi %[b0], %[b0], 512\n\t"
        "vfwmadot v16, v1, v6\n\t"
        "vle16.v v3, (%[b1])\n\t"
        "addi %[b1], %[b1], 512\n\t"
        "vfwmadot v18, v1, v7\n\t"
        "vle16.v v4, (%[b2])\n\t"
        "addi %[b2], %[b2], 512\n\t"
        "vfwmadot v20, v1, v8\n\t"
        "vle16.v v5, (%[b3])\n\t"
        "addi %[b3], %[b3], 512\n\t"
        "vfwmadot v22, v1, v9\n\t"
        "addi %[kc], %[kc], -1\n\t"
        "bnez %[kc], .L_qk8_loop_%=\n\t"
        ".L_qk8_cur_%=:\n\t"
        "vfwmadot v16, v0, v2\n\t"
        "vfwmadot v18, v0, v3\n\t"
        "vfwmadot v20, v0, v4\n\t"
        "vfwmadot v22, v0, v5\n\t"
        "j .L_qk8_pack_%=\n\t"
        ".L_qk8_next_%=:\n\t"
        "vfwmadot v16, v1, v6\n\t"
        "vfwmadot v18, v1, v7\n\t"
        "vfwmadot v20, v1, v8\n\t"
        "vfwmadot v22, v1, v9\n\t"
        ".L_qk8_pack_%=:\n\t"
        "vsetvli t0, zero, e32, m1, tu, mu\n\t"
        "vpack.vv v0, v16, v18, 2\n\t"
        "vpack.vv v2, v20, v22, 2\n\t"
        "vpack.vv v4, v17, v19, 2\n\t"
        "vpack.vv v6, v21, v23, 2\n\t"
        "vpack.vv v16, v0, v2, 3\n\t"
        "vpack.vv v18, v1, v3, 3\n\t"
        "vpack.vv v20, v4, v6, 3\n\t"
        "vpack.vv v22, v5, v7, 3\n\t"
        "vse32.v v16, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v17, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v18, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v19, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v20, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v21, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v22, (%[out])\n\t"
        "add %[out], %[out], %[stride]\n\t"
        "vse32.v v23, (%[out])\n\t"
        : [a] "+&r"(a), [b0] "+&r"(b0), [b1] "+&r"(b1), [b2] "+&r"(b2),
          [b3] "+&r"(b3), [kc] "+&r"(kc), [out] "+&r"(out)
        : [stride] "r"(stride)
        : "memory", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

void fa_pv_f16f16f32_m16n32_k64_accumulate(const _Float16 * b_f16_k8,
                                            _Float16 *       a_f16_k8,
                                            float *          c_ptr,
                                            size_t           count_m,
                                            size_t           ldc) {
    // Add C only after unpacking, with one F32 addition per completed dot product.
    // The row count prevents loads/stores beyond a partial query panel.
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<true>(64, b_f16_k8, a_f16_k8, c_ptr,
                                                count_m, 32, ldc, true);
}

void gemm_kernel_f16f16f32_m16_vfwmadot_add(size_t           gemm_k,
                                            const _Float16 * b_f16_k8,
                                            const _Float16 * a_f16_k8,
                                            float *          c_ptr,
                                            size_t           count_m,
                                            size_t           count_n,
                                            size_t           ldc) {
    GGML_ASSERT(count_m == 16 || count_n == 32);
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<true>(gemm_k, b_f16_k8, a_f16_k8, c_ptr,
                                                count_m, count_n, ldc, true);
}

// Pack row-major F16 rows into IME2 [K/8][panel rows][8] panels.
// Callers zero the destination for padding rows before packing.
void fa_pack_f16_k8(_Float16 * dst, const char * src, size_t row_bytes,
                           int rows, int depth, int panel_rows) {
    if (depth >= 128) {
        // Treat K8 as two 64-bit words. Strided segmented loads gather one
        // complete panel at a time; the store is contiguous in the native layout.
        for (int r = 0; r < rows; r += panel_rows) {
            const int count = std::min(panel_rows, rows - r);
            for (int k = 0; k < depth; k += 8) {
                const auto x = __riscv_vlsseg2e64_v_u64m2x2(
                    reinterpret_cast<const uint64_t *>(src + r * row_bytes + k * sizeof(_Float16)), row_bytes, count);
                __riscv_vsseg2e64_v_u64m2x2(
                    reinterpret_cast<uint64_t *>(dst + r * depth + (k / 8) * panel_rows * 8), x, count);
            }
        }
        return;
    }
    // For short rows, load contiguous words and scatter K8 pairs. This
    // avoids many VL=8 F16 loads/stores without gathering a narrow panel.
    const auto even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
    const auto odd = __riscv_vadd_vx_u64m1(even, 1, 8);
    for (int r = 0; r < rows; ++r) {
        const auto * row = reinterpret_cast<const uint64_t *>(src + r * row_bytes);
        auto * out = dst + (r / panel_rows) * panel_rows * depth + (r % panel_rows) * 8;
        for (int k = 0; k < depth; k += 64) {
            const int count = std::min(64, depth - k) / 8;
            const auto words = __riscv_vle64_v_u64m1(row + k / 4, count * 2);
            vuint64m1x2_t packed;
            packed = __riscv_vset_v_u64m1_u64m1x2(packed, 0, __riscv_vrgather_vv_u64m1(words, even, count));
            packed = __riscv_vset_v_u64m1_u64m1x2(packed, 1, __riscv_vrgather_vv_u64m1(words, odd, count));
            __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<uint64_t *>(out + k * panel_rows),
                                         panel_rows * 8 * sizeof(_Float16), packed, count);
        }
    }
}

void detail::gemm_f32_tile(size_t gemm_k, const _Float16 * b_f16_k8,
                           const _Float16 * a_f16_k8, float * c_ptr,
                           size_t count_m, size_t count_n, size_t ldc, bool accumulate) {
    gemm_kernel_f16f16f32_m16_vfwmadot_impl<false>(gemm_k, b_f16_k8, a_f16_k8, c_ptr,
                                                 count_m, count_n, ldc, accumulate);
}

namespace {
template <typename T> T * byte_offset(T * ptr, int64_t offset) {
    using byte_type = std::conditional_t<std::is_const_v<T>, const int8_t, int8_t>;
    return reinterpret_cast<T *>(reinterpret_cast<byte_type *>(ptr) + offset);
}

// Both output layouts write a complete M16xN32 tile. Dense tails are cropped by the caller.
template <typename in_type, typename weight_type, typename out_type>
void gemm_tile(in_type in, weight_type weight, out_type out,
               int64_t kc, int64_t out_stride_bytes) {
    constexpr int64_t mb = in_type::tile_r, nb = weight_type::tile_r;
    constexpr bool dense = out_type::tile_r == 1 && out_type::tile_c == 1;
    static_assert(mb == 16 && nb == 32 && in_type::tile_c == 8 && weight_type::tile_c == 8,
                  "Unsupported GEMM tile");
    static_assert(dense || (out_type::tile_r == mb && out_type::tile_c == nb), "Output tile mismatch");
    if constexpr (dense) {
        mlir::speir::spekernel::ime2::_spe_hpgemm_impl_m16n32k8_none(
            mb, nb, kc, in.data(), weight.data(), reinterpret_cast<int8_t *>(out.data()), out_stride_bytes);
    } else {
        // Split-K storage: [slice][2][4][8][8]; each physical tile is fully written.
        // offset(r,c) = ((r/8)*4+c/8)*64 + (r%8)*8+c%8.
        (void) out_stride_bytes;  // The packed tile has a fixed, contiguous layout.
        const auto * a = in.data();
        const auto * b = weight.data();
        auto *       c = reinterpret_cast<int8_t *>(out.data());
        __asm__ volatile(
            MMT4D_FP16_M16N32K8_INIT
            MMT4D_FP16_M16N32K8_COMPUTE_LOOP
            "vsetvli       t0, zero, e16, m1, tu, mu\n\t"
            "vfncvt.f.f.w  v0, v16\n\t"
            "vfncvt.f.f.w  v1, v18\n\t"
            "vfncvt.f.f.w  v2, v20\n\t"
            "vfncvt.f.f.w  v3, v22\n\t"
            "vfncvt.f.f.w  v4, v24\n\t"
            "vfncvt.f.f.w  v5, v26\n\t"
            "vfncvt.f.f.w  v6, v28\n\t"
            "vfncvt.f.f.w  v7, v30\n\t"
            "vse16.v       v0, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v1, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v2, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v3, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v4, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v5, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v6, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            "vse16.v       v7, (%[c])\n\t"
            "addi          %[c], %[c], 128\n\t"
            : [c] "+&r"(c)
            : [a] "r"(a), [b] "r"(b), [kc] "r"(kc)
            : "memory", "cc", "t0", "t2", "a1", "a2", "s1", "s2", "s3", "s4", "v0", "v1", "v2", "v3", "v4",
              "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
              "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
}

template <typename in_type, typename weight_type, typename out_type>
void gemm_kernel_impl(in_type in,
                      const std::array<int64_t, 2> & in_stride,
                      weight_type weight,
                      const std::array<int64_t, 2> & weight_stride,
                      out_type out,
                      const std::array<int64_t, 2> & out_stride,
                      int64_t M,
                      int64_t N,
                      int64_t K,
                      bool accumulate = false) {
    constexpr int64_t mb = in_type::tile_r, nb = weight_type::tile_r, kb = in_type::tile_c;
    constexpr bool dense = out_type::tile_r == 1 && out_type::tile_c == 1;
    static_assert(kb == weight_type::tile_c, "K tile mismatch");
    static_assert(dense || (out_type::tile_r == mb && out_type::tile_c == nb), "Output tile mismatch");
    GGML_ASSERT(M > 0 && N > 0 && K > 0);
    // Only the assembly microkernel consumes a K tile count.
    const int64_t k_tiles = 1 + (K - 1) / kb;
    // The assembly walks consecutive K tiles; outer panel pitches may be padded.
    GGML_ASSERT(in_stride[1] == int64_t(in_type::tile_elems * sizeof(typename in_type::elem_t)));
    GGML_ASSERT(weight_stride[1] == int64_t(weight_type::tile_elems * sizeof(typename weight_type::elem_t)));
    GGML_ASSERT(M <= mb || in_stride[0] >= k_tiles * in_stride[1]);
    GGML_ASSERT(N <= nb || weight_stride[0] >= k_tiles * weight_stride[1]);
    if constexpr (dense) {
        GGML_ASSERT(out_stride[1] >= int64_t(N * sizeof(typename out_type::elem_t)));
        GGML_ASSERT(M <= mb || out_stride[0] >= mb * out_stride[1]);
    } else {
        GGML_ASSERT(out_stride[1] >= int64_t(out_type::tile_elems * sizeof(typename out_type::elem_t)));
        GGML_ASSERT(M <= mb || out_stride[0] >= (1 + (N - 1) / nb) * out_stride[1]);
    }
    // The FP32 IME2 call sites already pass one M16/N32 tile at a time.
    // Keep the typed API, but bypass generic tile traversal and PackedPtr
    // re-wrapping for that common case, matching the old entry's direct call
    // shape as closely as possible.
    if constexpr (dense && std::is_same_v<typename out_type::elem_t, float>) {
        if (M <= mb && N <= nb) {
            GGML_ASSERT(out_stride[1] % sizeof(float) == 0);
            if (N == nb) {
                detail::gemm_f32_tile(k_tiles * kb, weight.data(), in.data(), out.data(), M, N,
                                      out_stride[1] / sizeof(float), accumulate);
            } else {
                alignas(128) float tile[mb * nb];
                detail::gemm_f32_tile(k_tiles * kb, weight.data(), in.data(), tile, mb, nb, nb, false);
                for (int64_t row = 0; row < M; ++row) {
                    auto * out_row = byte_offset(out.data(), row * out_stride[1]);
                    for (int64_t col = 0; col < N; ++col) {
                        out_row[col] = accumulate ? out_row[col] + tile[row * nb + col] : tile[row * nb + col];
                    }
                }
            }
            return;
        }
    }

    for (int64_t mi = 0; mi < M; mi += mb) {
        const in_type a(byte_offset(in.data(), mi / mb * in_stride[0]));
        auto *        dst = byte_offset(out.data(), mi / mb * out_stride[0]);
        for (int64_t ni = 0; ni < N; ni += nb) {
            const weight_type b(byte_offset(weight.data(), ni / nb * weight_stride[0]));
            if constexpr (dense && std::is_same_v<typename out_type::elem_t, float>) {
                const int64_t tile_m = std::min(M - mi, mb), tile_n = std::min(N - ni, nb);
                GGML_ASSERT(out_stride[1] % sizeof(float) == 0);
                if (tile_n == nb) {
                    detail::gemm_f32_tile(k_tiles * kb, b.data(), a.data(), dst + ni, tile_m, tile_n,
                                          out_stride[1] / sizeof(float), accumulate);
                } else {
                    // Keep the typed API's arbitrary-N tail support outside the legacy fast path.
                    alignas(128) float tile[mb * nb];
                    detail::gemm_f32_tile(k_tiles * kb, b.data(), a.data(), tile, mb, nb, nb, false);
                    for (int64_t row = 0; row < tile_m; ++row) {
                        auto * out_row = byte_offset(dst, row * out_stride[1]) + ni;
                        for (int64_t col = 0; col < tile_n; ++col) {
                            out_row[col] = accumulate ? out_row[col] + tile[row * nb + col] : tile[row * nb + col];
                        }
                    }
                }
            } else if constexpr (dense) {
                const int64_t tile_m = std::min(M - mi, mb), tile_n = std::min(N - ni, nb);
                if (tile_m == mb && tile_n == nb && !accumulate) {
                    gemm_tile(a, b, out_type(dst + ni), k_tiles, out_stride[1]);
                } else {
                    // Final dense output need not be padded; only the scratch tile is fully written.
                    alignas(128) typename out_type::elem_t tile[mb * nb];
                    gemm_tile(a, b, out_type(tile), k_tiles, nb * sizeof(typename out_type::elem_t));
                    for (int64_t row = 0; row < tile_m; ++row) {
                        auto * out_row = byte_offset(dst, row * out_stride[1]) + ni;
                        if constexpr (std::is_same_v<typename out_type::elem_t, float>) {
                            if (accumulate) {
                                for (int64_t col = 0; col < tile_n; ++col) {
                                    out_row[col] += tile[row * nb + col];
                                }
                                continue;
                            }
                        }
                        std::copy_n(tile + row * nb, tile_n, out_row);
                    }
                }
            } else {
                gemm_tile(a, b, out_type(byte_offset(dst, ni / nb * out_stride[1])), k_tiles, out_stride[1]);
            }
        }
    }
}
}  // namespace

void detail::gemm_kernel(
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<16, 8>> in,
    const std::array<int64_t, 2> & in_stride,
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<32, 8>> weight,
    const std::array<int64_t, 2> & weight_stride,
    mlir::speir::PackedPtr<_Float16, mlir::speir::Tile2D<1, 1>> out,
    const std::array<int64_t, 2> & out_stride, int64_t M, int64_t N, int64_t K, bool) {
    gemm_kernel_impl(in, in_stride, weight, weight_stride, out, out_stride, M, N, K);
}

void detail::gemm_kernel(
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<16, 8>> in,
    const std::array<int64_t, 2> & in_stride,
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<32, 8>> weight,
    const std::array<int64_t, 2> & weight_stride,
    mlir::speir::PackedPtr<_Float16, mlir::speir::TileLayout<
        mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>> out,
    const std::array<int64_t, 2> & out_stride, int64_t M, int64_t N, int64_t K, bool) {
    gemm_kernel_impl(in, in_stride, weight, weight_stride, out, out_stride, M, N, K);
}

void detail::gemm_kernel(mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<16, 8>> in,
                         const std::array<int64_t, 2> & in_stride,
                         mlir::speir::ConstPackedPtr<_Float16, mlir::speir::Tile2D<32, 8>> weight,
                         const std::array<int64_t, 2> & weight_stride,
                         mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>> out,
                         const std::array<int64_t, 2> & out_stride,
                         int64_t M,
                         int64_t N,
                         int64_t K,
                         bool accumulate) {
    gemm_kernel_impl(in, in_stride, weight, weight_stride, out, out_stride, M, N, K, accumulate);
}

namespace {
void reduce_tile(
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::TileLayout<
        mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>> input,
    mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>> output,
    int64_t out_stride, int64_t slice_count, int64_t dst_m, int64_t dst_n) {
    GGML_ASSERT(slice_count > 0);
    GGML_ASSERT(dst_m > 0 && dst_m <= 16 && dst_n > 0 && dst_n <= 32);
    auto *       in  = reinterpret_cast<const int8_t *>(input.data());
    auto *       out = reinterpret_cast<int8_t *>(output.data());
    size_t       nth = static_cast<size_t>(slice_count);
    size_t       m   = static_cast<size_t>(dst_m);
    const size_t n   = static_cast<size_t>(dst_n);
    const size_t os  = static_cast<size_t>(out_stride);
    __asm__ volatile(
        "vsetvli       t0, zero, e32, m8, tu, mu\n\t"
        "vxor.vv       v16, v16, v16\n\t"
        "vxor.vv       v24, v24, v24\n\t"
        "L_TILE8_SLICE%=:\n\t"
        "vsetvli       t0, zero, e16, m1, tu, mu\n\t"
        "vle16.v       v1, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v3, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v5, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v7, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v9, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v11, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v13, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vle16.v       v15, (%[in])\n\t"
        "addi          %[in], %[in], 128\n\t"
        "vfwcvt.f.f.v  v0, v1\n\t"
        "vfwcvt.f.f.v  v2, v3\n\t"
        "vfwcvt.f.f.v  v4, v5\n\t"
        "vfwcvt.f.f.v  v6, v7\n\t"
        "vfwcvt.f.f.v  v8, v9\n\t"
        "vfwcvt.f.f.v  v10, v11\n\t"
        "vfwcvt.f.f.v  v12, v13\n\t"
        "vfwcvt.f.f.v  v14, v15\n\t"
        "vsetvli       t0, zero, e32, m2, tu, mu\n\t"
        "vfadd.vv      v16, v16, v0\n\t"
        "vfadd.vv      v18, v18, v2\n\t"
        "vfadd.vv      v20, v20, v4\n\t"
        "vfadd.vv      v22, v22, v6\n\t"
        "vfadd.vv      v24, v24, v8\n\t"
        "vfadd.vv      v26, v26, v10\n\t"
        "vfadd.vv      v28, v28, v12\n\t"
        "vfadd.vv      v30, v30, v14\n\t"
        "addi          %[nth], %[nth], -1\n\t"
        "bnez          %[nth], L_TILE8_SLICE%=\n\t"
        "vsetvli       t0, zero, e32, m1, tu, mu\n\t" MMT4D_FP16_UNPACK_M16N32
        "vsetvli       zero, %[n], e32, m1, tu, mu\n\t"
        "vse32.v       v16, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v17, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v18, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v19, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v20, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v21, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v22, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v23, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v24, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v25, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v26, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v27, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v28, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v29, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v30, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "vse32.v       v31, (%[out])\n\t"
        "addi          %[m], %[m], -1\n\t"
        "beqz          %[m], L_TILE8_DONE%=\n\t"
        "add           %[out], %[out], %[os]\n\t"
        "L_TILE8_DONE%=:\n\t"
        : [in] "+&r"(in), [out] "+&r"(out), [nth] "+&r"(nth), [m] "+&r"(m)
        : [n] "r"(n), [os] "r"(os)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

}  // namespace

void detail::reduce_kernel(
    mlir::speir::ConstPackedPtr<_Float16, mlir::speir::TileLayout<
        mlir::speir::R<2>, mlir::speir::C<4>, mlir::speir::R<8>, mlir::speir::C<8>>> in,
    const std::array<int64_t, 2> & in_stride,
    mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>> out,
    const std::array<int64_t, 2> & out_stride, int64_t slice_count, int64_t m, int64_t n) {
    using in_type = decltype(in);
    using out_type = decltype(out);
    constexpr int64_t mb = in_type::tile_r, nb = in_type::tile_c;
    GGML_ASSERT(slice_count > 0 && m > 0 && n > 0);
    GGML_ASSERT(in_stride[1] >= int64_t(slice_count * in_type::tile_elems * sizeof(_Float16)));
    GGML_ASSERT(m <= mb || in_stride[0] >= (1 + (n - 1) / nb) * in_stride[1]);
    GGML_ASSERT(out_stride[1] >= int64_t(n * sizeof(float)));
    GGML_ASSERT(m <= mb || out_stride[0] >= mb * out_stride[1]);
    for (int64_t mi = 0; mi < m; mi += mb) {
        auto * dst = byte_offset(out.data(), mi / mb * out_stride[0]);
        for (int64_t ni = 0; ni < n; ni += nb) {
            const in_type src(byte_offset(in.data(), mi / mb * in_stride[0] + ni / nb * in_stride[1]));
            reduce_tile(src, out_type(dst + ni), out_stride[1], slice_count,
                        std::min(m - mi, mb), std::min(n - ni, nb));
        }
    }
}

static void fa_pack_v_f16(_Float16 * dst, const char * src_data, size_t stride, int rows, int dv) {
    // PV always consumes all 64 positions; explicitly zero padding, including masked non-finite tails.
    if (rows < ggml_fa_tile_config::KV) {
        rvv::detail::rvv_fill_f16(dst, 0.0f, ggml_fa_tile_config::KV * dv);
    }
    // Eight contiguous V rows become one contiguous K8 B panel.
    int tk = 0;
    for (; tk + 7 < rows; tk += 8) {
        const char * src = src_data + tk * stride;
        for (int d = 0; d < dv; d += 32) {
            vfloat16m1x8_t x;
            x = __riscv_vset_v_f16m1_f16m1x8(x, 0, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 0 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 1, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 1 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 2, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 2 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 3, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 3 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 4, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 4 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 5, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 5 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 6, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 6 * stride) + d, 32));
            x = __riscv_vset_v_f16m1_f16m1x8(x, 7, __riscv_vle16_v_f16m1(
                reinterpret_cast<const _Float16 *>(src + 7 * stride) + d, 32));
            __riscv_vsseg8e16_v_f16m1x8(dst + (d / 32) * 32 * ggml_fa_tile_config::KV + tk * 32, x, 32);
        }
    }
    for (; tk < rows; ++tk) {
        const auto * src = reinterpret_cast<const _Float16 *>(
            src_data + tk * stride);
        for (int d = 0; d < dv; d += 32) {
            const auto x = __riscv_vle16_v_f16m1(src + d, 32);
            __riscv_vsse16_v_f16m1(dst + (d / 32) * 32 * ggml_fa_tile_config::KV + (tk / 8) * 32 * 8 + tk % 8,
                                  8 * sizeof(_Float16), x, 32);
        }
    }
}

static bool flash_attn_ext_f16_prepack_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    // Start with one batch and matching KV heads. Outer strides may be arbitrary.
    // Workspace sizing runs on the X100 host thread; VLEN is checked by
    // the A100 worker dispatcher before this path executes.
    return q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
           q->ne[0] > 0 && q->ne[0] <= 256 && k->ne[0] == q->ne[0] && v->ne[0] == q->ne[0] &&
           q->ne[1] >= ggml_fa_tile_config::Q && k->ne[1] > 0 && k->ne[1] == v->ne[1] &&
           k->ne[2] > 0 && k->ne[2] == v->ne[2] && q->ne[2] % k->ne[2] == 0 &&
           q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
           q->nb[0] == sizeof(float) && k->nb[0] == sizeof(_Float16) && v->nb[0] == sizeof(_Float16);
}

size_t flash_attn_ext_f16_tiled_workspace_size(const ggml_tensor * dst, int nth) {
    size_t size = rvv::flash_attn_ext_f16_tiled_workspace_size(dst, nth);
    if (flash_attn_ext_f16_prepack_supported(dst)) {
        const ggml_tensor * k = dst->src[1];
        const ggml_tensor * v = dst->src[2];
        constexpr size_t kt = ggml_fa_tile_config::KV;
        const size_t tiles = (k->ne[1] + kt - 1) / kt;
        size += sizeof(_Float16) * tiles * kt * k->ne[2] * (k->ne[0] + v->ne[0]);
    }
    return size;
}

static void forward_flash_attn_ext_f16_prepack(ggml::spacemit::context & ctx, const ggml_tensor * dst) {
    GGML_ASSERT(flash_attn_ext_f16_prepack_supported(dst));
    GGML_ASSERT(ctx.workspace_size >= flash_attn_ext_f16_tiled_workspace_size(dst, ctx.nth));
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    constexpr int kt = ggml_fa_tile_config::KV;
    const int64_t tiles = (k->ne[1] + kt - 1) / kt;
    const int64_t tasks = tiles * k->ne[2];
    auto * packed_k = (_Float16 *) ((char *) ctx.workspace + rvv::flash_attn_ext_f16_tiled_workspace_size(dst, ctx.nth));
    auto * packed_v = packed_k + tasks * kt * k->ne[0];
    // Workers own disjoint tiles. The caller synchronizes every worker before use.
    for (int64_t task = ctx.ith; task < tasks; task += ctx.nth) {
        const int64_t h = task / tiles;
        const int64_t row = (task % tiles) * kt;
        const int rows = std::min<int64_t>(kt, k->ne[1] - row);
        const auto * ks = (const _Float16 *) ((const char *) k->data + h * k->nb[2] + row * k->nb[1]);
        const char * vs = (const char *) v->data + h * v->nb[2] + row * v->nb[1];
        if (rows < kt) {
            rvv::detail::rvv_fill_f16(packed_k + task * kt * k->ne[0], 0.0f, kt * k->ne[0]);
        }
        fa_pack_f16_k8(packed_k + task * kt * k->ne[0], (const char *) ks, k->nb[1], rows, k->ne[0], 32);
        fa_pack_v_f16(packed_v + task * kt * v->ne[0], vs, v->nb[1], rows, v->ne[0]);
    }
}

static bool fa_pack_binary_mask(const ggml_tensor * mask, uint64_t * bits, int64_t rows, int64_t tiles,
                                int ith, int nth) {
    const int64_t first = rows * ith / nth;
    const int64_t end   = rows * (ith + 1) / nth;
    for (int64_t t = first; t < end; ++t) {
        const auto * row = (const uint16_t *) ((const char *) mask->data + t * mask->nb[1]);
        auto invalid = __riscv_vmclr_m_b16(64);
        for (int64_t j = 0; j < tiles; ++j) {
            const auto v = __riscv_vle16_v_u16m1(row + j * 64, 64);
            const auto live = __riscv_vmsne_vx_u16m1_b16(v, 0xfc00, 64);
            const auto nonzero = __riscv_vmsne_vx_u16m1_b16(v, 0, 64);
            invalid = __riscv_vmor_mm_b16(invalid, __riscv_vmand_mm_b16(live, nonzero, 64), 64);
            __riscv_vsm_v_b16((uint8_t *) (bits + j * rows + t), live, 64);
        }
        if (__riscv_vcpop_m_b16(invalid, 64)) {
            return false;
        }
    }
    return true;
}

static inline void fa_gqa_qk_2(const _Float16 * q, const _Float16 * k, const uint8_t * ids, float * dst) {
    auto group = [k](int i) { return k + (i / 4) * 32 * 256 + (i % 4) * 64; };
    const _Float16 * b0 = group(ids[0]);
    const _Float16 * b1 = group(ids[1]);
    asm volatile(
            "vsetvli         t0, zero, e32, m4, ta, ma  \n\t"
            "vmv.v.i         v16, 0                     \n\t"
            "vsetvli         t0, zero, e16, m1, ta, ma  \n\t"
            "li              t1, 16                     \n\t"
            "1:                                         \n\t"
            "vl2r.v          v0, (%[q])                 \n\t"
            "addi            %[q], %[q], 256            \n\t"
            "vl1r.v          v2, (%[b0])                \n\t"
            "addi            %[b0], %[b0], 512          \n\t"
            "vl1r.v          v3, (%[b1])                \n\t"
            "addi            %[b1], %[b1], 512          \n\t"
            "vfwmadot        v16, v0, v2                \n\t"
            "vfwmadot        v18, v0, v3                \n\t"
            "vl1r.v          v2, (%[b0])                \n\t"
            "addi            %[b0], %[b0], 512          \n\t"
            "vl1r.v          v3, (%[b1])                \n\t"
            "addi            %[b1], %[b1], 512          \n\t"
            "vfwmadot        v16, v1, v2                \n\t"
            "vfwmadot        v18, v1, v3                \n\t"
            "addi            t1, t1, -1                 \n\t"
            "bnez            t1, 1b                     \n\t"
            "vs4r.v          v16, (%[dst])              \n\t"
        : [q] "+&r"(q), [b0] "+&r"(b0), [b1] "+&r"(b1)
        : [dst] "r"(dst)
        : "memory", "t0", "t1", "v0", "v1", "v2", "v3",
          "v16", "v17", "v18", "v19");
}

static inline void fa_gqa_qk_8(const _Float16 * q, const _Float16 * k, const uint8_t * ids, float * dst) {
    auto group = [k](int i) { return k + (i / 4) * 32 * 256 + (i % 4) * 64; };
    const _Float16 * b0 = group(ids[0]);
    const _Float16 * b1 = group(ids[1]);
    const _Float16 * b2 = group(ids[2]);
    const _Float16 * b3 = group(ids[3]);
    const _Float16 * b4 = group(ids[4]);
    const _Float16 * b5 = group(ids[5]);
    const _Float16 * b6 = group(ids[6]);
    const _Float16 * b7 = group(ids[7]);
    asm volatile(
            "vsetvli         t0, zero, e32, m8, ta, ma  \n\t"
            "vmv.v.i         v16, 0                     \n\t"
            "vmv.v.i         v24, 0                     \n\t"
            "vsetvli         t0, zero, e16, m1, ta, ma  \n\t"
            "li              t1, 16                     \n\t"
            "1:                                         \n\t"
            "vl2r.v          v0, (%[q])                 \n\t"
            "addi            %[q], %[q], 256            \n\t"
            "vl1r.v          v2, (%[b0])                \n\t"
            "addi            %[b0], %[b0], 512          \n\t"
            "vl1r.v          v3, (%[b1])                \n\t"
            "addi            %[b1], %[b1], 512          \n\t"
            "vl1r.v          v4, (%[b2])                \n\t"
            "addi            %[b2], %[b2], 512          \n\t"
            "vl1r.v          v5, (%[b3])                \n\t"
            "addi            %[b3], %[b3], 512          \n\t"
            "vl1r.v          v6, (%[b4])                \n\t"
            "addi            %[b4], %[b4], 512          \n\t"
            "vl1r.v          v7, (%[b5])                \n\t"
            "addi            %[b5], %[b5], 512          \n\t"
            "vl1r.v          v8, (%[b6])                \n\t"
            "addi            %[b6], %[b6], 512          \n\t"
            "vl1r.v          v9, (%[b7])                \n\t"
            "addi            %[b7], %[b7], 512          \n\t"
            "vfwmadot        v16, v0, v2                \n\t"
            "vfwmadot        v18, v0, v3                \n\t"
            "vfwmadot        v20, v0, v4                \n\t"
            "vfwmadot        v22, v0, v5                \n\t"
            "vfwmadot        v24, v0, v6                \n\t"
            "vfwmadot        v26, v0, v7                \n\t"
            "vfwmadot        v28, v0, v8                \n\t"
            "vfwmadot        v30, v0, v9                \n\t"
            "vl1r.v          v2, (%[b0])                \n\t"
            "addi            %[b0], %[b0], 512          \n\t"
            "vl1r.v          v3, (%[b1])                \n\t"
            "addi            %[b1], %[b1], 512          \n\t"
            "vl1r.v          v4, (%[b2])                \n\t"
            "addi            %[b2], %[b2], 512          \n\t"
            "vl1r.v          v5, (%[b3])                \n\t"
            "addi            %[b3], %[b3], 512          \n\t"
            "vl1r.v          v6, (%[b4])                \n\t"
            "addi            %[b4], %[b4], 512          \n\t"
            "vl1r.v          v7, (%[b5])                \n\t"
            "addi            %[b5], %[b5], 512          \n\t"
            "vl1r.v          v8, (%[b6])                \n\t"
            "addi            %[b6], %[b6], 512          \n\t"
            "vl1r.v          v9, (%[b7])                \n\t"
            "addi            %[b7], %[b7], 512          \n\t"
            "vfwmadot        v16, v1, v2                \n\t"
            "vfwmadot        v18, v1, v3                \n\t"
            "vfwmadot        v20, v1, v4                \n\t"
            "vfwmadot        v22, v1, v5                \n\t"
            "vfwmadot        v24, v1, v6                \n\t"
            "vfwmadot        v26, v1, v7                \n\t"
            "vfwmadot        v28, v1, v8                \n\t"
            "vfwmadot        v30, v1, v9                \n\t"
            "addi            t1, t1, -1                 \n\t"
            "bnez            t1, 1b                     \n\t"
            "vs8r.v          v16, (%[dst])              \n\t"
            "addi            t2, %[dst], 1024           \n\t"
            "vs8r.v          v24, (t2)                  \n\t"
        : [q] "+&r"(q), [b0] "+&r"(b0), [b1] "+&r"(b1), [b2] "+&r"(b2), [b3] "+&r"(b3),
          [b4] "+&r"(b4), [b5] "+&r"(b5), [b6] "+&r"(b6), [b7] "+&r"(b7)
        : [dst] "r"(dst)
        : "memory", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

static inline void fa_gqa_qk_4(const _Float16 * q, const _Float16 * k, const uint8_t * ids, float * dst) {
    auto group = [k](int i) { return k + (i / 4) * 32 * 256 + (i % 4) * 64; };
    const _Float16 * b0 = group(ids[0]);
    const _Float16 * b1 = group(ids[1]);
    const _Float16 * b2 = group(ids[2]);
    const _Float16 * b3 = group(ids[3]);
    asm volatile(
            "vsetvli         t0, zero, e32, m8, ta, ma  \n\t"
            "vmv.v.i         v16, 0                     \n\t"
            "vsetvli         t0, zero, e16, m1, ta, ma  \n\t"
            "li              t1, 16                     \n\t"
            "1:                                         \n\t"
            "vl2r.v          v0, (%[q])                 \n\t"
            "addi            %[q], %[q], 256            \n\t"
            "vl1r.v          v2, (%[b0])                \n\t"
            "addi            %[b0], %[b0], 512          \n\t"
            "vl1r.v          v3, (%[b1])                \n\t"
            "addi            %[b1], %[b1], 512          \n\t"
            "vl1r.v          v4, (%[b2])                \n\t"
            "addi            %[b2], %[b2], 512          \n\t"
            "vl1r.v          v5, (%[b3])                \n\t"
            "addi            %[b3], %[b3], 512          \n\t"
            "vfwmadot        v16, v0, v2                \n\t"
            "vfwmadot        v18, v0, v3                \n\t"
            "vfwmadot        v20, v0, v4                \n\t"
            "vfwmadot        v22, v0, v5                \n\t"
            "vl1r.v          v2, (%[b0])                \n\t"
            "addi            %[b0], %[b0], 512          \n\t"
            "vl1r.v          v3, (%[b1])                \n\t"
            "addi            %[b1], %[b1], 512          \n\t"
            "vl1r.v          v4, (%[b2])                \n\t"
            "addi            %[b2], %[b2], 512          \n\t"
            "vl1r.v          v5, (%[b3])                \n\t"
            "addi            %[b3], %[b3], 512          \n\t"
            "vfwmadot        v16, v1, v2                \n\t"
            "vfwmadot        v18, v1, v3                \n\t"
            "vfwmadot        v20, v1, v4                \n\t"
            "vfwmadot        v22, v1, v5                \n\t"
            "addi            t1, t1, -1                 \n\t"
            "bnez            t1, 1b                     \n\t"
            "vs8r.v          v16, (%[dst])              \n\t"
        : [q] "+&r"(q), [b0] "+&r"(b0), [b1] "+&r"(b1), [b2] "+&r"(b2), [b3] "+&r"(b3)
        : [dst] "r"(dst)
        : "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

static inline void fa_gqa_pv_64(const _Float16 * p, const _Float16 * v, const uint8_t * ids, int count, float * out) {
    asm volatile(
            "vsetvli         t0, zero, e32, m8, ta, ma  \n\t"
            "vmv.v.i         v16, 0                     \n\t"
            "vmv.v.i         v24, 0                     \n\t"
            "vsetvli         t0, zero, e16, m1, ta, ma  \n\t"
            "li              t0, 0                      \n\t"
            "1:                                         \n\t"
            "add             t1, %[ids], t0             \n\t"
            "lbu             t1, (t1)                   \n\t"
            "slli            t1, t1, 7                  \n\t"
            "slli            t2, t0, 7                  \n\t"
            "add             t2, t2, %[p]               \n\t"
            "slli            t1, t1, 2                  \n\t"
            "add             t1, t1, %[v]               \n\t"
            "vl1r.v          v0, (t2)                   \n\t"
            "vl4r.v          v4, (t1)                   \n\t"
            "li              t2, 4096                   \n\t"
            "add             t2, t1, t2                 \n\t"
            "vl4r.v          v8, (t2)                   \n\t"
            "vfwmadot        v16, v0, v4                \n\t"
            "vfwmadot        v18, v0, v5                \n\t"
            "vfwmadot        v20, v0, v6                \n\t"
            "vfwmadot        v22, v0, v7                \n\t"
            "vfwmadot        v24, v0, v8                \n\t"
            "vfwmadot        v26, v0, v9                \n\t"
            "vfwmadot        v28, v0, v10               \n\t"
            "vfwmadot        v30, v0, v11               \n\t"
            "addi            t0, t0, 1                  \n\t"
            "blt             t0, %[count], 1b           \n\t"
            "vl8r.v          v0, (%[out])               \n\t"
            "addi            t2, %[out], 1024           \n\t"
            "vl8r.v          v8, (t2)                   \n\t"
            "vsetvli         t1, zero, e32, m8, ta, ma  \n\t"
            "vfadd.vv        v16, v0, v16               \n\t"
            "vs8r.v          v16, (%[out])              \n\t"
            "vfadd.vv        v24, v8, v24               \n\t"
            "vs8r.v          v24, (t2)                  \n\t"
        :
        : [p] "r"(p), [v] "r"(v), [ids] "r"(ids), [count] "r"(count), [out] "r"(out)
        : "memory", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

// One query position uses the eight heads sharing a KV head as the rows of an IME2 tile.
struct fa_gqa_tile {
    static constexpr int tokens = 16;
    static constexpr int heads  = 8;
    static constexpr int width  = 256;
    static constexpr int keys   = 64;

    _Float16 q[tokens][heads * width];
    float    scores[heads * keys];
    _Float16 p[tokens][heads * keys];
    float    acc[tokens][heads * width];
    _Float16 k[keys * width];
    _Float16 v[keys * width];
    float    output[heads * width];
    float    maxima[tokens][heads];
    float    sums[tokens][heads];
    uint64_t mask[tokens];
    uint8_t  groups[tokens][keys / 8];
    int      count[tokens];
};

static inline vfloat32m2_t fa_gqa_zip(vfloat32m1_t a, vfloat32m1_t b) {
    vfloat32m2_t r;
    asm volatile(
        "vsetvli         t0, zero, e32, m1, ta, ma  \n\t"
        "vpack.vv        %0, %1, %2, 0              \n\t"
        : "=&vr"(r)
        : "vr"(a), "vr"(b)
        : "t0");
    return r;
}

static inline vfloat32m2_t fa_gqa_unzip_128(vfloat32m1_t a, vfloat32m1_t b) {
    vfloat32m2_t r;
    asm volatile(
        "vsetvli         t0, zero, e32, m1, ta, ma  \n\t"
        "vupack.vv       %0, %1, %2, 1              \n\t"
        : "=&vr"(r)
        : "vr"(a), "vr"(b)
        : "t0");
    return r;
}

static inline vfloat32m2_t fa_gqa_unzip(vfloat32m1_t a, vfloat32m1_t b) {
    vfloat32m2_t r;
    asm volatile(
        "vsetvli         t0, zero, e32, m1, ta, ma  \n\t"
        "vupack.vv       %0, %1, %2, 0              \n\t"
        : "=&vr"(r)
        : "vr"(a), "vr"(b)
        : "t0");
    return r;
}

static inline vfloat32m2_t fa_gqa_broadcast(const float * row) {
    const auto x = __riscv_vle32_v_f32m1(row, 8);
    const auto a = __riscv_vget_v_f32m2_f32m1(fa_gqa_zip(x, x), 0);
    const auto b = __riscv_vget_v_f32m2_f32m1(fa_gqa_zip(a, a), 0);
    return fa_gqa_zip(b, b);
}

static inline vfloat32m2_t fa_gqa_split(vfloat32m2_t x) {
    return fa_gqa_unzip_128(__riscv_vget_v_f32m2_f32m1(x, 0), __riscv_vget_v_f32m2_f32m1(x, 1));
}

static inline vfloat32m1_t fa_gqa_sum(vfloat32m1_t x) {
    const auto p = fa_gqa_unzip(x, x);
    const auto y = __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(p, 0), __riscv_vget_v_f32m2_f32m1(p, 1), 16);
    const auto q = fa_gqa_unzip(y, y);
    return __riscv_vfadd_vv_f32m1(__riscv_vget_v_f32m2_f32m1(q, 0), __riscv_vget_v_f32m2_f32m1(q, 1), 8);
}

static inline vfloat32m1_t fa_gqa_max(vfloat32m1_t x) {
    const auto p = fa_gqa_unzip(x, x);
    const auto y = __riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m2_f32m1(p, 0), __riscv_vget_v_f32m2_f32m1(p, 1), 16);
    const auto q = fa_gqa_unzip(y, y);
    return __riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m2_f32m1(q, 0), __riscv_vget_v_f32m2_f32m1(q, 1), 8);
}

static void fa_gqa_softmax(fa_gqa_tile & tile, int r) {
    using namespace rvv::detail;
    const auto neg_inf = __riscv_vfmv_v_f_f32m2(-INFINITY, 64);
    auto top = neg_inf;
    for (int i = 0; i < tile.count[r]; ++i) {
        const int group = tile.groups[r][i];
        const uint64_t bits = uint64_t(uint8_t(tile.mask[r] >> (group * 8))) * UINT64_C(0x0101010101010101);
        const auto valid = __riscv_vlm_v_b16((const uint8_t *) &bits, 64);
        float * scores = tile.scores + 64 * i;
        const auto raw = __riscv_vle32_v_f32m2(scores, 64);
        const auto x = __riscv_vmerge_vvm_f32m2(neg_inf, raw, valid, 64);
        top = __riscv_vfmax_vv_f32m2(top, x, 64);
        __riscv_vse32_v_f32m2(scores, x, 64);
    }
    // Split each eight-key group into the first and last four lanes for all eight heads.
    const auto p = fa_gqa_split(top);
    const auto best = fa_gqa_max(__riscv_vfmax_vv_f32m1(__riscv_vget_v_f32m2_f32m1(p, 0), __riscv_vget_v_f32m2_f32m1(p, 1), 32));
    float * m = tile.maxima[r];
    float * s = tile.sums[r];
    const auto current = __riscv_vle32_v_f32m1(m, 8);
    const auto higher = __riscv_vmfgt_vv_f32m1_b32(best, current, 8);
    if (__riscv_vfirst_m_b32(higher, 8) >= 0) {
        auto * scratch = tile.output;
        __riscv_vse32_v_f32m1(scratch, best, 8);
        float factors[8];
        for (int h = 0; h < 8; ++h) {
            const float x = scratch[h];
            factors[h] = 1.0f;
            if (x > m[h]) {
                factors[h] = expf(m[h] - x);
                m[h] = x;
                s[h] *= factors[h];
            }
        }
        const auto scale = fa_gqa_broadcast(factors);
        for (int d = 0; d < 8 * 256; d += 64) {
            float * v = tile.acc[r] + d;
            __riscv_vse32_v_f32m2(v, __riscv_vfmul_vv_f32m2(__riscv_vle32_v_f32m2(v, 64), scale, 64), 64);
        }
    }

    // The four stripes follow the A100 vfredusum order even when whole groups of eight zeros are skipped.
    const auto shift = fa_gqa_broadcast(m);
    auto sum = __riscv_vfmv_v_f_f32m1(0.0f, 32);
    for (int i = 0; i < tile.count[r]; ++i) {
        auto x = __riscv_vfsub_vv_f32m2(__riscv_vle32_v_f32m2(tile.scores + 64 * i, 64), shift, 64);
        const auto masked = __riscv_vmfeq_vf_f32m2_b16(x, -INFINITY, 64);
        x = __riscv_vfmerge_vfm_f32m2(x, 0.0f, masked, 64);
        x = rvv_expf_approx_f32m2(x, 64);
        x = __riscv_vfmerge_vfm_f32m2(x, 0.0f, masked, 64);
        const auto halves = fa_gqa_split(x);
        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vget_v_f32m2_f32m1(halves, 0), 32);
        sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vget_v_f32m2_f32m1(halves, 1), 32);
        __riscv_vse16_v_f16m1(tile.p[r] + 64 * i, __riscv_vfncvt_f_f_w_f16m1(x, 64), 64);
    }
    const auto val = fa_gqa_sum(sum);
    __riscv_vse32_v_f32m1(s, __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(s, 8), val, 8), 8);
}

static void fa_gqa_forward(ggml::spacemit::context & ctx, ggml_tensor * dst, const uint64_t * mask,
                           const _Float16 * packed_k, const _Float16 * packed_v, int64_t kv_tiles, float scale) {
    using namespace rvv::detail;
    constexpr int tokens = fa_gqa_tile::tokens;
    constexpr int heads  = fa_gqa_tile::heads;
    constexpr int width  = fa_gqa_tile::width;
    constexpr int keys   = fa_gqa_tile::keys;
    auto & tile = *static_cast<fa_gqa_tile *>(ctx.shared.data);
    const auto * q = dst->src[0];
    const int64_t rows = q->ne[1];
    const int64_t blocks = rows / tokens;
    for (int64_t job = ctx.ith; job < blocks * (q->ne[2] / heads); job += ctx.nth) {
        const int64_t group = job / blocks;
        const int64_t h = group * heads;
        const int64_t t = job % blocks * tokens;
        for (int r = 0; r < tokens; ++r) {
            std::fill_n(tile.sums[r], heads, 0.0f);
            std::fill_n(tile.maxima[r], heads, -INFINITY);
            rvv_zero_f32(tile.acc[r], heads * width);
            const char * row = (const char *) q->data + (t + r) * q->nb[1] + h * q->nb[2];
            rvv_pack_f32_as_scaled_f16(tile.k, width * sizeof(_Float16), row, q->nb[2], heads, width, scale);
            fa_pack_f16_k8(tile.q[r], (const char *) tile.k, width * sizeof(_Float16), heads, width, heads);
        }
        for (int64_t j = 0; j < kv_tiles; ++j) {
            const auto bits = __riscv_vle64_v_u64m1(mask + j * rows + t, tokens);
            __riscv_vse64_v_u64m1(tile.mask, bits, tokens);
            uint64_t any = 0;
            for (int r = 0; r < tokens; ++r) {
                any |= tile.mask[r];
            }
            if (!any) {
                continue;
            }
            const int64_t offset = (group * kv_tiles + j) * keys * width;
            rvv::memcpy1d(tile.k, packed_k + offset, sizeof(tile.k));
            for (int r = 0; r < tokens; ++r) {
                uint8_t * ids = tile.groups[r];
                std::fill_n(ids, keys / 8, 0);
                int count = 0;
                for (int g = 0; g < keys / 8; ++g) {
                    if ((tile.mask[r] >> (8 * g)) & 255) {
                        ids[count++] = g;
                    }
                }
                tile.count[r] = count;
                if (count) {
                    if (count >= 5) {
                        fa_gqa_qk_8(tile.q[r], tile.k, ids, tile.scores);
                    } else if (count <= 2) {
                        fa_gqa_qk_2(tile.q[r], tile.k, ids, tile.scores);
                    } else {
                        fa_gqa_qk_4(tile.q[r], tile.k, ids, tile.scores);
                    }
                    fa_gqa_softmax(tile, r);
                }
            }
            rvv::memcpy1d(tile.v, packed_v + offset, sizeof(tile.v));
            for (int r = 0; r < tokens; ++r) {
                if (tile.count[r]) {
                    for (int d = 0; d < width; d += 64) {
                        fa_gqa_pv_64(tile.p[r], tile.v + d * keys, tile.groups[r], tile.count[r], tile.acc[r] + d * heads);
                    }
                }
            }
        }
        for (int r = 0; r < tokens; ++r) {
            for (int i = 0; i < heads; ++i) {
                for (int d = 0; d < width; d += 8) {
                    const float * v = tile.acc[r] + d * heads + i * 8;
                    __riscv_vse32_v_f32m1(tile.output + i * width + d, __riscv_vle32_v_f32m1(v, 8), 8);
                }
            }
            float * out = (float *) ((char *) dst->data + ((t + r) * dst->ne[1] + h) * dst->nb[1]);
            fa_store_tile(out, dst->nb[1], tile.output, width, heads, tile.maxima[r], tile.sums[r], nullptr);
        }
    }
}

static bool fa_gqa_finite(ggml::spacemit::context & ctx, const ggml_tensor * q, float scale,
                          const _Float16 * kv, int64_t tiles) {
    const int64_t rows = q->ne[1];
    auto invalid = __riscv_vmclr_m_b4(256);
    for (int64_t i = ctx.ith; i < rows; i += ctx.nth) {
        for (int64_t h = 0; h < q->ne[2]; ++h) {
            const auto * row = (const float *) ((const char *) q->data + i * q->nb[1] + h * q->nb[2]);
            const auto x = __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(row, 256), scale, 256);
            const auto valid = __riscv_vmfle_vf_f32m8_b4(__riscv_vfabs_v_f32m8(x, 256), 65504.0f, 256);
            invalid = __riscv_vmor_mm_b4(invalid, __riscv_vmnot_m_b4(valid, 256), 256);
        }
    }
    if (__riscv_vfirst_m_b4(invalid, 256) >= 0) {
        return false;
    }
    constexpr int elems = 64 * 256;
    auto peak = __riscv_vmv_v_x_u16m8(0, 512);
    for (int p = 0; p < 2; ++p) {
        for (int64_t i = p * tiles + ctx.ith; i < (p + 1) * tiles; i += ctx.nth) {
            const auto * tile = (const uint16_t *) (kv + i * elems);
            for (int j = 0; j < elems; j += 512) {
                const auto bits = __riscv_vle16_v_u16m8(tile + j, 512);
                peak = __riscv_vmaxu_vv_u16m8(peak, __riscv_vand_vx_u16m8(bits, 0x7fff, 512), 512);
            }
        }
    }
    return __riscv_vfirst_m_b2(__riscv_vmsgtu_vx_u16m8_b2(peak, 0x7bff, 512), 512) < 0;
}

static inline vfloat32m2_t fa_binary_softmax(vfloat32m2_t score, const uint64_t * bits, size_t vl,
                                             float & m, float & sum, float * out, int64_t dv) {
    using namespace rvv::detail;
    const auto valid = __riscv_vlm_v_b16((const uint8_t *) bits, vl);
    const auto mask = __riscv_vmerge_vxm_u32m2(__riscv_vmv_v_x_u32m2(0xff800000u, vl), 0, valid, vl);
    score = __riscv_vfadd_vv_f32m2(score, __riscv_vreinterpret_v_u32m2_f32m2(mask), vl);
    const auto seed = __riscv_vfmv_v_f_f32m1(-INFINITY, 1);
    const float tile_max = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m2_f32m1(score, seed, vl));
    if (tile_max == -INFINITY) {
        return __riscv_vfmv_v_f_f32m2(0.0f, vl);
    }
    const float new_m = fmaxf(m, tile_max);
    if (new_m > m) {
        const float ms = expf(m - new_m);
        rvv_scale_f32(out, ms, dv);
        sum *= ms;
    }
    m = new_m;
    score = __riscv_vfsub_vf_f32m2(score, m, vl);
    const auto masked = __riscv_vmfeq_vf_f32m2_b16(score, -INFINITY, vl);
    score = __riscv_vfmerge_vfm_f32m2(score, 0.0f, masked, vl);
    score = rvv_expf_approx_f32m2(score, vl);
    score = __riscv_vfmerge_vfm_f32m2(score, 0.0f, masked, vl);
    sum += reduce_sum_f32m2_vlen1024(score, vl);
    return score;
}

void forward_flash_attn_ext_f16_tiled_ime2(ggml::spacemit::context & ctx,
                                          ggml_tensor *             dst,
                                          int                       ir0,
                                          int                       ir1) {
    using namespace rvv::detail;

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

    GGML_ASSERT(DK > 0 && DK <= 512 && DV > 0 && DV <= 512);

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
    GGML_ASSERT(__riscv_vlenb() == 128 && DK % 8 == 0 && DV % 32 == 0);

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
    static_assert(Q_TILE_SZ == KV_TILE_SZ && KV_TILE_SZ == 64, "IME2 Q staging and K8 tiles require Q=KV=64");

    // Q/K/V are F16; KQ, mask and the output accumulator are F32.
    const size_t q_bytes = Q_TILE_SZ * DK * sizeof(_Float16);
    const size_t v_bytes = KV_TILE_SZ * DV * sizeof(_Float16);
    const size_t base_size = fa_tiled_thread_bytes(dst, Q_TILE_SZ, KV_TILE_SZ);
    const bool use_shared_kv = flash_attn_ext_f16_prepack_supported(dst);
    const int64_t kv_tiles = (nek1 + KV_TILE_SZ - 1) / KV_TILE_SZ;
    const _Float16 * packed_k = nullptr;
    const _Float16 * packed_v = nullptr;
    const uint64_t * mask_bits = nullptr;
    bool use_eight_heads = false;
    if (use_shared_kv) {
        forward_flash_attn_ext_f16_prepack(ctx, dst);
        // TCM-backed tiles leave the per-thread workspace free. Keep worker flags in the last tile's padding.
        constexpr size_t padding = ggml::spacemit::cache_line_size_f32 * sizeof(float);
        const size_t capacity = base_size * ctx.nth - padding;
        auto * ready = (uint8_t *) ctx.workspace + capacity;
        const bool pack_mask = mask && mask->type == GGML_TYPE_F16 && mask->nb[0] == sizeof(ggml_fp16_t) &&
                mask->ne[0] >= nek1 && mask->ne[1] >= neq1 && mask->ne[2] == 1 && mask->ne[3] == 1 &&
                max_bias == 0.0f && logit_softcap == 0.0f && kv_tiles > 0 && nek1 % KV_TILE_SZ == 0 &&
                (size_t) ctx.nth <= padding && (size_t) neq1 <= capacity / sizeof(uint64_t) / kv_tiles;
        packed_k = (const _Float16 *) ((const char *) ctx.workspace + base_size * ctx.nth);
        packed_v = packed_k + kv_tiles * nek2 * KV_TILE_SZ * DK;
        if (pack_mask) {
            ready[ith] = ctx.shared.data && base_size <= ctx.shared.size &&
                    fa_pack_binary_mask(mask, (uint64_t *) ctx.workspace, neq1, kv_tiles, ith, ctx.nth);
            int frm;
            asm volatile("frrm            %0  \n\t" : "=r"(frm));
            if (frm == 0 && ready[ith] && !sinks && rk2 == 8 && rv2 == 8 && neq1 >= 128 && neq1 % fa_gqa_tile::tokens == 0 &&
                    DK == 256 && DV == 256 && ctx.shared.size >= sizeof(fa_gqa_tile) && (int64_t) ir0 * ctx.nth == ith * neq1 * neq2 &&
                    (int64_t) (ir1 - ir0) * ctx.nth == neq1 * neq2 && nek1 >= 1024 &&
                    fa_gqa_finite(ctx, q, scale, packed_k, kv_tiles * nek2)) {
                ready[ith] = 2;
            }
        }
        ctx.sync();
        if (pack_mask && std::find(ready, ready + ctx.nth, 0) == ready + ctx.nth) {
            mask_bits = (const uint64_t *) ctx.workspace;
            use_eight_heads = std::find(ready, ready + ctx.nth, 1) == ready + ctx.nth;
        }
    }
    char * base = (char *) ctx.workspace + ith * base_size;

    if (base_size <= ctx.shared.size && ctx.shared.data != nullptr) {
        base = (char *) ctx.shared.data;
    }

    float   S_M_Buf[Q_TILE_SZ * 2];  // buffer to hold S, M, bias for one tile to reduce register pressure in main loop
    float * S = S_M_Buf;
    float * M = S_M_Buf + Q_TILE_SZ;

    if (use_eight_heads) {
        fa_gqa_forward(ctx, dst, mask_bits, packed_k, packed_v, kv_tiles, scale);
        return;
    }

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
        // K scratch is dead until the KV loop; stage Q there to keep one compact Q allocation.
        rvv_pack_f32_as_scaled_f16((uint8_t *) K_f16, DK * sizeof(_Float16), (uint8_t *) pq, nbq1, tile_rows, DK,
                                   scale);
        rvv_fill_f16(Q_f16, 0.0f, Q_TILE_SZ * DK);
        fa_pack_f16_k8(Q_f16, (const char *) K_f16, DK * sizeof(_Float16), tile_rows, DK, 16);

        for (int64_t ic = 0; ic < nek1; ic += KV_TILE_SZ) {
            const int kv_tile = (int) std::min((int64_t) KV_TILE_SZ, nek1 - ic);
            int       active_kv[Q_TILE_SZ];
            int       max_active_kv = kv_tile;

            // skip the tile entirely if all the masks are -inf
            const uint64_t * visible = nullptr;
            if (mask_bits) {
                auto * bits = (uint64_t *) (mask32 + Q_TILE_SZ * KV_TILE_SZ / 2);
                const auto * src = mask_bits + (ic / KV_TILE_SZ) * neq1 + iq1;
                __riscv_vse64_v_u64m4(bits, __riscv_vle64_v_u64m4(src, tile_rows), tile_rows);
                visible = bits;
                uint64_t any = 0;
                for (int tq = 0; tq < tile_rows; ++tq) {
                    any |= bits[tq];
                    active_kv[tq] = bits[tq] ? 64 - __builtin_clzll(bits[tq]) : 0;
                }
                if (!any) {
                    continue;
                }
                max_active_kv = 64 - __builtin_clzll(any);
            } else if (mask) {
                const ggml_fp16_t * mp_row =
                    (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] +
                                           (iq2 % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3]);
                rvv_pack_scaled_f16_as_f32(mask32, KV_TILE_SZ * sizeof(float), mp_row + ic, mask->nb[1], tile_rows,
                                           kv_tile, slope);

                max_active_kv = 0;
                for (int tq = 0; tq < tile_rows; tq++) {
                    int tk = kv_tile;
                    if (mask32[tq * KV_TILE_SZ + tk - 1] == -INFINITY) {
                        const size_t vl = __riscv_vsetvl_e32m2(tk);
                        const auto values = __riscv_vle32_v_f32m2(mask32 + tq * KV_TILE_SZ, vl);
                        const auto valid = __riscv_vmfne_vf_f32m2_b16(values, -INFINITY, vl);
                        const auto indices = __riscv_vadd_vx_u32m2(__riscv_vid_v_u32m2(vl), 1, vl);
                        const auto selected = __riscv_vmerge_vvm_u32m2(__riscv_vmv_v_x_u32m2(0, vl), indices, valid, vl);
                        const auto last = __riscv_vredmaxu_vs_u32m2_u32m1(selected, __riscv_vmv_v_x_u32m1(0, 1), vl);
                        tk = __riscv_vmv_x_s_u32m1_u32(last);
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

            // The GEMM reads padded K8 panels.
            if (!use_shared_kv && max_active_kv < KV_TILE_SZ) {
                rvv_fill_f16(K_f16, 0.0f, DK * KV_TILE_SZ);
            }
            if (use_shared_kv) {
                const int64_t tile = ik2 * kv_tiles + ic / KV_TILE_SZ;
                rvv::memcpy1d(K_f16, packed_k + tile * KV_TILE_SZ * DK, KV_TILE_SZ * DK * sizeof(_Float16));
                // Preserve padding semantics when a causal tile ends in masked NaN/Inf rows.
                for (int r = max_active_kv; r < KV_TILE_SZ; ++r) {
                    for (int d = 0; d < DK; d += 8) {
                        rvv_fill_f16(K_f16 + (r / 32) * 32 * DK + d * 32 + (r % 32) * 8, 0.0f, 8);
                    }
                }
            } else {
                fa_pack_f16_k8(K_f16, (const char *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3,
                               nbk1, max_active_kv, DK, 32);
            }
            for (int tq = 0; tq < tile_rows; tq += 16) {
                for (int tk = 0; tk < max_active_kv; tk += 32) {
                    gemm_kernel_f16f16f32_m16_vfwmadot(DK, K_f16 + tk * DK, Q_f16 + tq * DK,
                                    KQ + tq * KV_TILE_SZ + tk, std::min(16, tile_rows - tq),
                                    std::min(32, max_active_kv - tk), KV_TILE_SZ, false);
                }
            }

            bool skip[Q_TILE_SZ] = {};

            if (!visible) {
                fa_update_softmax(KQ, mask32, mask != nullptr, logit_softcap, active_kv, skip,
                                  tile_rows, KV_TILE_SZ, DV, M, S, VKQ32);
            }

            // Packed F16 probabilities occupy the first half of mask32. Binary row masks use its second half.
            auto * P_ime2 = reinterpret_cast<_Float16 *>(mask32);
            memset(P_ime2, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(_Float16));
            // Gather K8 word pairs and store eight groups with a segmented stride.
            const auto even = __riscv_vsll_vx_u64m1(__riscv_vid_v_u64m1(8), 1, 8);
            const auto odd = __riscv_vadd_vx_u64m1(even, 1, 8);
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[tq] || !active_kv[tq]) {
                    continue;
                }
                auto * row = P_ime2 + (tq / 16) * 16 * KV_TILE_SZ + (tq % 16) * 8;
                {
                    const size_t vl = active_kv[tq];
                    auto p32 = __riscv_vle32_v_f32m2(KQ + tq * KV_TILE_SZ, vl);
                    if (visible) {
                        p32 = fa_binary_softmax(p32, visible + tq, vl, M[tq], S[tq], VKQ32 + tq * DV, DV);
                    }
                    const auto zero = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, KV_TILE_SZ);
                    const auto p16 = __riscv_vfncvt_f_f_w_f16m1_tu(zero, p32, vl);
                    const auto words = __riscv_vreinterpret_v_u16m1_u64m1(__riscv_vreinterpret_v_f16m1_u16m1(p16));
                    vuint64m1x2_t packed;
                    packed = __riscv_vset_v_u64m1_u64m1x2(packed, 0, __riscv_vrgather_vv_u64m1(words, even, 8));
                    packed = __riscv_vset_v_u64m1_u64m1x2(packed, 1, __riscv_vrgather_vv_u64m1(words, odd, 8));
                    __riscv_vssseg2e64_v_u64m1x2(reinterpret_cast<uint64_t *>(row), 16 * 8 * sizeof(_Float16), packed, 8);
                }
            }
            if (use_shared_kv) {
                const int64_t tile = iv2 * kv_tiles + ic / KV_TILE_SZ;
                rvv::memcpy1d(V_f16, packed_v + tile * KV_TILE_SZ * DV, KV_TILE_SZ * DV * sizeof(_Float16));
                if (max_active_kv < KV_TILE_SZ) {
                    const auto zero = __riscv_vfmv_v_f_f16m1((_Float16) 0, 32);
                    for (int d = 0; d < DV; d += 32) {
                        for (int tk = max_active_kv; tk < KV_TILE_SZ; ++tk) {
                            __riscv_vsse16_v_f16m1(V_f16 + d * KV_TILE_SZ + (tk / 8) * 256 + tk % 8,
                                                  8 * sizeof(_Float16), zero, 32);
                        }
                    }
                }
            } else {
                fa_pack_v_f16(V_f16, (const char *) v->data + ic * nbv1 + iv2 * nbv2 + iv3 * nbv3,
                              nbv1, max_active_kv, DV);
            }
            for (int tq = 0; tq < tile_rows; tq += 16) {
                for (int d = 0; d < DV; d += 32) {
                    fa_pv_f16f16f32_m16n32_k64_accumulate(
                        V_f16 + d * KV_TILE_SZ, P_ime2 + tq * KV_TILE_SZ,
                        VKQ32 + tq * DV + d, std::min(16, tile_rows - tq), DV);
                }
            }
        }

        const float * sink = sinks ? (const float *) sinks->data + h : nullptr;
        float * dst_ptr = (float *) ((char *) dst->data + (iq3 * ne2 * ne1 + iq2 + iq1 * ne1) * nb1);
        fa_store_tile(dst_ptr, nb1 * ne1, VKQ32, DV, tile_rows, M, S, sink);

        ir += tile_rows;
    }
}

}  // namespace ime2
}  // namespace spacemit_kernels
