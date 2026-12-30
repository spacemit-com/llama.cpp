#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "output.h"

#include "../rvv_kernels.h"
#include <riscv_vector.h>

#include <cmath>

namespace spacemit_kernels::kernel {

void detail::finish_row(float * dst, size_t n, const float * up) {
    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        const auto x = __riscv_vle32_v_f32m2(dst + i, vl);
        const auto ex = rvv::detail::rvv_expf_approx_f32m2(__riscv_vfneg_v_f32m2(x, vl), vl);
        auto y = __riscv_vfdiv_vv_f32m2(x, __riscv_vfadd_vf_f32m2(ex, 1.0f, vl), vl);
        if (up) {
            y = __riscv_vfmul_vv_f32m2(y, __riscv_vle32_v_f32m2(up + i, vl), vl);
        }
        __riscv_vse32_v_f32m2(dst + i, y, vl);
        i += vl;
    }
}

void detail::finish_row(float * dst, size_t n, epilogue_rmsnorm norm) {
    float sum = 0.0f;
    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        const auto x = __riscv_vle32_v_f32m2(dst + i, vl);
        sum += rvv::detail::reduce_sum_f32m2_vlen1024(__riscv_vfmul_vv_f32m2(x, x, vl), vl);
        i += vl;
    }
    const float scale = 1.0f / std::sqrt(sum / float(n) + norm.eps);
    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        auto y = __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(dst + i, vl), scale, vl);
        if (norm.weight) {
            y = __riscv_vfmul_vv_f32m2(y, __riscv_vle32_v_f32m2(norm.weight + i, vl), vl);
        }
        __riscv_vse32_v_f32m2(dst + i, y, vl);
        i += vl;
    }
}

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
