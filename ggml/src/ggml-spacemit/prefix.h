// Local experiment on the K3 IME2 workers. A validated row is +0* followed by -inf*.
#pragma once
#include <cstdlib>
#include <cstring>
#include <riscv_vector.h>

namespace k3_mask {
inline bool enabled(const char * name) {
    const char * opt = std::getenv(name);
    return opt && std::strcmp(opt, "1") == 0;
}

inline int row_length(const ggml_fp16_t * row, int n) {
    if (n < 1 || n > 256 || __riscv_vsetvl_e16m4(n) != (size_t) n) {
        return -1;
    }
    const auto x = __riscv_vle16_v_u16m4(row, n);
    const auto nonzero = __riscv_vmsne_vx_u16m4_b4(x, 0, n);
    const int first = (int) __riscv_vfirst_m_b4(nonzero, n);
    if (first < 0) {
        return n;
    }
    const auto masked = __riscv_vmseq_vx_u16m4_b4(x, 0xfc00, n);
    return (int) __riscv_vcpop_m_b4(masked, n) == n - first ? first : -1;
}
}
