#pragma once

#if defined(RISCV64_SPACEMIT_IME2)

#include "gemm/implementation.h"
#include "gemm/output.h"

namespace spacemit_kernels::kernel {

bool gemm_dispatch_ffn(const detail::quant_problem<q41_block> (&problems)[2], gemm_context & ctx, bool trace);

// All workers use the same problem and scratch sizes. Per-worker TCM must be disjoint from all operands.
// False means the caller can fall back without restoring the output.
template <typename A, typename B, typename C, typename E>
bool gemm_dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    ctx.retain_a = false;
    if (!detail::valid_shape(shape, ctx)) {
        return false;
    }
    if (!shape.m || !shape.n) {
        return true;
    }
    const size_t dst_bytes = detail::checked_output_span(shape, input, output, ctx.workspace);
    detail::elementwise op;
    if (!dst_bytes || !detail::prepare_epilogue(epilogue, shape, output, dst_bytes, op) ||
        !detail::executor<B>::compute(shape, input, weight, output, ctx, op)) {
        return false;
    }
    detail::finish_output(shape, output, epilogue, op, ctx);
    return true;
}

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
