#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP

#include "ime.h"

#include "common.h"
#include "ggml-backend-impl.h"
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ime_kernels.h"
#include "repack.h"
#include "kernel_entry.h"
#include "rvv_kernels.h"
#include "scalar_kernels.h"
#include "spacemit-context.h"
#include "spacemit-env.h"
#include "spacemit-fused.h"
#include "spacemit-opnode.h"
#include "spine_mem_pool.h"
#include "vec.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>  // for GGML_ASSERT
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <vector>
// The transpose kernel uses one shared batch stride and writes dense rows.
// Equal element counts alone do not guarantee either layout property.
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

static bool spacemit_cont_transpose_supported(const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    if (!src || op->type != src->type || !ggml_are_same_shape(op, src) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (op->nb[0] == src->nb[0] || op->nb[0] != src->nb[1] ||
        (op->nb[0] != sizeof(int32_t) && op->nb[0] != sizeof(int16_t))) {
        return false;
    }
    // The kernel flattens both batch axes using the destination's plane stride for both tensors.
    if (src->ne[2] > 1 && src->nb[2] != op->nb[2]) {
        return false;
    }
    return src->ne[3] <= 1 || src->nb[3] == src->ne[2] * op->nb[2];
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

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Woverlength-strings"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

// clang-format on

#if defined(RISCV64_SPACEMIT_IME2)
namespace spacemit_kernels::kernel_entry::gemm {

static bool w8a8_prefill_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_W8A8_PREFILL");
        if (!value) {
            value = std::getenv("GGML_SPACEMIT_INT8_PREFILL");
        }
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// Preserve the automatic entry for callers that do not request a compute type.
template <typename A, typename B, typename C, typename E>
bool gemm_dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx) {
    if constexpr (std::is_same_v<B, q41_block>) {
        if (detail::use_small_m(problem.shape, problem.input.is_2d)) {
            return detail::execute_small_m(problem, ctx);
        }
        if (w8a8_prefill_enabled() && gemm_dispatch<arch::IME2, compute_type::W8A8>(problem, ctx)) {
            return true;
        }
        return gemm_dispatch<arch::IME2, compute_type::W16A16>(problem, ctx);
    } else if constexpr (std::is_same_v<B, q51_block>) {
        if (!w8a8_prefill_enabled() && problem.shape.m && problem.shape.n) {
            return false;
        }
        return gemm_dispatch<arch::IME2, compute_type::W8A8>(problem, ctx);
    } else {
        return gemm_dispatch<arch::IME2, compute_type::W16A16>(problem, ctx);
    }
}

#define INSTANTIATE_GEMM(A, B, C, E) \
    template bool gemm_dispatch(const gemm_problem<A, B, C, E> &, gemm_context &)

#define INSTANTIATE_ELEMENTWISE(A, B, C) \
    INSTANTIATE_GEMM(A, B, C, epilogue_none); \
    INSTANTIATE_GEMM(A, B, C, epilogue_silu); \
    INSTANTIATE_GEMM(A, B, C, epilogue_swiglu<row_major_view<const float>>)

#define INSTANTIATE_QUANT(B) \
    INSTANTIATE_ELEMENTWISE(row_major_view<const float>, B, row_major_view<float>); \
    INSTANTIATE_ELEMENTWISE(row_major_view<const float>, B, row_major_view<_Float16>); \
    INSTANTIATE_ELEMENTWISE(row_major_view<const float>, B, tile_8x8_view<float>); \
    INSTANTIATE_ELEMENTWISE(row_major_view<const float>, B, tile_8x8_view<_Float16>); \
    INSTANTIATE_GEMM(row_major_view<const float>, B, row_major_view<float>, epilogue_rmsnorm)

INSTANTIATE_QUANT(q41_block);
INSTANTIATE_QUANT(q51_block);
INSTANTIATE_ELEMENTWISE(row_major_view<const _Float16>, _Float16, row_major_view<float>);
INSTANTIATE_GEMM(row_major_view<const _Float16>, _Float16, row_major_view<float>, epilogue_rmsnorm);

#undef INSTANTIATE_QUANT
#undef INSTANTIATE_ELEMENTWISE
#undef INSTANTIATE_GEMM

}  // namespace spacemit_kernels::kernel_entry::gemm
#endif

namespace ggml::cpu::riscv64_spacemit {

template <typename> inline constexpr bool always_false_v = false;

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS> constexpr size_t get_repacked_block_type_size() {
    if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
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
        static_assert(always_false_v<BLOC_TYPE>, "Unsupported repacked block type");
    }
}

template <typename BLOC_TYPE> constexpr bool block_type_has_zp() {
    if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0> ||
                  std::is_same_v<BLOC_TYPE, block_q3_K> || std::is_same_v<BLOC_TYPE, block_q4_0> ||
                  std::is_same_v<BLOC_TYPE, block_q5_0>) {
        return false;
    } else if constexpr (std::is_same_v<BLOC_TYPE, block_q4_1> || std::is_same_v<BLOC_TYPE, block_q4_K> ||
                         std::is_same_v<BLOC_TYPE, block_q2_K> || std::is_same_v<BLOC_TYPE, block_q5_1> ||
                         std::is_same_v<BLOC_TYPE, block_q5_K>) {
        return true;
    } else {
        static_assert(always_false_v<BLOC_TYPE>, "Unsupported zero-point block type");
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

#if defined(RISCV64_SPACEMIT_IME2)
namespace gemm = spacemit_kernels::kernel_entry::gemm;
using spacemit_kernels::q41_block;
using spacemit_kernels::q41_zero_point_mode;
using spacemit_kernels::q51_block;

static gemm::gemm_context make_gemm_context(ggml::spacemit::context & ctx, size_t tcm_size) {
    return {
        *ctx.runtime, ctx.ith, ctx.nth,
        { gemm::gemm_byte_view::from_raw(ctx.workspace), ctx.workspace_size },
        { gemm::gemm_byte_view::from_raw(ctx.shared.data), tcm_size },
    };
}

static gemm::gemm_shape gemm_shape_of(const ggml_tensor * op) {
    const auto * a = op->src[1];
    return { size_t(a->ne[1] * a->ne[2] * a->ne[3]), size_t(op->src[0]->ne[1]), size_t(a->ne[0]) };
}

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

static __attribute__((noinline)) gemm::q8_ime2_plan plan_q8_ime2(
        int64_t m, int64_t n, int64_t k_blocks, int64_t nth,
        int64_t a_stride, int64_t b_stride, int64_t workspace, int64_t tcm) {
    using model = q8_ime2_cost_model;
    constexpr int64_t panel        = gemm::q8_ime2_plan::panel_cols;
    constexpr int64_t growth       = 2;
    constexpr int     single_panel = 1;
    const int64_t wave        = nth * panel;
    const int64_t panel_bytes = panel * b_stride;
    gemm::q8_ime2_plan plan;
    if (nth != gemm::q8_ime2_plan::workers || tcm <= 0 || n <= 0 || k_blocks <= 0) {
        return plan;
    }

    if (m == gemm::q8_ime2_plan::gemv_rows) {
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
            plan = { gemm::q8_ime2_plan::unsplit_n, gemm::q8_ime2_plan::shared_a, panel, false, true };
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
                plan = { gemm::q8_ime2_plan::unsplit_n, gemm::q8_ime2_plan::shared_a, width * panel };
            }
            if (rounds % growth != 0 || growth * width * panel_bytes > available ||
                width * copy >= (rounds / growth) * round_ns) {
                break;
            }
            rounds /= growth;
        }
        return plan;
    }

    constexpr int64_t mr               = gemm::q8_ime2_plan::kernel_rows;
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
    for (int64_t n_parts = gemm::q8_ime2_plan::unsplit_n; n_parts <= nth; n_parts *= growth) {
        const int64_t local_m = rows * n_parts;
        for (int64_t width : { direct_width, single_panel, double_panel, quad_panel }) {
            const bool    direct = width == direct_width;
            const int64_t tile_n = direct ? panel : width * panel;
            if (direct ? n_parts != gemm::q8_ime2_plan::unsplit_n : n % (tile_n * n_parts) != 0) {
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
                const int64_t extra_streams = n_parts - gemm::q8_ime2_plan::unsplit_n;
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

template <typename Block>
using quant_gemm_problem = gemm::gemm_problem<gemm::row_major_view<const float>, Block, gemm::row_major_view<float>>;

template <typename Block, typename... Metadata>
static quant_gemm_problem<Block> make_gemm_problem(const ggml_tensor * op, Metadata... metadata) {
    const auto * a = op->src[1];
    const auto * w = op->src[0];
    GGML_ASSERT(a->nb[0] == sizeof(float) && op->nb[0] == sizeof(float));
    const bool standalone = !w->view_src && ggml_is_matrix(w) && ggml_is_contiguous(w);
    return {
        gemm_shape_of(op),
        { gemm::row_major_view<const float>::from_raw(a->data), a->nb[1], ggml_is_matrix(a) },
        { static_cast<const Block *>(w->data), standalone, metadata... },
        { gemm::row_major_view<float>::from_raw(op->data), op->nb[1] },
    };
}
#endif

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
        if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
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
                    if constexpr (INTER_SIZE == QK8_0 && std::is_same_v<BLOC_TYPE, block_q8_0>) {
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

        int64_t       gemm_m = ne11 * ne12 * ne13;
        const int64_t gemm_k = ne10;
        const int64_t gemm_n = ne01;

#if defined(RISCV64_SPACEMIT_IME2)
        if constexpr (std::is_same_v<BLOC_TYPE, block_q5_K> && INTER_SIZE == 32 && NB_COLS == 32) {
            if (global_spine_env_info.use_ime2 && src0->type == GGML_TYPE_Q5_K &&
                src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float)) {
                auto exec = make_gemm_context(ctx, ctx.common_tcm_size());
                if (gemm::gemm_dispatch(make_gemm_problem<q51_block>(op), exec)) {
                    return;
                }
            }
        }
#endif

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
        int64_t       gemm_workspace_size = GGML_PAD(gemm_m * row_stride_a, alignof(int64_t));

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
        int64_t           row_blks  = spacemit_kernels::div_round_up(gemm_m, row_align);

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
        if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0> && NB_COLS == 32 && INTER_SIZE == QK8_0) {
            if (global_spine_env_info.use_ime2 && src0->type == GGML_TYPE_Q8_0 && quantize_a_i8_r4 && tcm_buffer) {
                const auto shape = gemm_shape_of(op);
                constexpr int64_t group = gemm::q8_ime2_plan::workers * gemm::q8_ime2_plan::kernel_rows;
                const int64_t head_m = shape.m > group ? shape.m - shape.m % group : shape.m;
                const auto plan = plan_q8_ime2(head_m, shape.n, shape.k / QK8_0, ctx.nth, row_stride_a, row_stride_b,
                                               GGML_PAD(shape.m * row_stride_a, alignof(int64_t)), ctx.shared.size);
                const auto result = gemm::gemm_q8_ime2(shape, plan, feature, static_cast<const uint8_t *>(w_data),
                                                       output, row_stride_a, row_stride_b, make_gemm_context(ctx, ctx.shared.size));
                if (result.completed_rows == gemm_m) {
                    return;
                }
                if (result.completed_rows) {
                    feature += result.completed_rows * gemm_k;
                    output  += result.completed_rows * gemm_n;
                    gemm_m  -= result.completed_rows;
                    row_blks            = spacemit_kernels::div_round_up(gemm_m, row_align);
                    gemm_workspace_size = GGML_PAD(gemm_m * row_stride_a, alignof(int64_t));
                }
                direct_decode = result.direct_decode;
                overlap_first = result.overlap_first;
                overlap_tail  = result.overlap_tail;
                staged_n_cols = result.staged_n_cols;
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
                if constexpr (std::is_same_v<BLOC_TYPE, block_q8_0>) {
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
           ggml_is_contiguous(x) && ggml_is_contiguous(op) && !ggml_spacemit_is_f32_as_q8_0(x);
}

static bool strided_f16_cast_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    return x && op->src[1] == op && x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16 &&
           x->nb[0] == sizeof(float) && !ggml_is_contiguous(x) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(op, x) && !ggml_spacemit_is_f32_as_q8_0(x);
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

static void forward_dense_f16_pair(ggml::spacemit::context & ctx, ggml_tensor * op,
                                   const gemm::gemm_im2col_3x3 * col = nullptr) {
    auto exec = make_gemm_context(ctx, ctx.common_tcm_size());
    using input  = gemm::row_major_view<const _Float16>;
    using output = gemm::row_major_view<float>;
    const gemm::gemm_problem<input, _Float16, output> problem{
        gemm_shape_of(op),
        { input::from_raw(op->src[1]->data), op->src[1]->nb[1] },
        { static_cast<const _Float16 *>(op->src[0]->data), op->src[0]->nb[1], col },
        { output::from_raw(op->data), op->nb[1] },
    };
    GGML_ASSERT((gemm::gemm_dispatch<gemm::arch::IME2, gemm::compute_type::W16A16>(problem, exec)));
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
    const auto * col = conv2d_im2col_of(mm);
    const auto * x = col->src[1];
    const gemm::gemm_im2col_3x3 image{
        gemm::row_major_view<const float>::from_raw(x->data), x->ne[0], x->ne[1], x->ne[2],
        col->ne[1], col->ne[2], x->nb[1], x->nb[2], x->nb[3],
    };
    forward_dense_f16_pair(ctx, mm, &image);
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
                    size = gemm::dense_f16_workspace(n_threads, op->ne[1], op->src[0]->ne[0]);
                    return true;
                }
#endif
                if (op->src[0] && op->src[1] && op->src[1]->type == GGML_TYPE_F32) {
                    const auto * traits = ggml_get_type_traits_cpu(op->src[0]->type);
                    if (traits && traits->vec_dot) {
                        if (op->src[1]->type != traits->vec_dot_type) {
                            const size_t row_size = ggml_row_size(traits->vec_dot_type, op->src[1]->ne[0]);
                            size = row_size * op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3];
#if defined(__riscv_v) && defined(__riscv_v_intrinsic) && defined(__riscv_v_elen_fp) && __riscv_v_elen_fp >= 64
                            if (global_spine_env_info.vlen == 128 && op->src[0]->type == GGML_TYPE_BF16 &&
                                traits->vec_dot_type == GGML_TYPE_BF16 && traits->nrows == 1) {
                                // Only the per-worker weight panels may need workspace.
                                const size_t panel_bytes = GGML_PAD(op->src[0]->ne[0] * 32 * sizeof(float), 64);
                                size = op->src[1]->ne[1] >= 8 ? 63 + n_threads * panel_bytes : 0;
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
                    if (spacemit_cont_transpose_supported(op)) {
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
        const bool supported_types = (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
        const bool supported_shape = (DK > 0 && DK <= 512 && DV > 0 && DV <= 512);
        const size_t vlenb = __riscv_vlenb();
        const bool use_tiled = neq1 >= ggml_fa_tile_config::Q;
        const bool supported_vlen = vlenb == 128 || (vlenb == 32 && use_tiled);

        if (!(supported_prec && supported_types && supported_shape && supported_vlen)) {
            return false;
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
                                spacemit_kernels::rvv::flash_attn_ext_f16_split_kv_chunks_vlen1024_vf16(dst, nth) :
                                0;
        if (n_split > 0) {
            float * partials = (float *) ctx.workspace;
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_split_kv_partial_vlen1024_vf16(
                ctx, dst, n_split, partials, ctx.shared.data, ctx.shared.size);
            ctx.sync();
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_split_kv_reduce_vlen1024_vf16(ctx, dst, n_split, partials);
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
            spacemit_kernels::rvv::forward_flash_attn_ext_f16_one_chunk_vlen1024_vf16(ctx, dst, ir0, ir1);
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

// Dense 2-D Q4 uses Q41Block; MoE experts retain the integer path.
static bool use_q41_layout(const ggml_tensor * cur) {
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

#if defined(RISCV64_SPACEMIT_IME2)
template <q41_zero_point_mode Mode>
class tensor_traits_q41 : public ggml::spacemit::tensor_traits_base {
    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) const override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }
        size = gemm::gemm_q41_workspace(gemm_shape_of(op), ggml_is_matrix(op->src[1]), n_threads);
        return true;
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op) const override {
        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }
        auto exec = make_gemm_context(ctx, ctx.common_tcm_size());
        return gemm::gemm_dispatch(make_gemm_problem<q41_block>(op, Mode), exec);
    }

    bool compute_forward_fused(ggml::spacemit::context & ctx, const spacemit_opnode & node) const override {
        if (node.opcode == SPACEMIT_OP_GEMM_RMS_NORM_MUL_ROPE && node.fused.size() == 3) {
            const auto * rms = node.fused[0];
            auto * mul = node.fused[1];
            auto * rope = node.fused[2];
            const auto * weight = mul->src[0] == rms ? mul->src[1] : mul->src[0];
            const int mode = ggml_get_op_params_i32(rope, 2);
            const bool q_gate = rms->src[0]->op == GGML_OP_VIEW;
            const gemm::rmsnorm_rope_params params{
                { static_cast<const float *>(weight->data), ggml_get_op_params_f32(rms, 0) },
                static_cast<const int32_t *>(rope->src[1]->data), size_t(rope->ne[2]),
                rope->src[2] ? static_cast<const float *>(rope->src[2]->data) : nullptr,
                size_t(ggml_get_op_params_i32(rope, 1)), mode == GGML_ROPE_TYPE_NEOX,
                ggml_get_op_params_f32(rope, 5), ggml_get_op_params_f32(rope, 6), ggml_get_op_params_f32(rope, 8),
                mode == GGML_ROPE_TYPE_IMROPE,
                { ggml_get_op_params_i32(rope, 11), ggml_get_op_params_i32(rope, 12),
                  ggml_get_op_params_i32(rope, 13), ggml_get_op_params_i32(rope, 14) },
                q_gate ? static_cast<float *>(rope->data) : nullptr,
            };
            auto exec = make_gemm_context(ctx, ctx.common_tcm_size());
            auto problem = make_gemm_problem<q41_block>(node.node, Mode);
            if (!q_gate) {
                problem.output = { gemm::row_major_view<float>::from_raw(rope->data), problem.shape.n * sizeof(float) };
            }
            const bool fused = gemm::gemm_w8a8_rmsnorm_rope(problem, params, exec);
            static const bool trace = getenv("GGML_SPACEMIT_ROPE_TRACE") != nullptr;
            if (trace && ctx.ith == 0) {
                GGML_LOG_INFO("rope_trace: %s %s M=%zu N=%zu K=%zu head=%lld dims=%zu mode=%d gate=%d\n",
                              fused ? "fused" : "fallback", node.node->name, problem.shape.m, problem.shape.n,
                              problem.shape.k, (long long) rope->ne[0], params.n_dims, mode, int(q_gate));
            }
            if (fused) {
                return true;
            }
            if (!compute_forward(ctx, node.node)) {
                return false;
            }
            ctx.sync();
            spacemit_kernels::rvv::forward_rms_norm_mul_f32(ctx, rms, mul);
            ctx.sync();
            spacemit_kernels::rvv::forward_rope(ctx, rope);
            return true;
        }
        if (node.opcode != SPACEMIT_OP_MUL_MAT_FFN || node.fused.size() != 1) {
            return false;
        }
        ggml_tensor * first  = node.fused[0];
        ggml_tensor * second = node.node;
        static const bool trace = getenv("GGML_SPACEMIT_FFN_TRACE") != nullptr;
        const bool eligible = ggml_spacemit_ffn_f16_eligible(first, second);
        if (eligible) {
            auto exec = make_gemm_context(ctx, ctx.common_tcm_size());
            const quant_gemm_problem<q41_block> problems[] = {
                make_gemm_problem<q41_block>(first, Mode), make_gemm_problem<q41_block>(second, Mode),
            };
            if (gemm::gemm_dispatch_ffn(problems, exec, trace)) {
                return true;
            }
        }
        if (trace && ctx.ith == 0) {
            GGML_LOG_INFO("ffn_trace: fused op fell back to separate (%s)\n",
                          eligible ? "insufficient scratch" : "ineligible");
        }
        if (!compute_forward(ctx, first)) {
            return false;
        }
        ctx.sync();
        return compute_forward(ctx, second);
    }

    size_t fused_workspace_bytes(const spacemit_opnode & node) const override {
        if (node.opcode == SPACEMIT_OP_MUL_MAT_FFN && node.fused.size() == 1) {
            return ggml_spacemit_ffn_f16_workspace(node.fused[0], node.node);
        }
        if (node.opcode == SPACEMIT_OP_GEMM_RMS_NORM_MUL_ROPE) {
            return gemm::gemm_rope_workspace(node.fused.back()->ne[2]);
        }
        return 0;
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

class tensor_traits_q6_compact : public ggml::spacemit::tensor_traits_base {
    static constexpr size_t row_bytes = sizeof(float) + QK_K;

    bool work_size(int, const ggml_tensor * op, size_t & size) const override {
        const auto * x = op->src[1];
        if (!x || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
            return false;
        }
        const size_t stride = (x->ne[0] / QK_K) * (spacemit_kernels::ime2::q6_a16_bytes / 16);
        if (op->op == GGML_OP_MUL_MAT_ID) {
            const size_t routes = ggml_nelements(op->src[2]);
            const size_t experts = op->src[0]->ne[2];
            // The last group adds at most 15 lanes per expert, and never more than its live rows.
            const size_t packed_rows = x->ne[1] == 1 && x->ne[2] == 1 ? 1 : routes + std::min(routes, 15 * experts);
            size = (experts * 2 + 1 + routes) * sizeof(size_t) + packed_rows * stride;
        } else if (op->op == GGML_OP_MUL_MAT) {
            size = ggml_nrows(x) * stride;
        } else {
            return false;
        }
        return true;
    }

    static size_t row_offset(const ggml_tensor * t, size_t row) {
        const size_t i1 = row % t->ne[1];
        row /= t->ne[1];
        return i1 * t->nb[1] + row % t->ne[2] * t->nb[2] + row / t->ne[2] * t->nb[3];
    }

    template<class Compute>
    static void panels(ggml::spacemit::context & ctx, const uint8_t * weights, size_t tiles, size_t bytes,
                       uint8_t * stage, bool single_row, Compute compute) {
        const size_t lane = ctx.ith % 2;
        const bool paired = stage && (lane != 0 || ctx.ith + 1 < ctx.nth);
        GGML_ASSERT(!paired || (global_spine_env_info.init_barrier && ctx.ith / 2 < spine_init_barrier_count));
        auto * barrier = paired ? &global_spine_env_info.init_barrier[ctx.ith / 2] : nullptr;
        auto copy = [&](size_t tile) {
            if (stage && tile < tiles) {
                spacemit_kernels::rvv::memcpy1d(stage, weights + tile * bytes, bytes);
            }
        };
        constexpr size_t min_stream_bytes = 1u << 20;
        if (single_row && stage && ctx.nth % 4 == 0 && tiles / ctx.nth > min_stream_bytes / bytes) {
            const size_t first = ctx.ith / 4 * 4 + ctx.ith % 4 / 2;
            for (size_t base = first; base < tiles; base += ctx.nth) {
                const size_t tile = base + 2 * lane;
                if (!lane) {
                    copy(tile);
                }
                spine_barrier_wait(barrier);
                if (lane) {
                    copy(tile);
                } else {
                    compute(tile, stage);
                }
                spine_barrier_wait(barrier);
                if (lane && tile < tiles) {
                    compute(tile, stage);
                }
            }
            return;
        }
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
                compute(tile, stage ? stage : weights + tile * bytes);
            }
            if (paired && !lane) {
                spine_barrier_wait(barrier);
            }
            copy(tile + ctx.nth);
        }
    }

    // One Q8_K scale per input row and K256. Interleave K16 chunks in IME row order.
    static void quantize(const ggml_tensor * x, const uint8_t * src, uint8_t * dst, size_t width, size_t lane) {
        const auto * values = reinterpret_cast<const float *>(src);
        const auto v = x->nb[0] == sizeof(float) ? __riscv_vle32_v_f32m8(values, QK_K) :
                                                  __riscv_vlse32_v_f32m8(values, x->nb[0], QK_K);
        const auto seed = __riscv_vfmv_s_f_f32m1(0.f, 1);
        const float hi = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(v, seed, QK_K));
        const float lo = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmin_vs_f32m8_f32m1(v, seed, QK_K));
        const float peak = hi > -lo ? hi : lo;
        const float scale = peak != 0.f ? -127.f / peak : 0.f;
        const float d = peak != 0.f ? 1.f / scale : 0.f;
        const auto vi = __riscv_vfncvt_x_f_w_i16m4_rm(__riscv_vfmul_vf_f32m8(v, scale, QK_K), __RISCV_FRM_RNE, QK_K);
        const auto q = __riscv_vnsra_wx_i8m2(vi, 0, QK_K);
        memcpy(dst + lane * sizeof(float), &d, sizeof(float));
        if (width == 1) {
            __riscv_vse8_v_i8m2(reinterpret_cast<int8_t *>(dst + sizeof(float)), q, QK_K);
        } else {
            alignas(128) int8_t qs[QK_K];
            __riscv_vse8_v_i8m2(qs, q, QK_K);
            const size_t header = width == 16 ? 128 : width * sizeof(float);
            for (size_t j = 0; j < QK_K / 16; ++j) {
                memcpy(dst + header + (j * width + lane) * 16, qs + j * 16, 16);
            }
        }
    }

    // A logical K view starts at a Q6_K block within each N32 panel.
    // Its physical panel stride is still the full K of the owning tensor.
    static const uint8_t * panel_base(const ggml_tensor * w) {
        const auto * root = w->view_src ? w->view_src : w;
        return static_cast<const uint8_t *>(root->data) + w->view_offs / sizeof(block_q6_K) * q6_compact_layout::tile_bytes;
    }

    static size_t panel_stride(const ggml_tensor * w) {
        const auto * root = w->view_src ? w->view_src : w;
        return root->ne[0] / QK_K * q6_compact_layout::tile_bytes;
    }

    static bool prefill(ggml::spacemit::context & ctx, ggml_tensor * out) {
        using namespace spacemit_kernels::ime2;
        const auto * x = out->src[1];
        const size_t k = x->ne[0];
        const size_t blocks = k / QK_K;
        const size_t n = out->ne[0];
        const size_t tiles = (n + 31) / 32;
        const size_t rows = ggml_nrows(x);
        auto * b = static_cast<uint8_t *>(ctx.shared.data);
        const size_t pad = -reinterpret_cast<uintptr_t>(b) & 127;
        if (rows < 16 || rows % 16 || !ggml_is_contiguous(x) || !ggml_is_contiguous(out) ||
            !b || pad + 2 * blocks * q6_b16_bytes > ctx.shared.size) {
            return false;
        }
        b += pad;
        auto * a = static_cast<uint8_t *>(ctx.workspace);
        for (size_t task = ctx.ith; task < rows / 16 * blocks; task += ctx.nth) {
            for (size_t lane = 0; lane < 16; ++lane) {
                const size_t r = task / blocks * 16 + lane;
                const auto * src = static_cast<const uint8_t *>(x->data) + (r * k + task % blocks * QK_K) * sizeof(float);
                quantize(x, src, a + task * q6_a16_bytes, 16, lane);
            }
        }
        ctx.sync();
        for (size_t t = ctx.ith; t < tiles; t += ctx.nth) {
            const auto * w = panel_base(out->src[0]) + t * panel_stride(out->src[0]);
            pack_q6k_to_i8x2_k256(w, b, blocks);
            for (size_t g = 0; g < rows / 16; ++g) {
                for (size_t j = 0; j < 2 && t * 32 + j * 16 < n; ++j) {
                    const size_t col = t * 32 + j * 16;
                    gemm_i8i6k_m16_k256(a + g * blocks * q6_a16_bytes, b + j * q6_b16_bytes,
                                        static_cast<float *>(out->data) + g * 16 * n + col, blocks, n,
                                        std::min<size_t>(16, n - col));
                }
            }
        }
        return true;
    }

    static void experts(ggml::spacemit::context & ctx, ggml_tensor * out) {
        using namespace spacemit_kernels::ime2;
        const auto * w = out->src[0];
        const auto * x = out->src[1];
        const auto * ids = out->src[2];
        const size_t used = ids->ne[0];
        const size_t routes = ggml_nelements(ids);
        const size_t count = w->ne[2];
        const size_t blocks = x->ne[0] / QK_K;
        const size_t n = out->ne[0];
        const size_t tiles = (n + 31) / 32;
        const size_t weight_stride = (w->view_src ? w->view_src : w)->ne[1];
        const size_t expert_stride = ((weight_stride + 31) / 32) * panel_stride(w);
        auto * starts = static_cast<size_t *>(ctx.workspace);
        auto * cursor = starts + count + 1;
        auto * order = cursor + count;
        auto * a = reinterpret_cast<uint8_t *>(order + routes);
        auto dst = [&](size_t i) {
            return reinterpret_cast<float *>(static_cast<uint8_t *>(out->data) + row_offset(out, i));
        };
        auto expert_id = [&](size_t i) {
            return *reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(ids->data) +
                                                     (i / used) * ids->nb[1] + (i % used) * ids->nb[0]);
        };

        auto * scratch = static_cast<uint8_t *>(ctx.shared.data);
        const size_t pad = -reinterpret_cast<uintptr_t>(scratch) & 127;
        const size_t space = scratch && ctx.shared.size > pad ? ctx.shared.size - pad : 0;
        const size_t expanded = 2 * blocks * q6_b16_bytes;
        const size_t stride = blocks * (q6_a16_bytes / 16);
        const bool broadcast = x->ne[1] == 1 && x->ne[2] == 1;
        const auto width_for = [&](size_t rows) -> size_t {
            if (broadcast || rows <= 1) {
                return 1;
            }
            return rows >= 16 && expanded <= space ? 16 : 4;
        };

        if (ctx.ith == 0) {
            std::fill_n(starts, count + 1, 0);
            for (size_t i = 0; i < routes; ++i) {
                const int32_t id = expert_id(i);
                if (id == -1) {
                    memset(dst(i), 0, n * sizeof(float));
                } else {
                    GGML_ASSERT(id >= 0 && size_t(id) < count);
                    ++starts[id + 1];
                }
            }
            for (size_t e = 0; e < count; ++e) {
                cursor[e] = starts[e];
                starts[e + 1] += starts[e];
            }
            for (size_t i = 0; i < routes; ++i) {
                const int32_t id = expert_id(i);
                if (id >= 0) {
                    order[cursor[id]++] = i;
                }
            }
            size_t next = 0;
            for (size_t e = 0; e < count; ++e) {
                cursor[e] = next;
                const size_t rows = starts[e + 1] - starts[e];
                next += GGML_PAD(rows, width_for(rows));
            }
        }
        ctx.sync();

        const auto * src = static_cast<const uint8_t *>(x->data);
        if (broadcast) {
            for (size_t k = ctx.ith; k < blocks; k += ctx.nth) {
                quantize(x, src + k * QK_K * x->nb[0], a + k * row_bytes, 1, 0);
            }
        } else {
            size_t task = ctx.ith;
            for (size_t e = 0; e < count; ++e) {
                const size_t rows = starts[e + 1] - starts[e];
                const size_t width = width_for(rows);
                const size_t bytes = width == 16 ? q6_a16_bytes : width * row_bytes;
                for (size_t r = 0; r < rows; r += width) {
                    auto * aq = a + (cursor[e] + r) * stride;
                    for (; task < blocks; task += ctx.nth) {
                        const size_t valid = std::min(width, rows - r);
                        if (valid < width) {
                            memset(aq + task * bytes, 0, bytes);
                        }
                        for (size_t lane = 0; lane < valid; ++lane) {
                            const size_t i = order[starts[e] + r + lane];
                            const size_t offset = (i / used) * x->nb[2] + (i % used % x->ne[1]) * x->nb[1];
                            quantize(x, src + offset + task * QK_K * x->nb[0], aq + task * bytes, width, lane);
                        }
                    }
                    task -= blocks;
                }
            }
        }
        ctx.sync();

        size_t tile = ctx.ith;
        for (size_t e = 0; e < count; ++e) {
            const size_t rows = starts[e + 1] - starts[e];
            if (rows == 0) {
                continue;
            }
            const size_t width = width_for(rows);
            const size_t reserve = width == 16 ? expanded : 0;
            const size_t packed = GGML_PAD(rows, width) * stride;
            const auto * activations = broadcast ? a : a + cursor[e] * stride;
            if (width > 1 && tile + ctx.nth < tiles && reserve + packed <= space) {
                spacemit_kernels::rvv::memcpy1d(scratch + pad + reserve, activations, packed);
                activations = scratch + pad + reserve;
            }
            const auto * weights = panel_base(w) + e * expert_stride;
            for (; tile < tiles; tile += ctx.nth) {
                const size_t col = 32 * tile;
                const size_t cols = std::min<size_t>(32, n - col);
                const auto * b = weights + tile * panel_stride(w);
                if (broadcast) {
                    float * first = dst(order[starts[e]]) + col;
                    gemm_i8i6k_m1_k256(a, b, first, blocks, cols);
                    for (size_t r = starts[e] + 1; r < starts[e + 1]; ++r) {
                        memcpy(dst(order[r]) + col, first, cols * sizeof(float));
                    }
                    continue;
                }
                if (width == 1) {
                    gemm_i8i6k_m1_k256(activations, b, dst(order[starts[e]]) + col, blocks, cols);
                    continue;
                }
                if (width == 16) {
                    pack_q6k_to_i8x2_k256(b, scratch + pad, blocks);
                }
                for (size_t r = 0; r < rows; r += width) {
                    const auto * aq = activations + r * stride;
                    alignas(128) float tmp[16][32];
                    if (width == 16) {
                        for (size_t j = 0; j * 16 < cols; ++j) {
                            gemm_i8i6k_m16_k256(aq, scratch + pad + j * q6_b16_bytes, tmp[0] + j * 16, blocks, 32,
                                                std::min<size_t>(16, cols - j * 16));
                        }
                    } else {
                        gemm_i8i6k_m4_k256(aq, b, tmp[0], blocks, 32, cols);
                    }
                    for (size_t lane = 0; lane < std::min(width, rows - r); ++lane) {
                        memcpy(dst(order[starts[e] + r + lane]) + col, tmp[lane], cols * sizeof(float));
                    }
                }
            }
            tile -= tiles;
        }
    }

    bool compute_forward(ggml::spacemit::context & ctx, ggml_tensor * out) const override {
        size_t workspace_size;
        if (!work_size(ctx.nth, out, workspace_size)) {
            return false;
        }
        GGML_ASSERT(ctx.workspace_size >= workspace_size && out->nb[0] == sizeof(float));
        if (out->op == GGML_OP_MUL_MAT_ID) {
            experts(ctx, out);
            return true;
        }
        if (prefill(ctx, out)) {
            return true;
        }
        const auto * x = out->src[1];
        const auto * src = static_cast<const uint8_t *>(x->data);
        const auto * weights = panel_base(out->src[0]);
        const size_t rows = ggml_nrows(x);
        const size_t k = x->ne[0];
        const size_t n = out->ne[0];
        const size_t tiles = (n + 31) / 32;
        const size_t blocks = k / QK_K;
        const size_t panel = panel_stride(out->src[0]);
        const size_t groups = ggml_is_contiguous(out) ? rows / 4 : 0;
        const size_t tail = rows - 4 * groups;
        const size_t stride = blocks * row_bytes;
        const size_t a_bytes = rows * stride;
        auto * a = static_cast<uint8_t *>(ctx.workspace);
        for (size_t task = ctx.ith; task < (groups + tail) * blocks; task += ctx.nth) {
            const size_t g = task / blocks;
            const size_t width = g < groups ? 4 : 1;
            const size_t first = g < groups ? g * 4 : groups * 4 + g - groups;
            for (size_t r = 0; r < width; ++r) {
                const auto * values = src + row_offset(x, first + r) + (task % blocks) * QK_K * x->nb[0];
                quantize(x, values, a + first * stride + task % blocks * width * row_bytes, width, r);
            }
        }
        ctx.sync();

        auto * stage = static_cast<uint8_t *>(ctx.shared.data);
        const size_t pad = -reinterpret_cast<uintptr_t>(stage) & 127;
        if (!stage || pad + panel > ctx.shared.size) {
            stage = nullptr;
        } else {
            stage += pad;
            const size_t aligned_a = GGML_PAD(a_bytes, 128);
            if (pad + aligned_a + panel <= ctx.shared.size) {
                spacemit_kernels::rvv::memcpy1d(stage, a, a_bytes);
                a = stage;
                stage += aligned_a;
            }
        }

        auto compute = [&](size_t tile, const uint8_t * b, size_t begin, size_t limit) {
            const size_t col = 32 * tile;
            const size_t cols = std::min<size_t>(32, n - col);
            for (size_t g = begin; g < limit; ++g) {
                if (g < groups) {
                    float * dst = static_cast<float *>(out->data) + g * 4 * n + col;
                    spacemit_kernels::ime2::gemm_i8i6k_m4_k256(a + g * 4 * stride, b, dst, k / QK_K, n, cols);
                } else {
                    const size_t row = g - groups;
                    float * dst = reinterpret_cast<float *>(static_cast<uint8_t *>(out->data) +
                                                            row_offset(out, 4 * groups + row)) + col;
                    const auto * aq = a + (groups * 4 + row) * stride;
                    spacemit_kernels::ime2::gemm_i8i6k_m1_k256(aq, b, dst, k / QK_K, cols);
                }
            }
        };
        if (tiles <= 4 * ctx.nth || panel != blocks * q6_compact_layout::tile_bytes) {
            for (size_t task = ctx.ith; task < tiles * (groups + tail); task += ctx.nth) {
                const size_t tile = task % tiles;
                compute(tile, weights + tile * panel, task / tiles, task / tiles + 1);
            }
        } else {
            panels(ctx, weights, tiles, panel, stage, rows == 1, [&](size_t tile, const uint8_t * b) {
                compute(tile, b, 0, groups + tail);
            });
        }
        return true;
    }

    int repack(ggml_tensor * t, const void * data, size_t size) const override {
        return repack_q6_compact(t, data, size);
    }

    void unpack(const ggml_tensor * t, void * data, size_t size) const override {
        unpack_q6_compact(t, data, size);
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

#if defined(RISCV64_SPACEMIT_IME2)
template <q41_zero_point_mode Mode>
static const auto & q41_traits() {
    return traits_instance<tensor_traits_q41<Mode>>();
}
#endif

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
static bool q6_compatible_view(const ggml_tensor * t, const ggml_tensor * root) {
    return t->type == root->type && ggml_are_same_stride(t, root) &&
           t->ne[1] <= root->ne[1] && t->ne[2] == root->ne[2] && t->ne[3] == root->ne[3] &&
           t->view_offs % sizeof(block_q6_K) == 0 && t->ne[0] % QK_K == 0 &&
           t->view_offs + ggml_row_size(t->type, t->ne[0]) <= root->nb[1];
}

static bool q8_0_ime2_alias_view(const ggml_tensor * t, const ggml_tensor * root) {
    return t->type == GGML_TYPE_Q8_0 && root->type == GGML_TYPE_Q8_0 &&
           ggml_are_same_shape(t, root) && ggml_are_same_stride(t, root);
}

static const ggml::spacemit::tensor_traits_base * q8_0_ime2_alias_view_traits(const ggml_tensor * cur) {
    if (!cur || !cur->view_src || cur->type != GGML_TYPE_Q8_0) {
        return nullptr;
    }
    const ggml_tensor * root = cur;
    while (root->view_src) {
        if (root->view_offs != 0) {
            return nullptr;
        }
        root = root->view_src;
    }
    if (!q8_0_ime2_alias_view(cur, root)) {
        return nullptr;
    }
    const auto * packed =
        &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q8_0_ime2>();
    if (root->extra) {
        return root->extra == packed ? packed : nullptr;
    }
    return ggml_spacemit_get_optimal_repack_type(root) == packed ? packed : nullptr;
}
#endif

const ggml_tensor * ggml_spacemit_q6_compact_root(const ggml_tensor * t) {
#if defined(RISCV64_SPACEMIT_IME2)
    const auto * root = t->view_src ? t->view_src : t;
    if (root->type == GGML_TYPE_Q6_K && root->extra ==
            &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q6_compact>()) {
        return root;
    }
#else
    GGML_UNUSED(t);
#endif
    return nullptr;
}

const ggml_tensor * ggml_spacemit_q8_0_ime2_root(const ggml_tensor * t) {
#if defined(RISCV64_SPACEMIT_IME2)
    if (!t) {
        return nullptr;
    }
    const auto * root = t;
    while (root->view_src) {
        root = root->view_src;
    }
    if (root->type == GGML_TYPE_Q8_0 && root->extra ==
            &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q8_0_ime2>()) {
        return root;
    }
#else
    GGML_UNUSED(t);
#endif
    return nullptr;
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
    if (cur->view_src && cur->type == GGML_TYPE_Q6_K) {
        return q6_compatible_view(cur, cur->view_src) ? ggml_spacemit_get_optimal_repack_type(cur->view_src) : nullptr;
    }
    if (cur->view_src && cur->type == GGML_TYPE_Q8_0) {
        return q8_0_ime2_alias_view_traits(cur);
    }
#endif
#if defined(RISCV64_SPACEMIT_IME2)
    using ggml::cpu::riscv64_spacemit::q41_traits;
    using spacemit_kernels::q41_zero_point_mode;
#endif
    using ggml::cpu::riscv64_spacemit::i8_traits;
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
                if (ggml::cpu::riscv64_spacemit::use_q41_layout(cur)) {
                    return &q41_traits<q41_zero_point_mode::fixed_8>();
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
                if (ggml::cpu::riscv64_spacemit::use_q41_layout(cur)) {
                    return &q41_traits<q41_zero_point_mode::per_row>();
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
                if (ggml::cpu::riscv64_spacemit::use_q41_layout(cur)) {
                    return &q41_traits<q41_zero_point_mode::per_row>();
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
#if defined(RISCV64_SPACEMIT_IME2)
            if (ggml::cpu::riscv64_spacemit::global_spine_env_info.use_ime2 && !cur->view_src &&
                cur->op == GGML_OP_NONE && ggml_is_contiguous(cur) && cur->ne[0] % QK_K == 0 && cur->ne[3] == 1) {
                return &traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q6_compact>();
            }
#endif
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
            if (ggml::cpu::riscv64_spacemit::use_q41_layout(tensor)) {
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
            if (ggml_spacemit_get_optimal_repack_type(tensor)) {
                // Each expert starts on a fresh panel, including when N is not divisible by 32.
                nbytes = tensor->ne[2] * ((tensor->ne[1] + 31) / 32) * (tensor->ne[0] / QK_K) *
                         ggml::cpu::riscv64_spacemit::q6_compact_layout::tile_bytes;
                break;
            }
#endif
            return ggml_nbytes(tensor);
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
            nbytes = ggml::cpu::riscv64_spacemit::use_q41_layout(tensor)
                         ? remap_block_nbytes(sizeof(block_q4_0), sizeof(ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>) / 32, 32)
                         : add_strided_nbytes(row_nbytes, 1, 1);
            break;
        case GGML_TYPE_Q4_1:
            nbytes = ggml::cpu::riscv64_spacemit::use_q41_layout(tensor)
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

#if defined(RISCV64_SPACEMIT_IME2)
    if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && op->src[0] &&
        op->src[0]->type == GGML_TYPE_Q6_K && op->src[0]->view_src &&
        !q6_compatible_view(op->src[0], op->src[0]->view_src) &&
        ggml_spacemit_get_optimal_repack_type(op->src[0]->view_src)) {
        return nullptr;
    }
#endif
#if defined(RISCV64_SPACEMIT_IME2)
    // Views use logical byte offsets; only complete zero-offset Q8_0 aliases share the packed IME2 layout.
    if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) &&
        op->src[0] && op->src[0]->view_src) {
        const ggml_tensor * base = op->src[0]->view_src;
        while (base->view_src) {
            base = base->view_src;
        }
        const auto * q8_packed =
            &ggml::cpu::riscv64_spacemit::traits_instance<ggml::cpu::riscv64_spacemit::tensor_traits_q8_0_ime2>();
        if (base->type == GGML_TYPE_Q8_0 &&
            (base->extra == q8_packed ||
             (!base->extra && ggml_spacemit_get_optimal_repack_type(base) == q8_packed)) &&
            !q8_0_ime2_alias_view_traits(op->src[0])) {
            return nullptr;
        }
    }
#endif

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
                (ggml_n_dims(op->src[0]) == 2 || ((op->src[0]->type == GGML_TYPE_F32 ||
                                                  op->src[0]->type == GGML_TYPE_Q6_K) && ggml_is_matrix(op->src[0]))) &&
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
            if (op->src[0] && op->src[1] && (ggml_n_dims(op->src[0]) == 3 ||
                (op->src[0]->type == GGML_TYPE_Q6_K && ggml_is_matrix(op->src[0]))) &&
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
                if (spacemit_cont_transpose_supported(op)) {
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
            if (op->src[0] && (op->src[0]->type == GGML_TYPE_Q8_0 || op->src[0]->type == GGML_TYPE_Q6_K) &&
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

#if defined(RISCV64_SPACEMIT_IME2)

bool ggml_spacemit_w8a8_rope_eligible(const ggml_tensor * mm, const ggml_tensor * rms,
                                      const ggml_tensor * mul, const ggml_tensor * rope) {
    using namespace ggml::cpu::riscv64_spacemit;
    if (!mm || !rms || !mul || !rope || !mm->src[0] || !mm->src[1] || !rms->src[0] ||
        !mul->src[0] || !mul->src[1] || !rope->src[0] || !rope->src[1]) {
        return false;
    }
    const auto * w = mm->src[0];
    const auto * a = mm->src[1];
    const auto * expected = &q41_traits<q41_zero_point_mode::fixed_8>();
    if (!gemm::w8a8_prefill_enabled() || mm->src[2] || w->type != GGML_TYPE_Q4_0 || w->view_src ||
        w->extra != expected || ggml_spacemit_get_tensor_traits(mm) != expected || !ggml_is_contiguous(w) ||
        !ggml_is_matrix(w) || w->ne[1] != mm->ne[0] || a->ne[1] != mm->ne[1] ||
        a->type != GGML_TYPE_F32 || !ggml_is_matrix(a) || a->nb[0] != sizeof(float) || a->ne[0] % 64 || a->ne[0] != w->ne[0] ||
        mm->type != GGML_TYPE_F32 || !ggml_is_matrix(mm) || !ggml_is_contiguous(mm) || mm->ne[0] < 128 ||
        mm->ne[1] < 16 || mm->ne[1] % 16) {
        return false;
    }
    const auto * x = rms->src[0];
    const bool q_gate = x->op == GGML_OP_VIEW;
    const int mode = ggml_get_op_params_i32(rope, 2);
    const bool imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const int64_t width = imrope ? 256 : 128;
    const int64_t pitch = q_gate ? 2 * width : width;
    if (x->ne[0] != width || x->ne[3] != 1 || mm->ne[0] % pitch ||
        (x != mm && (x->ne[1] != mm->ne[0] / pitch || x->ne[2] != mm->ne[1])) ||
        (imrope && x == mm) || (!q_gate && !ggml_is_contiguous(x)) ||
        (q_gate && (!imrope || !mm->data || !rope->data || x->nb[1] != pitch * sizeof(float) || x->nb[2] != mm->nb[1]))) {
        return false;
    }
    const size_t heads = size_t(mm->ne[0] / pitch);
    const size_t mt = size_t(mm->ne[1] / 16);
    constexpr size_t min_parallel_tiles = 8;
    if (mt < (min_parallel_tiles + heads - 1) / heads) {
        return false;
    }
    const auto * weight = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const auto * pos = rope->src[1];
    const auto * freq = rope->src[2];
    const int dims = ggml_get_op_params_i32(rope, 1);
    const bool standard = mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX;
    const bool supported = imrope ? dims == 64 : standard && dims > 0 && dims <= 128 && dims % 2 == 0;
    return supported && rms->type == GGML_TYPE_F32 && ggml_are_same_shape(x, rms) &&
           ggml_is_vector(weight) && ggml_is_contiguous(weight) &&
           ggml_is_contiguous(mul) && rope->type == GGML_TYPE_F32 && ggml_is_contiguous(rope) && ggml_are_same_shape(rope, mul) &&
           pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos) && ggml_nelements(pos) >= (imrope ? 4 : 1) * rope->ne[2] &&
           ggml_get_op_params_f32(rope, 7) == 0 && ggml_get_op_params_i32(rope, 15) == 0 &&
           (!freq || (freq->type == GGML_TYPE_F32 && ggml_is_contiguous(freq) && ggml_nelements(freq) >= dims / 2));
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
    if (!use_q41_layout(w0) || !use_q41_layout(w1)) {
        FFN_REJECT("use_q41_layout");
    }
    const auto * expected = &q41_traits<q41_zero_point_mode::fixed_8>();
    if (w0->extra != static_cast<const void *>(expected) || w1->extra != static_cast<const void *>(expected)) {
        FFN_REJECT("weight traits not q41 fixed_8");
    }
    if (ggml_spacemit_get_tensor_traits(first) != expected || ggml_spacemit_get_tensor_traits(second) != expected) {
        FFN_REJECT("mul_mat traits not q41 fixed_8");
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

size_t ggml_spacemit_ffn_f16_workspace(const ggml_tensor * first, const ggml_tensor * second) {
    using namespace ggml::cpu::riscv64_spacemit;
    return ggml_spacemit_ffn_f16_eligible(first, second) ? gemm::gemm_f16_ffn_workspace(gemm_shape_of(first)) : 0;
}
#else
bool ggml_spacemit_ffn_f16_eligible(const ggml_tensor *, const ggml_tensor *) {
    return false;
}

size_t ggml_spacemit_ffn_f16_workspace(const ggml_tensor *, const ggml_tensor *) {
    return 0;
}
#endif  // RISCV64_SPACEMIT_IME2
