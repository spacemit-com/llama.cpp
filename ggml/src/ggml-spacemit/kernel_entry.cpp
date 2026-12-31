#define GGML_COMMON_DECL_CPP
#include "kernel_entry.h"

#if defined(RISCV64_SPACEMIT_IME2)
#include "ggml-impl.h"
#include "repack.h"
#include "rvv_kernels.h"
#include "spe_kernels.h"
#include <riscv_vector.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <new>

namespace spacemit_kernels::kernel_entry::gemm {

namespace {

template <typename Block, typename Output = row_major_view<float>, typename E = epilogue_none>
using quant_problem = gemm_problem<row_major_view<const float>, Block, Output, E>;

using dense_problem = gemm_problem<row_major_view<const _Float16>, _Float16, row_major_view<float>>;

using f32_input  = gemm_input<row_major_view<const float>>;
using f32_output = gemm_output<row_major_view<float>>;

struct epilogue_params {
    bool                                            silu = false;
    const gemm_input<row_major_view<const float>> * up   = nullptr;
    const epilogue_rmsnorm *                        norm = nullptr;
};

constexpr size_t m_tile = 16;
constexpr size_t n_tile = 32;
constexpr size_t pack_align = 64;

constexpr size_t q41_k = gemm_traits<q41_block>::block_k;
constexpr size_t max_paired_workers = 16;
constexpr size_t split_k_min = 2048;
constexpr size_t split_n_m_max = 256;
constexpr size_t workspace_align = 128;
constexpr size_t hp_k = 64;
constexpr size_t partial_tile_bytes = m_tile * n_tile * sizeof(_Float16);

template <typename View>
inline constexpr bool native_output_v = std::is_same_v<View, row_major_view<float>>;

namespace spe = mlir::speir;
using a_panel = spe::ConstAlignedPackedPtr<_Float16, spe::Tile2D<16, 8>, 64, spe::RowMajor>;
using b_panel = spe::ConstAlignedPackedPtr<_Float16, spe::Tile2D<32, 8>, 64, spe::RowMajor>;
using c_layout = spe::TileLayout<spe::R<2>, spe::C<4>, spe::R<8>, spe::C<8>>;
using c_panel = spe::AlignedPackedPtr<_Float16, c_layout, 64, spe::RowMajor>;
using c_slice = spe::ConstAlignedPackedPtr<_Float16, c_layout, 64, spe::RowMajor>;
using strides = std::array<int64_t, 2>;

constexpr int64_t a_bytes = a_panel::tile_elems * sizeof(_Float16);
constexpr int64_t b_bytes = b_panel::tile_elems * sizeof(_Float16);
constexpr int64_t c_bytes = c_panel::tile_elems * sizeof(_Float16);

static_assert(c_layout::tile_r == m_tile && c_layout::tile_c == n_tile);
static_assert(c_bytes == partial_tile_bytes);

template <typename Block>
const Block * weight_panel(const gemm_weight<Block> & weight, size_t nt, size_t k) {
    static_assert(gemm_traits<Block>::block_n == n_tile, "Weight panel width must match the IME output tile");
    return weight.data + nt * (k / gemm_traits<Block>::block_k);
}

inline size_t scratch_bytes(size_t count, size_t stride, size_t overhead) {
    return stride && count <= (SIZE_MAX - overhead) / stride ? count * stride + overhead : 0;
}

template <typename View>
size_t span_bytes(View view, size_t stride, size_t rows, size_t cols) {
    if (!rows || !cols) {
        return 0;
    }
    const size_t tiles = (cols - 1) / View::tile_c + 1;
    if (tiles > SIZE_MAX / View::tile_bytes) {
        return 0;
    }
    const size_t width = tiles * View::tile_bytes;
    const size_t last = (rows - 1) / View::tile_r;
    if (!view.data() || !View::is_aligned(view.data()) || stride < width || stride % View::tile_bytes ||
        last > (SIZE_MAX - width) / stride) {
        return 0;
    }
    return last * stride + width;
}

inline bool overlaps(const void * a, size_t na, const void * b, size_t nb) {
    if (!a || !b || !na || !nb) {
        return false;
    }
    const auto x = uintptr_t(a);
    const auto y = uintptr_t(b);
    return x <= y ? y - x < na : x - y < nb;
}

inline bool valid_span(const void * data, size_t bytes) {
    return !bytes || (data && bytes <= UINTPTR_MAX - uintptr_t(data));
}

inline bool outside_scratch(const gemm_context & ctx, const void * data, size_t bytes) {
    return valid_span(data, bytes) && !overlaps(ctx.workspace.data.data(), ctx.workspace.size, data, bytes) &&
           !overlaps(ctx.tcm.data.data(), ctx.tcm.size, data, bytes);
}

inline bool validate_scratch(const gemm_context & ctx) {
    const auto & ws = ctx.workspace;
    const auto & tcm = ctx.tcm;
    return valid_span(ws.data.data(), ws.size) && valid_span(tcm.data.data(), tcm.size) &&
           !overlaps(ws.data.data(), ws.size, tcm.data.data(), tcm.size);
}

inline bool validate_shape(gemm_shape shape, const gemm_context & ctx) {
    return ctx.nth && ctx.ith < ctx.nth && shape.k && shape.m <= INT32_MAX && shape.n <= INT32_MAX && shape.k <= INT32_MAX;
}

template <typename Input, typename Output>
size_t checked_output_span(gemm_shape shape, const gemm_input<Input> & input,
                           const gemm_output<Output> & output, const gemm_context & ctx) {
    const size_t src_bytes = span_bytes(input.data, input.stride_bytes, shape.m, shape.k);
    const size_t dst_bytes = span_bytes(output.data, output.stride_bytes, shape.m, shape.n);
    if (!src_bytes || !dst_bytes || output.stride_bytes > INT64_MAX / m_tile ||
        overlaps(input.data.data(), src_bytes, output.data.data(), dst_bytes) ||
        !outside_scratch(ctx, input.data.data(), src_bytes) || !outside_scratch(ctx, output.data.data(), dst_bytes)) {
        return 0;
    }
    return dst_bytes;
}

template <typename Block>
size_t quant_weight_span(const gemm_weight<Block> & weight, gemm_shape shape) {
    constexpr size_t block_k = gemm_traits<Block>::block_k;
    constexpr size_t block_n = gemm_traits<Block>::block_n;
    if (!weight.data || uintptr_t(weight.data) % alignof(Block) || shape.k % block_k) {
        return 0;
    }
    const size_t row_bytes = shape.k / block_k * sizeof(Block);
    const size_t panels = (shape.n - 1) / block_n + 1;
    return panels <= SIZE_MAX / row_bytes ? panels * row_bytes : 0;
}

template <typename Block, typename View>
bool validate_weight(const quant_problem<Block, View> & problem, const gemm_context & ctx, size_t dst_bytes) {
    if constexpr (std::is_same_v<Block, q41_block>) {
        const auto mode = problem.weight.mode;
        if (mode != q41_zero_point_mode::fixed_8 && mode != q41_zero_point_mode::per_row) {
            return false;
        }
    }
    const size_t bytes = quant_weight_span(problem.weight, problem.shape);
    return bytes && outside_scratch(ctx, problem.weight.data, bytes) &&
           !overlaps(problem.weight.data, bytes, problem.output.data.data(), dst_bytes);
}

size_t image_span(const gemm_im2col_3x3 & col, gemm_shape shape) {
    if (!col.image.data() || col.channels <= 0 || size_t(col.channels) != shape.k / 9 || shape.k % 9 ||
        col.width <= 0 || col.height <= 0 || col.width > INT32_MAX || col.height > INT32_MAX ||
        col.out_width <= 0 || col.out_height <= 0 || col.out_width > (col.width + 1) / 2 || col.out_height > (col.height + 1) / 2) {
        return 0;
    }
    const size_t plane = span_bytes(col.image, col.row_bytes, col.height, col.width);
    if (!plane || col.channel_bytes < plane || col.channel_bytes % sizeof(float)) {
        return 0;
    }
    const size_t batch = scratch_bytes(col.channels - 1, col.channel_bytes, plane);
    const size_t last = (shape.n - 1) / (size_t(col.out_width) * col.out_height);
    if (!batch || (last && (col.batch_bytes < batch || col.batch_bytes % sizeof(float)))) {
        return 0;
    }
    return last ? scratch_bytes(last, col.batch_bytes, batch) : batch;
}

bool validate_weight(const dense_problem & problem, const gemm_context & ctx, size_t dst_bytes) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    if (shape.k != 9 && shape.k % 8) {
        return false;
    }
    const auto * col = weight.col;
    const size_t bytes = col ? image_span(*col, shape) :
        span_bytes(row_major_view<const _Float16>(weight.data), weight.stride_bytes, shape.n, shape.k);
    const auto * data = col ? static_cast<const void *>(col->image.data()) : weight.data;
    return bytes && outside_scratch(ctx, data, bytes) && !overlaps(data, bytes, output.data.data(), dst_bytes);
}

bool validate_epilogue(epilogue_params params, gemm_shape shape, const gemm_context & ctx, const void * dst, size_t dst_bytes) {
    if (params.norm) {
        const auto * weight = params.norm->weight;
        if (!weight) {
            return params.norm->eps > 0;
        }
        const size_t bytes = shape.n * sizeof(float);
        return params.norm->eps > 0 && uintptr_t(weight) % alignof(float) == 0 &&
               outside_scratch(ctx, weight, bytes) && !overlaps(weight, bytes, dst, dst_bytes);
    }
    if (params.up) {
        const size_t bytes = span_bytes(params.up->data, params.up->stride_bytes, shape.m, shape.n);
        return bytes && outside_scratch(ctx, params.up->data.data(), bytes) &&
               !overlaps(params.up->data.data(), bytes, dst, dst_bytes);
    }
    return true;
}

template <typename A, typename B, typename C>
bool validate_operands(const gemm_problem<A, B, C> & problem, const gemm_context & ctx, epilogue_params params) {
    if constexpr (gemm_traits<B>::supported) {
        if (!ctx.tcm.size) {
            return false;
        }
    }
    const auto & dst = problem.output;
    const size_t bytes = checked_output_span(problem.shape, problem.input, dst, ctx);
    return bytes && validate_weight(problem, ctx, bytes) &&
           validate_epilogue(params, problem.shape, ctx, dst.data.data(), bytes);
}

bool validate_ffn(const quant_problem<q41_block> (&problems)[2], const gemm_context & ctx) {
    const auto & [first, second] = problems;
    const auto & input = first.input;
    const auto & other = second.input;
    const auto [m, n, k] = first.shape;
    const auto & shape = second.shape;
    const auto mode = first.weight.mode;
    if (mode != q41_zero_point_mode::fixed_8 || second.weight.mode != mode || !input.is_2d || !other.is_2d ||
        input.data.data() != other.data.data() || input.stride_bytes != other.stride_bytes ||
        m != shape.m || n != shape.n || k != shape.k || !m || !n || n % n_tile || k % q41_k ||
        !validate_shape(shape, ctx) || !ctx.tcm.data.data() || !a_panel::is_aligned(ctx.tcm.data.data())) {
        return false;
    }
    const size_t c0 = checked_output_span(shape, input, first.output, ctx);
    const size_t c1 = checked_output_span(shape, input, second.output, ctx);
    const size_t w0 = quant_weight_span(first.weight, shape);
    const size_t w1 = quant_weight_span(second.weight, shape);
    const auto * dst0 = first.output.data.data();
    const auto * dst1 = second.output.data.data();
    if (!c0 || !c1 || !w0 || !w1 || !outside_scratch(ctx, first.weight.data, w0) ||
        !outside_scratch(ctx, second.weight.data, w1) || overlaps(dst0, c0, dst1, c1) ||
        overlaps(dst0, c0, first.weight.data, w0) || overlaps(dst0, c0, second.weight.data, w1) ||
        overlaps(dst1, c1, first.weight.data, w0) || overlaps(dst1, c1, second.weight.data, w1)) {
        return false;
    }
    return true;
}

inline int8_t * aligned_workspace(gemm_buffer workspace, size_t count, size_t stride, size_t alignment = workspace_align) {
    auto * base = workspace.data.data();
    const size_t bytes = scratch_bytes(count, stride, alignment - 1);
    if (!base || !count || !bytes || bytes > workspace.size) {
        return nullptr;
    }
    return base + (-uintptr_t(base) & (alignment - 1));
}

inline size_t partials_bytes(size_t mt, size_t nt, size_t slices, size_t table_bytes = 0) {
    if (!mt || !nt || mt > SIZE_MAX / nt / partial_tile_bytes) {
        return 0;
    }
    return scratch_bytes(slices, mt * nt * partial_tile_bytes, pack_align + table_bytes);
}

struct small_m_plan {
    static constexpr size_t block_bytes = q8_blk_size(q41_k, true);
    size_t blocks;
    size_t row_bytes;
    size_t packed_offset;
    size_t workspace_bytes;
    bool expand;
    bool copy;
    size_t copy_offset;
};

inline small_m_plan plan_small_m(gemm_shape shape, bool is_2d, bool fixed, size_t tcm_size) {
    const size_t blocks = div_round_up(shape.k, q41_k);
    const size_t row_bytes = blocks * small_m_plan::block_bytes;
    if (shape.m > 1 && detail::use_small_m(shape, is_2d)) {
        const size_t packed_offset = GGML_PAD(shape.m * row_bytes, pack_align);
        return { blocks, row_bytes, packed_offset, packed_offset + 4 * row_bytes, false, false, 0 };
    }
    const bool expand = shape.k <= 2048 && shape.n >= 1024 && blocks <= tcm_size / 512;
    const size_t offset = expand ? GGML_PAD(blocks * 512, workspace_align) : 0;
    const bool copy = (!expand || !fixed) && shape.k >= 256 && shape.n >= 256 &&
                      offset <= tcm_size && row_bytes <= tcm_size - offset;
    return { blocks, row_bytes, 0, row_bytes, expand, copy, offset };
}

struct alignas(64) panel_state {
    std::atomic<size_t> ready[2] = { { 0 }, { 0 } };  // (sequence << 1) | HP format
    std::atomic<size_t> done{ 0 };
};

static_assert(std::atomic<size_t>::is_always_lock_free);
static_assert(sizeof(panel_state) == 64, "Paired B panel state must fit the 64-byte TCM reservation");

struct int8_q41_plan {
    size_t    groups;
    size_t    capacity;
    int8_t *  shared_a;
    bool      ping_pong;
    int8_t *  cache;
    int8_t ** bases;
    size_t    state_offset;
    size_t    a_offset;
    size_t    scales_offset;
};

struct int8_q51_plan {
    int8_t * a;
    float *  scales;
};

struct int8_partition {
    size_t m_first;
    size_t m_end;
    size_t n_first;
    size_t n_end;
    size_t n_step;
    int8_t * a;
    float * scales;
};

struct int8_schedule {
    gemm_shape shape;
    size_t nth;
    size_t tcm_size;
    gemm_buffer workspace;
    const size_t k = shape.k;
    const size_t mt = shape.m / m_tile;
    const size_t nt = shape.n / n_tile;
    const bool k64 = k % hp_k == 0;
    const size_t tile_bytes = m_tile * (k + sizeof(float));
    const size_t panel_bytes = k64 ? n_tile * k + k * sizeof(_Float16) : n_tile * (k + sizeof(float));

    bool supported(bool is_2d, bool standalone, size_t block_k) const {
        return is_2d && standalone && mt && nt && k && shape.m % m_tile == 0 && shape.n % n_tile == 0 &&
               k % block_k == 0 && k <= INT32_MAX / (127 * 127) && tcm_size >= panel_bytes + tile_bytes;
    }

    int8_q51_plan plan_q51() const {
        auto * a = k64 ? aligned_workspace(workspace, mt, tile_bytes) : nullptr;
        return { a, a ? reinterpret_cast<float *>(a + mt * m_tile * k) : nullptr };
    }

    int8_q41_plan plan_q41() const {
        // A K32 panel can also hold the per-column FP32 fallback (K is a multiple of 64).
        static_assert(hp_k * sizeof(_Float16) >= n_tile * sizeof(float), "K32 panel must fit fallback scales");
        const size_t state_offset = (tcm_size - sizeof(panel_state)) & ~(alignof(panel_state) - 1);
        const size_t local_tiles = (tcm_size - panel_bytes) / tile_bytes;
        auto * cache = k64 && local_tiles < div_round_up(mt, nth) ? aligned_workspace(workspace, nt, panel_bytes + 1) : nullptr;
        size_t capacity = cache ? tcm_size / tile_bytes : local_tiles;
        const size_t target_groups = shape.m >= 2048 ? 8 : shape.m >= 256 ? 4 : 2;
        const bool   split_by_m    = k64 && nth == 8 && mt >= target_groups && nt >= 8 / target_groups;
        size_t       groups        = split_by_m ? target_groups : 1;
        if (!split_by_m) {
            while (groups < nth && (capacity < div_round_up(mt, groups) || nth / groups > nt)) {
                do {
                    ++groups;
                } while (nth % groups);
            }
        }
        // With one M16 tile per worker, partition packing independently of GEMM.
        const bool pp128 = nth == 8 && mt == 8 && nt >= 8;
        auto * shared_a = pp128 && groups < nth && capacity >= div_round_up(mt, groups) ? aligned_workspace(workspace, mt, tile_bytes) : nullptr;
        if (pp128 && !shared_a && !split_by_m) {
            groups = std::max(groups, size_t(4));
        }

        const size_t lanes = nth / groups;
        // TCM: [one or two N32 panels][A tiles][A scales][pair state].
        const bool can_pair = k64 && nth == 8 && groups >= 2 && nt >= 2 * lanes &&
                              state_offset >= panel_bytes + local_tiles * tile_bytes;
        bool ping_pong = false;
        int8_t ** bases = nullptr;
        if (shared_a && k64 && k >= 1024 && groups == 2 && nt % (2 * lanes) == 0 &&
            state_offset >= panel_bytes + lanes * tile_bytes) {
            const size_t offset = mt * tile_bytes;
            if (aligned_workspace(workspace, 1, offset + nth * sizeof(int8_t *))) {
                bases     = reinterpret_cast<int8_t **>(shared_a + offset);
                capacity  = lanes;
                ping_pong = state_offset >= 2 * panel_bytes + capacity * tile_bytes;
            }
        } else if (can_pair && !cache && mt == 32 && (k == 2048 || k == 3072) && capacity >= div_round_up(mt, groups)) {
            bases = reinterpret_cast<int8_t **>(aligned_workspace(workspace, nth, sizeof(int8_t *)));
        } else if (can_pair && cache && local_tiles >= 5 && mt % groups == 0 && nt % (2 * lanes) == 0) {
            const size_t offset = GGML_PAD(nt * (panel_bytes + 1), workspace_align);
            const size_t available = workspace.size - (workspace_align - 1);
            if (offset <= available && nth <= (available - offset) / sizeof(int8_t *)) {
                const size_t tiles      = mt / groups;
                const size_t rounds     = (tiles + local_tiles - 1) / local_tiles;
                const size_t dual_tiles = (state_offset - 2 * panel_bytes) / tile_bytes;
                ping_pong = dual_tiles * rounds >= tiles;
                capacity  = ping_pong ? dual_tiles : local_tiles;
                bases     = reinterpret_cast<int8_t **>(cache + offset);
            }
        }
        const size_t slots = cache && !bases ? 0 : (ping_pong ? 2 : 1);
        const size_t a_offset = slots * panel_bytes;
        const size_t scales_offset = a_offset + capacity * m_tile * k;
        return { groups, capacity, shared_a, ping_pong, cache, bases, state_offset, a_offset, scales_offset };
    }

    int8_partition partition(const int8_q41_plan & plan, size_t ith, int8_t * tcm) const {
        const size_t lanes = nth / plan.groups;
        const size_t group = plan.bases ? (ith / 2 / lanes) * 2 + (ith & 1) : ith / lanes;
        const size_t lane  = plan.bases ? ith / 2 % lanes : ith % lanes;
        auto * a = tcm + plan.a_offset;
        auto * scales = reinterpret_cast<float *>(tcm + plan.scales_offset);
        const bool interleave = plan.shared_a && plan.bases;
        return { mt * group / plan.groups, mt * (group + 1) / plan.groups,
                 interleave ? 2 * lane : nt * lane / lanes, interleave ? nt : nt * (lane + 1) / lanes,
                 interleave ? 2 * lanes : 2, a, scales };
    }
};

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

q8_ime2_plan plan_q8_ime2(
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
        const int64_t quant   = model::tg_quant_ns_per_k32 * div_round_up(k_blocks, nth);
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
        const int64_t waits   = div_round_up(panels, panels_per_sync);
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
    const int64_t panels = div_round_up(n, panel);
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

enum class f16_path { split_n, split_n_blocked, split_mn, paired_k, split_k, stream_k };

struct alignas(pack_align) f16_panel_state {
    std::atomic<uint64_t> ready{ 0 };
    std::atomic<uint64_t> done{ 0 };
};

static_assert(sizeof(f16_panel_state) == pack_align);

struct f16_plan {
    f16_path path;
    size_t kb;
    size_t m_block = 0;
    size_t m_blocks = 0;
    size_t n_parts = 0;
    size_t slices = 0;
    size_t slots = 0;
    _Float16 * partials = nullptr;
    uint64_t * bases = nullptr;
    size_t state_offset = 0;
};

struct f16_schedule {
    const gemm_shape shape;
    const size_t nth;
    const size_t tcm_size;
    const gemm_buffer workspace;
    const size_t m = shape.m;
    const size_t k = shape.k;
    const size_t mt_count = div_round_up(m, m_tile);
    const size_t nt_count = div_round_up(shape.n, n_tile);
    static constexpr size_t block_k = q41_k;

    size_t k_capacity(size_t rows) const {
        const size_t capacity = tcm_size / ((rows + n_tile) * sizeof(_Float16));
        return std::min(k, capacity / block_k * block_k);
    }

    size_t m_capacity(size_t ks, size_t slots = 1, size_t reserved = 0) const {
        const size_t reserved_bytes = slots * n_tile * ks * sizeof(_Float16) + reserved;
        if (!ks || tcm_size <= reserved_bytes) {
            return 0;
        }
        return ((tcm_size - reserved_bytes) / (ks * sizeof(_Float16))) & ~(m_tile - 1);
    }

    _Float16 * partials(size_t slices, size_t table_bytes = 0) const {
        const size_t bytes = partials_bytes(mt_count, nt_count, slices, table_bytes);
        return workspace.data.data() && bytes && workspace.size >= bytes ?
               reinterpret_cast<_Float16 *>(GGML_PAD(uintptr_t(workspace.data.data()), pack_align)) : nullptr;
    }

    bool plan_split_mn(size_t kb, f16_plan & plan) const {
        const size_t m_fit = m_capacity(kb);
        if (m_fit < m_tile) {
            return false;
        }
        const size_t n_parts = nth >= 4 && nth % 2 == 0 && nt_count >= 2 &&
                               GGML_PAD(div_round_up(m, nth / 2), m_tile) <= m_fit ? 2 : 1;
        const size_t m_parts = nth / n_parts;
        size_t count = std::max(div_round_up(m, m_fit), m_parts);
        size_t block;
        do {
            block = GGML_PAD(div_round_up(m, count), m_tile);
            if ((count - 1) * block < m) {
                break;
            }
            --count;
        } while (count > 1);
        if (block > m_fit || block < m_tile) {
            return false;
        }
        plan = { f16_path::split_mn, kb, block, count, n_parts };
        return true;
    }

    bool plan_paired_k(f16_plan & plan) const {
        if (nth % 2 || nth > max_paired_workers || tcm_size % alignof(uint64_t)) {
            return false;
        }
        const size_t groups = nth / 2;
        auto * shared = partials(groups, nth * sizeof(uint64_t));
        if (k % (block_k * groups) || !shared) {
            return false;
        }
        const size_t ks = k / groups;
        const size_t chunks = div_round_up(nt_count, size_t(2));
        const size_t fit1 = m_capacity(ks, 1, pack_align);
        const size_t fit2 = m_capacity(ks, 2, pack_align);
        if (fit1 < m_tile) {
            return false;
        }
        const size_t passes = div_round_up(m, 2 * fit1);
        const size_t slots = chunks > 1 && fit2 >= m_tile && div_round_up(m, 2 * fit2) == passes ? 2 : 1;
        const size_t m_fit = slots == 2 ? fit2 : fit1;
        if (fit1 < 128 && k % (block_k * nth) == 0) {
            const size_t fit = m_capacity(k / nth);
            if (fit >= m_tile && div_round_up(m, std::min(std::max(m, m_tile), fit)) < passes) {
                return false;
            }
        }

        auto * bases = reinterpret_cast<uint64_t *>(shared + groups * mt_count * nt_count * c_panel::tile_elems);
        plan = { f16_path::paired_k, ks, m_fit, 0, 0, groups, slots, shared, bases, (tcm_size - pack_align) & ~(pack_align - 1) };
        return true;
    }

    f16_plan plan(bool native_output) const {
        const size_t kb = k_capacity(m_tile);
        if (k < split_k_min) {
            if (m <= split_n_m_max) {
                const size_t pitch = k_capacity(mt_count * m_tile);
                if (!native_output && (pitch ? pitch : kb) < k) {
                    return { f16_path::stream_k, pitch ? pitch : kb };
                }
                if (pitch >= block_k) {
                    return { f16_path::split_n, pitch, mt_count * m_tile };
                }
                const size_t m_fit = m_capacity(kb);
                if (m_fit >= m_tile) {
                    return { f16_path::split_n_blocked, kb, m_fit };
                }
            } else {
                if (!native_output && kb < k) {
                    return { f16_path::stream_k, kb };
                }
                f16_plan mn{};
                if (plan_split_mn(kb, mn)) {
                    return mn;
                }
            }
        }
        f16_plan paired{};
        if (plan_paired_k(paired)) {
            return paired;
        }
        for (size_t slices = nth; slices; --slices) {
            if (k % (block_k * slices)) {
                continue;
            }
            const size_t ks = k / slices;
            const size_t m_fit = m_capacity(ks);
            auto * shared = partials(slices);
            if (m_fit >= m_tile && shared) {
                return { f16_path::split_k, ks, std::min(mt_count * m_tile, m_fit), 0, 0, slices, 0, shared };
            }
        }
        return { f16_path::stream_k, kb };
    }
};

inline size_t ffn_pack_bytes(gemm_shape shape) {
    if (!shape.m || !shape.k || shape.m > INT32_MAX || shape.k > INT32_MAX) {
        return 0;
    }
    return scratch_bytes(GGML_PAD(shape.m, m_tile), shape.k * sizeof(_Float16), pack_align - 1);
}

struct ffn_plan {
    size_t kb;
    _Float16 * packed;
};

inline ffn_plan plan_ffn(const f16_schedule & schedule) {
    const size_t kb = schedule.k_capacity(schedule.mt_count * m_tile);
    if (kb < q41_k) {
        return {};
    }
    auto * packed = aligned_workspace(schedule.workspace, schedule.mt_count * m_tile,
                                     schedule.k * sizeof(_Float16), pack_align);
    return { kb, reinterpret_cast<_Float16 *>(packed) };
}

// K extent of one block: the packed rows of all M panels, m_pad * kc F16, fit the L2 of a core cluster.
// A multiple of 72 keeps whole groups of eight 3x3 input channels together.
inline int64_t dense_f16_k_block(int64_t k, int64_t m_pad) {
    if (k % 8 != 0) {
        return k;
    }
    int64_t kc = 416 * 1024 / (int64_t) (m_pad * sizeof(_Float16));
    kc = kc >= 72 ? kc / 72 * 72 : std::max<int64_t>(8, kc / 8 * 8);
    return kc * 3 / 2 >= k ? k : kc;
}

struct dense_workspace_layout {
    size_t m_pad;
    size_t k_pad;
    size_t a_bytes;
    size_t worker_bytes;
    size_t bytes;
};

inline dense_workspace_layout dense_layout(size_t nth, size_t m, size_t k) {
    if (!nth || !m || !k || m > INT32_MAX || k > INT32_MAX) {
        return {};
    }
    const size_t m_pad = GGML_PAD(m, m_tile);
    const size_t k_pad = GGML_PAD(k, 8);
    const size_t worker_bytes = n_tile * (k_pad * sizeof(_Float16) + m_pad * sizeof(float));
    const size_t packed_bytes = m_pad * k_pad * sizeof(_Float16);
    const size_t bytes = scratch_bytes(nth, worker_bytes, packed_bytes);
    return { m_pad, k_pad, packed_bytes, worker_bytes, bytes };
}

struct dense_plan {
    dense_workspace_layout layout;
    _Float16 * a;
    _Float16 * b;
    float * tiles;
    size_t kc;
    size_t panels;
};

inline dense_plan plan_dense(gemm_shape shape, const gemm_im2col_3x3 * col, const gemm_context & ctx) {
    const auto layout = dense_layout(ctx.nth, shape.m, shape.k);
    if (!layout.bytes) {
        return {};
    }
    auto * base = aligned_workspace(ctx.workspace, 1, layout.bytes);
    if (!base) {
        return {};
    }
    size_t kc = dense_f16_k_block(layout.k_pad, layout.m_pad);
    if (col) {
        kc = col->channels == 1 ? layout.k_pad : std::max<size_t>(72, kc / 72 * 72);
    }
    const size_t panel_bytes = n_tile * kc * sizeof(_Float16);
    const size_t tile_bytes = layout.m_pad * n_tile * sizeof(float);
    const bool blocked = col || kc < layout.k_pad;
    auto * scratch = base + layout.a_bytes + ctx.ith * layout.worker_bytes;
    size_t panels = 1;
    if (blocked && ctx.tcm.size >= panel_bytes + tile_bytes && uintptr_t(ctx.tcm.data.data()) % pack_align == 0) {
        scratch = ctx.tcm.data.data();
        panels = (ctx.tcm.size - panel_bytes) / tile_bytes;
    }
    auto * tiles = blocked ? reinterpret_cast<float *>(scratch + panel_bytes) : nullptr;
    return { layout, reinterpret_cast<_Float16 *>(base), reinterpret_cast<_Float16 *>(scratch), tiles, kc, panels };
}

const float * up_at(const epilogue_params & params, size_t row, size_t col) {
    return params.up ? params.up->data.tile_ptr_strided(row, col, params.up->stride_bytes / sizeof(float)) : nullptr;
}

inline row_major_view<float> tile_address(const f32_output & output, size_t row, size_t nt) {
    auto * base = reinterpret_cast<uint8_t *>(output.data.data()) + row * output.stride_bytes;
    return row_major_view<float>(reinterpret_cast<float *>(base) + nt * n_tile);
}

template <typename View, bool FusedEpilogue> struct output_tile {
    const gemm_output<View> & output;
    const epilogue_params & params;
    size_t row;
    size_t nt;
    size_t rows;
    size_t cols;

    // A non-native store owns one completed tile, never a partial K slice.
    template <typename Compute>
    void write(Compute compute_tile) const {
        if constexpr (native_output_v<View>) {
            compute_tile(f32_output{ tile_address(output, row, nt), output.stride_bytes });
        } else {
            alignas(pack_align) float tile[m_tile * n_tile];
            compute_tile(f32_output{ row_major_view<float>(tile), n_tile * sizeof(float) });
            const size_t col = nt * n_tile;
            const size_t stride = output.stride_bytes / View::tile_bytes;
            for (size_t r = 0; r < rows; ++r) {
                if (!FusedEpilogue && params.silu) {
                    rvv::silu_mul_f32(tile + r * n_tile, cols, up_at(params, row + r, col));
                }
                if constexpr (View::tile_c == 1) {
                    std::copy_n(tile + r * n_tile, cols, output.data.tile_ptr_strided(row + r, col, stride));
                } else {
                    for (size_t j = 0; j < cols; j += View::tile_c) {
                        auto * dst = output.data.tile_ptr_strided((row + r) / View::tile_r, (col + j) / View::tile_c, stride);
                        dst += (row + r) % View::tile_r * View::tile_c;
                        std::copy_n(tile + r * n_tile + j, std::min(View::tile_c, cols - j), dst);
                    }
                }
            }
        }
    }
};

void finish(gemm_shape shape, const f32_output & output, epilogue_params params, gemm_context & ctx) {
    if (!params.silu && !params.norm) {
        return;
    }
    ctx.runtime.sync();
    for (size_t row = ctx.ith; row < shape.m; row += ctx.nth) {
        float * dst = output.data.tile_ptr_strided(row, 0, output.stride_bytes / sizeof(float));
        if (params.norm) {
            rvv::rms_norm_f32(dst, shape.n, params.norm->weight, params.norm->eps);
        } else {
            rvv::silu_mul_f32(dst, shape.n, up_at(params, row, 0));
        }
    }
}

template <typename View> struct small_m_kernel {
    static constexpr bool fused_epilogue = false;

    static void quantize_a(const f32_input & input, size_t row, size_t first, size_t count, uint8_t * dst) {
        const auto * src = input.data.tile_ptr_strided(row, first * q41_k, input.stride_bytes / sizeof(float));
        rvv::quantize_a_i8_r1(q41_k, src, count * q41_k, dst);
    }

    static void interleave_a(const uint8_t * src, uint8_t * dst, size_t row_bytes, size_t rows, size_t first, size_t count) {
        const size_t offset = first * small_m_plan::block_bytes;
        ime2::pack_q8_rows_m4(src + offset, row_bytes, rows, count, dst + 4 * offset);
    }

    static void expand_a(const uint8_t * src, uint8_t * dst, size_t blocks) {
        ime2::expand_q8_gemv_a(src, dst, blocks);
    }

    decltype(&ime2::gemm_kernel_i8i4_m4_q40)          m4;
    decltype(&ime2::gemm_kernel_i8i4_m1_q40)          m1;
    decltype(&ime2::gemm_kernel_i8i4_m1_q40_expanded) m1_expanded;

    explicit small_m_kernel(q41_zero_point_mode mode) {
        const bool fixed = mode == q41_zero_point_mode::fixed_8;
        m4          = fixed ? ime2::gemm_kernel_i8i4_m4_q40 : ime2::gemm_kernel_i8i4_m4_q41;
        m1          = fixed ? ime2::gemm_kernel_i8i4_m1_q40 : ime2::gemm_kernel_i8i4_m1_q41;
        m1_expanded = fixed ? ime2::gemm_kernel_i8i4_m1_q40_expanded : ime2::gemm_kernel_i8i4_m1_q41_expanded;
    }

    void run(const uint8_t * a, const q41_block * weights, const uint8_t * expanded, size_t blocks,
             const output_tile<View, fused_epilogue> & dst) const {
        const auto * b = reinterpret_cast<const uint8_t *>(weights);
        dst.write([&](f32_output tile) {
            if (dst.rows > 1) {
                m4(a, b, tile.data.data(), dst.rows, dst.cols, blocks, tile.stride_bytes / sizeof(float));
            } else if (expanded) {
                m1_expanded(a, b, tile.data.data(), dst.cols, blocks, expanded);
            } else {
                m1(a, b, tile.data.data(), dst.cols, blocks);
            }
        });
    }
};

template <typename View> struct int8_kernel {
    static constexpr bool fused_epilogue = false;

    static void pack_a(const f32_input & input, size_t mt, size_t k, int8_t * dst, float * scales) {
        const size_t stride = input.stride_bytes / sizeof(float);
        ime2::pack_q8_rows_m16(input.data.tile_ptr_strided(mt * m_tile, 0, stride), stride, int(k), dst, scales);
    }

    static bool pack_b(const gemm_weight<q41_block> & weight, size_t nt, size_t k, int8_t * dst) {
        return ime2::pack_int8_prefill_b_n32(weight_panel(weight, nt, k), k, dst, weight.mode);
    }

    static bool pack_b(const gemm_weight<q51_block> & weight, size_t nt, size_t k, int8_t * dst) {
        return ime2::pack_int8_prefill_b_n32(weight_panel(weight, nt, k), k, dst);
    }

    static void run(const int8_t * a, const int8_t * b, const float * scales, size_t k, bool direct,
                    const output_tile<View, fused_epilogue> & dst) {
        dst.write([&](f32_output tile) {
            auto * out = reinterpret_cast<uint8_t *>(tile.data.data());
            ime2::gemm_int8_prefill_m16n32(a, b, k, out, tile.stride_bytes, scales, direct);
        });
    }
};

constexpr size_t head_dim = 128;
using head_tile = row_major_tile<float, m_tile, head_dim, tile_scope::full_row>;

struct rmsnorm_rope_stage {
    using input_tile  = head_tile;
    using output_tile = head_tile;
    const rmsnorm_rope_params & params;
    const float * angles;

    void run(const head_tile & tile) const {
        const size_t stride = params.position_count == 1 ? 0 : head_dim;
        rvv::rms_norm_mul_rope_f32(tile.data, tile.region.rows, params.norm.weight, params.norm.eps,
                                   angles + tile.region.row * stride, stride, params.n_dims, params.neox);
    }
};

bool valid_rope_inputs(const quant_problem<q41_block> & problem, const rmsnorm_rope_params & p, const gemm_context & ctx) {
    const auto & shape = problem.shape;
    if (!validate_shape(shape, ctx) || !shape.m || !shape.n || shape.n % head_dim || shape.k % hp_k ||
        problem.weight.mode != q41_zero_point_mode::fixed_8 || !validate_scratch(ctx) ||
        (p.position_count != 1 && p.position_count != shape.m) || !p.n_dims || p.n_dims > head_dim || p.n_dims % 2 ||
        !p.norm.weight || !std::isfinite(p.norm.eps) || !(p.freq_base > 0) || !std::isfinite(p.freq_base) ||
        !(p.freq_scale > 0) || !std::isfinite(p.freq_scale) || !std::isfinite(p.attn_factor)) {
        return false;
    }
    const auto & out = problem.output;
    const size_t bytes = checked_output_span(shape, problem.input, out, ctx);
    const auto valid = [&](const auto * ptr, size_t count) {
        return uintptr_t(ptr) % alignof(std::remove_reference_t<decltype(*ptr)>) == 0 && outside_scratch(ctx, ptr, count * sizeof(*ptr)) &&
               !overlaps(ptr, count * sizeof(*ptr), out.data.data(), bytes);
    };
    return bytes && validate_weight(problem, ctx, bytes) &&
           validate_epilogue({ false, nullptr, &p.norm }, { shape.m, head_dim, shape.k }, ctx, out.data.data(), bytes) &&
           valid(p.positions, p.position_count) && (!p.freq_factors || valid(p.freq_factors, p.n_dims / 2));
}

void prepare_rope_angles(const rmsnorm_rope_params & p, float * angles, const gemm_context & ctx) {
    const float step = std::pow(p.freq_base, -2.0f / p.n_dims);
    for (size_t i = ctx.ith; i < p.position_count; i += ctx.nth) {
        float theta = float(p.positions[i]);
        float * row = angles + i * head_dim;
        for (size_t j = 0; j < p.n_dims / 2; ++j) {
            const float angle = p.freq_scale * (theta / (p.freq_factors ? p.freq_factors[j] : 1.0f));
            row[j] = std::cos(angle) * p.attn_factor;
            row[j + head_dim / 2] = std::sin(angle) * p.attn_factor;
            theta *= step;
        }
    }
}

struct f16_pack_kernels {
    spe::spekernel::spe_pack_cast_function_def cast_a;
    spe::spekernel::spe_pack_cast_function_def dequant_b;

    explicit f16_pack_kernels(q41_zero_point_mode mode) {
        SpineArchInfoDef march{};
        march.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
        march.fields.matrix_info  = 128;
        march.fields.vector_info  = 128;
        march.fields.core_ext_info.fields.rvv = 1 << 0;
        march.fields.core_ext_info.fields.ime = 1 << 1;
        cast_a = spe::spekernel::ime2::get_spe_pack_cast_function(
            march.value, typeid(float), typeid(_Float16), 1, 1, m_tile, a_panel::tile_c);
        dequant_b = spe::spekernel::ime2::get_spe_pack_cast_function(
            march.value, typeid(q41_block), typeid(_Float16), gemm_traits<q41_block>::block_n, q41_k,
            n_tile, b_panel::tile_c, mode);
        if (!cast_a || !dequant_b) {
            GGML_ABORT("f16 link: missing pack kernel (pack=%d q41=%d)", cast_a ? 1 : 0, dequant_b ? 1 : 0);
        }
    }

    void pack_a(const f32_input & input, _Float16 * a, size_t row, size_t rows, size_t k0, size_t kk, size_t pitch) const {
        cast_a(const_cast<float *>(input.data.data()), row * input.stride_bytes + k0 * sizeof(float),
               input.stride_bytes, a, 0, pitch * m_tile * sizeof(_Float16), rows, kk, 1, kk / a_panel::tile_c);
    }

    void pack_b(const gemm_weight<q41_block> & weight, _Float16 * b, size_t nt, size_t k, size_t k0, size_t kk) const {
        const auto * src = weight_panel(weight, nt, k) + k0 / q41_k;
        const size_t stride = k / q41_k * sizeof(*src);
        dequant_b(const_cast<q41_block *>(src), 0, stride, b, 0, (kk / b_panel::tile_c) * b_bytes,
                  1, kk / q41_k, 1, kk / b_panel::tile_c);
    }
};

const f16_pack_kernels & get_f16_pack_kernels(q41_zero_point_mode mode) {
    if (mode == q41_zero_point_mode::fixed_8) {
        static const f16_pack_kernels fixed(q41_zero_point_mode::fixed_8);
        return fixed;
    }
    static const f16_pack_kernels dynamic(q41_zero_point_mode::per_row);
    return dynamic;
}

template <typename View> struct f16_kernel {
    static constexpr bool fused_epilogue = false;

    const f16_pack_kernels & packs;

    explicit f16_kernel(q41_zero_point_mode mode) : packs(get_f16_pack_kernels(mode)) {}

    static strides output_stride(const f32_output & output) {
        return { int64_t(m_tile * output.stride_bytes), int64_t(output.stride_bytes) };
    }

    template <typename Output>
    static void multiply(const _Float16 * a, const _Float16 * b, Output out, const strides & stride,
                         size_t rows, size_t cols, size_t kk, bool accumulate = false) {
        ime2::gemm_kernel(a_panel(a), { int64_t(kk * m_tile * sizeof(_Float16)), a_bytes },
                          b_panel(b), { int64_t(kk * n_tile * sizeof(_Float16)), b_bytes },
                          out, stride, rows, cols, kk, accumulate);
    }

    static void run(const _Float16 * a, const _Float16 * b, size_t kk, bool accumulate,
                    const output_tile<View, fused_epilogue> & dst) {
        dst.write([&](f32_output tile) {
            multiply(a, b, tile.data, output_stride(tile), dst.rows, dst.cols, kk, accumulate);
        });
    }

    static void reduce(const _Float16 * data, const strides & stride, size_t slices,
                       const output_tile<View, fused_epilogue> & dst) {
        dst.write([&](f32_output tile) {
            ime2::reduce_kernel(c_slice(data), stride, tile.data, output_stride(tile), slices, dst.rows, dst.cols);
        });
    }
};

template <typename View> struct stream_k_kernel {
    static constexpr bool fused_epilogue = false;

    const f16_pack_kernels & packs;
    _Float16 * tcm;
    size_t kb;

    stream_k_kernel(q41_zero_point_mode mode, gemm_context & ctx, size_t kb) :
        packs(get_f16_pack_kernels(mode)), tcm(reinterpret_cast<_Float16 *>(ctx.tcm.data.data())), kb(kb) {}

    void run(const quant_problem<q41_block, View> & problem, const output_tile<View, fused_epilogue> & dst) const {
        const size_t k = problem.shape.k;
        auto * b = tcm + m_tile * kb;
        dst.write([&](f32_output tile) {
            for (size_t k0 = 0; k0 < k; k0 += kb) {
                const size_t kk = std::min(kb, k - k0);
                packs.pack_a(problem.input, tcm, dst.row, dst.rows, k0, kk, kb);
                packs.pack_b(problem.weight, b, dst.nt, k, k0, kk);
                f16_kernel<View>::multiply(tcm, b, tile.data, f16_kernel<View>::output_stride(tile),
                                           dst.rows, dst.cols, kk, k0 != 0);
            }
        });
    }
};

struct dense_kernel {
    static constexpr bool fused_epilogue = false;

    // Row-major F16 rows into one [depth/8][panel][8] panel, two 64-bit words per K8 group.
    static void f16_rows_k8(_Float16 * dst, const char * src, size_t row_bytes, int rows, int depth, int panel) {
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
    static void f16_panel(_Float16 * dst, const _Float16 * src, size_t row_bytes, int64_t depth, int64_t start, int rows, int panel,
                          int64_t k0, int64_t kb) {
        const char * data = reinterpret_cast<const char *>(src) + start * row_bytes;
        if (rows != panel || depth == 9) {
            memset(dst, 0, panel * GGML_PAD(kb, 8) * sizeof(_Float16));
        }
        if (depth == 9) {
            // The first single-channel 3x3 convolution needs one padded K8 block.
            for (int r = 0; r < rows; ++r) {
                const auto * in = (const _Float16 *) (data + r * row_bytes);
                memcpy(dst + r * 8, in, 8 * sizeof(_Float16));
                dst[(panel + r) * 8] = in[8];
            }
            return;
        }
        f16_rows_k8(dst, data + k0 * sizeof(_Float16), row_bytes, rows, (int) kb, panel);
    }

    static void pack_a(_Float16 * dst, const gemm_input<row_major_view<const _Float16>> & input, size_t k, int64_t row, int rows) {
        f16_panel(dst, input.data.data(), input.stride_bytes, k, row, rows, m_tile, 0, k);
    }

    static void pack_b(_Float16 * dst, const gemm_weight<_Float16> & weight, size_t k, int64_t j, int cols,
                       int64_t k0, int64_t kb) {
        if (const auto * col = weight.col) {
            ime2::pack_im2col_3x3_f16_n32(dst, *col, j, cols, k0 / 9, col->channels == 1 ? 1 : kb / 9);
        } else {
            f16_panel(dst, weight.data, weight.stride_bytes, k, j, cols, n_tile, k0, kb);
        }
    }

    static void store(const float * tile, const f32_output & output, int64_t j, int64_t m, size_t cols) {
        const size_t ldc = output.stride_bytes / sizeof(float);
        for (int64_t i = 0; i < m; ++i) {
            std::memcpy(output.data.data() + i * ldc + j, tile + i * n_tile, cols * sizeof(float));
        }
    }

    static void run(size_t k, _Float16 * a, _Float16 * b, float * dst, size_t rows, size_t cols, size_t ldc, bool accumulate) {
        if (accumulate) {
            ime2::gemm_kernel_f16f16f32_m16_vfwmadot_add(k, b, a, dst, rows, cols, ldc);
        } else {
            ime2::gemm_kernel_f16f16f32_m16_vfwmadot(k, b, a, dst, rows, cols, ldc);
        }
    }
};

// Each worker owns complete output tiles, including all K slices and the final store.
template <typename Kernel, typename A, typename B, typename C>
void run_tiles(const Kernel & kernel, const gemm_problem<A, B, C> & problem, gemm_context & ctx, epilogue_params params) {
    const auto & shape = problem.shape;
    const size_t mt_count = div_round_up(shape.m, m_tile);
    const size_t nt_count = div_round_up(shape.n, n_tile);
    for (size_t t = ctx.ith; t < mt_count * nt_count; t += ctx.nth) {
        const size_t row = t / nt_count * m_tile;
        const size_t nt = t % nt_count;
        const size_t rows = std::min(m_tile, shape.m - row);
        const size_t cols = std::min(n_tile, shape.n - nt * n_tile);
        kernel.run(problem, output_tile<C, Kernel::fused_epilogue>{ problem.output, params, row, nt, rows, cols });
    }
}

template <typename View, typename Kernel> struct small_m_gemm {
    const quant_problem<q41_block, View> & problem;
    gemm_context & ctx;
    epilogue_params params;

    void run(const small_m_plan & plan) const {
        const auto [m, n, k] = problem.shape;
        const size_t ith = ctx.ith;
        const size_t nth = ctx.nth;
        const size_t blocks = plan.blocks;
        const Kernel kernel(problem.weight.mode);
        auto * quant_a = reinterpret_cast<uint8_t *>(ctx.workspace.data.data());
        const size_t tasks = m * blocks;
        const size_t per_thread = div_round_up(tasks, nth);
        const size_t end = std::min((ith + 1) * per_thread, tasks);
        for (size_t task = ith * per_thread; task < end;) {
            const size_t row = task / blocks;
            const size_t first = task % blocks;
            const size_t count = std::min(end - task, blocks - first);
            kernel.quantize_a(problem.input, row, first, count, quant_a + task * small_m_plan::block_bytes);
            task += count;
        }
        ctx.runtime.sync();

        const uint8_t * a = quant_a;
        const uint8_t * expanded = nullptr;
        if (plan.packed_offset) {
            auto * packed = quant_a + plan.packed_offset;
            const size_t first = blocks * ith / nth;
            const size_t last = blocks * (ith + 1) / nth;
            if (last > first) {
                kernel.interleave_a(quant_a, packed, plan.row_bytes, m, first, last - first);
            }
            ctx.runtime.sync();
            a = packed;
        } else {
            auto * tcm = reinterpret_cast<uint8_t *>(ctx.tcm.data.data());
            if (plan.expand) {
                kernel.expand_a(quant_a, tcm, blocks);
                expanded = tcm;
            }
            if (plan.copy) {
                std::memcpy(tcm + plan.copy_offset, quant_a, plan.row_bytes);
                a = tcm + plan.copy_offset;
            }
        }

        for (size_t nt = ith; nt * n_tile < n; nt += nth) {
            const size_t cols = std::min(n_tile, n - nt * n_tile);
            const auto * weights = weight_panel(problem.weight, nt, k);
            kernel.run(a, weights, expanded, blocks, { problem.output, params, 0, nt, m, cols });
        }
    }
};

template <typename View, typename Kernel> struct int8_gemm {
    const f32_input & input;
    const gemm_output<View> & dst;
    gemm_context & ctx;
    epilogue_params params;
    const int8_schedule & schedule;
    const size_t k = schedule.k;
    const size_t mt = schedule.mt;
    const size_t nt = schedule.nt;
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const size_t panel_bytes = schedule.panel_bytes;
    int8_t * const tcm = ctx.tcm.data.data();

    void multiply(const int8_t * a, const int8_t * b, const float * sa, size_t m, size_t n, bool direct) const {
        Kernel::run(a, b, sa, k, direct, { dst, params, m * m_tile, n, m_tile, n_tile });
    }

    void share_a(int8_t * base, const int8_partition & part) const {
        const size_t bytes = m_tile * k;
        const size_t count = part.m_end - part.m_first;
        auto * scales = reinterpret_cast<float *>(base + nth * bytes);
        Kernel::pack_a(input, ith, k, base + ith * bytes, scales + ith * m_tile);
        ctx.runtime.sync();
        rvv::memcpy1d(part.a, base + part.m_first * bytes, count * bytes);
        std::memcpy(part.scales, scales + part.m_first * m_tile, count * m_tile * sizeof(float));
    }

    void run(const gemm_weight<q51_block> & weight, const int8_q51_plan & plan) const {
        const auto [a, sa] = plan;
        for (size_t m = mt * ith / nth; m < mt * (ith + 1) / nth; ++m) {
            Kernel::pack_a(input, m, k, a + m * m_tile * k, sa + m * m_tile);
        }
        ctx.runtime.sync();
        for (size_t n = nt * ith / nth; n < nt * (ith + 1) / nth; ++n) {
            const bool direct = Kernel::pack_b(weight, n, k, tcm);
            for (size_t m = 0; m < mt; ++m) {
                multiply(a + m * m_tile * k, tcm, sa + m * m_tile, m, n, direct);
            }
        }
    }

    void run(const gemm_weight<q41_block> & weight, const int8_q41_plan & plan) const {
        const auto pack_b = [&](size_t n, int8_t * panel) {
            return Kernel::pack_b(weight, n, k, panel);
        };

        const auto part = schedule.partition(plan, ith, tcm);

        auto * modes = plan.cache ? plan.cache + nt * panel_bytes : nullptr;
        const size_t side = ith & 1;
        auto * b = tcm;

        panel_state * self    = nullptr;
        panel_state * peer    = nullptr;
        int8_t *      sibling = nullptr;
        if (plan.bases) {
            plan.bases[ith] = b;
            self = new (b + plan.state_offset) panel_state{};
        }
        if (plan.cache) {
            for (size_t n = nt * ith / nth; n < nt * (ith + 1) / nth; ++n) {
                modes[n] = pack_b(n, plan.cache + n * panel_bytes);
            }
        }
        if (plan.shared_a) {
            share_a(plan.shared_a, part);
        } else if (plan.cache || plan.bases) {
            ctx.runtime.sync();
        }
        if (plan.bases) {
            sibling = plan.bases[ith ^ 1];
            peer    = reinterpret_cast<panel_state *>(sibling + plan.state_offset);
        }
        size_t seq = 0;
        for (size_t m = part.m_first; m < part.m_end; m += plan.capacity) {
            const size_t count = std::min(plan.capacity, part.m_end - m);
            if (!plan.shared_a) {
                for (size_t i = 0; i < count; ++i) {
                    Kernel::pack_a(input, m + i, k, part.a + i * m_tile * k, part.scales + i * m_tile);
                }
            }
            const auto multiply_panel = [&](size_t n, const int8_t * panel, bool direct) {
                for (size_t i = 0; i < count; ++i) {
                    multiply(part.a + i * m_tile * k, panel, part.scales + i * m_tile, m + i, n, direct);
                }
            };
            if (!plan.bases) {
                for (size_t n = part.n_first; n < part.n_end; ++n) {
                    const auto * panel = plan.cache ? plan.cache + n * panel_bytes : b;
                    multiply_panel(n, panel, plan.cache ? modes[n] != 0 : pack_b(n, b));
                }
                continue;
            }
            // Peer ready for round r is published after its last read of our slot from r - 1.
            // With alternating slots this precedes reuse in r + 1, even across M chunks.
            for (size_t n = part.n_first; n + 1 < part.n_end; n += part.n_step) {
                const size_t slot   = plan.ping_pong ? (seq & 1) : 0;
                const size_t offset = slot * panel_bytes;
                auto *       panel  = b + offset;
                const bool   direct = plan.cache ? modes[n + side] != 0 : pack_b(n + side, panel);
                ++seq;
                if (plan.cache) {
                    std::memcpy(panel, plan.cache + (n + side) * panel_bytes,
                                direct ? panel_bytes : n_tile * (k + sizeof(float)));
                }
                self->ready[slot].store(2 * seq + direct, std::memory_order_release);
                multiply_panel(n + side, panel, direct);
                size_t ready;
                do {
                    ready = peer->ready[slot].load(std::memory_order_acquire);
                } while (ready < 2 * seq);
                multiply_panel(n + 1 - side, sibling + offset, ready & 1);
                if (!plan.ping_pong) {
                    self->done.store(seq, std::memory_order_release);
                    while (peer->done.load(std::memory_order_acquire) < seq) {
                    }
                }
            }
            if ((part.n_end - part.n_first) & 1) {
                multiply_panel(part.n_end - 1, b, pack_b(part.n_end - 1, b));
            }
        }
    }
};

void run_q8_tiles(const q8_ime2_plan & plan, int64_t head_m, int64_t gemm_n, int64_t gemm_k,
                  const float * input, const uint8_t * weight, float * output, int64_t row_stride_a,
                  int64_t row_stride_b, const gemm_context & ctx) {
    const int64_t ith = ctx.ith;
    const int64_t nth = ctx.nth;
    const int64_t b_k_blks = gemm_k / QK8_0;
    const bool direct_b   = plan.direct_b;
    const int64_t n_parts = plan.n_parts;
    const int64_t rows    = head_m / (nth / n_parts);
    const int64_t tile_m  = plan.tile_m;
    const int64_t tile_n  = plan.tile_n;
    const int64_t a_bytes = tile_m * row_stride_a;
    const int64_t b_bytes = direct_b ? 0 : tile_n * row_stride_b;
    // Direct tiles share the same N32 panel across workers. Only packed activations occupy TCM.
    auto * a = reinterpret_cast<uint8_t *>(ctx.tcm.data.data());
    auto * b = a + a_bytes;
    const int64_t n0 = ith % n_parts * tile_n;
    const int64_t m0 = ith / n_parts * (direct_b ? tile_m : rows);
    const int64_t step = direct_b ? nth : 1;
    for (int64_t offset = 0; offset < rows; offset += tile_m) {
        const int64_t m = m0 + offset * step;
        for (int64_t i = 0; i < tile_m; i += 4) {
            const float * x = input + (m + i) * gemm_k;
            rvv::quantize_q8_0_m4(x, gemm_k, a + i * row_stride_a);
        }
        for (int64_t n = n0; n < gemm_n; n += n_parts * tile_n) {
            const int64_t count = std::min(tile_n, gemm_n - n);
            const uint8_t * panel = weight + n * row_stride_b;
            if (!direct_b) {
                rvv::memcpy1d(b, panel, b_bytes);
                panel = b;
            }
            for (int64_t i = 0; i < tile_m; i += q8_ime2_plan::kernel_rows) {
                ime2::gemm_i8i8_m8_k32(a + i * row_stride_a, panel,
                                      output + (m + i) * gemm_n + n, count, b_k_blks, gemm_n);
            }
        }
    }
}

template <typename View, typename Kernel> struct f16_gemm {
    const quant_problem<q41_block, View> & problem;
    gemm_context & ctx;
    epilogue_params params;
    const Kernel kernel{ problem.weight.mode };
    const size_t m = problem.shape.m;
    const size_t n = problem.shape.n;
    const size_t k = problem.shape.k;
    const size_t mt_count = div_round_up(m, m_tile);
    const size_t nt_count = div_round_up(n, n_tile);
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    _Float16 * const tcm = reinterpret_cast<_Float16 *>(ctx.tcm.data.data());

    void pack_a(_Float16 * a, size_t row, size_t rows, size_t k0, size_t kk, size_t pitch) const {
        kernel.packs.pack_a(problem.input, a, row, rows, k0, kk, pitch);
    }

    void pack_b(_Float16 * b, const gemm_weight<q41_block> & weight, size_t nt, size_t k0, size_t kk) const {
        kernel.packs.pack_b(weight, b, nt, k, k0, kk);
    }

    void compute_tile(const _Float16 * a, const _Float16 * b, const gemm_output<View> & output,
                      size_t row, size_t nt, size_t k0, size_t kk) const {
        const size_t rows = std::min(m_tile, m - row);
        const size_t cols = std::min(n_tile, n - nt * n_tile);
        kernel.run(a, b, kk, k0 != 0, { output, params, row, nt, rows, cols });
    }

    void resident_a(size_t mb, size_t block, size_t pitch, size_t first, size_t end, size_t step) const {
        const size_t rows = std::min(block, m - mb);
        auto * b = tcm + block * pitch;
        for (size_t k0 = 0; k0 < k; k0 += pitch) {
            const size_t kk = std::min(pitch, k - k0);
            for (size_t i = 0; i < rows; i += m_tile) {
                pack_a(tcm + i * pitch, mb + i, std::min(m_tile, rows - i), k0, kk, pitch);
            }
            for (size_t nt = first; nt < end; nt += step) {
                pack_b(b, problem.weight, nt, k0, kk);
                for (size_t i = 0; i < rows; i += m_tile) {
                    compute_tile(tcm + i * pitch, b, problem.output, mb + i, nt, k0, kk);
                }
            }
        }
    }

    void split_n(const f16_plan & plan) const {
        if (ith >= nt_count) {
            return;
        }
        for (size_t mb = 0; mb < m; mb += plan.m_block) {
            resident_a(mb, plan.m_block, plan.kb, ith, nt_count, nth);
        }
    }

    void split_mn(const f16_plan & plan) const {
        const size_t block = plan.m_block;
        const size_t n_parts = plan.n_parts;
        const size_t m_parts = nth / n_parts;
        const size_t m_group = ith / n_parts;
        const size_t n_group = ith % n_parts;
        const size_t count = plan.m_blocks;
        const size_t kb = plan.kb;
        for (size_t i = m_group; i < count; i += m_parts) {
            const size_t mb = i * block;
            resident_a(mb, block, kb, nt_count * n_group / n_parts,
                       nt_count * (n_group + 1) / n_parts, 1);
        }
    }

    strides partial_stride(size_t slices) const {
        return { int64_t(nt_count * slices) * c_bytes, int64_t(slices) * c_bytes };
    }

    void partial_tile(_Float16 * partials, const _Float16 * a, const _Float16 * b, size_t row, size_t rows, size_t nt,
                      size_t slice, size_t slices, size_t ks) const {
        const size_t index = (row / m_tile * nt_count + nt) * slices + slice;
        const c_panel tile(c_panel(partials).tile_ptr(index));
        kernel.multiply(a, b, tile, partial_stride(slices), rows, std::min(n_tile, n - nt * n_tile), ks);
    }

    void reduce(_Float16 * data, size_t slices, size_t workers) const {
        ctx.runtime.sync();
        if (ith >= workers) {
            return;
        }
        constexpr size_t chunk = 4;
        const size_t count = mt_count * nt_count;
        const c_panel partials(data);
        for (size_t start = ith * chunk; start < count; start += workers * chunk) {
            for (size_t t = start; t < std::min(count, start + chunk); ++t) {
                const size_t row = t / nt_count * m_tile;
                const size_t nt = t % nt_count;
                const size_t rows = std::min(m_tile, m - row);
                const size_t cols = std::min(n_tile, n - nt * n_tile);
                kernel.reduce(partials.tile_ptr(t * slices), partial_stride(slices), slices,
                              { problem.output, params, row, nt, rows, cols });
            }
        }
    }

    void paired_k(const f16_plan & plan) const {
        const size_t groups = plan.slices;
        const size_t ks = plan.kb;
        const size_t chunks = div_round_up(nt_count, size_t(2));
        const size_t slots = plan.slots;
        const size_t m_fit = plan.m_block;
        const size_t group = ith / 2;
        const size_t side = ith % 2;
        const size_t k0 = group * ks;
        const size_t slot_size = n_tile * ks;
        // Per-worker TCM: [m_fit x ks A][slots x 32 x ks B][64B ready/done flags].
        auto * bases = plan.bases;
        auto * b = tcm + m_fit * ks;
        bases[ith] = reinterpret_cast<uint64_t>(tcm);
        auto * self = new (ctx.tcm.data.data() + plan.state_offset) f16_panel_state{};
        ctx.runtime.sync();
        const auto * peer_b = reinterpret_cast<const _Float16 *>(bases[ith ^ 1]) + m_fit * ks;
        const auto * peer = reinterpret_cast<const f16_panel_state *>(bases[ith ^ 1] + plan.state_offset);
        const auto fill = [&](size_t pos) {
            const size_t nt = (pos + group) % chunks * 2 + side;
            if (nt < nt_count) {
                pack_b(b + (pos % slots) * slot_size, problem.weight, nt, k0, ks);
            }
        };
        uint64_t seq = 0;
        for (size_t mb = 0; mb < m; mb += 2 * m_fit) {
            const size_t rows = std::min(2 * m_fit, m - mb);
            const size_t first = std::min({ div_round_up(rows, 2 * m_tile) * m_tile, rows, m_fit });
            const size_t row = side ? mb + first : mb;
            const size_t count = side ? rows - first : first;
            fill(0);
            self->ready.store(seq + 1, std::memory_order_release);
            for (size_t i = 0; i < count; i += m_tile) {
                pack_a(tcm + i * ks, row + i, std::min(m_tile, count - i), k0, ks, ks);
            }
            for (size_t j = 0; j < chunks; ++j) {
                const size_t nt0 = (j + group) % chunks * 2;
                const size_t offset = j % slots * slot_size;
                const auto multiply_panel = [&](size_t nt, const _Float16 * panel) {
                    if (nt < nt_count) {
                        for (size_t i = 0; i < count; i += m_tile) {
                            partial_tile(plan.partials, tcm + i * ks, panel + offset, row + i, std::min(m_tile, count - i),
                                         nt, group, groups, ks);
                        }
                    }
                };
                ++seq;
                multiply_panel(nt0 + side, b);
                while (peer->ready.load(std::memory_order_acquire) < seq) {
                }
                multiply_panel(nt0 + 1 - side, peer_b);
                self->done.store(seq, std::memory_order_release);
                // The peer releases a slot after seq for single buffering, seq-1 for double buffering.
                if (j + 1 < chunks) {
                    while (peer->done.load(std::memory_order_acquire) < seq - (slots - 1)) {
                    }
                    fill(j + 1);
                    self->ready.store(seq + 1, std::memory_order_release);
                }
            }
            while (peer->done.load(std::memory_order_acquire) < seq) {
            }
        }
        reduce(plan.partials, groups, nth);
    }

    void split_k(const f16_plan & plan) const {
        const size_t slices = plan.slices;
        const size_t ks = plan.kb;
        const size_t m_block = plan.m_block;
        auto * b = tcm + m_block * ks;
        if (ith < slices) {
            const size_t k0 = ith * ks;
            for (size_t mb = 0; mb < m; mb += m_block) {
                const size_t rows = std::min(m_block, m - mb);
                const size_t tiles = div_round_up(rows, m_tile);
                for (size_t i = 0; i < rows; i += m_tile) {
                    pack_a(tcm + i * ks, mb + i, std::min(m_tile, rows - i), k0, ks, ks);
                }
                for (size_t j = 0; j < nt_count; ++j) {
                    const size_t nt = (j + ith) % nt_count;
                    pack_b(b, problem.weight, nt, k0, ks);
                    for (size_t i = 0; i < tiles; ++i) {
                        const size_t pos = (i + ith) % tiles * m_tile;
                        partial_tile(plan.partials, tcm + pos * ks, b, mb + pos, std::min(m_tile, rows - pos), nt, ith, slices, ks);
                    }
                }
            }
        }
        reduce(plan.partials, slices, slices);
    }

    void ffn(const quant_problem<q41_block> & second, const ffn_plan & plan, bool trace) const {
        const size_t padded = mt_count * m_tile;
        const auto [kb, packed] = plan;
        if (trace && ith == 0) {
            GGML_LOG_INFO("ffn_trace: fused M=%zu K=%zu N=%zu kb=%zu\n", m, k, n, kb);
        }
        for (size_t mt = ith; mt < mt_count; mt += nth) {
            const size_t row = mt * m_tile;
            pack_a(packed + row * k, row, std::min(m_tile, m - row), 0, k, k);
        }
        ctx.runtime.sync();
        auto * b = tcm + padded * kb;
        for (size_t k0 = 0; k0 < k; k0 += kb) {
            const size_t kk = std::min(kb, k - k0);
            for (size_t mt = 0; mt < mt_count; ++mt) {
                // The shared A pack is [M/16][K/8][16][8].
                const auto * src = packed + mt * m_tile * k + k0 * m_tile;
                std::memcpy(tcm + mt * m_tile * kb, src, kk * m_tile * sizeof(_Float16));
            }
            for (size_t task = ith; task < 2 * nt_count; task += nth) {
                const size_t nt = task % nt_count;
                const auto & proj = task < nt_count ? problem : second;
                pack_b(b, proj.weight, nt, k0, kk);
                for (size_t mt = 0; mt < mt_count; ++mt) {
                    compute_tile(tcm + mt * m_tile * kb, b, proj.output, mt * m_tile, nt, k0, kk);
                }
            }
        }
    }
};

template <typename Kernel> struct dense_gemm {
    const dense_problem & problem;
    gemm_context & ctx;
    const dense_plan & plan;
    const int64_t m = problem.shape.m;
    const int64_t n = problem.shape.n;
    const int64_t k = plan.layout.k_pad;
    const int64_t m_pad = plan.layout.m_pad;
    _Float16 * const a = plan.a;

    // Per-worker scratch is [K block of B][N panels of F32 sums], in TCM when possible.
    void run_blocked() const {
        const int64_t kc = plan.kc;
        const int64_t nb = plan.panels;
        auto * b = plan.b;
        auto * tiles = plan.tiles;
        const int64_t panels = (n + 31) / 32;
        const int64_t p_end  = panels * (ctx.ith + 1) / ctx.nth;
        for (int64_t p = panels * ctx.ith / ctx.nth; p < p_end; p += nb) {
            const int64_t count = std::min(nb, p_end - p);
            for (int64_t k0 = 0; k0 < k; k0 += kc) {
                const int64_t kb = std::min(kc, k - k0);
                for (int64_t q = 0; q < count; ++q) {
                    const int64_t j    = (p + q) * 32;
                    const int     cols = int(std::min<int64_t>(32, n - j));
                    Kernel::pack_b(b, problem.weight, problem.shape.k, j, cols, k0, kb);
                    float * tile = tiles + q * m_pad * 32;
                    for (int64_t i = 0; i < m; i += 16) {
                        // packed A is [k/8][16][8] per M panel: 16 F16 per unit of K
                        _Float16 *   ai   = a + i * k + k0 * 16;
                        const size_t rows = (size_t) std::min<int64_t>(16, m - i);
                        Kernel::run(kb, ai, b, tile + i * 32, rows, 32, 32, k0 != 0);
                    }
                }
            }
            for (int64_t q = 0; q < count; ++q) {
                const int64_t j = (p + q) * 32;
                Kernel::store(tiles + q * m_pad * 32, problem.output, j, m, std::min<int64_t>(32, n - j));
            }
        }
    }

    void run() const {
        const size_t ldc = problem.output.stride_bytes / sizeof(float);
        for (int64_t i = ctx.ith * 16; i < m; i += ctx.nth * 16) {
            Kernel::pack_a(a + i * k, problem.input, problem.shape.k, i, int(std::min<int64_t>(16, m - i)));
        }
        ctx.runtime.sync();
        if (plan.tiles) {
            run_blocked();
            return;
        }
        auto * b = plan.b;
        for (int64_t j = ctx.ith * 32; j < n; j += ctx.nth * 32) {
            const int cols = int(std::min<int64_t>(32, n - j));
            Kernel::pack_b(b, problem.weight, problem.shape.k, j, cols, 0, k);
            for (int64_t i = 0; i < m; i += 16) {
                Kernel::run(k, a + i * k, b, problem.output.data.data() + i * ldc + j,
                            size_t(std::min<int64_t>(16, m - i)), cols, ldc, false);
            }
        }
    }
};

template <typename Kernel, typename A, typename B, typename C>
bool complete(const gemm_problem<A, B, C> & problem, gemm_context & ctx, epilogue_params params) {
    if constexpr (native_output_v<C> && !Kernel::fused_epilogue) {
        finish(problem.shape, problem.output, params, ctx);
    }
    return true;
}

template <typename Kernel, typename View>
bool run_small_m(const quant_problem<q41_block, View> & problem, gemm_context & ctx, epilogue_params params) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    if (!detail::use_small_m(shape, input.is_2d)) {
        return false;
    }
    const bool fixed = weight.mode == q41_zero_point_mode::fixed_8;
    const auto plan = plan_small_m(shape, input.is_2d, fixed, ctx.tcm.size);
    if (!ctx.workspace.data.data() || ctx.workspace.size < plan.workspace_bytes) {
        return false;
    }
    small_m_gemm<View, Kernel>{ problem, ctx, params }.run(plan);
    return complete<Kernel>(problem, ctx, params);
}

template <typename Kernel, typename Block, typename View>
bool run_int8(const quant_problem<Block, View> & problem, gemm_context & ctx, epilogue_params params) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    const int8_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
    if (__riscv_vlenb() != 128 || uintptr_t(ctx.tcm.data.data()) % alignof(panel_state) ||
        !schedule.supported(input.is_2d, weight.standalone, gemm_traits<Block>::block_k)) {
        return false;
    }
    const int8_gemm<View, Kernel> executor{ input, output, ctx, params, schedule };
    if constexpr (std::is_same_v<Block, q41_block>) {
        executor.run(weight, schedule.plan_q41());
    } else {
        const auto plan = schedule.plan_q51();
        if (!plan.a) {
            return false;
        }
        executor.run(weight, plan);
    }
    return complete<Kernel>(problem, ctx, params);
}

template <typename Kernel, typename Stream, typename View>
bool run_f16(const quant_problem<q41_block, View> & problem, gemm_context & ctx, epilogue_params params) {
    const auto & shape = problem.shape;
    const f16_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
    if (schedule.k_capacity(m_tile) < q41_k || !a_panel::is_aligned(ctx.tcm.data.data())) {
        return false;
    }
    const auto plan = schedule.plan(native_output_v<View>);
    const auto executor = [&] { return f16_gemm<View, Kernel>{ problem, ctx, params }; };
    switch (plan.path) {
        case f16_path::split_n:
        case f16_path::split_n_blocked: executor().split_n(plan); break;
        case f16_path::split_mn:        executor().split_mn(plan); break;
        case f16_path::paired_k:        executor().paired_k(plan); break;
        case f16_path::split_k:         executor().split_k(plan); break;
        case f16_path::stream_k: {
            const Stream kernel(problem.weight.mode, ctx, plan.kb);
            run_tiles(kernel, problem, ctx, params);
            return complete<Stream>(problem, ctx, params);
        }
    }
    return complete<Kernel>(problem, ctx, params);
}

template <typename Kernel>
bool run_dense(const dense_problem & problem, gemm_context & ctx, epilogue_params params) {
    const auto plan = plan_dense(problem.shape, problem.weight.col, ctx);
    if (!plan.a) {
        return false;
    }
    dense_gemm<Kernel>{ problem, ctx, plan }.run();
    return complete<Kernel>(problem, ctx, params);
}

template <arch Arch, compute_type Compute, typename Problem> struct kernel_selection;

template <typename View, typename E>
struct kernel_selection<arch::IME2, compute_type::W8A8, quant_problem<q41_block, View, E>> {
    static constexpr auto run = run_int8<int8_kernel<View>, q41_block, View>;
};

template <typename View, typename E>
struct kernel_selection<arch::IME2, compute_type::W8A8, quant_problem<q51_block, View, E>> {
    static constexpr auto run = run_int8<int8_kernel<View>, q51_block, View>;
};

template <typename View, typename E>
struct kernel_selection<arch::IME2, compute_type::W16A16, quant_problem<q41_block, View, E>> {
    using kernel = f16_kernel<View>;
    static constexpr auto run = run_f16<kernel, stream_k_kernel<View>, View>;
};

template <typename E>
struct kernel_selection<arch::IME2, compute_type::W16A16,
                        gemm_problem<row_major_view<const _Float16>, _Float16, row_major_view<float>, E>> {
    static constexpr auto run = run_dense<dense_kernel>;
};

template <auto Run, typename A, typename B, typename C>
bool dispatch(const gemm_problem<A, B, C> & problem, gemm_context & ctx, epilogue_params params) {
    const auto & shape = problem.shape;
    if (!validate_shape(shape, ctx)) {
        return false;
    }
    if (!shape.m || !shape.n) {
        return true;
    }
    return validate_scratch(ctx) && validate_operands(problem, ctx, params) && Run(problem, ctx, params);
}

template <auto Run, typename A, typename B, typename C, typename E>
bool dispatch(const gemm_problem<A, B, C, E> & problem, gemm_context & ctx) {
    if constexpr (std::is_same_v<E, epilogue_none>) {
        return dispatch<Run>(problem, ctx, {});
    } else {
        epilogue_params params;
        if constexpr (std::is_same_v<E, epilogue_rmsnorm>) {
            params.norm = &problem.epilogue;
        } else {
            params.silu = true;
            if constexpr (is_swiglu_v<E>) {
                params.up = &problem.epilogue.up;
            }
        }
        return dispatch<Run, A, B, C>({ problem.shape, problem.input, problem.weight, problem.output }, ctx, params);
    }
}

}  // namespace

q8_ime2_result gemm_q8_ime2(gemm_shape shape, const float * input, const uint8_t * weight, float * output,
                            int64_t row_stride_a, int64_t row_stride_b, const gemm_context & ctx) {
    if (!ctx.tcm.data.data() || !shape.k || shape.k % QK8_0 || ctx.nth != q8_ime2_plan::workers) {
        return { 0, q8_ime2_plan::panel_cols, false, false, false };
    }
    constexpr int64_t group = q8_ime2_plan::workers * q8_ime2_plan::kernel_rows;
    const int64_t m = shape.m;
    const int64_t head_m = m > group ? m - m % group : m;
    const auto plan = plan_q8_ime2(head_m, shape.n, shape.k / QK8_0, ctx.nth, row_stride_a, row_stride_b,
                                   GGML_PAD(m * row_stride_a, alignof(int64_t)), ctx.tcm.size);
    if (plan.tile_m == q8_ime2_plan::shared_a) {
        return { 0, plan.tile_n, plan.direct_b, plan.overlap_first, plan.overlap_tail };
    }
    run_q8_tiles(plan, head_m, shape.n, shape.k, input, weight, output, row_stride_a, row_stride_b, ctx);
    return { head_m, q8_ime2_plan::panel_cols, false, false, false };
}

size_t gemm_rope_workspace(size_t positions) {
    return scratch_bytes(positions, head_tile::stride_bytes, workspace_align - 1);
}

bool gemm_w8a8_rmsnorm_rope(const quant_problem<q41_block> & problem, const rmsnorm_rope_params & params, gemm_context & ctx) {
    using kernel = int8_kernel<row_major_view<float>>;
    constexpr size_t panels = head_dim / n_tile;
    if (!valid_rope_inputs(problem, params, ctx) || __riscv_vlenb() != 128 ||
        uintptr_t(ctx.tcm.data.data()) % pack_align || ctx.tcm.size < head_tile::storage_bytes) {
        return false;
    }
    const auto & shape  = problem.shape;
    const auto & input  = problem.input;
    const auto & weight = problem.weight;
    const auto & output = problem.output;
    const int8_schedule schedule{ shape, ctx.nth, ctx.tcm.size - head_tile::storage_bytes, ctx.workspace };
    auto * workspace = aligned_workspace(ctx.workspace, params.position_count, head_tile::stride_bytes);
    if (!workspace || !schedule.supported(input.is_2d, weight.standalone, q41_k)) {
        return false;
    }
    // A complete head tile requires all four N32 weight panels to be resident.
    const bool resident = schedule.tcm_size >= schedule.tile_bytes + panels * schedule.panel_bytes;
    if (!resident) {
        return false;
    }

    const size_t heads = shape.n / head_dim;
    const size_t lanes = std::min<size_t>(heads, ctx.nth);
    const size_t lane = ctx.ith % lanes;
    const size_t group = ctx.ith / lanes;
    const size_t groups = (ctx.nth - 1 - lane) / lanes + 1;
    const size_t first = schedule.mt * group / groups;
    const size_t end = schedule.mt * (group + 1) / groups;
    const size_t angle_bytes = params.position_count * head_tile::stride_bytes;
    const size_t total = scratch_bytes(schedule.mt, schedule.tile_bytes, angle_bytes);
    const bool share_a = heads > 1 && total && aligned_workspace(ctx.workspace, 1, total);
    auto * angles = reinterpret_cast<float *>(workspace);
    prepare_rope_angles(params, angles, ctx);
    auto * shared = workspace + angle_bytes;
    if (share_a) {
        for (size_t m = ctx.ith; m < schedule.mt; m += ctx.nth) {
            auto * a = shared + m * schedule.tile_bytes;
            kernel::pack_a(input, m, shape.k, a, reinterpret_cast<float *>(a + m_tile * shape.k));
        }
    }
    ctx.runtime.sync();

    // Worker TCM: [one complete head tile][A and row scales][four resident B panels or one streaming slot].
    auto * scratch = ctx.tcm.data.data();
    auto * a = scratch + head_tile::storage_bytes;
    auto * scales = reinterpret_cast<float *>(a + m_tile * shape.k);
    auto * b = a + schedule.tile_bytes;
    const auto chain = make_tile_chain<head_tile>(rmsnorm_rope_stage{ params, angles });
    for (size_t head = lane; head < heads && first < end; head += lanes) {
        bool hp[panels];
        if (resident) {
            for (size_t j = 0; j < panels; ++j) {
                hp[j] = kernel::pack_b(weight, head * panels + j, shape.k, b + j * schedule.panel_bytes);
            }
        }
        for (size_t m = first; m < end; ++m) {
            const tile_region region{ m * m_tile, 0, m_tile, head_dim, shape.m, head_dim };
            const auto produce = [&](const head_tile & tile) {
                if (share_a) {
                    rvv::memcpy1d(a, shared + m * schedule.tile_bytes, schedule.tile_bytes);
                } else {
                    kernel::pack_a(input, m, shape.k, a, scales);
                }
                const f32_output dst{ row_major_view<float>(tile.data), head_tile::stride_bytes };
                for (size_t j = 0; j < panels; ++j) {
                    auto * panel = resident ? b + j * schedule.panel_bytes : b;
                    const bool direct = resident ? hp[j] : kernel::pack_b(weight, head * panels + j, shape.k, panel);
                    kernel::run(a, panel, scales, shape.k, direct, { dst, {}, 0, j, m_tile, n_tile });
                }
            };
            const auto store = [&](const head_tile & tile) {
                for (size_t i = 0; i < tile.region.rows; ++i) {
                    auto * dst = tile_address(output, tile.region.row + i, head * panels).data();
                    rvv::memcpy1d(dst, tile.data + i * head_dim, head_tile::stride_bytes);
                }
            };
            GGML_ASSERT(chain.run_in_tcm(scratch, head_tile::storage_bytes, region, produce, store));
        }
    }
    return true;
}

size_t gemm_q41_workspace(gemm_shape shape, bool is_2d, int n_threads) {
    if (n_threads <= 0 || shape.m > INT32_MAX || shape.n > INT32_MAX || !shape.k || shape.k > INT32_MAX) {
        return 0;
    }
    const size_t mt = div_round_up(shape.m, m_tile);
    const size_t nt = div_round_up(shape.n, n_tile);
    const size_t partials = partials_bytes(mt, nt, n_threads, max_paired_workers * sizeof(uint64_t));
    if (mt && nt && !partials) {
        return 0;
    }
    const size_t gemv = plan_small_m(shape, is_2d, false, 0).workspace_bytes;
    return std::max(partials, GGML_PAD(gemv, sizeof(int64_t)));
}

size_t gemm_f16_ffn_workspace(gemm_shape shape) {
    return ffn_pack_bytes(shape);
}

size_t dense_f16_workspace(int n_threads, size_t m, size_t k) {
    const size_t bytes = n_threads > 0 ? dense_layout(n_threads, m, k).bytes : 0;
    return bytes ? scratch_bytes(1, bytes, workspace_align - 1) : 0;
}

bool gemm_dispatch_ffn(const quant_problem<q41_block> (&problems)[2], gemm_context & ctx, bool trace) {
    if (!validate_scratch(ctx) || !validate_ffn(problems, ctx)) {
        return false;
    }
    const auto plan = plan_ffn({ problems[0].shape, ctx.nth, ctx.tcm.size, ctx.workspace });
    if (!plan.packed) {
        return false;
    }
    using kernels = kernel_selection<arch::IME2, compute_type::W16A16, quant_problem<q41_block>>;
    f16_gemm<row_major_view<float>, kernels::kernel>{ problems[0], ctx, {} }.ffn(problems[1], plan, trace);
    return true;
}

namespace detail {

template <arch Arch, compute_type Compute, typename Problem>
bool execute(const Problem & problem, gemm_context & ctx) {
    return dispatch<kernel_selection<Arch, Compute, Problem>::run>(problem, ctx);
}

template <typename View, typename E>
bool execute_small_m(const quant_problem<q41_block, View, E> & problem, gemm_context & ctx) {
    return dispatch<run_small_m<small_m_kernel<View>, View>>(problem, ctx);
}

#define INSTANTIATE_QUANT(View, E) \
    template bool execute_small_m(const quant_problem<q41_block, View, E> &, gemm_context &); \
    template bool execute<arch::IME2, compute_type::W8A8>(const quant_problem<q41_block, View, E> &, gemm_context &); \
    template bool execute<arch::IME2, compute_type::W8A8>(const quant_problem<q51_block, View, E> &, gemm_context &); \
    template bool execute<arch::IME2, compute_type::W16A16>(const quant_problem<q41_block, View, E> &, gemm_context &)

#define INSTANTIATE_ELEMENTWISE(View) \
    INSTANTIATE_QUANT(View, epilogue_none); \
    INSTANTIATE_QUANT(View, epilogue_silu); \
    INSTANTIATE_QUANT(View, epilogue_swiglu<row_major_view<const float>>)

INSTANTIATE_ELEMENTWISE(row_major_view<float>);
INSTANTIATE_ELEMENTWISE(row_major_view<_Float16>);
INSTANTIATE_ELEMENTWISE(tile_8x8_view<float>);
INSTANTIATE_ELEMENTWISE(tile_8x8_view<_Float16>);
INSTANTIATE_QUANT(row_major_view<float>, epilogue_rmsnorm);

#undef INSTANTIATE_ELEMENTWISE
#undef INSTANTIATE_QUANT

#define INSTANTIATE_DENSE(E) \
    template bool execute<arch::IME2, compute_type::W16A16>( \
        const gemm_problem<row_major_view<const _Float16>, _Float16, row_major_view<float>, E> &, gemm_context &)

INSTANTIATE_DENSE(epilogue_none);
INSTANTIATE_DENSE(epilogue_silu);
INSTANTIATE_DENSE(epilogue_swiglu<row_major_view<const float>>);
INSTANTIATE_DENSE(epilogue_rmsnorm);

#undef INSTANTIATE_DENSE

}  // namespace detail

}  // namespace spacemit_kernels::kernel_entry::gemm
#endif  // RISCV64_SPACEMIT_IME2
