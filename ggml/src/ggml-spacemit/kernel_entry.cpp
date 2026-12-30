#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "kernel_entry.h"

#include "ggml-impl.h"
#include "repack.h"
#include "rvv_kernels.h"
#include "spe_kernels.h"
#include <riscv_vector.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

namespace spacemit_kernels::kernel_entry::gemm {

namespace {

template <typename Block, typename Output = row_major_view<float>>
using quant_problem = gemm_problem<row_major_view<const float>, Block, Output>;

using dense_problem = gemm_problem<row_major_view<const _Float16>, _Float16, row_major_view<float>>;

using f32_input  = gemm_input<row_major_view<const float>>;
using f32_output = gemm_output<row_major_view<float>>;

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
    return count <= (SIZE_MAX - overhead) / stride ? count * stride + overhead : 0;
}

namespace validate {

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

inline bool shape_ok(gemm_shape shape, const gemm_context & ctx) {
    return ctx.nth && ctx.ith < ctx.nth && shape.k && shape.m <= INT32_MAX && shape.n <= INT32_MAX && shape.k <= INT32_MAX;
}

template <typename Input, typename Output>
size_t checked_output_span(gemm_shape shape, const gemm_input<Input> & input,
                           const gemm_output<Output> & output, const gemm_buffer & workspace) {
    const size_t src_bytes = span_bytes(input.data, input.stride_bytes, shape.m, shape.k);
    const size_t dst_bytes = span_bytes(output.data, output.stride_bytes, shape.m, shape.n);
    if (!src_bytes || !dst_bytes || overlaps(input.data.data(), src_bytes, output.data.data(), dst_bytes) ||
        overlaps(workspace.data.data(), workspace.size, output.data.data(), dst_bytes)) {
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
bool weight(const quant_problem<Block, View> & problem, size_t dst_bytes) {
    const size_t bytes = quant_weight_span(problem.weight, problem.shape);
    return bytes && !overlaps(problem.weight.data, bytes, problem.output.data.data(), dst_bytes);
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

bool epilogue(detail::epilogue_params params, gemm_shape shape, const void * dst, size_t dst_bytes) {
    if (params.norm) {
        return params.norm->eps > 0 && !overlaps(params.norm->weight, shape.n * sizeof(float), dst, dst_bytes);
    }
    if (params.up) {
        const size_t bytes = span_bytes(params.up->data, params.up->stride_bytes, shape.m, shape.n);
        return bytes && !overlaps(params.up->data.data(), bytes, dst, dst_bytes);
    }
    return true;
}

bool weight(const dense_problem & problem, size_t dst_bytes) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    if (shape.k != 9 && shape.k % 8) {
        return false;
    }
    const auto * col = weight.col;
    const size_t bytes = col ? image_span(*col, shape) :
        span_bytes(row_major_view<const _Float16>(weight.data), weight.stride_bytes, shape.n, shape.k);
    const auto * data = col ? static_cast<const void *>(col->image.data()) : weight.data;
    return bytes && !overlaps(data, bytes, output.data.data(), dst_bytes);
}

bool ffn(const quant_problem<q41_block> (&problems)[2], const gemm_context & ctx) {
    const auto & [first, second] = problems;
    const auto & input = first.input;
    const auto & other = second.input;
    const auto [m, n, k] = first.shape;
    const auto & shape = second.shape;
    const auto mode = first.weight.mode;
    if (mode != q41_zero_point_mode::fixed_8 || second.weight.mode != mode || !input.is_2d || !other.is_2d ||
        input.data.data() != other.data.data() || input.stride_bytes != other.stride_bytes ||
        m != shape.m || n != shape.n || k != shape.k || !m || !n || n % n_tile || k % q41_k ||
        !shape_ok(shape, ctx) || !ctx.tcm.data.data() || !a_panel::is_aligned(ctx.tcm.data.data())) {
        return false;
    }
    const size_t c0 = checked_output_span(shape, input, first.output, ctx.workspace);
    const size_t c1 = checked_output_span(shape, input, second.output, ctx.workspace);
    const size_t w0 = quant_weight_span(first.weight, shape);
    const size_t w1 = quant_weight_span(second.weight, shape);
    const auto * dst0 = first.output.data.data();
    const auto * dst1 = second.output.data.data();
    if (!c0 || !c1 || !w0 || !w1 || overlaps(dst0, c0, dst1, c1) ||
        overlaps(dst0, c0, first.weight.data, w0) || overlaps(dst0, c0, second.weight.data, w1) ||
        overlaps(dst1, c1, first.weight.data, w0) || overlaps(dst1, c1, second.weight.data, w1)) {
        return false;
    }
    return true;
}

}  // namespace validate

namespace planning {

inline int8_t * aligned_workspace(gemm_buffer workspace, size_t count, size_t stride) {
    const size_t bytes = scratch_bytes(count, stride, workspace_align - 1);
    if (!workspace.data.data() || !bytes || bytes > workspace.size) {
        return nullptr;
    }
    return reinterpret_cast<int8_t *>(GGML_PAD(uintptr_t(workspace.data.data()), workspace_align));
}

inline size_t partials_bytes(size_t mt, size_t nt, size_t slices, size_t table_bytes = 0) {
    if (!mt || !nt || mt > SIZE_MAX / nt / partial_tile_bytes) {
        return 0;
    }
    return scratch_bytes(slices, mt * nt * partial_tile_bytes, pack_align + table_bytes);
}

inline bool use_m4(gemm_shape shape, bool is_2d) {
    return is_2d && shape.m >= 2 && shape.m <= 4 && shape.k > 0 && shape.k % q41_k == 0;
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
    if (use_m4(shape, is_2d)) {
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
};

struct int8_partition {
    size_t m_first;
    size_t m_end;
    size_t n_first;
    size_t n_end;
    size_t lane;
    size_t lanes;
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

    int8_t * plan_q51(bool is_2d, bool standalone) const {
        return k64 && supported(is_2d, standalone, gemm_traits<q51_block>::block_k) ?
               aligned_workspace(workspace, mt, tile_bytes) : nullptr;
    }

    int8_q41_plan plan_q41() const {
        // A K32 panel can also hold the per-column FP32 fallback (K is a multiple of 64).
        static_assert(hp_k * sizeof(_Float16) >= n_tile * sizeof(float), "K32 panel must fit fallback scales");
        // Share B only for multiple M rounds. PP128's single-round A exchange cannot overlap it.
        // The shared panels and their per-panel HP flags live until the graph's node barrier.
        const size_t state_offset = (tcm_size - sizeof(panel_state)) & ~(alignof(panel_state) - 1);
        const size_t local_tiles = (tcm_size - panel_bytes) / tile_bytes;
        auto *       cache       = k64 && mt > local_tiles * nth ?
                                       aligned_workspace(workspace, nt, panel_bytes + 1) : nullptr;
        size_t       capacity    = cache ? tcm_size / tile_bytes : local_tiles;
        const size_t target_groups = shape.m >= 2048 ? 8 : shape.m >= 256 ? 4 : 2;
        const bool   split_by_m    = k64 && nth == 8 && mt >= target_groups && nt >= 8 / target_groups;
        size_t       groups        = split_by_m ? target_groups : 1;
        if (!split_by_m) {
            while (groups < nth && (groups * capacity < mt || nth / groups > nt)) {
                do {
                    ++groups;
                } while (nth % groups);
            }
        }
        // With one M16 tile per worker, partition packing independently of GEMM.
        const bool pp128 = nth == 8 && mt == 8 && nt >= 8;
        auto * shared_a = pp128 && groups * capacity >= mt ? aligned_workspace(workspace, mt, tile_bytes) : nullptr;
        if (pp128 && !shared_a && !split_by_m) {
            groups = std::max(groups, size_t(4));
        }

        const size_t lanes = nth / groups;
        // TCM: [one or two N32 panels][A tiles][A scales][pair state].
        const bool can_pair = k64 && nth == 8 && groups >= 2 && nt >= 2 * lanes &&
                              state_offset >= panel_bytes + local_tiles * tile_bytes;
        bool ping_pong = false;
        int8_t ** bases = nullptr;
        if (can_pair && !cache && mt == 32 && (k == 2048 || k == 3072) && groups * capacity >= mt) {
            bases = reinterpret_cast<int8_t **>(aligned_workspace(workspace, nth, sizeof(int8_t *)));
        } else if (can_pair && cache && local_tiles >= 5 && mt % groups == 0 && nt % (2 * lanes) == 0) {
            const size_t offset = (nt * (panel_bytes + 1) + 127) & ~size_t(127);
            if (offset <= workspace.size && workspace.size - offset >= 127 + nth * sizeof(int8_t *)) {
                const size_t tiles      = mt / groups;
                const size_t rounds     = (tiles + local_tiles - 1) / local_tiles;
                const size_t dual_tiles = (state_offset - 2 * panel_bytes) / tile_bytes;
                ping_pong = dual_tiles * rounds >= tiles;
                capacity  = ping_pong ? dual_tiles : local_tiles;
                bases     = reinterpret_cast<int8_t **>(cache + offset);
            }
        }
        return { groups, capacity, shared_a, ping_pong, cache, bases, state_offset };
    }

    int8_partition partition(const int8_q41_plan & plan, size_t ith, int8_t * tcm) const {
        const size_t lanes = nth / plan.groups;
        const size_t group = plan.bases ? (ith / 2 / lanes) * 2 + (ith & 1) : ith / lanes;
        const size_t lane  = plan.bases ? ith / 2 % lanes : ith % lanes;
        const size_t slots = plan.cache && !plan.bases ? 0 : (plan.ping_pong ? 2 : 1);
        auto * a = tcm + panel_bytes * slots;
        auto * scales = reinterpret_cast<float *>(a + plan.capacity * m_tile * k);
        return { mt * group / plan.groups, mt * (group + 1) / plan.groups,
                 nt * lane / lanes, nt * (lane + 1) / lanes, lane, lanes, a, scales };
    }
};

enum class f16_path { split_n, split_n_blocked, split_mn, paired_k, split_k, stream_k };

struct f16_plan {
    f16_path path;
    size_t kb;
    size_t m_block = 0;
    size_t m_blocks = 0;
    size_t n_parts = 0;
    size_t slices = 0;
    size_t slots = 0;
    _Float16 * partials = nullptr;
};

struct quant_f16_schedule {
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

        plan = { f16_path::paired_k, ks, m_fit, 0, 0, groups, slots, shared };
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
                    return { f16_path::split_n, pitch };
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
    return GGML_PAD(shape.m, m_tile) * shape.k * sizeof(_Float16) + pack_align - 1;
}

struct ffn_plan {
    size_t kb;
    _Float16 * packed;
};

inline ffn_plan plan_ffn(const quant_f16_schedule & schedule) {
    const size_t kb = schedule.k_capacity(schedule.mt_count * m_tile);
    const auto & ws = schedule.workspace;
    if (kb < q41_k || !ws.data.data() || ws.size < ffn_pack_bytes(schedule.shape)) {
        return {};
    }
    return { kb, reinterpret_cast<_Float16 *>(GGML_PAD(uintptr_t(ws.data.data()), pack_align)) };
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
    const size_t bytes = scratch_bytes(nth, worker_bytes, workspace_align - 1 + m_pad * k_pad * sizeof(_Float16));
    return { m_pad, k_pad, worker_bytes, bytes };
}

struct dense_plan {
    dense_workspace_layout layout;
    _Float16 * a;
    size_t kc;
    size_t tcm_panels;
};

inline dense_plan plan_dense(gemm_shape shape, const gemm_im2col_3x3 * col, const gemm_context & ctx) {
    const auto layout = dense_layout(ctx.nth, shape.m, shape.k);
    if (!layout.bytes || ctx.workspace.size < layout.bytes) {
        return {};
    }
    auto * a = reinterpret_cast<_Float16 *>(aligned_workspace(ctx.workspace, layout.m_pad * layout.k_pad, sizeof(_Float16)));
    if (!a) {
        return {};
    }
    size_t kc = dense_f16_k_block(layout.k_pad, layout.m_pad);
    if (col) {
        kc = col->channels == 1 ? layout.k_pad : std::max<size_t>(72, kc / 72 * 72);
    }
    const size_t panel_bytes = n_tile * kc * sizeof(_Float16);
    const size_t tile_bytes = layout.m_pad * n_tile * sizeof(float);
    const size_t panels = ctx.tcm.data.data() && ctx.tcm.size >= panel_bytes + tile_bytes ?
                          (ctx.tcm.size - panel_bytes) / tile_bytes : 0;
    return { layout, a, kc, panels };
}

}  // namespace planning

}  // namespace

size_t gemm_q41_workspace(gemm_shape shape, bool is_2d, int n_threads) {
    GGML_ASSERT(n_threads > 0);
    const size_t mt = div_round_up(shape.m, m_tile);
    const size_t nt = div_round_up(shape.n, n_tile);
    const size_t partials = planning::partials_bytes(mt, nt, n_threads, max_paired_workers * sizeof(uint64_t));
    GGML_ASSERT(!mt || !nt || partials);
    const size_t gemv = planning::plan_small_m(shape, is_2d, false, 0).workspace_bytes;
    return std::max(partials, GGML_PAD(gemv, sizeof(int64_t)));
}

size_t gemm_f16_ffn_workspace(gemm_shape shape) {
    return planning::ffn_pack_bytes(shape);
}

size_t dense_f16_workspace(int n_threads, size_t m, size_t k) {
    return planning::dense_layout(n_threads, m, k).bytes;
}

namespace {

namespace output {

void finish(gemm_shape shape, const f32_output & output, detail::epilogue_params params, gemm_context & ctx);

}  // namespace output

namespace execute {

template <typename View> struct int8_gemm;
template <typename View> struct f16_gemm;

template <typename View>
void small_m(const quant_problem<q41_block, View> & problem, gemm_context & ctx,
             detail::epilogue_params params, const planning::small_m_plan & plan);
void dense_f16(const dense_problem & problem, gemm_context & ctx, const planning::dense_plan & plan);
void ffn(const quant_problem<q41_block> (&problems)[2], gemm_context & ctx, const planning::ffn_plan & plan, bool trace);

}  // namespace execute

bool int8_prefill_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT8_PREFILL");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

template <typename View>
bool route(const quant_problem<q41_block, View> & problem, gemm_context & ctx, detail::epilogue_params params) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    const auto mode = weight.mode;
    if (!ctx.tcm.data.data() || !ctx.tcm.size ||
        (mode != q41_zero_point_mode::fixed_8 && mode != q41_zero_point_mode::per_row)) {
        return false;
    }
    if (shape.m == 1 || planning::use_m4(shape, input.is_2d)) {
        const auto plan = planning::plan_small_m(shape, input.is_2d, mode == q41_zero_point_mode::fixed_8, ctx.tcm.size);
        if (!ctx.workspace.data.data() || ctx.workspace.size < plan.workspace_bytes) {
            return false;
        }
        execute::small_m(problem, ctx, params, plan);
        return true;
    }
    if (int8_prefill_enabled()) {
        const planning::int8_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
        if (schedule.supported(input.is_2d, weight.standalone, q41_k) && __riscv_vlenb() == 128) {
            const auto plan = schedule.plan_q41();
            execute::int8_gemm<View>{ input, output, ctx, params, schedule }.run(weight, plan);
            return true;
        }
    }
    const planning::quant_f16_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
    if (schedule.k_capacity(m_tile) < q41_k || !a_panel::is_aligned(ctx.tcm.data.data())) {
        return false;
    }
    const auto plan = schedule.plan(native_output_v<View>);
    execute::f16_gemm<View>{ problem, ctx, params }.run(plan);
    return true;
}

template <typename View>
bool route(const quant_problem<q51_block, View> & problem, gemm_context & ctx, detail::epilogue_params params) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    if (!ctx.tcm.data.data() || !int8_prefill_enabled()) {
        return false;
    }
    const planning::int8_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
    const auto plan = schedule.plan_q51(input.is_2d, weight.standalone);
    if (!plan || __riscv_vlenb() != 128) {
        return false;
    }
    execute::int8_gemm<View>{ input, output, ctx, params, schedule }.run(weight, plan);
    return true;
}

bool route(const dense_problem & problem, gemm_context & ctx, detail::epilogue_params) {
    const auto plan = planning::plan_dense(problem.shape, problem.weight.col, ctx);
    if (!plan.a) {
        return false;
    }
    execute::dense_f16(problem, ctx, plan);
    return true;
}

}  // namespace

template <typename A, typename B, typename C>
bool detail::dispatch(const gemm_problem<A, B, C> & problem, gemm_context & ctx, detail::epilogue_params params) {
    const auto & shape = problem.shape;
    const auto & dst = problem.output;
    ctx.retain_a = false;
    if (!validate::shape_ok(shape, ctx)) {
        return false;
    }
    if (!shape.m || !shape.n) {
        return true;
    }
    const size_t bytes = validate::checked_output_span(shape, problem.input, dst, ctx.workspace);
    if (!bytes || !validate::weight(problem, bytes) || !validate::epilogue(params, shape, dst.data.data(), bytes)) {
        return false;
    }
    if (!route(problem, ctx, params)) {
        return false;
    }
    if constexpr (native_output_v<C>) {
        output::finish(shape, dst, params, ctx);
    }
    return true;
}

bool gemm_dispatch_ffn(const quant_problem<q41_block> (&problems)[2], gemm_context & ctx, bool trace) {
    ctx.retain_a = false;
    if (!validate::ffn(problems, ctx)) {
        return false;
    }
    const auto plan = planning::plan_ffn({ problems[0].shape, ctx.nth, ctx.tcm.size, ctx.workspace });
    if (!plan.packed) {
        return false;
    }
    execute::ffn(problems, ctx, plan, trace);
    return true;
}

namespace {

namespace output {

void finish_row(float * dst, size_t n, const float * up) {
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

void finish_row(float * dst, size_t n, epilogue_rmsnorm norm) {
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

const float * up_at(const detail::epilogue_params & params, size_t row, size_t col) {
    return params.up ? params.up->data.tile_ptr_strided(row, col, params.up->stride_bytes / sizeof(float)) : nullptr;
}

inline row_major_view<float> output_tile(const f32_output & output, size_t row, size_t nt) {
    auto * base = reinterpret_cast<uint8_t *>(output.data.data()) + row * output.stride_bytes;
    return row_major_view<float>(reinterpret_cast<float *>(base) + nt * n_tile);
}

// A non-native store owns one completed tile, never a partial K slice.
template <typename View, typename Compute>
void write_tile(const gemm_output<View> & output, const detail::epilogue_params & params, size_t row, size_t nt,
                size_t rows, size_t cols, Compute compute) {
    if constexpr (native_output_v<View>) {
        compute(f32_output{ output_tile(output, row, nt), output.stride_bytes });
    } else {
        alignas(pack_align) float tile[m_tile * n_tile];
        compute(f32_output{ row_major_view<float>(tile), n_tile * sizeof(float) });
        const size_t col = nt * n_tile;
        const size_t stride = output.stride_bytes / View::tile_bytes;
        for (size_t r = 0; r < rows; ++r) {
            if (params.silu) {
                finish_row(tile + r * n_tile, cols, up_at(params, row + r, col));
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

void finish(gemm_shape shape, const f32_output & output, detail::epilogue_params params, gemm_context & ctx) {
    if (!params.silu && !params.norm) {
        return;
    }
    ctx.runtime.sync();
    for (size_t row = ctx.ith; row < shape.m; row += ctx.nth) {
        float * dst = output.data.tile_ptr_strided(row, 0, output.stride_bytes / sizeof(float));
        if (params.norm) {
            finish_row(dst, shape.n, *params.norm);
        } else {
            finish_row(dst, shape.n, up_at(params, row, 0));
        }
    }
}

}  // namespace output

namespace ukernel {

using rvv::quantize_a_i8_r1;
using ime2::expand_q8_gemv_a;
using ime2::pack_q8_rows_m4;
using ime2::pack_q8_rows_m16;
using ime2::pack_int8_prefill_b_n32;

struct small_m_kernels {
    decltype(&ime2::gemm_kernel_i8i4_m4_q40)          m4;
    decltype(&ime2::gemm_kernel_i8i4_m1_q40)          m1;
    decltype(&ime2::gemm_kernel_i8i4_m1_q40_expanded) m1_expanded;

    explicit small_m_kernels(q41_zero_point_mode mode) {
        const bool fixed = mode == q41_zero_point_mode::fixed_8;
        m4          = fixed ? ime2::gemm_kernel_i8i4_m4_q40 : ime2::gemm_kernel_i8i4_m4_q41;
        m1          = fixed ? ime2::gemm_kernel_i8i4_m1_q40 : ime2::gemm_kernel_i8i4_m1_q41;
        m1_expanded = fixed ? ime2::gemm_kernel_i8i4_m1_q40_expanded : ime2::gemm_kernel_i8i4_m1_q41_expanded;
    }
};

void int8(const int8_t * a, const int8_t * b, const float * scales, size_t k, f32_output tile, bool direct) {
    auto * out = reinterpret_cast<uint8_t *>(tile.data.data());
    ime2::gemm_int8_prefill_m16n32(a, b, k, out, tile.stride_bytes, scales, direct);
}

struct f16_packs {
    spe::spekernel::spe_pack_cast_function_def cast_a;
    spe::spekernel::spe_pack_cast_function_def dequant_b;

    explicit f16_packs(q41_zero_point_mode mode) {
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

const f16_packs & get_f16_packs(q41_zero_point_mode mode) {
    if (mode == q41_zero_point_mode::fixed_8) {
        static const f16_packs fixed(q41_zero_point_mode::fixed_8);
        return fixed;
    }
    static const f16_packs dynamic(q41_zero_point_mode::per_row);
    return dynamic;
}

static strides output_stride(const f32_output & output) {
    return { int64_t(m_tile * output.stride_bytes), int64_t(output.stride_bytes) };
}

template <typename Output>
void quant_f16(const _Float16 * a, const _Float16 * b, Output out, const strides & stride,
               size_t rows, size_t cols, size_t kk, bool accumulate = false) {
    ime2::gemm_kernel(a_panel(a), { int64_t(kk * m_tile * sizeof(_Float16)), a_bytes },
                      b_panel(b), { int64_t(kk * n_tile * sizeof(_Float16)), b_bytes },
                      out, stride, rows, cols, kk, accumulate);
}

void reduce(const _Float16 * data, const strides & stride, f32_output tile, size_t slices, size_t rows, size_t cols) {
    ime2::reduce_kernel(c_slice(data), stride, tile.data, output_stride(tile), slices, rows, cols);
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
static void pack_f16_panel(_Float16 * dst, const _Float16 * src, size_t row_bytes, int64_t depth, int64_t start, int rows, int panel,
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
    pack_f16_rows_k8(dst, data + k0 * sizeof(_Float16), row_bytes, rows, (int) kb, panel);
}

// Columns [j, j + cols) of the im2col matrix (one column per output pixel), input channels
// [c0, c0 + cn), as one zero-padded [9 * cn / 8][32][8] panel packed from the im2col input.
// cn is a multiple of 8, or 1 for a single-channel input, whose nine taps pad to two K8 blocks.
static void pack_im2col_3x3_panel(_Float16 * dst, const gemm_im2col_3x3 & col, int64_t j, int cols, int64_t c0, int64_t cn) {
    const int64_t w  = col.width;
    const int64_t h  = col.height;
    const int64_t ow = col.out_width;
    const int64_t oh = col.out_height;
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
        runs[n_runs++] = { (const char *) col.image.data() + (row / oh) * col.batch_bytes, row % oh, ox, len, r };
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
            if (col.channel_bytes >= 8192 && c0 + g + c + 1 < col.channels) {
                for (int i = 0; i < n_runs; ++i) {
                    const run &  s     = runs[i];
                    const char * plane = s.plane + (c0 + g + c + 1) * col.channel_bytes;
                    for (int64_t y = std::max<int64_t>(0, 2 * s.oy - 1); y <= std::min<int64_t>(h - 1, 2 * s.oy + 1); ++y) {
                        const int64_t first = std::max<int64_t>(0, 2 * (int64_t) s.ox - 1);
                        const int64_t count = std::min<int64_t>(w - first, 2 * s.len + 1);
                        const char * row = plane + y * col.row_bytes + first * sizeof(float);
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
                    const float * in    = (const float *) (s.plane + (c0 + g + c) * col.channel_bytes + y * col.row_bytes) + 2 * s.ox;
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

void dense_f16(size_t k, _Float16 * a, _Float16 * b, float * dst, size_t rows, size_t cols, size_t ldc, bool accumulate) {
    if (accumulate) {
        ime2::gemm_kernel_f16f16f32_m16_vfwmadot_add(k, b, a, dst, rows, cols, ldc);
    } else {
        ime2::gemm_kernel_f16f16f32_m16_vfwmadot(k, b, a, dst, rows, cols, ldc);
    }
}

}  // namespace ukernel

namespace execute {

template <typename View>
void small_m(const quant_problem<q41_block, View> & problem, gemm_context & ctx,
             detail::epilogue_params params, const planning::small_m_plan & plan) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    const auto [m, n, k] = shape;
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const ukernel::small_m_kernels kernels(weight.mode);
    const size_t blocks = plan.blocks;
    const size_t row_bytes = plan.row_bytes;
    const size_t packed_offset = plan.packed_offset;
    constexpr size_t block_bytes = planning::small_m_plan::block_bytes;
    auto * quant_a = reinterpret_cast<uint8_t *>(ctx.workspace.data.data());

    if (packed_offset) {
        const size_t tasks = m * blocks;
        const size_t per_thread = div_round_up(tasks, nth);
        const size_t end = std::min((ith + 1) * per_thread, tasks);
        for (size_t task = ith * per_thread; task < end;) {
            const size_t row = task / blocks;
            const size_t kb0 = task % blocks;
            const size_t count = std::min(end - task, blocks - kb0);
            const auto * src = reinterpret_cast<const uint8_t *>(input.data.data()) + row * input.stride_bytes;
            ukernel::quantize_a_i8_r1(q41_k, reinterpret_cast<const float *>(src) + kb0 * q41_k,
                                      count * q41_k, quant_a + task * block_bytes);
            task += count;
        }
        ctx.runtime.sync();
        auto * packed = quant_a + packed_offset;
        const size_t kb0 = blocks * ith / nth;
        const size_t kb1 = blocks * (ith + 1) / nth;
        if (kb1 > kb0) {
            ukernel::pack_q8_rows_m4(quant_a + kb0 * block_bytes, row_bytes, m, kb1 - kb0, packed + kb0 * 4 * block_bytes);
        }
        ctx.runtime.sync();
        for (size_t nt = ith; nt * n_tile < n; nt += nth) {
            const size_t col = nt * n_tile;
            const auto * weights = reinterpret_cast<const uint8_t *>(weight_panel(weight, nt, k));
            const size_t cols = std::min(n_tile, n - col);
            output::write_tile(output, params, 0, nt, m, cols, [&](f32_output tile) {
                kernels.m4(packed, weights, tile.data.data(), problem.shape.m, cols, blocks, tile.stride_bytes / sizeof(float));
            });
        }
        return;
    }
    const size_t per_thread = div_round_up(blocks, nth);
    const size_t begin = ith * per_thread;
    const size_t end = std::min(begin + per_thread, blocks);
    if (begin < end) {
        ukernel::quantize_a_i8_r1(q41_k, input.data.data() + begin * q41_k, (end - begin) * q41_k,
                                  quant_a + begin * block_bytes);
    }
    ctx.runtime.sync();
    auto * tcm = reinterpret_cast<uint8_t *>(ctx.tcm.data.data());
    uint8_t * expanded = nullptr;
    if (plan.expand) {
        expanded = tcm;
        ukernel::expand_q8_gemv_a(quant_a, expanded, blocks);
    }
    const uint8_t * gemv_a = quant_a;
    if (plan.copy) {
        std::memcpy(tcm + plan.copy_offset, quant_a, row_bytes);
        gemv_a = tcm + plan.copy_offset;
    }
    for (size_t nt = ith; nt * n_tile < n; nt += nth) {
        const size_t col = nt * n_tile;
        const auto * weights = reinterpret_cast<const uint8_t *>(weight_panel(weight, nt, k));
        const size_t cols = std::min(n_tile, n - col);
        output::write_tile(output, params, 0, nt, 1, cols, [&](f32_output tile) {
            if (expanded) {
                kernels.m1_expanded(gemv_a, weights, tile.data.data(), cols, blocks, expanded);
            } else {
                kernels.m1(gemv_a, weights, tile.data.data(), cols, blocks);
            }
        });
    }
}

template <typename View> struct int8_gemm {
    const f32_input & input;
    const gemm_output<View> & dst;
    gemm_context & ctx;
    detail::epilogue_params params;
    const planning::int8_schedule & schedule;
    const size_t k = schedule.k;
    const size_t mt = schedule.mt;
    const size_t nt = schedule.nt;
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const size_t panel_bytes = schedule.panel_bytes;
    int8_t * const tcm = ctx.tcm.data.data();

    void pack_a(size_t m, int8_t * a, float * sa) const {
        const size_t stride = input.stride_bytes / sizeof(float);
        ukernel::pack_q8_rows_m16(input.data.tile_ptr_strided(m * m_tile, 0, stride), stride, int(k), a, sa);
    }

    void multiply(const int8_t * a, const int8_t * b, const float * sa, size_t m, size_t n, bool direct) const {
        output::write_tile(dst, params, m * m_tile, n, m_tile, n_tile, [&](f32_output tile) {
            ukernel::int8(a, b, sa, k, tile, direct);
        });
    }

    void share_a(int8_t * base, int8_t * a, float * sa, size_t first, size_t count, size_t lane) const {
        const size_t bytes = m_tile * k;
        auto * scales = reinterpret_cast<float *>(base + nth * bytes);
        std::memcpy(base + ith * bytes, a + lane * bytes, bytes);
        std::memcpy(scales + ith * m_tile, sa + lane * m_tile, m_tile * sizeof(float));
        ctx.runtime.sync();
        for (size_t i = 0; i < count; ++i) {
            if (i != lane) {
                std::memcpy(a + i * bytes, base + (first + i) * bytes, bytes);
                std::memcpy(sa + i * m_tile, scales + (first + i) * m_tile, m_tile * sizeof(float));
            }
        }
    }

    void run(const gemm_weight<q51_block> & weight, int8_t * a) const {
        auto * sa = reinterpret_cast<float *>(a + mt * m_tile * k);
        for (size_t m = mt * ith / nth; m < mt * (ith + 1) / nth; ++m) {
            pack_a(m, a + m * m_tile * k, sa + m * m_tile);
        }
        ctx.runtime.sync();
        for (size_t n = nt * ith / nth; n < nt * (ith + 1) / nth; ++n) {
            const bool direct = ukernel::pack_int8_prefill_b_n32(weight_panel(weight, n, k), k, tcm);
            for (size_t m = 0; m < mt; ++m) {
                multiply(a + m * m_tile * k, tcm, sa + m * m_tile, m, n, direct);
            }
        }
    }

    void run(const gemm_weight<q41_block> & weight, const planning::int8_q41_plan & plan) const {
        const auto pack_b = [&](size_t n, int8_t * panel) {
            return ukernel::pack_int8_prefill_b_n32(weight_panel(weight, n, k), k, panel, weight.mode);
        };

        const auto part = schedule.partition(plan, ith, tcm);
        const bool hit = plan.shared_a && ctx.reuse_a;
        ctx.retain_a = plan.shared_a != nullptr;

        auto * modes = plan.cache ? plan.cache + nt * panel_bytes : nullptr;
        const size_t side = ith & 1;
        auto * b = tcm;

        planning::panel_state * self    = nullptr;
        planning::panel_state * peer    = nullptr;
        int8_t *                sibling = nullptr;
        if (plan.bases) {
            plan.bases[ith] = b;
            self = new (b + plan.state_offset) planning::panel_state{};
        }
        if (plan.cache) {
            for (size_t n = nt * ith / nth; n < nt * (ith + 1) / nth; ++n) {
                modes[n] = pack_b(n, plan.cache + n * panel_bytes);
            }
        }
        if (plan.cache || plan.bases) {
            ctx.runtime.sync();
        }
        if (plan.bases) {
            sibling = plan.bases[ith ^ 1];
            peer    = reinterpret_cast<planning::panel_state *>(sibling + plan.state_offset);
        }
        size_t seq = 0;
        for (size_t m = part.m_first; m < part.m_end; m += plan.capacity) {
            const size_t count = std::min(plan.capacity, part.m_end - m);
            if (!hit && plan.shared_a && part.lanes > 1) {
                pack_a(ith, part.a + part.lane * m_tile * k, part.scales + part.lane * m_tile);
                share_a(plan.shared_a, part.a, part.scales, m, count, part.lane);
            } else if (!hit) {
                for (size_t i = 0; i < count; ++i) {
                    pack_a(m + i, part.a + i * m_tile * k, part.scales + i * m_tile);
                }
            }
            const auto compute = [&](size_t n, const int8_t * panel, bool direct) {
                for (size_t i = 0; i < count; ++i) {
                    multiply(part.a + i * m_tile * k, panel, part.scales + i * m_tile, m + i, n, direct);
                }
            };
            if (!plan.bases) {
                for (size_t n = part.n_first; n < part.n_end; ++n) {
                    const auto * panel = plan.cache ? plan.cache + n * panel_bytes : b;
                    compute(n, panel, plan.cache ? modes[n] != 0 : pack_b(n, b));
                }
                continue;
            }
            // Peer ready for round r is published after its last read of our slot from r - 1.
            // With alternating slots this precedes reuse in r + 1, even across M chunks.
            for (size_t n = part.n_first; n + 1 < part.n_end; n += 2) {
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
                compute(n + side, panel, direct);
                size_t ready;
                do {
                    ready = peer->ready[slot].load(std::memory_order_acquire);
                } while (ready < 2 * seq);
                compute(n + 1 - side, sibling + offset, ready & 1);
                if (!plan.ping_pong) {
                    self->done.store(seq, std::memory_order_release);
                    while (peer->done.load(std::memory_order_acquire) < seq) {
                    }
                }
            }
            if ((part.n_end - part.n_first) & 1) {
                compute(part.n_end - 1, b, pack_b(part.n_end - 1, b));
            }
        }
    }
};

template <typename View> struct f16_gemm {
    static constexpr size_t block_k = gemm_traits<q41_block>::block_k;
    const quant_problem<q41_block, View> & problem;
    gemm_context & ctx;
    detail::epilogue_params params;
    const ukernel::f16_packs & packs = ukernel::get_f16_packs(problem.weight.mode);
    const size_t m = problem.shape.m;
    const size_t n = problem.shape.n;
    const size_t k = problem.shape.k;
    const size_t mt_count = div_round_up(m, m_tile);
    const size_t nt_count = div_round_up(n, n_tile);
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const size_t tcm_size = ctx.tcm.size;
    _Float16 * const tcm = reinterpret_cast<_Float16 *>(ctx.tcm.data.data());

    void pack_a(_Float16 * a, size_t row, size_t rows, size_t k0, size_t kk, size_t pitch) const {
        packs.pack_a(problem.input, a, row, rows, k0, kk, pitch);
    }

    void pack_b(_Float16 * b, const gemm_weight<q41_block> & weight, size_t nt, size_t k0, size_t kk) const {
        packs.pack_b(weight, b, nt, k, k0, kk);
    }

    void compute_tile(const _Float16 * a, const _Float16 * b, const gemm_output<View> & output,
                    size_t row, size_t nt, size_t k0, size_t kk) const {
        const size_t rows = std::min(m_tile, m - row);
        const size_t cols = std::min(n_tile, n - nt * n_tile);
        output::write_tile(output, params, row, nt, rows, cols, [&](f32_output tile) {
            ukernel::quant_f16(a, b, tile.data, ukernel::output_stride(tile), rows, cols, kk, k0 != 0);
        });
    }

    void resident_a(size_t mb, size_t block, size_t pitch, size_t first, size_t end, size_t step) const {
        const size_t rows = std::min(block, m - mb);
        auto * b = tcm + GGML_PAD(block, m_tile) * pitch;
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

    void split_n_blocked(size_t kb, size_t m_fit) const {
        auto * b = tcm + m_fit * kb;
        for (size_t nt = ith; nt < nt_count; nt += nth) {
            for (size_t k0 = 0; k0 < k; k0 += kb) {
                const size_t kk = std::min(kb, k - k0);
                pack_b(b, problem.weight, nt, k0, kk);
                for (size_t mb = 0; mb < m; mb += m_fit) {
                    const size_t rows = std::min(m_fit, m - mb);
                    for (size_t i = 0; i < rows; i += m_tile) {
                        pack_a(tcm + i * kb, mb + i, std::min(m_tile, rows - i), k0, kk, kb);
                        compute_tile(tcm + i * kb, b, problem.output, mb + i, nt, k0, kk);
                    }
                }
            }
        }
    }

    void split_mn(const planning::f16_plan & plan) const {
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
        ukernel::quant_f16(a, b, tile, partial_stride(slices), rows, std::min(n_tile, n - nt * n_tile), ks);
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
                output::write_tile(problem.output, params, row, nt, rows, cols, [&](f32_output tile) {
                    ukernel::reduce(partials.tile_ptr(t * slices), partial_stride(slices), tile, slices, rows, cols);
                });
            }
        }
    }

    void paired_k(const planning::f16_plan & plan) const {
        const size_t groups = plan.slices;
        const size_t ks = plan.kb;
        const size_t chunks = div_round_up(nt_count, size_t(2));
        const size_t slots = plan.slots;
        const size_t m_fit = plan.m_block;
        GGML_ASSERT(a_panel::is_aligned(tcm));
        const size_t group = ith / 2;
        const size_t side = ith % 2;
        const size_t k0 = group * ks;
        const size_t slot_size = n_tile * ks;
        // Per-worker TCM: [m_fit x ks A][slots x 32 x ks B][64B ready/done flags].
        auto * bases = reinterpret_cast<uint64_t *>(plan.partials + groups * mt_count * nt_count * c_panel::tile_elems);
        auto * b = tcm + m_fit * ks;
        const auto flags = [&](uint64_t base) {
            return reinterpret_cast<volatile uint64_t *>(base + tcm_size - pack_align);
        };
        bases[ith] = reinterpret_cast<uint64_t>(tcm);
        auto * self = flags(bases[ith]);
        self[0] = 0;
        self[1] = 0;
        ctx.runtime.sync();
        const auto * peer_b = reinterpret_cast<const _Float16 *>(bases[ith ^ 1]) + m_fit * ks;
        const auto * peer = flags(bases[ith ^ 1]);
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
            __sync_synchronize();
            self[0] = seq + 1;
            for (size_t i = 0; i < count; i += m_tile) {
                pack_a(tcm + i * ks, row + i, std::min(m_tile, count - i), k0, ks, ks);
            }
            for (size_t j = 0; j < chunks; ++j) {
                const size_t nt0 = (j + group) % chunks * 2;
                const size_t offset = j % slots * slot_size;
                const auto compute = [&](size_t nt, const _Float16 * panel) {
                    if (nt < nt_count) {
                        for (size_t i = 0; i < count; i += m_tile) {
                            partial_tile(plan.partials, tcm + i * ks, panel + offset, row + i, std::min(m_tile, count - i),
                                         nt, group, groups, ks);
                        }
                    }
                };
                ++seq;
                compute(nt0 + side, b);
                while (peer[0] < seq) {
                }
                __sync_synchronize();
                compute(nt0 + 1 - side, peer_b);
                __sync_synchronize();
                self[1] = seq;
                // The peer releases a slot after seq for single buffering, seq-1 for double buffering.
                if (j + 1 < chunks) {
                    while (peer[1] < seq - (slots - 1)) {
                    }
                    fill(j + 1);
                    __sync_synchronize();
                    self[0] = seq + 1;
                }
            }
            while (peer[1] < seq) {
            }
        }
        reduce(plan.partials, groups, nth);
    }

    void stream_k(size_t kb) const {
        GGML_ASSERT(kb >= block_k);
        auto * b = tcm + m_tile * kb;
        for (size_t t = ith; t < mt_count * nt_count; t += nth) {
            const size_t row = t / nt_count * m_tile;
            const size_t nt = t % nt_count;
            const size_t rows = std::min(m_tile, m - row);
            const size_t cols = std::min(n_tile, n - nt * n_tile);
            output::write_tile(problem.output, params, row, nt, rows, cols, [&](f32_output tile) {
                for (size_t k0 = 0; k0 < k; k0 += kb) {
                    const size_t kk = std::min(kb, k - k0);
                    pack_a(tcm, row, rows, k0, kk, kb);
                    pack_b(b, problem.weight, nt, k0, kk);
                    ukernel::quant_f16(tcm, b, tile.data, ukernel::output_stride(tile), rows, cols, kk, k0 != 0);
                }
            });
        }
    }

    void split_k(const planning::f16_plan & plan) const {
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

    void run(const planning::f16_plan & plan) const {
        switch (plan.path) {
            case planning::f16_path::split_n:         resident_a(0, m, plan.kb, ith, nt_count, nth); break;
            case planning::f16_path::split_n_blocked: split_n_blocked(plan.kb, plan.m_block);        break;
            case planning::f16_path::split_mn:        split_mn(plan);                               break;
            case planning::f16_path::paired_k:        paired_k(plan);                               break;
            case planning::f16_path::split_k:         split_k(plan);                                break;
            case planning::f16_path::stream_k:        stream_k(plan.kb);                            break;
        }
    }

    void ffn(const quant_problem<q41_block> & second, const planning::ffn_plan & plan, bool trace) const {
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

void ffn(const quant_problem<q41_block> (&problems)[2], gemm_context & ctx, const planning::ffn_plan & plan, bool trace) {
    f16_gemm<row_major_view<float>>{ problems[0], ctx, {} }.ffn(problems[1], plan, trace);
}

// Per-worker scratch is [K block of B][N panels of F32 sums], in TCM when possible.
void dense_f16_blocked(const dense_problem & problem, gemm_context & ctx, const planning::dense_plan & plan) {
    const int64_t k = plan.layout.k_pad;
    const int64_t kc = plan.kc;
    auto * a = plan.a;
    const auto & [shape, input, weight, output, epilogue] = problem;
    const auto * col = weight.col;
    const size_t ldc = output.stride_bytes / sizeof(float);
    const int64_t n = shape.n;
    const int64_t m = shape.m;
    const int64_t m_pad = plan.layout.m_pad;
    const size_t panel_bytes = size_t(32) * kc * sizeof(_Float16);
    char * scratch = plan.tcm_panels ? reinterpret_cast<char *>(ctx.tcm.data.data()) :
                      reinterpret_cast<char *>(a + m_pad * k) + ctx.ith * plan.layout.worker_bytes;
    const int64_t nb = plan.tcm_panels ? plan.tcm_panels : 1;
    auto * b     = (_Float16 *) scratch;
    auto * tiles = (float *) (scratch + panel_bytes);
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
                    ukernel::pack_im2col_3x3_panel(b, *col, j, cols, k0 / 9, col->channels == 1 ? 1 : kb / 9);
                } else {
                    ukernel::pack_f16_panel(b, weight.data, weight.stride_bytes, shape.k, j, cols, 32, k0, kb);
                }
                float * tile = tiles + q * m_pad * 32;
                for (int64_t i = 0; i < m; i += 16) {
                    // packed A is [k/8][16][8] per M panel: 16 F16 per unit of K
                    _Float16 *   ai   = a + i * k + k0 * 16;
                    const size_t rows = (size_t) std::min<int64_t>(16, m - i);
                    ukernel::dense_f16(kb, ai, b, tile + i * 32, rows, 32, 32, k0 != 0);
                }
            }
        }
        for (int64_t q = 0; q < count; ++q) {
            const int64_t j     = (p + q) * 32;
            const size_t  bytes = (size_t) std::min<int64_t>(32, n - j) * sizeof(float);
            const float * tile  = tiles + q * m_pad * 32;
            for (int64_t i = 0; i < m; ++i) {
                memcpy(output.data.data() + i * ldc + j, tile + i * 32, bytes);
            }
        }
    }
}

void dense_f16(const dense_problem & problem, gemm_context & ctx, const planning::dense_plan & plan) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    const int64_t k = plan.layout.k_pad;
    const int64_t m_pad = plan.layout.m_pad;
    const int64_t n = shape.n;
    const int64_t m = shape.m;
    const size_t ldc = output.stride_bytes / sizeof(float);
    auto * a = plan.a;
    for (int64_t i = ctx.ith * 16; i < m; i += ctx.nth * 16) {
        ukernel::pack_f16_panel(a + i * k, input.data.data(), input.stride_bytes, shape.k, i,
                                int(std::min<int64_t>(16, m - i)), 16, 0, shape.k);
    }
    ctx.runtime.sync();
    if (weight.col || plan.kc < size_t(k)) {
        dense_f16_blocked(problem, ctx, plan);
        return;
    }
    auto * b = a + (m_pad + 32 * ctx.ith) * k;
    GGML_ASSERT((uintptr_t) (b + 32 * k) <= (uintptr_t) ctx.workspace.data.data() + ctx.workspace.size);
    for (int64_t j = ctx.ith * 32; j < n; j += ctx.nth * 32) {
        const int cols = int(std::min<int64_t>(32, n - j));
        ukernel::pack_f16_panel(b, weight.data, weight.stride_bytes, shape.k, j, cols, 32, 0, shape.k);
        for (int64_t i = 0; i < m; i += 16) {
            ukernel::dense_f16(k, a + i * k, b, output.data.data() + i * ldc + j,
                               size_t(std::min<int64_t>(16, m - i)), cols, ldc, false);
        }
    }
}

}  // namespace execute

}  // namespace

namespace detail {

template bool dispatch(const quant_problem<q41_block, row_major_view<float>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q41_block, row_major_view<_Float16>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q41_block, tile_8x8_view<float>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q41_block, tile_8x8_view<_Float16>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q51_block, row_major_view<float>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q51_block, row_major_view<_Float16>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q51_block, tile_8x8_view<float>> &, gemm_context &, epilogue_params);
template bool dispatch(const quant_problem<q51_block, tile_8x8_view<_Float16>> &, gemm_context &, epilogue_params);
template bool dispatch(const dense_problem &, gemm_context &, epilogue_params);

}  // namespace detail

}  // namespace spacemit_kernels::kernel_entry::gemm
#endif  // RISCV64_SPACEMIT_IME2
