#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "kernel_dispatch.h"

#include "ggml-impl.h"
#include "ime_kernels.h"
#include "rvv_kernels.h"
#include "spe_kernels.h"
#include <riscv_vector.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>

namespace spacemit_kernels::kernel {

namespace ime2 = spacemit_kernels::ime2;

static void share_a16(gemm_context & ctx, int8_t * a, float * sa, size_t k,
                      size_t first, size_t count, size_t lane) {
    auto *       base   = reinterpret_cast<int8_t *>((uintptr_t(ctx.workspace.data.data()) + 127) & ~uintptr_t(127));
    auto *       scales = reinterpret_cast<float *>(base + ctx.nth * 16 * k);
    std::memcpy(base + ctx.ith * 16 * k, a + lane * 16 * k, 16 * k);
    std::memcpy(scales + ctx.ith * 16, sa + lane * 16, 16 * sizeof(float));
    ctx.runtime.sync();
    for (size_t i = 0; i < count; ++i) {
        if (i != lane) {
            std::memcpy(a + i * 16 * k, base + (first + i) * 16 * k, 16 * k);
            std::memcpy(sa + i * 16, scales + (first + i) * 16, 16 * sizeof(float));
        }
    }
}

static int8_t * aligned_workspace(gemm_context & ctx, size_t count, size_t stride) {
    if (!ctx.workspace.data.data() || ctx.workspace.size < 127 || count > (ctx.workspace.size - 127) / stride) {
        return nullptr;
    }
    return reinterpret_cast<int8_t *>((uintptr_t(ctx.workspace.data.data()) + 127) & ~uintptr_t(127));
}

template <>
bool gemm_kernel<isa::IME2>(gemm_activation_view activation, size_t activation_stride,
                            gemm_weight_view weight, size_t weight_stride, gemm_weight_kind weight_kind,
                            gemm_output_view output, size_t output_stride, gemm_shape shape, gemm_context & ctx) {
    const size_t k           = shape.k;
    const bool   k64         = k > 0 && k % 64 == 0;
    const size_t ith         = ctx.ith;
    const size_t nth         = ctx.nth;
    void *       tcm         = ctx.tcm.data.data();
    const size_t tcm_size    = ctx.tcm.size;
    const size_t mt          = shape.m / 16;
    const size_t nt          = shape.n / 32;
    const size_t tile_bytes  = 16 * (k + sizeof(float));
    const size_t panel_bytes = k64 ? 32 * k + k * sizeof(_Float16) : 32 * (k + sizeof(float));
    if (shape.m % 16 || shape.n % 32 || shape.k % 32 ||
        (weight_kind == gemm_weight_kind::q5_1 && !k64) || !nth || ith >= nth ||
        !tcm || tcm_size < panel_bytes + tile_bytes || __riscv_vlenb() != 128) {
        return false;
    }
    if (weight_kind == gemm_weight_kind::q5_1) {
        const size_t need = mt * 16 * (k + sizeof(float));
        auto * aws = aligned_workspace(ctx, need, 1);
        if (!aws || tcm_size < panel_bytes) {
            return false;
        }
        auto * a_all  = aws;
        auto * sa_all = reinterpret_cast<float *>(a_all + mt * 16 * k);
        const size_t am0 = mt * ith / nth;
        const size_t am1 = mt * (ith + 1) / nth;
        for (size_t m = am0; m < am1; ++m) {
            ime2::pack_q8_rows_m16(activation.tile_ptr_strided(m * 16, 0, activation_stride),
                                   activation_stride, int(k), a_all + m * 16 * k, sa_all + m * 16);
        }
        ctx.runtime.sync();
        auto * panel = static_cast<int8_t *>(tcm);
        const size_t first = nt * ith / nth;
        const size_t last  = nt * (ith + 1) / nth;
        for (size_t n = first; n < last; ++n) {
            const auto * blocks = weight.tile_ptr_strided(n, 0, weight_stride);
            const bool direct = ime2::pack_q5_1_i8_hp_n32(blocks, k, panel);
            for (size_t m = 0; m < mt; ++m) {
                auto * tile = output.tile_ptr_strided(m * 16, n * 32, output_stride);
                ime2::gemm_int8_prefill_m16n32(a_all + m * 16 * k, panel, k,
                                               reinterpret_cast<uint8_t *>(tile),
                                               output_stride * sizeof(float), sa_all + m * 16, direct);
            }
        }
        return true;
    }
    // A K32 panel can also hold the per-column FP32 fallback (K is a multiple of 64).
    static_assert(64 * sizeof(_Float16) >= 32 * sizeof(float), "K32 panel must fit fallback scales");
    // Share B only for multiple M rounds. PP128's single-round A exchange cannot overlap it.
    // The shared panels and their per-panel HP flags live until the graph's node barrier.
    const size_t local_tiles = (tcm_size - panel_bytes) / tile_bytes;
    auto *       cache       = k64 && mt > local_tiles * size_t(nth) ?
                                   aligned_workspace(ctx, nt, panel_bytes + 1) : nullptr;
    auto *       modes       = cache ? cache + nt * panel_bytes : nullptr;
    size_t       capacity    = cache ? tcm_size / tile_bytes : local_tiles;
    const size_t target_groups = shape.m >= 2048 ? 8 : shape.m >= 256 ? 4 : 2;
    const bool   split_by_m    = k64 && nth == 8 && mt >= target_groups && nt >= 8 / target_groups;
    size_t       groups        = split_by_m ? target_groups : 1;
    if (!split_by_m) {
        while (groups < size_t(nth) && (groups * capacity < mt || size_t(nth) / groups > nt)) {
            do {
                ++groups;
            } while (nth % groups);
        }
    }
    // With one M16 tile per worker, partition packing independently of GEMM.
    const bool pp128       = nth == 8 && mt == 8 && nt >= 8;
    const bool shared_pack = pp128 && groups * capacity >= mt && aligned_workspace(ctx, mt, tile_bytes);
    if (pp128 && !shared_pack && !split_by_m) {
        groups = std::max(groups, size_t(4));
    }

    struct alignas(64) panel_state {
        std::atomic<size_t> ready[2] = { { 0 }, { 0 } };  // (sequence << 1) | HP format
        std::atomic<size_t> done{ 0 };
    };

    static_assert(std::atomic<size_t>::is_always_lock_free);
    static_assert(sizeof(panel_state) == 64, "Paired B panel state must fit the 64-byte TCM reservation");
    const size_t lanes        = nth / groups;
    // TCM: [one or two N32 panels][A tiles][A scales][pair state].
    const size_t state_offset = (tcm_size - sizeof(panel_state)) & ~(alignof(panel_state) - 1);
    const bool   can_pair     = k64 && nth == 8 && groups >= 2 && nt >= 2 * lanes &&
                              state_offset >= panel_bytes + local_tiles * tile_bytes;
    bool         ping_pong    = false;
    int8_t **    bases        = nullptr;
    if (can_pair && !cache && mt == 32 && (k == 2048 || k == 3072) && groups * capacity >= mt) {
        bases = reinterpret_cast<int8_t **>(aligned_workspace(ctx, nth, sizeof(int8_t *)));
    } else if (can_pair && cache && local_tiles >= 5 && mt % groups == 0 && nt % (2 * lanes) == 0) {
        const size_t offset = (nt * (panel_bytes + 1) + 127) & ~size_t(127);
        if (offset <= ctx.workspace.size && ctx.workspace.size - offset >= 127 + nth * sizeof(int8_t *)) {
            const size_t tiles      = mt / groups;
            const size_t rounds     = (tiles + local_tiles - 1) / local_tiles;
            const size_t dual_tiles = (state_offset - 2 * panel_bytes) / tile_bytes;
            ping_pong = dual_tiles * rounds >= tiles;
            capacity  = ping_pong ? dual_tiles : local_tiles;
            bases     = reinterpret_cast<int8_t **>(cache + offset);
        }
    }

    const size_t side  = ith & 1;
    const size_t group = bases ? (ith / 2 / lanes) * 2 + side : ith / lanes;
    const size_t lane  = bases ? ith / 2 % lanes : ith % lanes;
    const size_t end   = mt * (group + 1) / groups;
    auto *       b     = static_cast<int8_t *>(tcm);
    auto *       a     = b + (cache && !bases ? 0 : panel_bytes * (ping_pong ? 2 : 1));
    auto *       sa    = reinterpret_cast<float *>(a + capacity * 16 * k);
    const bool   hit   = shared_pack && ctx.reuse_a;
    ctx.retain_a = shared_pack;
    auto pack_panel = [&](size_t n, int8_t * dst) {
        const auto * blocks = weight.tile_ptr_strided(n, 0, weight_stride);
        if (weight_kind == gemm_weight_kind::q5_1) {
            return ime2::pack_q5_1_i8_hp_n32(blocks, k, dst);
        }
        return ime2::pack_int8_prefill_b_n32(blocks, k, weight_kind == gemm_weight_kind::q4_fixed8, dst);
    };
    panel_state * self    = nullptr;
    panel_state * peer    = nullptr;
    int8_t *      sibling = nullptr;
    if (bases) {
        bases[ith] = b;
        self       = new (b + state_offset) panel_state{};
    }
    if (cache) {
        for (size_t n = nt * ith / nth; n < nt * (ith + 1) / nth; ++n) {
            modes[n] = pack_panel(n, cache + n * panel_bytes);
        }
    }
    if (cache || bases) {
        ctx.runtime.sync();
    }
    if (bases) {
        sibling = bases[ith ^ 1];
        peer    = reinterpret_cast<panel_state *>(sibling + state_offset);
    }
    size_t seq = 0;
    for (size_t m = mt * group / groups; m < end; m += capacity) {
        const size_t count = std::min(capacity, end - m);
        if (!hit && shared_pack && lanes > 1) {
            ime2::pack_q8_rows_m16(activation.tile_ptr_strided(ith * 16, 0, activation_stride),
                                   activation_stride, int(k), a + lane * 16 * k, sa + lane * 16);
            share_a16(ctx, a, sa, k, m, count, lane);
        } else if (!hit) {
            for (size_t i = 0; i < count; ++i) {
                ime2::pack_q8_rows_m16(activation.tile_ptr_strided((m + i) * 16, 0, activation_stride),
                                       activation_stride, int(k), a + i * 16 * k, sa + i * 16);
            }
        }
        const auto compute = [&](size_t n, const int8_t * panel, bool direct) {
            for (size_t i = 0; i < count; ++i) {
                auto * tile = output.tile_ptr_strided((m + i) * 16, n * 32, output_stride);
                ime2::gemm_int8_prefill_m16n32(a + i * 16 * k, panel, k, reinterpret_cast<uint8_t *>(tile),
                                                       output_stride * sizeof(float), sa + i * 16, direct);
            }
        };
        const size_t first = nt * lane / lanes;
        const size_t last  = nt * (lane + 1) / lanes;
        if (!bases) {
            for (size_t n = first; n < last; ++n) {
                const auto * panel = cache ? cache + n * panel_bytes : b;
                compute(n, panel, cache ? modes[n] != 0 : pack_panel(n, b));
            }
            continue;
        }
        // Peer ready for round r is published after its last read of our slot from r - 1.
        // With alternating slots this precedes reuse in r + 1, even across M chunks.
        for (size_t n = first; n + 1 < last; n += 2) {
            const size_t slot   = ping_pong ? (seq & 1) : 0;
            const size_t offset = slot * panel_bytes;
            auto *       panel  = b + offset;
            const bool   direct = cache ? modes[n + side] != 0 : pack_panel(n + side, panel);
            ++seq;
            if (cache) {
                std::memcpy(panel, cache + (n + side) * panel_bytes,
                            direct ? panel_bytes : 32 * (k + sizeof(float)));
            }
            self->ready[slot].store(2 * seq + direct, std::memory_order_release);
            compute(n + side, panel, direct);
            size_t ready;
            do {
                ready = peer->ready[slot].load(std::memory_order_acquire);
            } while (ready < 2 * seq);
            compute(n + 1 - side, sibling + offset, ready & 1);
            if (!ping_pong) {
                self->done.store(seq, std::memory_order_release);
                while (peer->done.load(std::memory_order_acquire) < seq) {
                }
            }
        }
        if ((last - first) & 1) {
            compute(last - 1, b, pack_panel(last - 1, b));
        }
    }
    return true;
}

namespace {

using q41_block = ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>;
using namespace mlir::speir;
using a_panel = ConstAlignedPackedPtr<_Float16, Tile2D<16, 8>, 64, RowMajor>;
using b_panel = ConstAlignedPackedPtr<_Float16, Tile2D<32, 8>, 64, RowMajor>;
using c_layout = TileLayout<R<2>, C<4>, R<8>, C<8>>;
using c_panel = AlignedPackedPtr<_Float16, c_layout, 64, RowMajor>;
using c_slice = ConstAlignedPackedPtr<_Float16, c_layout, 64, RowMajor>;
using strides = std::array<int64_t, 2>;

constexpr size_t m_tile = c_layout::tile_r;
constexpr size_t n_tile = c_layout::tile_c;
constexpr size_t k_block = 32;
constexpr size_t pack_align = 64;
constexpr size_t max_paired_workers = 16;
constexpr size_t split_k_min = 2048;
constexpr size_t split_n_m_max = 256;
constexpr int64_t a_bytes = a_panel::tile_elems * sizeof(_Float16);
constexpr int64_t b_bytes = b_panel::tile_elems * sizeof(_Float16);
constexpr int64_t c_bytes = c_panel::tile_elems * sizeof(_Float16);

bool use_m4(gemm_shape shape, bool is_2d) {
    return is_2d && shape.m >= 2 && shape.m <= 4 && shape.k > 0 && shape.k % k_block == 0;
}

struct f16_packs {
    spekernel::spe_pack_cast_function_def cast_a;
    spekernel::spe_pack_cast_function_def dequant_b;

    explicit f16_packs(spekernel::ime2::q41_zero_point_mode mode) {
        SpineArchInfoDef march{};
        march.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
        march.fields.matrix_info  = 128;
        march.fields.vector_info  = 128;
        march.fields.core_ext_info.fields.rvv = 1 << 0;
        march.fields.core_ext_info.fields.ime = 1 << 1;
        cast_a = spekernel::ime2::get_spe_pack_cast_function(
            march.value, typeid(float), typeid(_Float16), 1, 1, m_tile, 8);
        dequant_b = spekernel::ime2::get_spe_pack_cast_function(
            march.value, typeid(q41_block), typeid(_Float16), n_tile, k_block, n_tile, 8, mode);
        if (!cast_a || !dequant_b) {
            GGML_ABORT("f16 link: missing pack kernel (pack=%d q41=%d)", cast_a ? 1 : 0, dequant_b ? 1 : 0);
        }
    }
};

const f16_packs & get_f16_packs(gemm_weight_kind kind) {
    using mode = spekernel::ime2::q41_zero_point_mode;
    if (kind == gemm_weight_kind::q4_fixed8) {
        static const f16_packs fixed(mode::fixed_8);
        return fixed;
    }
    static const f16_packs dynamic(mode::per_row);
    return dynamic;
}

bool q41_small_m(const gemm_f16_input & input, const gemm_f16_projection & projection,
                 gemm_weight_kind kind, gemm_context & ctx) {
    const auto [m, n, k] = input.shape;
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const bool fixed = kind == gemm_weight_kind::q4_fixed8;
    const size_t blocks = k / k_block;
    constexpr size_t block_bytes = q8_blk_size(k_block, true);
    const size_t row_bytes = blocks * block_bytes;
    auto * quant_a = reinterpret_cast<uint8_t *>(ctx.workspace.data.data());
    const uint8_t * b = projection.weight.data();
    float * out = projection.output.data();

    if (use_m4(input.shape, input.is_2d)) {
        const size_t packed_offset = GGML_PAD(m * row_bytes, pack_align);
        GGML_ASSERT(quant_a && ctx.workspace.size >= packed_offset + 4 * row_bytes);
        GGML_ASSERT(projection.stride_bytes % sizeof(float) == 0);
        const size_t tasks = m * blocks;
        const size_t per_thread = div_round_up(tasks, nth);
        const size_t end = std::min((ith + 1) * per_thread, tasks);
        for (size_t task = ith * per_thread; task < end;) {
            const size_t row = task / blocks;
            const size_t kb0 = task % blocks;
            const size_t count = std::min(end - task, blocks - kb0);
            const auto * src = reinterpret_cast<const uint8_t *>(input.activation.data()) + row * input.stride_bytes;
            rvv::quantize_a_i8_r1(k_block, reinterpret_cast<const float *>(src) + kb0 * k_block,
                                  count * k_block, quant_a + task * block_bytes);
            task += count;
        }
        ctx.runtime.sync();
        auto * packed = quant_a + packed_offset;
        const size_t kb0 = blocks * ith / nth;
        const size_t kb1 = blocks * (ith + 1) / nth;
        if (kb1 > kb0) {
            ime2::pack_q8_rows_m4(quant_a + kb0 * block_bytes, row_bytes, m, kb1 - kb0, packed + kb0 * 4 * block_bytes);
        }
        ctx.runtime.sync();
        const auto gemm = fixed ? ime2::gemm_kernel_i8i4_m4_q40 : ime2::gemm_kernel_i8i4_m4_q41;
        for (size_t nt = ith; nt * n_tile < n; nt += nth) {
            const size_t col = nt * n_tile;
            gemm(packed, b + nt * blocks * sizeof(q41_block), out + col, m, std::min(n_tile, n - col), blocks,
                 projection.stride_bytes / sizeof(float));
        }
        return true;
    }
    if (m != 1 || !quant_a || ctx.workspace.size < row_bytes) {
        return false;
    }
    const size_t per_thread = div_round_up(blocks, nth);
    const size_t begin = ith * per_thread;
    const size_t end = std::min(begin + per_thread, blocks);
    if (begin < end) {
        rvv::quantize_a_i8_r1(k_block, input.activation.data() + begin * k_block, (end - begin) * k_block,
                              quant_a + begin * block_bytes);
    }
    ctx.runtime.sync();
    auto * tcm = reinterpret_cast<uint8_t *>(ctx.tcm.data.data());
    uint8_t * expanded = nullptr;
    if (k <= 2048 && n >= 1024 && blocks <= ctx.tcm.size / 512) {
        expanded = tcm;
        ime2::expand_q8_gemv_a(quant_a, expanded, blocks);
    }
    const uint8_t * gemv_a = quant_a;
    const size_t offset = expanded ? GGML_PAD(blocks * 512, 128) : 0;
    if ((!expanded || !fixed) && k >= 256 && n >= 256 && offset <= ctx.tcm.size && row_bytes <= ctx.tcm.size - offset) {
        std::memcpy(tcm + offset, quant_a, row_bytes);
        gemv_a = tcm + offset;
    }
    const auto gemv = fixed ? ime2::gemm_kernel_i8i4_m1_q40 : ime2::gemm_kernel_i8i4_m1_q41;
    const auto expand_gemv = fixed ? ime2::gemm_kernel_i8i4_m1_q40_expanded : ime2::gemm_kernel_i8i4_m1_q41_expanded;
    for (size_t nt = ith; nt * n_tile < n; nt += nth) {
        const size_t col = nt * n_tile;
        const auto * weights = b + nt * blocks * sizeof(q41_block);
        if (expanded) {
            expand_gemv(gemv_a, weights, out + col, std::min(n_tile, n - col), blocks, expanded);
        } else {
            gemv(gemv_a, weights, out + col, std::min(n_tile, n - col), blocks);
        }
    }
    return true;
}

struct f16_gemm {
    const gemm_f16_input & input;
    const gemm_f16_projection & dst;
    const f16_packs & packs;
    gemm_context & ctx;
    const size_t m = input.shape.m;
    const size_t n = input.shape.n;
    const size_t k = input.shape.k;
    const size_t mt_count = div_round_up(m, m_tile);
    const size_t nt_count = div_round_up(n, n_tile);
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const size_t tcm_size = ctx.tcm.size;
    _Float16 * const tcm = reinterpret_cast<_Float16 *>(ctx.tcm.data.data());

    _Float16 * workspace() const {
        return reinterpret_cast<_Float16 *>(GGML_PAD(reinterpret_cast<uintptr_t>(ctx.workspace.data.data()), pack_align));
    }

    size_t k_capacity(size_t rows) const {
        return std::min(k, (tcm_size / ((rows + n_tile) * sizeof(_Float16))) & ~(k_block - 1));
    }

    size_t m_capacity(size_t ks, size_t slots = 1, size_t reserved = 0) const {
        const size_t b_bytes_total = slots * n_tile * ks * sizeof(_Float16) + reserved;
        if (!ks || tcm_size <= b_bytes_total) {
            return 0;
        }
        return ((tcm_size - b_bytes_total) / (ks * sizeof(_Float16))) & ~(m_tile - 1);
    }

    void pack_a(_Float16 * a, size_t row, size_t rows, size_t k0, size_t kk, size_t pitch) const {
        packs.cast_a(const_cast<float *>(input.activation.data()), row * input.stride_bytes + k0 * sizeof(float),
                     input.stride_bytes, a, 0, pitch * m_tile * sizeof(_Float16), rows, kk, 1, kk / 8);
    }

    void pack_b(_Float16 * b, const gemm_f16_projection & proj, size_t nt, size_t k0, size_t kk) const {
        const size_t stride = k / k_block * sizeof(q41_block);
        packs.dequant_b(const_cast<uint8_t *>(proj.weight.data()), nt * stride + k0 / k_block * sizeof(q41_block),
                        stride, b, 0, (kk / 8) * b_bytes, 1, kk / k_block, 1, kk / 8);
    }

    static strides output_stride(const gemm_f16_projection & proj) {
        return { int64_t(m_tile * proj.stride_bytes), int64_t(proj.stride_bytes) };
    }

    static gemm_output_view output_tile(const gemm_f16_projection & proj, size_t row, size_t nt) {
        auto * base = reinterpret_cast<uint8_t *>(proj.output.data()) + row * proj.stride_bytes;
        return gemm_output_view(reinterpret_cast<float *>(base) + nt * n_tile);
    }

    template <typename Output>
    static void multiply(const _Float16 * a, const _Float16 * b, Output out, const strides & stride,
                         size_t rows, size_t cols, size_t kk, bool accumulate = false) {
        ime2::gemm_kernel(a_panel(a), { int64_t(kk * m_tile * sizeof(_Float16)), a_bytes },
                          b_panel(b), { int64_t(kk * n_tile * sizeof(_Float16)), b_bytes },
                          out, stride, rows, cols, kk, accumulate);
    }

    void dense_tile(const _Float16 * a, const _Float16 * b, const gemm_f16_projection & proj,
                    size_t row, size_t nt, size_t k0, size_t kk) const {
        multiply(a, b, output_tile(proj, row, nt), output_stride(proj), std::min(m_tile, m - row),
                 std::min(n_tile, n - nt * n_tile), kk, k0 != 0);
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
                pack_b(b, dst, nt, k0, kk);
                for (size_t i = 0; i < rows; i += m_tile) {
                    dense_tile(tcm + i * pitch, b, dst, mb + i, nt, k0, kk);
                }
            }
        }
    }

    bool split_n() const {
        const size_t pitch = k_capacity(mt_count * m_tile);
        if (pitch >= k_block) {
            resident_a(0, m, pitch, ith, nt_count, nth);
            return true;
        }
        const size_t kb = k_capacity(m_tile);
        const size_t m_fit = m_capacity(kb);
        if (m_fit < m_tile) {
            return false;
        }
        auto * b = tcm + m_fit * kb;
        for (size_t nt = ith; nt < nt_count; nt += nth) {
            for (size_t k0 = 0; k0 < k; k0 += kb) {
                const size_t kk = std::min(kb, k - k0);
                pack_b(b, dst, nt, k0, kk);
                for (size_t mb = 0; mb < m; mb += m_fit) {
                    const size_t rows = std::min(m_fit, m - mb);
                    for (size_t i = 0; i < rows; i += m_tile) {
                        pack_a(tcm + i * kb, mb + i, std::min(m_tile, rows - i), k0, kk, kb);
                        dense_tile(tcm + i * kb, b, dst, mb + i, nt, k0, kk);
                    }
                }
            }
        }
        return true;
    }

    bool split_mn() const {
        const size_t kb = k_capacity(m_tile);
        const size_t m_fit = m_capacity(kb);
        if (m_fit < m_tile) {
            return false;
        }
        const size_t n_parts = nth >= 4 && nth % 2 == 0 && nt_count >= 2 &&
                               GGML_PAD(div_round_up(m, nth / 2), m_tile) <= m_fit ? 2 : 1;
        const size_t m_parts = nth / n_parts;
        const size_t m_group = ith / n_parts;
        const size_t n_group = ith % n_parts;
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
        for (size_t i = m_group; i < count; i += m_parts) {
            const size_t mb = i * block;
            resident_a(mb, block, kb, nt_count * n_group / n_parts,
                       nt_count * (n_group + 1) / n_parts, 1);
        }
        return true;
    }

    // Split-K partials: [mt][nt][slice][2][4][8][8], followed by the optional TCM base table.
    bool partials_fit(size_t slices, size_t table_bytes = 0) const {
        const size_t metadata = pack_align + table_bytes;
        return ctx.workspace.data.data() && ctx.workspace.size >= metadata &&
               slices <= (ctx.workspace.size - metadata) / c_bytes / mt_count / nt_count;
    }

    strides partial_stride(size_t slices) const {
        return { int64_t(nt_count * slices) * c_bytes, int64_t(slices) * c_bytes };
    }

    void partial_tile(const _Float16 * a, const _Float16 * b, size_t row, size_t rows, size_t nt,
                      size_t slice, size_t slices, size_t ks) const {
        const size_t index = (row / m_tile * nt_count + nt) * slices + slice;
        const c_panel tile(c_panel(workspace()).tile_ptr(index));
        multiply(a, b, tile, partial_stride(slices), rows, std::min(n_tile, n - nt * n_tile), ks);
    }

    void reduce(size_t slices, size_t workers) const {
        ctx.runtime.sync();
        if (ith >= workers) {
            return;
        }
        constexpr size_t chunk = 4;
        const size_t count = mt_count * nt_count;
        const c_panel partials(workspace());
        for (size_t start = ith * chunk; start < count; start += workers * chunk) {
            for (size_t t = start; t < std::min(count, start + chunk); ++t) {
                const size_t row = t / nt_count * m_tile;
                const size_t nt = t % nt_count;
                ime2::reduce_kernel(c_slice(partials.tile_ptr(t * slices)), partial_stride(slices),
                                    output_tile(dst, row, nt), output_stride(dst), slices,
                                    std::min(m_tile, m - row), std::min(n_tile, n - nt * n_tile));
            }
        }
    }

    bool paired_k() const {
        if (nth % 2 || nth > max_paired_workers) {
            return false;
        }
        const size_t groups = nth / 2;
        if (k % (k_block * groups) || !partials_fit(groups, nth * sizeof(uint64_t))) {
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
        if (fit1 < 128 && k % (k_block * nth) == 0) {
            const size_t fit = m_capacity(k / nth);
            if (fit >= m_tile && div_round_up(m, std::min(std::max(m, m_tile), fit)) < passes) {
                return false;
            }
        }

        GGML_ASSERT(a_panel::is_aligned(tcm));
        const size_t group = ith / 2;
        const size_t side = ith % 2;
        const size_t k0 = group * ks;
        const size_t slot_size = n_tile * ks;
        // Per-worker TCM: [m_fit x ks A][slots x 32 x ks B][64B ready/done flags].
        auto * bases = reinterpret_cast<uint64_t *>(workspace() + groups * mt_count * nt_count * c_panel::tile_elems);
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
                pack_b(b + (pos % slots) * slot_size, dst, nt, k0, ks);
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
                            partial_tile(tcm + i * ks, panel + offset, row + i, std::min(m_tile, count - i),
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
        reduce(groups, nth);
        return true;
    }

    void stream_k() const {
        const size_t kb = k_capacity(m_tile);
        GGML_ASSERT(kb >= k_block);
        auto * b = tcm + m_tile * kb;
        for (size_t t = ith; t < mt_count * nt_count; t += nth) {
            const size_t row = t / nt_count * m_tile;
            const size_t nt = t % nt_count;
            for (size_t k0 = 0; k0 < k; k0 += kb) {
                const size_t kk = std::min(kb, k - k0);
                pack_a(tcm, row, std::min(m_tile, m - row), k0, kk, kb);
                pack_b(b, dst, nt, k0, kk);
                dense_tile(tcm, b, dst, row, nt, k0, kk);
            }
        }
    }

    void split_k() const {
        size_t slices = nth;
        while (slices && (k % (k_block * slices) || m_capacity(k / slices) < m_tile || !partials_fit(slices))) {
            --slices;
        }
        if (!slices) {
            stream_k();
            return;
        }
        GGML_ASSERT(a_panel::is_aligned(tcm));
        const size_t ks = k / slices;
        const size_t m_block = std::min(mt_count * m_tile, m_capacity(ks));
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
                    pack_b(b, dst, nt, k0, ks);
                    for (size_t i = 0; i < tiles; ++i) {
                        const size_t pos = (i + ith) % tiles * m_tile;
                        partial_tile(tcm + pos * ks, b, mb + pos, std::min(m_tile, rows - pos), nt, ith, slices, ks);
                    }
                }
            }
        }
        reduce(slices, slices);
    }

    bool ffn(const gemm_f16_projection (&projections)[2], bool trace) const {
        const size_t padded = mt_count * m_tile;
        const size_t kb = k_capacity(padded);
        if (!tcm || kb < k_block || !ctx.workspace.data.data() ||
            ctx.workspace.size < gemm_f16_ffn_workspace(input.shape)) {
            return false;
        }
        if (trace && ith == 0) {
            GGML_LOG_INFO("ffn_trace: fused M=%zu K=%zu N=%zu kb=%zu\n", m, k, n, kb);
        }
        auto * packed = workspace();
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
                const auto & proj = projections[task / nt_count];
                pack_b(b, proj, nt, k0, kk);
                for (size_t mt = 0; mt < mt_count; ++mt) {
                    dense_tile(tcm + mt * m_tile * kb, b, proj, mt * m_tile, nt, k0, kk);
                }
            }
        }
        return true;
    }
};

}  // namespace

size_t gemm_f16_workspace(gemm_shape shape, bool is_2d, int n_threads) {
    GGML_ASSERT(n_threads > 0);
    const size_t padded_m = GGML_PAD(shape.m, m_tile);
    const size_t padded_n = GGML_PAD(shape.n, n_tile);
    constexpr size_t metadata = pack_align + max_paired_workers * sizeof(uint64_t);
    const size_t slices = size_t(n_threads);
    size_t partials = 0;
    if (padded_m && padded_n) {
        GGML_ASSERT(padded_m <= (SIZE_MAX - metadata) / padded_n / sizeof(_Float16) / slices);
        partials = slices * padded_m * padded_n * sizeof(_Float16) + metadata;
    }
    const size_t row_bytes = div_round_up(shape.k, k_block) * q8_blk_size(k_block, true);
    const size_t gemv = use_m4(shape, is_2d) ? GGML_PAD(shape.m * row_bytes, pack_align) + 4 * row_bytes : row_bytes;
    return std::max(partials, GGML_PAD(gemv, sizeof(int64_t)));
}

size_t gemm_f16_ffn_workspace(gemm_shape shape) {
    return GGML_PAD(shape.m, m_tile) * shape.k * sizeof(_Float16) + pack_align - 1;
}

template <>
bool gemm_kernel_f16<isa::IME2>(const gemm_f16_input & input, const gemm_f16_projection & projection,
                                gemm_weight_kind kind, bool try_int8, gemm_context & ctx) {
    const auto [m, n, k] = input.shape;
    GGML_ASSERT(ctx.nth && ctx.ith < ctx.nth && k > 0 && k % k_block == 0);
    GGML_ASSERT(kind == gemm_weight_kind::q4_fixed8 || kind == gemm_weight_kind::q4_dynamic);
    if (!ctx.tcm.data.data() || !ctx.tcm.size) {
        GGML_ABORT("q4_0_f16: no shared TCM buffer");
    }
    if (!m || !n) {
        return true;
    }
    if (m <= 4 && q41_small_m(input, projection, kind, ctx)) {
        return true;
    }
    if (try_int8 && input.is_2d && m % m_tile == 0 && input.stride_bytes % sizeof(float) == 0 &&
        projection.stride_bytes % sizeof(float) == 0 &&
        gemm_kernel<isa::IME2>(input.activation, input.stride_bytes / sizeof(float), projection.weight,
                               k / k_block * sizeof(q41_block), kind, projection.output,
                               projection.stride_bytes / sizeof(float), input.shape, ctx)) {
        return true;
    }
    const f16_gemm gemm{ input, projection, get_f16_packs(kind), ctx };
    if (k < split_k_min && (m <= split_n_m_max ? gemm.split_n() : gemm.split_mn())) {
        return true;
    }
    if (!gemm.paired_k()) {
        gemm.split_k();
    }
    return true;
}

template <>
bool gemm_kernel_f16_ffn<isa::IME2>(const gemm_f16_input & input, const gemm_f16_projection (&projections)[2],
                                    gemm_context & ctx, bool trace) {
    if (!input.is_2d || !input.shape.m || !input.shape.n || !input.shape.k ||
        input.shape.n % n_tile || input.shape.k % k_block || !ctx.nth || ctx.ith >= ctx.nth) {
        return false;
    }
    const f16_gemm gemm{ input, projections[0], get_f16_packs(gemm_weight_kind::q4_fixed8), ctx };
    return gemm.ffn(projections, trace);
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
static void pack_f16_panel(_Float16 * dst, gemm_f16_view src, int64_t depth, int64_t start, int rows, int panel,
                           int64_t k0, int64_t kb) {
    const size_t row_bytes = depth * sizeof(_Float16);
    const char * data = reinterpret_cast<const char *>(src.data()) + start * row_bytes;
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

// K extent of one block: the packed rows of all M panels, m_pad * kc F16, fit the L2 of a core cluster.
// A multiple of 72 keeps whole groups of eight 3x3 input channels together.
static int64_t dense_f16_k_block(int64_t k, int64_t m_pad) {
    if (k % 8 != 0) {
        return k;
    }
    int64_t kc = 416 * 1024 / (int64_t) (m_pad * sizeof(_Float16));
    kc = kc >= 72 ? kc / 72 * 72 : std::max<int64_t>(8, kc / 8 * 8);
    return kc * 3 / 2 >= k ? k : kc;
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

// Per-worker scratch is [K block of B][N panels of F32 sums], in TCM when possible.
static void dense_f16_blocked(gemm_context & ctx, gemm_f16_view rhs, gemm_output_view output, gemm_shape shape,
                              const _Float16 * a, int64_t k, int64_t kc, const gemm_im2col_3x3 * col) {
    const int64_t n = shape.n;
    const int64_t m = shape.m;
    const int64_t m_pad = GGML_PAD(m, 16);
    const size_t panel_bytes = size_t(32) * kc * sizeof(_Float16);
    const size_t tile_bytes  = size_t(m_pad) * 32 * sizeof(float);
    char *  scratch = (char *) (a + m_pad * k) + ctx.ith * (32 * k * sizeof(_Float16) + tile_bytes);
    int64_t nb      = 1;
    if (ctx.tcm.data.data() && ctx.tcm.size >= panel_bytes + tile_bytes) {
        scratch = (char *) ctx.tcm.data.data();
        nb      = (ctx.tcm.size - panel_bytes) / tile_bytes;
    } else {
        GGML_ASSERT((uintptr_t) (scratch + panel_bytes + tile_bytes) <=
                    (uintptr_t) ctx.workspace.data.data() + ctx.workspace.size);
    }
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
                    pack_im2col_3x3_panel(b, *col, j, cols, k0 / 9, col->channels == 1 ? 1 : kb / 9);
                } else {
                    pack_f16_panel(b, rhs, shape.k, j, cols, 32, k0, kb);
                }
                float * tile = tiles + q * m_pad * 32;
                for (int64_t i = 0; i < m; i += 16) {
                    // packed A is [k/8][16][8] per M panel: 16 F16 per unit of K
                    const _Float16 * ai   = a + i * k + k0 * 16;
                    const size_t     rows = (size_t) std::min<int64_t>(16, m - i);
                    if (k0 == 0) {
                        ime2::gemm_kernel_f16f16f32_m16_vfwmadot(
                            kb, b, const_cast<_Float16 *>(ai), tile + i * 32, rows, 32, 32);
                    } else {
                        ime2::gemm_kernel_f16f16f32_m16_vfwmadot_add(kb, b, ai, tile + i * 32, rows, 32, 32);
                    }
                }
            }
        }
        for (int64_t q = 0; q < count; ++q) {
            const int64_t j     = (p + q) * 32;
            const size_t  bytes = (size_t) std::min<int64_t>(32, n - j) * sizeof(float);
            const float * tile  = tiles + q * m_pad * 32;
            for (int64_t i = 0; i < m; ++i) {
                memcpy(output.data() + i * n + j, tile + i * 32, bytes);
            }
        }
    }
}

size_t dense_f16_workspace(int n_threads, size_t m, size_t k) {
    const size_t m_pad = GGML_PAD(m, 16);
    const size_t k_pad = GGML_PAD(k, 8);
    return 127 + m_pad * k_pad * sizeof(_Float16) +
           size_t(n_threads) * (32 * k_pad * sizeof(_Float16) + m_pad * 32 * sizeof(float));
}

template <>
void gemm_kernel_dense_f16<isa::IME2>(gemm_f16_view lhs, gemm_f16_view rhs, gemm_output_view output,
                                      gemm_shape shape, gemm_context & ctx, const gemm_im2col_3x3 * col) {
    GGML_ASSERT(ctx.nth && ctx.ith < ctx.nth && shape.k && (shape.k == 9 || shape.k % 8 == 0));
    const int64_t k = GGML_PAD(shape.k, 8);
    const int64_t n = shape.n;
    const int64_t m = shape.m;
    const int64_t m_pad = GGML_PAD(m, 16);
    auto * a = reinterpret_cast<_Float16 *>(aligned_workspace(ctx, m_pad * k, sizeof(_Float16)));
    GGML_ASSERT(a);
    for (int64_t i = ctx.ith * 16; i < m; i += ctx.nth * 16) {
        pack_f16_panel(a + i * k, lhs, shape.k, i, int(std::min<int64_t>(16, m - i)), 16, 0, shape.k);
    }
    ctx.runtime.sync();
    int64_t kc = dense_f16_k_block(k, m_pad);
    if (col) {
        kc = col->channels == 1 ? k : std::max<int64_t>(72, kc / 72 * 72);
    }
    if (col || kc < k) {
        dense_f16_blocked(ctx, rhs, output, shape, a, k, kc, col);
        return;
    }
    auto * b = a + (m_pad + 32 * ctx.ith) * k;
    GGML_ASSERT((uintptr_t) (b + 32 * k) <= (uintptr_t) ctx.workspace.data.data() + ctx.workspace.size);
    for (int64_t j = ctx.ith * 32; j < n; j += ctx.nth * 32) {
        const int cols = int(std::min<int64_t>(32, n - j));
        pack_f16_panel(b, rhs, shape.k, j, cols, 32, 0, shape.k);
        for (int64_t i = 0; i < m; i += 16) {
            ime2::gemm_kernel_f16f16f32_m16_vfwmadot(
                k, b, a + i * k, output.data() + i * n + j, size_t(std::min<int64_t>(16, m - i)), cols, n);
        }
    }
}

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
