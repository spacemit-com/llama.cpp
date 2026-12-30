#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "../kernel_entry.h"

#include "plan.h"
#include "../repack.h"
#include "../rvv_kernels.h"
#include "../spe_kernels.h"
#include <riscv_vector.h>

#include <cstdlib>
#include <cstring>
#include <new>

namespace spacemit_kernels::kernel {

namespace {

namespace ime2 = spacemit_kernels::ime2;
using namespace detail;
using namespace mlir::speir;
using a_panel = ConstAlignedPackedPtr<_Float16, Tile2D<16, 8>, 64, RowMajor>;
using b_panel = ConstAlignedPackedPtr<_Float16, Tile2D<32, 8>, 64, RowMajor>;
using c_layout = TileLayout<R<2>, C<4>, R<8>, C<8>>;
using c_panel = AlignedPackedPtr<_Float16, c_layout, 64, RowMajor>;
using c_slice = ConstAlignedPackedPtr<_Float16, c_layout, 64, RowMajor>;
using strides = std::array<int64_t, 2>;

constexpr int64_t a_bytes = a_panel::tile_elems * sizeof(_Float16);
constexpr int64_t b_bytes = b_panel::tile_elems * sizeof(_Float16);
constexpr int64_t c_bytes = c_panel::tile_elems * sizeof(_Float16);

template <typename Block>
const Block * weight_panel(const gemm_weight<Block> & weight, size_t nt, size_t k) {
    static_assert(gemm_traits<Block>::block_n == n_tile, "Weight panel width must match the IME output tile");
    return weight.data + nt * (k / gemm_traits<Block>::block_k);
}

static_assert(c_layout::tile_r == m_tile && c_layout::tile_c == n_tile);
static_assert(c_bytes == partial_tile_bytes);

bool int8_prefill_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT8_PREFILL");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

template <typename View> struct int8_gemm {
    const f32_input & input;
    const gemm_output<View> & dst;
    gemm_context & ctx;
    detail::elementwise op;
    const int8_schedule & schedule;
    const size_t k = schedule.k;
    const size_t mt = schedule.mt;
    const size_t nt = schedule.nt;
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const size_t panel_bytes = schedule.panel_bytes;
    int8_t * const tcm = ctx.tcm.data.data();

    void pack_a(size_t m, int8_t * a, float * sa) const {
        const size_t stride = input.stride_bytes / sizeof(float);
        ime2::pack_q8_rows_m16(input.data.tile_ptr_strided(m * m_tile, 0, stride), stride, int(k), a, sa);
    }

    void multiply(const int8_t * a, const int8_t * b, const float * sa, size_t m, size_t n, bool direct) const {
        write_tile(dst, op, m * m_tile, n, m_tile, n_tile, [&](f32_output tile) {
            auto * out = reinterpret_cast<uint8_t *>(tile.data.data());
            ime2::gemm_int8_prefill_m16n32(a, b, k, out, tile.stride_bytes, sa, direct);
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
            const bool direct = ime2::pack_int8_prefill_b_n32(weight_panel(weight, n, k), k, tcm);
            for (size_t m = 0; m < mt; ++m) {
                multiply(a + m * m_tile * k, tcm, sa + m * m_tile, m, n, direct);
            }
        }
    }

    void run(const gemm_weight<q41_block> & weight, const int8_q41_plan & plan) const {
        const auto pack_b = [&](size_t n, int8_t * panel) {
            return ime2::pack_int8_prefill_b_n32(weight_panel(weight, n, k), k, panel, weight.mode);
        };
        const auto [groups, capacity, shared_a, ping_pong, cache, bases, state_offset] = plan;
        const size_t lanes = nth / groups;
        auto * modes = cache ? cache + nt * panel_bytes : nullptr;
        const size_t side  = ith & 1;
        const size_t group = bases ? (ith / 2 / lanes) * 2 + side : ith / lanes;
        const size_t lane  = bases ? ith / 2 % lanes : ith % lanes;
        const size_t end   = mt * (group + 1) / groups;
        auto *       b     = tcm;
        auto *       a     = b + (cache && !bases ? 0 : panel_bytes * (ping_pong ? 2 : 1));
        auto *       sa    = reinterpret_cast<float *>(a + capacity * m_tile * k);
        const bool   hit   = shared_a && ctx.reuse_a;
        ctx.retain_a = shared_a != nullptr;

        panel_state * self    = nullptr;
        panel_state * peer    = nullptr;
        int8_t *      sibling = nullptr;
        if (bases) {
            bases[ith] = b;
            self       = new (b + state_offset) panel_state{};
        }
        if (cache) {
            for (size_t n = nt * ith / nth; n < nt * (ith + 1) / nth; ++n) {
                modes[n] = pack_b(n, cache + n * panel_bytes);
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
            if (!hit && shared_a && lanes > 1) {
                pack_a(ith, a + lane * m_tile * k, sa + lane * m_tile);
                share_a(shared_a, a, sa, m, count, lane);
            } else if (!hit) {
                for (size_t i = 0; i < count; ++i) {
                    pack_a(m + i, a + i * m_tile * k, sa + i * m_tile);
                }
            }
            const auto compute = [&](size_t n, const int8_t * panel, bool direct) {
                for (size_t i = 0; i < count; ++i) {
                    multiply(a + i * m_tile * k, panel, sa + i * m_tile, m + i, n, direct);
                }
            };
            const size_t first = nt * lane / lanes;
            const size_t last  = nt * (lane + 1) / lanes;
            if (!bases) {
                for (size_t n = first; n < last; ++n) {
                    const auto * panel = cache ? cache + n * panel_bytes : b;
                    compute(n, panel, cache ? modes[n] != 0 : pack_b(n, b));
                }
                continue;
            }
            // Peer ready for round r is published after its last read of our slot from r - 1.
            // With alternating slots this precedes reuse in r + 1, even across M chunks.
            for (size_t n = first; n + 1 < last; n += 2) {
                const size_t slot   = ping_pong ? (seq & 1) : 0;
                const size_t offset = slot * panel_bytes;
                auto *       panel  = b + offset;
                const bool   direct = cache ? modes[n + side] != 0 : pack_b(n + side, panel);
                ++seq;
                if (cache) {
                    std::memcpy(panel, cache + (n + side) * panel_bytes,
                                direct ? panel_bytes : n_tile * (k + sizeof(float)));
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
                compute(last - 1, b, pack_b(last - 1, b));
            }
        }
    }
};

struct f16_packs {
    spekernel::spe_pack_cast_function_def cast_a;
    spekernel::spe_pack_cast_function_def dequant_b;

    explicit f16_packs(q41_zero_point_mode mode) {
        SpineArchInfoDef march{};
        march.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
        march.fields.matrix_info  = 128;
        march.fields.vector_info  = 128;
        march.fields.core_ext_info.fields.rvv = 1 << 0;
        march.fields.core_ext_info.fields.ime = 1 << 1;
        cast_a = spekernel::ime2::get_spe_pack_cast_function(
            march.value, typeid(float), typeid(_Float16), 1, 1, m_tile, a_panel::tile_c);
        dequant_b = spekernel::ime2::get_spe_pack_cast_function(
            march.value, typeid(q41_block), typeid(_Float16), gemm_traits<q41_block>::block_n, q41_k,
            n_tile, b_panel::tile_c, mode);
        if (!cast_a || !dequant_b) {
            GGML_ABORT("f16 link: missing pack kernel (pack=%d q41=%d)", cast_a ? 1 : 0, dequant_b ? 1 : 0);
        }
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

template <typename View>
void q41_small_m(const quant_problem<q41_block, View> & problem, gemm_context & ctx, elementwise op,
                 const small_m_plan & plan) {
    const auto & [shape, input, weight, output, epilogue] = problem;
    const auto [m, n, k] = shape;
    const size_t ith = ctx.ith;
    const size_t nth = ctx.nth;
    const bool fixed = weight.mode == q41_zero_point_mode::fixed_8;
    const size_t blocks = plan.blocks;
    const size_t row_bytes = plan.row_bytes;
    const size_t packed_offset = plan.packed_offset;
    constexpr size_t block_bytes = small_m_plan::block_bytes;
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
            rvv::quantize_a_i8_r1(q41_k, reinterpret_cast<const float *>(src) + kb0 * q41_k,
                                  count * q41_k, quant_a + task * block_bytes);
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
            const auto * weights = reinterpret_cast<const uint8_t *>(weight_panel(weight, nt, k));
            const size_t cols = std::min(n_tile, n - col);
            write_tile(output, op, 0, nt, m, cols, [&](f32_output tile) {
                gemm(packed, weights, tile.data.data(), problem.shape.m, cols, blocks, tile.stride_bytes / sizeof(float));
            });
        }
        return;
    }
    const size_t per_thread = div_round_up(blocks, nth);
    const size_t begin = ith * per_thread;
    const size_t end = std::min(begin + per_thread, blocks);
    if (begin < end) {
        rvv::quantize_a_i8_r1(q41_k, input.data.data() + begin * q41_k, (end - begin) * q41_k,
                              quant_a + begin * block_bytes);
    }
    ctx.runtime.sync();
    auto * tcm = reinterpret_cast<uint8_t *>(ctx.tcm.data.data());
    uint8_t * expanded = nullptr;
    if (plan.expand) {
        expanded = tcm;
        ime2::expand_q8_gemv_a(quant_a, expanded, blocks);
    }
    const uint8_t * gemv_a = quant_a;
    if (plan.copy) {
        std::memcpy(tcm + plan.copy_offset, quant_a, row_bytes);
        gemv_a = tcm + plan.copy_offset;
    }
    const auto gemv = fixed ? ime2::gemm_kernel_i8i4_m1_q40 : ime2::gemm_kernel_i8i4_m1_q41;
    const auto expand_gemv = fixed ? ime2::gemm_kernel_i8i4_m1_q40_expanded : ime2::gemm_kernel_i8i4_m1_q41_expanded;
    for (size_t nt = ith; nt * n_tile < n; nt += nth) {
        const size_t col = nt * n_tile;
        const auto * weights = reinterpret_cast<const uint8_t *>(weight_panel(weight, nt, k));
        const size_t cols = std::min(n_tile, n - col);
        write_tile(output, op, 0, nt, 1, cols, [&](f32_output tile) {
            if (expanded) {
                expand_gemv(gemv_a, weights, tile.data.data(), cols, blocks, expanded);
            } else {
                gemv(gemv_a, weights, tile.data.data(), cols, blocks);
            }
        });
    }
}

template <typename View> struct f16_gemm {
    static constexpr size_t block_k = gemm_traits<q41_block>::block_k;
    const quant_problem<q41_block, View> & problem;
    const f16_packs & packs;
    gemm_context & ctx;
    detail::elementwise op;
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
        const auto & input = problem.input;
        packs.cast_a(const_cast<float *>(input.data.data()), row * input.stride_bytes + k0 * sizeof(float),
                     input.stride_bytes, a, 0, pitch * m_tile * sizeof(_Float16), rows, kk, 1, kk / a_panel::tile_c);
    }

    void pack_b(_Float16 * b, const gemm_weight<q41_block> & weight, size_t nt, size_t k0, size_t kk) const {
        const auto * src = weight_panel(weight, nt, k) + k0 / block_k;
        const size_t stride = k / block_k * sizeof(*src);
        packs.dequant_b(const_cast<q41_block *>(src), 0, stride, b, 0, (kk / b_panel::tile_c) * b_bytes,
                        1, kk / block_k, 1, kk / b_panel::tile_c);
    }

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

    void dense_tile(const _Float16 * a, const _Float16 * b, const gemm_output<View> & output,
                    size_t row, size_t nt, size_t k0, size_t kk) const {
        const size_t rows = std::min(m_tile, m - row);
        const size_t cols = std::min(n_tile, n - nt * n_tile);
        write_tile(output, op, row, nt, rows, cols, [&](f32_output tile) {
            multiply(a, b, tile.data, output_stride(tile), rows, cols, kk, k0 != 0);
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
                    dense_tile(tcm + i * pitch, b, problem.output, mb + i, nt, k0, kk);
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
                        dense_tile(tcm + i * kb, b, problem.output, mb + i, nt, k0, kk);
                    }
                }
            }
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
        multiply(a, b, tile, partial_stride(slices), rows, std::min(n_tile, n - nt * n_tile), ks);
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
                write_tile(problem.output, op, row, nt, rows, cols, [&](f32_output tile) {
                    ime2::reduce_kernel(c_slice(partials.tile_ptr(t * slices)), partial_stride(slices),
                                        tile.data, output_stride(tile), slices, rows, cols);
                });
            }
        }
    }

    void paired_k(const f16_plan & plan) const {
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
            write_tile(problem.output, op, row, nt, rows, cols, [&](f32_output tile) {
                for (size_t k0 = 0; k0 < k; k0 += kb) {
                    const size_t kk = std::min(kb, k - k0);
                    pack_a(tcm, row, rows, k0, kk, kb);
                    pack_b(b, problem.weight, nt, k0, kk);
                    multiply(tcm, b, tile.data, output_stride(tile), rows, cols, kk, k0 != 0);
                }
            });
        }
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

    void run(const f16_plan & plan) const {
        switch (plan.path) {
            case f16_path::split_n:         resident_a(0, m, plan.kb, ith, nt_count, nth); break;
            case f16_path::split_n_blocked: split_n_blocked(plan.kb, plan.m_block);        break;
            case f16_path::split_mn:        split_mn(plan);                               break;
            case f16_path::paired_k:        paired_k(plan);                               break;
            case f16_path::split_k:         split_k(plan);                                break;
            case f16_path::stream_k:        stream_k(plan.kb);                            break;
        }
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
                    dense_tile(tcm + mt * m_tile * kb, b, proj.output, mt * m_tile, nt, k0, kk);
                }
            }
        }
    }
};

}  // namespace

size_t gemm_q41_workspace(gemm_shape shape, bool is_2d, int n_threads) {
    GGML_ASSERT(n_threads > 0);
    const size_t mt = div_round_up(shape.m, m_tile);
    const size_t nt = div_round_up(shape.n, n_tile);
    const size_t partials = partials_bytes(mt, nt, n_threads, max_paired_workers * sizeof(uint64_t));
    GGML_ASSERT(!mt || !nt || partials);
    const size_t gemv = plan_small_m(shape, is_2d, false, 0).workspace_bytes;
    return std::max(partials, GGML_PAD(gemv, sizeof(int64_t)));
}

size_t gemm_f16_ffn_workspace(gemm_shape shape) {
    return ffn_pack_bytes(shape);
}

template <typename View>
bool detail::executor<q41_block>::compute(gemm_shape shape, const f32_input & input, const gemm_weight<q41_block> & weight,
                                          const gemm_output<View> & output, gemm_context & ctx, elementwise op) {
    const auto mode = weight.mode;
    if (!valid_quant_weight(weight, shape, output) || !ctx.tcm.data.data() || !ctx.tcm.size ||
        (mode != q41_zero_point_mode::fixed_8 && mode != q41_zero_point_mode::per_row)) {
        return false;
    }
    const quant_problem<q41_block, View> problem{ shape, input, weight, output };
    if (shape.m == 1 || use_m4(shape, input.is_2d)) {
        const auto plan = plan_small_m(shape, input.is_2d, mode == q41_zero_point_mode::fixed_8, ctx.tcm.size);
        if (!ctx.workspace.data.data() || ctx.workspace.size < plan.workspace_bytes) {
            return false;
        }
        q41_small_m(problem, ctx, op, plan);
        return true;
    }
    if (int8_prefill_enabled()) {
        const int8_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
        if (schedule.supported(input.is_2d, weight.standalone, q41_k) && __riscv_vlenb() == 128) {
            const auto plan = schedule.plan_q41();
            int8_gemm<View>{ input, output, ctx, op, schedule }.run(weight, plan);
            return true;
        }
    }
    const quant_f16_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
    if (schedule.k_capacity(m_tile) < q41_k || !a_panel::is_aligned(ctx.tcm.data.data())) {
        return false;
    }
    const auto plan = schedule.plan(native_output_v<View>);
    f16_gemm<View>{ problem, get_f16_packs(mode), ctx, op }.run(plan);
    return true;
}

template <typename View>
bool detail::executor<q51_block>::compute(gemm_shape shape, const f32_input & input, const gemm_weight<q51_block> & weight,
                                          const gemm_output<View> & output, gemm_context & ctx, elementwise op) {
    if (!valid_quant_weight(weight, shape, output) || !ctx.tcm.data.data() || !int8_prefill_enabled()) {
        return false;
    }
    const int8_schedule schedule{ shape, ctx.nth, ctx.tcm.size, ctx.workspace };
    const auto plan = schedule.plan_q51(input.is_2d, weight.standalone);
    if (!plan || __riscv_vlenb() != 128) {
        return false;
    }
    int8_gemm<View>{ input, output, ctx, op, schedule }.run(weight, plan);
    return true;
}

bool gemm_dispatch_ffn(const quant_problem<q41_block> (&problems)[2], gemm_context & ctx, bool trace) {
    const auto & [first, second] = problems;
    const auto & input = first.input;
    const auto & other = second.input;
    const auto [m, n, k] = first.shape;
    const auto & shape = second.shape;
    const auto mode = first.weight.mode;
    ctx.retain_a = false;
    if (mode != q41_zero_point_mode::fixed_8 || second.weight.mode != mode || !input.is_2d || !other.is_2d ||
        input.data.data() != other.data.data() || input.stride_bytes != other.stride_bytes ||
        m != shape.m || n != shape.n || k != shape.k || !m || !n || n % n_tile || k % q41_k ||
        !valid_shape(shape, ctx) || !ctx.tcm.data.data() || !a_panel::is_aligned(ctx.tcm.data.data())) {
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
    const auto plan = plan_ffn({ first.shape, ctx.nth, ctx.tcm.size, ctx.workspace });
    if (!plan.packed) {
        return false;
    }
    f16_gemm<row_major_view<float>>{ first, get_f16_packs(mode), ctx, {} }.ffn(second, plan, trace);
    return true;
}

template bool detail::executor<q41_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q41_block> &, const gemm_output<row_major_view<float>> &, gemm_context &, elementwise);
template bool detail::executor<q41_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q41_block> &, const gemm_output<row_major_view<_Float16>> &, gemm_context &, elementwise);
template bool detail::executor<q41_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q41_block> &, const gemm_output<tile_8x8_view<float>> &, gemm_context &, elementwise);
template bool detail::executor<q41_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q41_block> &, const gemm_output<tile_8x8_view<_Float16>> &, gemm_context &, elementwise);
template bool detail::executor<q51_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q51_block> &, const gemm_output<row_major_view<float>> &, gemm_context &, elementwise);
template bool detail::executor<q51_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q51_block> &, const gemm_output<row_major_view<_Float16>> &, gemm_context &, elementwise);
template bool detail::executor<q51_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q51_block> &, const gemm_output<tile_8x8_view<float>> &, gemm_context &, elementwise);
template bool detail::executor<q51_block>::compute(
    gemm_shape, const f32_input &, const gemm_weight<q51_block> &, const gemm_output<tile_8x8_view<_Float16>> &, gemm_context &, elementwise);

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
