#pragma once

#include "output.h"
#include "../rvv_kernels.h"

#include "ggml-impl.h"

#include <atomic>

namespace spacemit_kernels::kernel::detail {

inline constexpr size_t q41_k = gemm_traits<q41_block>::block_k;
inline constexpr size_t max_paired_workers = 16;
inline constexpr size_t split_k_min = 2048;
inline constexpr size_t split_n_m_max = 256;
inline constexpr size_t workspace_align = 128;
inline constexpr size_t hp_k = 64;
inline constexpr size_t partial_tile_bytes = m_tile * n_tile * sizeof(_Float16);

inline size_t scratch_bytes(size_t count, size_t stride, size_t overhead) {
    return count <= (SIZE_MAX - overhead) / stride ? count * stride + overhead : 0;
}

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

}  // namespace spacemit_kernels::kernel::detail
