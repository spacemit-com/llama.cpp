#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "kernel_dispatch.h"

#include "ime_kernels.h"
#include "int4_pack.h"
#include <riscv_vector.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <new>
#include <time.h>
#include <utility>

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

// Temporary profiling: buffer totals on each worker and print only at thread exit.
struct prefill_phase_totals {
    uint64_t a = 0, b = 0, g = 0;
    size_t ac = 0, bc = 0, gc = 0;
    unsigned worker = 0;
    bool used = false;
    size_t m = 0;
};

struct prefill_phase_thread {
    prefill_phase_totals int8, int4;

    ~prefill_phase_thread() {
        for (auto entry : { std::pair<const char *, prefill_phase_totals *>{ "int8", &int8 }, { "int4", &int4 } }) {
            const auto & t = *entry.second;
            if (t.used) {
                std::fprintf(stderr,
                             "PHASE path=%s M=%zu worker=%u apack_ns=%llu apack_calls=%zu "
                             "bpack_ns=%llu bpack_calls=%zu gemm_ns=%llu gemm_calls=%zu\n",
                             entry.first, t.m, t.worker, (unsigned long long) t.a, t.ac,
                             (unsigned long long) t.b, t.bc, (unsigned long long) t.g, t.gc);
            }
        }
    }
};

static thread_local prefill_phase_thread prefill_thread_totals;

struct prefill_phase_stats {
    bool enabled;
    prefill_phase_totals & t;
    uint64_t & a;
    uint64_t & b;
    uint64_t & g;
    size_t & ac;
    size_t & bc;
    size_t & gc;

    prefill_phase_stats(const char * path, gemm_shape shape, unsigned worker) :
        enabled([] {
            const char * value = std::getenv("GGML_SPACEMIT_PREFILL_PROFILE");
            return value && std::strcmp(value, "1") == 0;
        }()),
        t(std::strcmp(path, "int4") == 0 ? prefill_thread_totals.int4 : prefill_thread_totals.int8),
        a(t.a), b(t.b), g(t.g), ac(t.ac), bc(t.bc), gc(t.gc) {
        if (enabled) {
            t.used = true;
            t.worker = worker;
            t.m = shape.m;
        }
    }
};

struct prefill_phase_timer {
    uint64_t & sum;
    size_t & calls;
    timespec start{};
    bool on;

    prefill_phase_timer(prefill_phase_stats & stats, uint64_t & elapsed, size_t & count) :
        sum(elapsed), calls(count), on(stats.enabled) {
        if (on) {
            clock_gettime(CLOCK_MONOTONIC_RAW, &start);
        }
    }

    ~prefill_phase_timer() {
        if (on) {
            timespec end{};
            clock_gettime(CLOCK_MONOTONIC_RAW, &end);
            sum += uint64_t(end.tv_sec - start.tv_sec) * 1000000000ull + uint64_t(end.tv_nsec - start.tv_nsec);
            ++calls;
        }
    }
};

static bool int4_prefill_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT4_PREFILL");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static void gemm_q40_reference(const float * x, size_t activation_stride, const void * blocks_ptr,
                              size_t k, float * out, size_t output_stride, bool repair_only) {
    using block = ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>;
    const auto * blocks = static_cast<const block *>(blocks_ptr);
    for (size_t r = 0; r < 32; ++r) {
        for (size_t c = 0; c < 32; ++c) {
            auto & dst = out[r * output_stride + c];
            if (repair_only && std::isfinite(dst)) {
                continue;
            }
            double sum = 0;
            for (size_t t = 0; t < k / 32; ++t) {
                double term = 0;
                const int zero = blocks[t].zp[c];
                for (size_t j = 0; j < 32; j += 2) {
                    const auto q = blocks[t].data[c * 16 + j / 2].val;
                    const auto * src = x + r * activation_stride + t * 32 + j;
                    term += double(src[0]) * (int(q & 15) - zero) + double(src[1]) * (int(q >> 4) - zero);
                }
                sum += term * double(blocks[t].scale[c]);
            }
            dst = float(sum);
        }
    }
}

static bool gemm_int4_prefill(gemm_activation_view activation, size_t activation_stride,
                              gemm_weight_view weight, size_t weight_stride,
                              gemm_output_view output, size_t output_stride,
                              gemm_shape shape, gemm_context & ctx) {
    const size_t k = shape.k;
    const size_t mt = shape.m / 32;
    const size_t nt = shape.n / 32;
    if (!int4_prefill_enabled() || !mt || !nt || !k || shape.m % 32 || shape.n % 32 || k % 32 ||
        activation_stride < k || output_stride < shape.n || !ctx.nth || ctx.ith >= ctx.nth ||
        !ctx.tcm.data.data() || __riscv_vlenb() != 128) {
        return false;
    }
    const size_t panel_bytes = 20 * k;
    const size_t tile_bytes = 32 * (k + sizeof(float));
    if (ctx.tcm.size < panel_bytes + tile_bytes) {
        return false;
    }
    const size_t target_groups = shape.m >= 2048 ? 8 : shape.m >= 256 ? 4 : 2;
    size_t groups = std::min({size_t(ctx.nth), target_groups, mt});
    while (ctx.nth % groups) {
        --groups;
    }
    const size_t capacity = (ctx.tcm.size - panel_bytes) / tile_bytes;
    const size_t lanes = ctx.nth / groups;
    const size_t group = ctx.ith / lanes;
    const size_t lane = ctx.ith % lanes;
    const size_t m_first = mt * group / groups;
    const size_t m_last = mt * (group + 1) / groups;
    const size_t n_first = nt * lane / lanes;
    const size_t n_last = nt * (lane + 1) / lanes;
    if (n_first == n_last) {
        return true;
    }
    auto * b = ctx.tcm.data.data();
    auto * a = b + panel_bytes;
    auto * sa = reinterpret_cast<float *>(a + capacity * 32 * k);
    const auto * sb = reinterpret_cast<const _Float16 *>(b + 16 * k);
    prefill_phase_stats phase("int4", shape, unsigned(ctx.ith));
    size_t fallback_tiles = 0;
    for (size_t m = m_first; m < m_last; m += capacity) {
        const size_t count = std::min(capacity, m_last - m);
        for (size_t i = 0; i < count; ++i) {
            const auto * x = activation.tile_ptr_strided((m + i) * 32, 0, activation_stride);
            prefill_phase_timer timer(phase, phase.a, phase.ac);
            ime2::pack_i4_m32_adj(x, activation_stride, int(k), a + i * 32 * k, sa + i * 32);
        }
        for (size_t n = n_first; n < n_last; ++n) {
            const auto * blocks = weight.tile_ptr_strided(n, 0, weight_stride);
            bool packed;
            {
                prefill_phase_timer timer(phase, phase.b, phase.bc);
                packed = ime2::pack_i4_n32_adj(blocks, b, k / 32);
            }
            for (size_t i = 0; i < count; ++i) {
                auto * tile = output.tile_ptr_strided((m + i) * 32, n * 32, output_stride);
                if (!packed || (prefill_phase_timer(phase, phase.g, phase.gc), ime2::i4_hp_m32n32(a + i * 32 * k, b, k / 32,
                                                   tile, output_stride * sizeof(float), sa + i * 32, sb))) {
                    const auto * x = activation.tile_ptr_strided((m + i) * 32, 0, activation_stride);
                    gemm_q40_reference(x, activation_stride, blocks, k, tile, output_stride, packed);
                    ++fallback_tiles;
                }
            }
        }
    }
    static const bool trace = std::getenv("GGML_SPACEMIT_INT4_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "SPACEMIT_INT4 M=%zu N=%zu K=%zu worker=%u groups=%zu tiles=%zu fallback=%zu\n",
                     shape.m, shape.n, k, ctx.ith, groups, (m_last - m_first) * (n_last - n_first), fallback_tiles);
    }
    return true;
}

template <>
bool gemm_kernel<isa::IME2>(gemm_activation_view activation, size_t activation_stride,
                            gemm_weight_view weight, size_t weight_stride, bool fixed_zp_8,
                            gemm_output_view output, size_t output_stride, gemm_shape shape, gemm_context & ctx) {
    if (fixed_zp_8 && gemm_int4_prefill(activation, activation_stride, weight, weight_stride,
                                        output, output_stride, shape, ctx)) {
        return true;
    }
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
    if (shape.m % 16 || shape.n % 32 || shape.k % 32 || !nth || ith >= nth ||
        !tcm || tcm_size < panel_bytes + tile_bytes || __riscv_vlenb() != 128) {
        return false;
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

    prefill_phase_stats phase("int8", shape, unsigned(ith));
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
        return (prefill_phase_timer(phase, phase.b, phase.bc), ime2::pack_int8_prefill_b_n32(blocks, k, fixed_zp_8, dst));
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
            (prefill_phase_timer(phase, phase.a, phase.ac), ime2::pack_q8_rows_m16(activation.tile_ptr_strided(ith * 16, 0, activation_stride),
                                   activation_stride, int(k), a + lane * 16 * k, sa + lane * 16));
            share_a16(ctx, a, sa, k, m, count, lane);
        } else if (!hit) {
            for (size_t i = 0; i < count; ++i) {
                (prefill_phase_timer(phase, phase.a, phase.ac), ime2::pack_q8_rows_m16(activation.tile_ptr_strided((m + i) * 16, 0, activation_stride),
                                       activation_stride, int(k), a + i * 16 * k, sa + i * 16));
            }
        }
        const auto compute = [&](size_t n, const int8_t * panel, bool direct) {
            for (size_t i = 0; i < count; ++i) {
                auto * tile = output.tile_ptr_strided((m + i) * 16, n * 32, output_stride);
                (prefill_phase_timer(phase, phase.g, phase.gc), ime2::gemm_int8_prefill_m16n32(a + i * 16 * k, panel, k, reinterpret_cast<uint8_t *>(tile),
                                                       output_stride * sizeof(float), sa + i * 16, direct));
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

}  // namespace spacemit_kernels::kernel
#endif  // RISCV64_SPACEMIT_IME2
