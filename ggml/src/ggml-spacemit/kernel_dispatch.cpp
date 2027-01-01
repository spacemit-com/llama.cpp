#if defined(RISCV64_SPACEMIT_IME2)
#define GGML_COMMON_DECL_CPP
#include "kernel_dispatch.h"

#include "ime_kernels.h"
#include "int4_pack.h"
#include "i4_resident.h"
#include "rvv_kernels.h"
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
using ggml::spacemit::a_pack;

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

static inline void copy_panel(int8_t * dst, const int8_t * src, size_t bytes) {
    while (bytes >= 2048) {
        asm volatile(
            "vl4re8.v v0, (%0)\n\t"
            "vl4re8.v v4, (%1)\n\t"
            "vl4re8.v v8, (%2)\n\t"
            "vs4r.v v0, (%4)\n\t"
            "vl4re8.v v12, (%3)\n\t"
            "vs4r.v v4, (%5)\n\t"
            "vs4r.v v8, (%6)\n\t"
            "vs4r.v v12, (%7)"
            :
            : "r"(src), "r"(src + 512), "r"(src + 1024), "r"(src + 1536),
              "r"(dst), "r"(dst + 512), "r"(dst + 1024), "r"(dst + 1536)
            : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
        src += 2048;
        dst += 2048;
        bytes -= 2048;
    }
    while (bytes >= 1024) {
        const auto x0 = __riscv_vle8_v_i8m4(src, 512);
        const auto x1 = __riscv_vle8_v_i8m4(src + 512, 512);
        __riscv_vse8_v_i8m4(dst, x0, 512);
        __riscv_vse8_v_i8m4(dst + 512, x1, 512);
        dst += 1024;
        src += 1024;
        bytes -= 1024;
    }
    if (bytes) {
        std::memcpy(dst, src, bytes);
    }
}

static size_t repair_i4_head(const _Float16 * tiles, const float * sa, const float * x, size_t activation_stride,
                             gemm_weight_view weight, size_t weight_stride, size_t n, size_t k,
                             float * dst, size_t stride, const float * gamma, float eps) {
    size_t repaired = 0;
    for (size_t j = 0; j < 4; ++j) {
        auto * out = dst + j * 32;
        bool repair = false;
        for (size_t r = 0; r < 32; ++r) {
            for (size_t c = 0; c < 32; ++c) {
                const size_t index = ((r / 8) * 4 + c / 8) * 64 + (r % 8) * 8 + c % 8;
                const float value = float(tiles[j * 1024 + index]) * sa[r];
                out[r * stride + c] = value;
                repair |= !std::isfinite(value);
            }
        }
        if (repair) {
            const auto * blocks = resident::enabled() ? resident::restore(resident::panel(weight.data(), n + j, k / 32), k / 32) :
                                  weight.tile_ptr_strided(n + j, 0, weight_stride);
            gemm_q40_reference(x, activation_stride, blocks, k, out, stride, true);
            ++repaired;
        }
    }
    rvv::rms_norm_head128_tcm_f32(dst, gamma, eps, dst, stride, stride);
    return repaired;
}

static bool gemm_int4_prefill(gemm_activation_view activation, size_t activation_stride,
                              gemm_weight_view weight, size_t weight_stride,
                              gemm_output_view output, size_t output_stride,
                              gemm_shape shape, gemm_context & ctx, const float * gamma = nullptr, float eps = 0.0f,
                           const float * rope = nullptr) {
    constexpr size_t head_tiles = 4;
    constexpr size_t head_width = head_tiles * 32;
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
    static const bool tiled_rms = [] {
        const char * mode = std::getenv("GGML_SPACEMIT_I4_RMS_TCM");
        return mode && std::strcmp(mode, "fp16") == 0;
    }();
    const bool f16_tiles = gamma && tiled_rms;
    const size_t c_tile_bytes = gamma ? 32 * head_width * (f16_tiles ? sizeof(_Float16) : sizeof(float)) : 0;
    if ((rope && !f16_tiles) || (gamma && nt % head_tiles) || ctx.tcm.size < panel_bytes + tile_bytes + c_tile_bytes) {
        return false;
    }
    const bool ready_b = resident::enabled();
    const size_t local_capacity = (ctx.tcm.size - panel_bytes) / (tile_bytes + c_tile_bytes);
    size_t target_groups = shape.m >= 2048 ? 8 : shape.m >= 256 ? 4 : 2;
    if (ctx.resident_q5_weights && ctx.nth == 8 && (shape.m == 128 || shape.m == 256)) {
        target_groups = 1;
        while (target_groups < 8 && mt > target_groups * local_capacity) {
            target_groups *= 2;
        }
    }
    size_t groups = std::min({size_t(ctx.nth), target_groups, mt});
    while (ctx.nth % groups) {
        --groups;
    }
    const size_t lanes = ctx.nth / groups;
    static const bool share_a = [] {
        const char * value = std::getenv("GGML_SPACEMIT_I4_SHARE_A");
        return value && std::strcmp(value, "1") == 0;
    }();
    static const bool share_b = [] {
        const char * value = std::getenv("GGML_SPACEMIT_I4_SHARE_B");
        return value && std::strcmp(value, "1") == 0;
    }();
    struct alignas(64) pair_state {
        std::atomic<size_t> ready[2] = {{0}, {0}};
    };
    const size_t state_offset = (ctx.tcm.size - sizeof(pair_state)) & ~(alignof(pair_state) - 1);
    const size_t dual_capacity = state_offset > 2 * panel_bytes ?
                                (state_offset - 2 * panel_bytes) / (tile_bytes + c_tile_bytes) : 0;
    const size_t group_tiles = mt / groups;
    const size_t n_step = gamma ? head_tiles : 1;
    const size_t n_units = nt / n_step;
    const bool balanced = ctx.nth == 8 && mt % groups == 0 && n_units % lanes == 0 && n_units >= lanes;
    auto ** bases = reinterpret_cast<int8_t **>(balanced && (share_a || share_b) ?
        aligned_workspace(ctx, ctx.nth, sizeof(int8_t *)) : nullptr);
    const bool use_a = bases && share_a && shape.m <= 512 && lanes >= 2 && lanes % 2 == 0 && group_tiles >= 2;
    const bool use_b = bases && !use_a && share_b && shape.m >= 256 && groups % 2 == 0 &&
                       nt % (2 * lanes) == 0 && dual_capacity &&
                       (group_tiles + dual_capacity - 1) / dual_capacity ==
                       (group_tiles + local_capacity - 1) / local_capacity;
    const size_t side = ctx.ith % 2;
    const size_t group = use_b ? (ctx.ith / 2 / lanes) * 2 + side : ctx.ith / lanes;
    const size_t lane = use_b ? (ctx.ith / 2) % lanes : ctx.ith % lanes;
    const size_t capacity = use_b ? dual_capacity : local_capacity;
    const size_t m_first = mt * group / groups;
    const size_t m_last = mt * (group + 1) / groups;
    const size_t n_first = n_units * lane / lanes * n_step;
    const size_t n_last = n_units * (lane + 1) / lanes * n_step;
    if (n_first == n_last) {
        return true;
    }
    auto * b = ctx.tcm.data.data();
    auto * a = b + (use_b ? 2 : 1) * panel_bytes;
    const size_t a_bytes = 32 * k;
    const size_t base_capacity = ((use_b ? state_offset : ctx.tcm.size) - (use_b ? 2 : 1) * panel_bytes) / tile_bytes;
    const bool layout_unchanged = !gamma || (balanced && group_tiles <= capacity &&
        (base_capacity - group_tiles) * a_bytes >= group_tiles * c_tile_bytes);
    const size_t scale_capacity = layout_unchanged ? base_capacity : capacity;
    auto * sa = reinterpret_cast<float *>(a + scale_capacity * a_bytes);
    // When the entire M group fits, use the free space between its A tiles and the original scale array.
    auto * scratch = gamma ? (layout_unchanged ? a + group_tiles * a_bytes :
                              reinterpret_cast<int8_t *>(sa + capacity * 32)) : nullptr;
    auto * c = reinterpret_cast<float *>(scratch);
    auto * tiles = reinterpret_cast<_Float16 *>(scratch);
    int8_t * sibling = nullptr;
    pair_state * self = nullptr;
    const pair_state * peer = nullptr;
    if (use_a || use_b) {
        bases[ctx.ith] = b;
        if (use_b) {
            self = new (b + state_offset) pair_state{};
        }
        ctx.runtime.sync();
        sibling = bases[ctx.ith ^ 1];
        if (use_b) {
            peer = reinterpret_cast<const pair_state *>(sibling + state_offset);
        }
    }
    const auto * sibling_a = use_a ? sibling + panel_bytes : nullptr;
    const auto * sibling_sa = use_a ? reinterpret_cast<const float *>(sibling_a + scale_capacity * a_bytes) : nullptr;
    // With a fixed M split, one round leaves every local A tile and scale intact beyond the node barrier.
    if (balanced && !use_a && group_tiles <= capacity && layout_unchanged) {
        ctx.retain_a = use_b ? a_pack::INT4_PAIRED_B : a_pack::INT4;
    }
    const bool hit = ctx.retain_a != a_pack::NONE && ctx.reuse_a == ctx.retain_a;
    prefill_phase_stats phase("int4", shape, ctx.ith);
    size_t fallback_tiles = 0;
    size_t shared_a_tiles = 0;
    size_t shared_b_panels = 0;
    size_t sequence = 0;
    size_t wait_calls = 0;
    uint64_t wait_ns = 0;
    for (size_t m = m_first; m < m_last; m += capacity) {
        const size_t count = std::min(capacity, m_last - m);
        for (size_t i = use_a ? side : 0; !hit && i < count; i += use_a ? 2 : 1) {
            const auto * x = activation.tile_ptr_strided((m + i) * 32, 0, activation_stride);
            const prefill_phase_timer timer(phase, phase.a, phase.ac);
            ime2::pack_i4_m32_adj(x, activation_stride, int(k), a + i * 32 * k, sa + i * 32);
        }
        if (use_a) {
            shared_a_tiles += (count + side) / 2;
            const prefill_phase_timer timer(phase, wait_ns, wait_calls);
            ctx.runtime.sync();
        }
        const auto pack = [&](size_t n, int8_t * panel) {
            if (ready_b) {
                const auto * src = resident::panel(weight.data(), n, k / 32);
                const prefill_phase_timer timer(phase, phase.b, phase.bc);
                copy_panel(panel, src, panel_bytes);
                return resident::valid(panel, k / 32);
            }
            const auto * blocks = weight.tile_ptr_strided(n, 0, weight_stride);
            return (prefill_phase_timer(phase, phase.b, phase.bc), ime2::pack_i4_n32_adj(blocks, panel, k / 32));
        };
        const auto compute = [&](size_t n, const int8_t * panel, bool packed) {
            const auto * sb = reinterpret_cast<const _Float16 *>(panel + 16 * k);
            for (size_t i = 0; i < count; ++i) {
                const bool remote_a = use_a && i % 2 != side;
                const auto * ai = (remote_a ? sibling_a : a) + i * 32 * k;
                if (f16_tiles) {
                    auto * tile = tiles + i * 32 * head_width + (n % head_tiles) * 32 * 32;
                    if (packed) {
                        const prefill_phase_timer timer(phase, phase.g, phase.gc);
                        ime2::i4_hp_m32n32_f16_tiles(ai, panel, k / 32, tile, sb);
                    } else {
                        // Mark the entire N32 panel for FP32 repair before normalization.
                        std::memset(tile, 0xff, 32 * 32 * sizeof(_Float16));
                    }
                    continue;
                }
                const auto * sai = (remote_a ? sibling_sa : sa) + i * 32;
                auto * tile = gamma ? c + i * 32 * head_width + (n % head_tiles) * 32 :
                             output.tile_ptr_strided((m + i) * 32, n * 32, output_stride);
                const size_t stride = gamma ? head_width : output_stride;
                if (!packed || (prefill_phase_timer(phase, phase.g, phase.gc), ime2::i4_hp_m32n32(ai, panel, k / 32,
                                        tile, stride * sizeof(float), sai, sb))) {
                    const auto * x = activation.tile_ptr_strided((m + i) * 32, 0, activation_stride);
                    const auto * blocks = ready_b ? resident::restore(panel, k / 32) : weight.tile_ptr_strided(n, 0, weight_stride);
                    gemm_q40_reference(x, activation_stride, blocks, k, tile, stride, packed);
                    ++fallback_tiles;
                }
            }
        };
        const auto normalize = [&](size_t n) {
            if (!gamma || n % head_tiles != head_tiles - 1) {
                return;
            }
            for (size_t i = 0; i < count; ++i) {
                auto * dst = output.tile_ptr_strided((m + i) * 32, (n + 1 - head_tiles) * 32, output_stride);
                if (!f16_tiles) {
                    rvv::rms_norm_head128_tcm_f32(c + i * 32 * head_width, gamma, eps, dst, output_stride);
                    continue;
                }
                const auto * head = tiles + i * 32 * head_width;
                const auto * scales = (use_a && i % 2 != side ? sibling_sa : sa) + i * 32;
                const auto * coeff = rope ? rope + (m + i) * 32 * head_width : nullptr;
                if (!rvv::rms_norm_head128_tcm_f16(head, scales, gamma, eps, dst, output_stride, coeff)) {
                    const auto * x = activation.tile_ptr_strided((m + i) * 32, 0, activation_stride);
                    fallback_tiles += repair_i4_head(head, scales, x, activation_stride, weight, weight_stride,
                                                     n + 1 - head_tiles, k, dst, output_stride, gamma, eps);
                    if (coeff) {
                        rvv::rotate_neox128_rows(dst, output_stride, coeff);
                    }
                }
            }
        };
        if (use_b) {
            // A peer publishes the next round only after its last read of this slot.
            for (size_t n = n_first; n < n_last; n += 2) {
                const size_t slot = sequence % 2;
                const size_t offset = slot * panel_bytes;
                auto * panel = b + offset;
                const bool packed = pack(n + side, panel);
                const size_t ready_min = 2 * ++sequence;
                self->ready[slot].store(ready_min + packed, std::memory_order_release);
                compute(n + side, panel, packed);
                size_t ready;
                {
                    const prefill_phase_timer timer(phase, wait_ns, wait_calls);
                    do {
                        ready = peer->ready[slot].load(std::memory_order_acquire);
                    } while (ready < ready_min);
                }
                compute(n + 1 - side, sibling + offset, (ready & 1) != 0);
                normalize(n + 1);
                ++shared_b_panels;
            }
        } else {
            for (size_t n = n_first; n < n_last; ++n) {
                compute(n, b, pack(n, b));
                normalize(n);
            }
        }
        if (use_a && m + count < m_last) {
            const prefill_phase_timer timer(phase, wait_ns, wait_calls);
            ctx.runtime.sync();
        }
    }
    static const bool trace = std::getenv("GGML_SPACEMIT_INT4_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "SPACEMIT_INT4 M=%zu N=%zu K=%zu worker=%u groups=%zu tiles=%zu fallback=%zu rope=%d\n",
                     shape.m, shape.n, k, ctx.ith, groups, (m_last - m_first) * (n_last - n_first), fallback_tiles, int(rope != nullptr));
    }
    static const bool trial_trace = std::getenv("GGML_SPACEMIT_I4_TRIAL_TRACE") != nullptr;
    if (trial_trace) {
        std::fprintf(stderr, "I4_TRIAL mode=%s M=%zu N=%zu K=%zu worker=%u apack_tiles=%zu bpack_panels=%zu remote_a=%zu remote_b=%zu copies=%zu wait_ns=%llu wait_calls=%zu fallback=%zu reuse=%d\n",
                     ready_b ? "tcm" : use_a ? "a" : use_b ? "b" : "base", shape.m, shape.n, k, ctx.ith,
                     hit ? 0 : (m_last - m_first) - shared_a_tiles,
                     ready_b ? 0 : (n_last - n_first) * ((m_last - m_first + capacity - 1) / capacity) - shared_b_panels,
                     shared_a_tiles, shared_b_panels,
                     ready_b ? (n_last - n_first) * ((m_last - m_first + capacity - 1) / capacity) - shared_b_panels : 0,
                     (unsigned long long) wait_ns, wait_calls, fallback_tiles, int(hit));
    }
    return true;
}

bool gemm_int4_rms(gemm_activation_view activation, size_t activation_stride, gemm_weight_view weight,
                  gemm_output_view output, size_t output_stride, gemm_shape shape, gemm_context & ctx,
                  const float * gamma, float eps, const float * rope) {
    // The standalone RMSNorm uses a different reduction for each worker's last 1-3 rows.
    const size_t rows = shape.m * (shape.n / 128);
    if (!ctx.nth || rows % (size_t(ctx.nth) * 4) != 0) {
        return false;
    }
    return gemm_int4_prefill(activation, activation_stride, weight, shape.k / 32, output, output_stride,
                             shape, ctx, gamma, eps, rope);
}

bool gemm_int4_swiglu(gemm_activation_view activation, size_t activation_stride,
                      gemm_weight_view gate, gemm_weight_view up, gemm_output_view output,
                      size_t output_stride, gemm_shape shape, gemm_context & ctx) {
    const size_t k = shape.k;
    const size_t mt = shape.m / 32;
    const size_t nt = shape.n / 32;
    const size_t blocks = k / 32;
    const size_t panel_bytes = 20 * k;
    const size_t tile_bytes = 32 * (k + sizeof(float));
    constexpr size_t scratch_bytes = 2 * 32 * 32 * sizeof(float);
    const size_t reserved = 2 * panel_bytes + scratch_bytes;
    if (ctx.nth != 8 || __riscv_vlenb() != 128 || !ctx.tcm.data.data() ||
        ctx.tcm.size < reserved + tile_bytes || !mt || nt < 2 || !blocks) {
        return false;
    }
    const size_t capacity = (ctx.tcm.size - reserved) / tile_bytes;
    const size_t groups = shape.m >= 2048 ? 8 : 4;
    const size_t lanes = ctx.nth / groups;
    const size_t group = ctx.ith / lanes;
    const size_t lane = ctx.ith % lanes;
    const size_t m_end = mt * (group + 1) / groups;
    auto * b0 = ctx.tcm.data.data();
    auto * b1 = b0 + panel_bytes;
    auto * gate_tile = reinterpret_cast<float *>(b1 + panel_bytes);
    auto * up_tile = gate_tile + 32 * 32;
    auto * a = b0 + reserved;
    auto * sa = reinterpret_cast<float *>(a + capacity * 32 * k);
    prefill_phase_stats phase("int4", shape, ctx.ith);
    size_t fallback = 0;
    size_t fused_tiles = 0;
    size_t swiglu_calls = 0;
    uint64_t swiglu_ns = 0;
    for (size_t m = mt * group / groups; m < m_end; m += capacity) {
        const size_t count = std::min(capacity, m_end - m);
        for (size_t i = 0; i < count; ++i) {
            prefill_phase_timer timer(phase, phase.a, phase.ac);
            ime2::pack_i4_m32_adj(activation.tile_ptr_strided((m + i) * 32, 0, activation_stride),
                                 activation_stride, int(k), a + i * 32 * k, sa + i * 32);
        }
        for (size_t n = nt * lane / lanes; n < nt * (lane + 1) / lanes; ++n) {
            const auto prepare = [&](gemm_weight_view w, int8_t * dst) {
                prefill_phase_timer timer(phase, phase.b, phase.bc);
                if (!resident::enabled()) {
                    return ime2::pack_i4_n32_adj(w.tile_ptr_strided(n, 0, blocks), dst, blocks);
                }
                copy_panel(dst, resident::panel(w.data(), n, blocks), panel_bytes);
                return resident::valid(dst, blocks);
            };
            const bool gate_packed = prepare(gate, b0);
            const bool up_packed = prepare(up, b1);
            for (size_t i = 0; i < count; ++i) {
                const auto compute = [&](bool packed, gemm_weight_view weight, const int8_t * panel, float * dst) {
                    if (!packed || (prefill_phase_timer(phase, phase.g, phase.gc),
                        ime2::i4_hp_m32n32(a + i * 32 * k, panel, blocks, dst, 32 * sizeof(float),
                                          sa + i * 32, reinterpret_cast<const _Float16 *>(panel + 16 * k)))) {
                        gemm_q40_reference(activation.tile_ptr_strided((m + i) * 32, 0, activation_stride),
                                           activation_stride, resident::enabled() ? resident::restore(panel, blocks) :
                                               weight.tile_ptr_strided(n, 0, blocks), k, dst, 32, packed);
                        ++fallback;
                    }
                };
                compute(gate_packed, gate, b0, gate_tile);
                compute(up_packed, up, b1, up_tile);
                const prefill_phase_timer timer(phase, swiglu_ns, swiglu_calls);
                auto * dst = output.tile_ptr_strided((m + i) * 32, n * 32, output_stride);
                for (size_t r = 0; r < 32; r += 2) {
                    const auto g = __riscv_vle32_v_f32m2(gate_tile + r * 32, 64);
                    const auto u = __riscv_vle32_v_f32m2(up_tile + r * 32, 64);
                    const auto y = rvv::swiglu_f32m2(g, u, 64);
                    __riscv_vse32_v_f32m1(dst + r * output_stride, __riscv_vget_v_f32m2_f32m1(y, 0), 32);
                    __riscv_vse32_v_f32m1(dst + (r + 1) * output_stride, __riscv_vget_v_f32m2_f32m1(y, 1), 32);
                }
                ++fused_tiles;
            }
        }
    }
    static const bool trace = std::getenv("GGML_SPACEMIT_I4_TRIAL_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "I4_TRIAL mode=ffn M=%zu N=%zu K=%zu worker=%u fused_tiles=%zu fallback=%zu swiglu_ns=%llu swiglu_calls=%zu\n",
                     shape.m, shape.n, k, ctx.ith, fused_tiles, fallback, (unsigned long long) swiglu_ns, swiglu_calls);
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
    if (shape.m % 16 || shape.n % 32 || shape.k % 32 || (ctx.q51_weights && !k64) || !nth || ith >= nth ||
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
    const bool   hit   = shared_pack && ctx.reuse_a == a_pack::INT8;
    ctx.retain_a = shared_pack ? a_pack::INT8 : a_pack::NONE;
    const bool legacy_b = fixed_zp_8 && resident::enabled();
    auto pack_panel = [&](size_t n, int8_t * dst) {
        if (ctx.q51_weights) {
            const auto * q51 = reinterpret_cast<const nrow_block_q5_1<32> *>(weight.data());
            return (prefill_phase_timer(phase, phase.b, phase.bc), ime2::pack_q51_i8_hp_n32(q51 + n * (k / 32), dst, k / 32));
        }
        const auto * blocks = legacy_b ? resident::restore(resident::panel(weight.data(), n, k / 32), k / 32) :
                                       weight.tile_ptr_strided(n, 0, weight_stride);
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
