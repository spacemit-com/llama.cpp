#define GGML_COMMON_DECL_CPP
#include "int8-prefill.h"

#include "ime_kernels.h"
#include "repack.h"
#include "spacemit-context.h"

#include <riscv_vector.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace ggml::cpu::riscv64_spacemit {

namespace ime2 = spacemit_kernels::ime2;

static bool hp_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT8_HP");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// One tile stores A[K/16][16][16], FP16 sa[K/32][16], then FP16 restore[16].
static size_t hp_tile_bytes(size_t k) {
    return (16 * k + k + 32 + 127) & ~size_t(127);
}

static bool use_scale_two_apack() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT8_APACK");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool use_hp_bpack() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT8_BPACK");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static void share_a16(ggml::spacemit::context & ctx, int8_t * a, float * sa, size_t k,
                      size_t first, size_t count, size_t lane) {
    auto *       base   = reinterpret_cast<int8_t *>((uintptr_t(ctx.workspace) + 127) & ~uintptr_t(127));
    auto *       scales = reinterpret_cast<float *>(base + ctx.nth * 16 * k);
    std::memcpy(base + ctx.ith * 16 * k, a + lane * 16 * k, 16 * k);
    std::memcpy(scales + ctx.ith * 16, sa + lane * 16, 16 * sizeof(float));
    ctx.sync();
    for (size_t i = 0; i < count; ++i) {
        if (i != lane) {
            std::memcpy(a + i * 16 * k, base + (first + i) * 16 * k, 16 * k);
            std::memcpy(sa + i * 16, scales + (first + i) * 16, 16 * sizeof(float));
        }
    }
}

// Common TCM contract for the norm producer and its GEMM consumers.
static int8_t * resident_a(ggml::spacemit::context & ctx, size_t panel_bytes) {
    return static_cast<int8_t *>(ctx.shared.data) + panel_bytes;
}

bool int8_prefill_norm_pack(const ggml_tensor *       rms,
                            ggml_tensor *             mul,
                            const ggml_tensor *       next,
                            ggml::spacemit::context & ctx) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SPACEMIT_INT8_NORM_PACK");
        return !value || std::strcmp(value, "1") == 0;
    }();
    constexpr size_t k           = 1024;
    constexpr size_t panel_bytes = 32 * (k + sizeof(float));
    constexpr size_t tile_bytes  = panel_bytes / 2;
    // One M group, one tile per worker. Check every fallback before writing any output or TCM.
    if (!enabled || hp_enabled() || ctx.nth != 8 || mul->ne[0] != k || mul->ne[1] != 128 || mul->ne[2] != 1 ||
        mul->ne[3] != 1 || !next || next->op != GGML_OP_MUL_MAT || next->src[1] != mul || !next->src[0] ||
        next->src[0]->ne[0] != k || next->src[0]->ne[1] < 256 || !use_int8_prefill(next->src[0]) || !ctx.workspace ||
        ctx.workspace_size < 8 * tile_bytes + 127 || !ctx.shared.data ||
        ctx.shared.size < panel_bytes + 8 * tile_bytes || __riscv_vlenb() != 128) {
        return false;
    }
    const auto * x = rms->src[0];
    const auto * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    // The existing RMS_NORM_MUL matcher already checks F32 and the x/mul shapes.
    if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(mul)) {
        return false;
    }
    const size_t capacity = (ctx.shared.size - panel_bytes) / tile_bytes;
    auto *       a        = resident_a(ctx, panel_bytes);
    auto *       sa       = reinterpret_cast<float *>(a + capacity * 16 * k);
    const size_t row      = ctx.ith * 16;
    float        eps;
    std::memcpy(&eps, rms->op_params, sizeof(eps));
    ime2::pack_q8_rows_m16_rms_norm(static_cast<const float *>(x->data) + row * k, k, k, a + row * k, sa + row,
                                    static_cast<const float *>(w->data), static_cast<float *>(mul->data) + row * k,
                                    eps);
    share_a16(ctx, a, sa, k, 0, ctx.nth, ctx.ith);
    if (ctx.ith == 0 && std::getenv("GGML_SPACEMIT_INT8_TRACE")) {
        std::fprintf(stderr, "int8_norm_pack %s -> %s M=128 K=1024\n", mul->name, next->src[0]->name);
    }
    return true;
}

static int8_t * aligned_workspace(ggml::spacemit::context & ctx, size_t count, size_t stride) {
    if (!ctx.workspace || ctx.workspace_size < 127 || count > (ctx.workspace_size - 127) / stride) {
        return nullptr;
    }
    return reinterpret_cast<int8_t *>((uintptr_t(ctx.workspace) + 127) & ~uintptr_t(127));
}

static bool hp_prefill_compute(const ggml_tensor *       weights,
                               const ggml_tensor *       input,
                               ggml_tensor *             output,
                               ggml::spacemit::context & ctx) {
    const size_t k           = weights->ne[0];
    const size_t ncols       = weights->ne[1];
    const size_t mt          = input->ne[1] / 16;
    const size_t nt          = (ncols + 47) / 48;
    const size_t panel_bytes = 48 * (k + sizeof(float));
    const size_t tile_bytes  = hp_tile_bytes(k);
    const bool   two_pass    = use_scale_two_apack();
    const size_t b_bytes     = (panel_bytes + 127) & ~size_t(127);
    if (!ctx.shared.data || ctx.shared.size < b_bytes + tile_bytes || __riscv_vlenb() != 128) {
        return false;
    }
    const size_t capacity = (ctx.shared.size - b_bytes) / tile_bytes;
    const size_t nth      = ctx.nth;
    const size_t ith      = ctx.ith;
    const size_t stride   = input->nb[1] / sizeof(float);
    const auto * src      = static_cast<const float *>(input->data);
    auto *       b        = static_cast<int8_t *>(ctx.shared.data);
    auto *       sb       = reinterpret_cast<float *>(b + 48 * k);
    auto *       a        = resident_a(ctx, b_bytes);
    auto *       packed   = aligned_workspace(ctx, mt, tile_bytes);
    const bool   shared   = nth > 1 && mt == nth && nt >= nth && packed;
    const bool   hit      = shared && mt <= capacity && ctx.int8_input == input;
    if (shared && !hit) {
        for (size_t i = ith; i < mt; i += nth) {
            ime2::pack_q8_rows_hp_m16(src + i * 16 * stride, stride, k, packed + i * tile_bytes, two_pass);
        }
        ctx.sync();
    }
    if (shared && mt <= capacity) {
        ctx.int8_retained = input;
    }
    size_t groups = 1;
    while (groups < nth && (groups * capacity < mt || nth / groups > nt)) {
        do {
            ++groups;
        } while (nth % groups);
    }
    const size_t lanes = nth / groups;
    const size_t lane  = ith % lanes;
    const size_t group = ith / lanes;
    const size_t end   = mt * (group + 1) / groups;
    if (ith == 0 && std::getenv("GGML_SPACEMIT_INT8_TRACE")) {
        std::fprintf(stderr, "int8_hp_m16n48 M=%zu N=%zu K=%zu shared=%d hit=%d apack_scale_two=%d\n", mt * 16, ncols,
                     k, shared, hit, two_pass);
    }
    for (size_t m = mt * group / groups; m < end; m += capacity) {
        const size_t count = std::min(capacity, end - m);
        if (shared && !hit) {
            std::memcpy(a, packed + m * tile_bytes, count * tile_bytes);
        } else if (!shared) {
            for (size_t i = 0; i < count; ++i) {
                ime2::pack_q8_rows_hp_m16(src + (m + i) * 16 * stride, stride, k, a + i * tile_bytes, two_pass);
            }
        }
        for (size_t n = nt * lane / lanes; n < nt * (lane + 1) / lanes; ++n) {
            const size_t cols = std::min<size_t>(48, ncols - n * 48);
            ime2::pack_q41_i8_n48(weights->data, k, n * 48, cols, b);
            for (size_t i = 0; i < count; ++i) {
                const size_t row = (m + i) * 16;
                auto *       dst = static_cast<uint8_t *>(output->data) + row * output->nb[1];
                ime2::gemm_kernel_i8i8_hp_m16n48(a + i * tile_bytes, b, sb, src + row * stride, stride, k, cols,
                                                 reinterpret_cast<float *>(dst) + n * 48, output->nb[1]);
            }
        }
    }
    if (shared && !hit) {
        ctx.sync();
    }
    return true;
}

bool int8_prefill_compute(const ggml_tensor *       weights,
                          const ggml_tensor *       input,
                          ggml_tensor *             output,
                          ggml::spacemit::context & ctx) {
    const size_t k     = weights->ne[0];
    const bool   bpack = use_hp_bpack();
    const bool   hp    = hp_enabled();
    const bool   k32   = hp && bpack && k > 0 && k % 64 == 0;
    if (hp && !bpack && k > 0 && k % 128 == 0 && k <= ime2::Q8_HP_M16_MAX_K) {
        return hp_prefill_compute(weights, input, output, ctx);
    }
    const int    ith         = ctx.ith;
    const int    nth         = ctx.nth;
    void *       tcm         = ctx.shared.data;
    const size_t tcm_size    = ctx.shared.size;
    const size_t mt          = input->ne[1] / 16;
    const size_t nt          = weights->ne[1] / 32;
    const size_t tile_bytes  = 16 * (k + sizeof(float));
    const size_t panel_bytes = k32 ? 32 * k + k * sizeof(_Float16) : 32 * (k + sizeof(float));
    if (!tcm || tcm_size < panel_bytes + tile_bytes || __riscv_vlenb() != 128) {
        return false;
    }
    // A K32 panel can also hold the per-column FP32 fallback (K is a multiple of 64).
    static_assert(64 * sizeof(_Float16) >= 32 * sizeof(float), "K32 panel must fit fallback scales");
    // Share B only for multiple M rounds. PP128's single-round A exchange cannot overlap it.
    // The shared panels and their per-panel HP flags live until the graph's node barrier.
    const size_t local_tiles = (tcm_size - panel_bytes) / tile_bytes;
    auto *       cache       = k32 && mt > local_tiles * size_t(nth) ?
                                   aligned_workspace(ctx, nt, panel_bytes + 1) : nullptr;
    auto *       modes       = cache ? cache + nt * panel_bytes : nullptr;
    size_t       capacity    = cache ? tcm_size / tile_bytes : local_tiles;
    const size_t target_groups = input->ne[1] >= 2048 ? 8 : input->ne[1] >= 256 ? 4 : 2;
    const bool   split_by_m    = k32 && nth == 8 && mt >= target_groups && nt >= 8 / target_groups;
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
    const bool   can_pair     = k32 && nth == 8 && groups >= 2 && nt >= 2 * lanes &&
                              state_offset >= panel_bytes + local_tiles * tile_bytes;
    bool         ping_pong    = false;
    int8_t **    bases        = nullptr;
    if (can_pair && !cache && mt == 32 && (k == 2048 || k == 3072) && groups * capacity >= mt) {
        bases = reinterpret_cast<int8_t **>(aligned_workspace(ctx, nth, sizeof(int8_t *)));
    } else if (can_pair && cache && local_tiles >= 5 && mt % groups == 0 && nt % (2 * lanes) == 0) {
        const size_t offset = (nt * (panel_bytes + 1) + 127) & ~size_t(127);
        if (offset <= ctx.workspace_size && ctx.workspace_size - offset >= 127 + nth * sizeof(int8_t *)) {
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
    const auto * src   = static_cast<const uint8_t *>(input->data);
    auto *       out   = static_cast<uint8_t *>(output->data);
    auto *       b     = static_cast<int8_t *>(tcm);
    auto *       a     = resident_a(ctx, cache && !bases ? 0 : panel_bytes * (ping_pong ? 2 : 1));
    auto *       sa    = reinterpret_cast<float *>(a + capacity * 16 * k);
    const bool   hit   = shared_pack && ctx.int8_input == input;
    if (shared_pack) {
        ctx.int8_retained = input;
    }
    static const bool trace     = std::getenv("GGML_SPACEMIT_INT8_TRACE") != nullptr;
    size_t            fallbacks = 0;
    if (ith == 0 && trace) {
        std::fprintf(stderr, "int8_m16 %s M=%zu N=%zu K=%zu workers=%d tcm=%zu groups=%zu hit=%d shared=%d "
                             "k32=%d shared_b=%d capacity=%zu pair=%d ping_pong=%d\n",
                     weights->name, mt * 16, nt * 32, k, nth, tcm_size, groups, hit, shared_pack, k32,
                     cache != nullptr, capacity, bases != nullptr, ping_pong);
    }
    const auto pack_hp    = weights->type == GGML_TYPE_Q4_0 ? ime2::pack_q40_i8_hp_n32 : ime2::pack_q41_i8_hp_n32;
    auto       pack_panel = [&](size_t n, int8_t * dst) {
        const auto * blocks = static_cast<const Q41Block<32, 32, 2> *>(weights->data) + n * (k / 32);
        const bool   direct = k32 && pack_hp(blocks, dst, k / 32);
        if (!direct) {
            ime2::pack_q41_i8_n32(blocks, k, dst, bpack);
            fallbacks += k32;
        }
        return direct;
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
        ctx.sync();
    }
    if (bases) {
        sibling = bases[ith ^ 1];
        peer    = reinterpret_cast<panel_state *>(sibling + state_offset);
    }
    size_t seq = 0;
    for (size_t m = mt * group / groups; m < end; m += capacity) {
        const size_t count = std::min(capacity, end - m);
        if (!hit && shared_pack && lanes > 1) {
            ime2::pack_q8_rows_m16(reinterpret_cast<const float *>(src + ith * 16 * input->nb[1]),
                                   input->nb[1] / sizeof(float), int(k), a + lane * 16 * k, sa + lane * 16);
            share_a16(ctx, a, sa, k, m, count, lane);
        } else if (!hit) {
            for (size_t i = 0; i < count; ++i) {
                ime2::pack_q8_rows_m16(reinterpret_cast<const float *>(src + (m + i) * 16 * input->nb[1]),
                                       input->nb[1] / sizeof(float), int(k), a + i * 16 * k, sa + i * 16);
            }
        }
        const auto compute = [&](size_t n, const int8_t * panel, bool direct) {
            for (size_t i = 0; i < count; ++i) {
                auto * tile = out + (m + i) * 16 * output->nb[1] + n * 32 * sizeof(float);
                if (direct) {
                    ime2::gemm_kernel_i8i8_hp_m16n32(a + i * 16 * k, panel, k, tile, output->nb[1], sa + i * 16);
                } else {
                    const auto * sb = reinterpret_cast<const float *>(panel + 32 * k);
                    ime2::gemm_kernel_i8i8_m16n32(a + i * 16 * k, panel, k / 32, tile, output->nb[1],
                                                  sa + i * 16, sb);
                }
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
    if (trace && fallbacks) {
        std::fprintf(stderr, "int8_k32 %s worker=%d fallback_panels=%zu\n", weights->name, ith, fallbacks);
    }
    return true;
}

}  // namespace ggml::cpu::riscv64_spacemit
