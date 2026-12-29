#pragma once

#include "repack.h"
#include <cstdlib>
#include <cstring>
#include <vector>

namespace spacemit_kernels::resident {

using block = ggml::cpu::riscv64_spacemit::Q41Block<32, 32, 2>;

// Each N32 panel stores K32 signed nibble blocks, then pairs of FP16 scale vectors (d, 16*d).
constexpr size_t block_bytes = 512 + 2 * 32 * sizeof(_Float16);

inline bool enabled() {
    static const bool active = [] {
        const char * value = std::getenv("GGML_SPACEMIT_I4_RESIDENT_B");
        return value && std::strcmp(value, "tcm") == 0;
    }();
    return active;
}

inline const int8_t * panel(const void * base, size_t n, size_t blocks) {
    return static_cast<const int8_t *>(base) + n * blocks * block_bytes;
}

// The original d is always recoverable. A NaN in the first 16*d slot marks a panel that cannot use FP16 scaling.
inline bool valid(const int8_t * b, size_t blocks) {
    uint16_t bits;
    std::memcpy(&bits, b + blocks * 512 + 64, 2);
    return (bits & 0x7fff) < 0x7c00;
}

inline void encode(int8_t * dst, const block * src, size_t blocks) {
    auto * meta = dst + blocks * 512;
    bool invalid = false;
    for (size_t t = 0; t < blocks; ++t) {
        for (size_t i = 0; i < 512; i += 8) {
            uint64_t bits;
            std::memcpy(&bits, src[t].data + i, 8);
            bits ^= UINT64_C(0x8888888888888888);
            std::memcpy(dst + 512 * t + i, &bits, 8);
        }
        std::memcpy(meta + t * 128, src[t].scale, 64);
        for (size_t j = 0; j < 32; ++j) {
            uint16_t bits;
            std::memcpy(&bits, &src[t].scale[j], 2);
            invalid |= (bits & 0x7fff) >= 0x6c00;
            const _Float16 d16 = _Float16(float(src[t].scale[j]) * 16.0f);
            std::memcpy(meta + t * 128 + 64 + 2 * j, &d16, 2);
        }
    }
    if (invalid) {
        const uint16_t nan = 0x7e00;
        std::memcpy(meta + 64, &nan, 2);
    }
}

// Restore at most one N32 panel for legacy consumers, never a second tensor.
inline const block * restore(const int8_t * src, size_t blocks) {
    static thread_local std::vector<uint64_t> storage;
    storage.resize(blocks * sizeof(block) / 8);
    auto * tmp = reinterpret_cast<block *>(storage.data());
    for (size_t t = 0; t < blocks; ++t) {
        auto & b = tmp[t];
        for (size_t i = 0; i < 512; i += 8) {
            uint64_t bits;
            std::memcpy(&bits, src + t * 512 + i, 8);
            bits ^= UINT64_C(0x8888888888888888);
            std::memcpy(reinterpret_cast<uint8_t *>(b.data) + i, &bits, 8);
        }
        std::memset(b.zp, 8, 32);
        std::memcpy(b.scale, src + blocks * 512 + t * 128, 64);
    }
    return tmp;
}

inline int repack(ggml_tensor * w, const void * data, size_t bytes) {
    using namespace ggml::cpu::riscv64_spacemit;
    const size_t blocks = w->ne[0] / 32, count = w->ne[1] / 32;
    const size_t in_size = 32 * ggml_type_size(GGML_TYPE_Q4_0) * blocks;
    if (!blocks || !count || bytes != count * in_size) {
        return -1;
    }
    ggml_tensor tile = *w;
    tile.ne[1] = 32;
    std::vector<uint64_t> tmp(blocks * sizeof(block) / 8);
    tile.data = tmp.data();
    for (size_t n = 0; n < count; ++n) {
        auto * dst = static_cast<int8_t *>(w->data) + n * blocks * block_bytes;
        if (repack_q4_0_to_q41(&tile, static_cast<const uint8_t *>(data) + n * in_size, in_size) != 0) {
            return -1;
        }
        encode(dst, reinterpret_cast<const block *>(tmp.data()), blocks);
    }
    return 0;
}

inline int unpack(const ggml_tensor * w, void * data, size_t bytes) {
    const size_t blocks = w->ne[0] / 32, count = w->ne[1] / 32;
    const size_t out_size = 32 * ggml_type_size(GGML_TYPE_Q4_0) * blocks;
    if (!blocks || !count || bytes != count * out_size) {
        return -1;
    }
    ggml_tensor tile = *w;
    tile.ne[1] = 32;
    for (size_t n = 0; n < count; ++n) {
        tile.data = const_cast<block *>(restore(panel(w->data, n, blocks), blocks));
        if (ggml::cpu::riscv64_spacemit::unpack_q41_to_q4_0_common(&tile, static_cast<uint8_t *>(data) + n * out_size, out_size) != 0) {
            return -1;
        }
    }
    return 0;
}

} // namespace spacemit_kernels::resident

namespace spacemit_kernels::ime2 {
void resident_f16(const int8_t *, size_t, size_t, int64_t, void *);
void gemv_resident(const uint8_t *, const uint8_t *, float *, size_t, size_t, const uint8_t *);
}
