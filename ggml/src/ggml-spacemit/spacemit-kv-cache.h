#pragma once

#include "spacemit-context.h"

#include <unordered_map>
#include <vector>

namespace ggml::spacemit {

enum class kv_format { undecided, dense, key, value };

struct kv_layout {
    ggml_tensor * root;
    kv_format     format = kv_format::dense;
    int64_t       depth = 0;
    int64_t       packed_rows = 0;

    void unpack(context & ctx);
    bool store(context & ctx, const ggml_tensor * op);
    size_t offset(size_t element) const;

    const _Float16 * panel(int64_t row, int64_t head) const {
        return static_cast<const _Float16 *>(root->data) + row * root->ne[0] + head * 64 * depth;
    }
};

struct buffer_context {
    void * base;
    std::unordered_map<const ggml_tensor *, kv_layout> layouts;
};

struct kv_access {
    kv_layout * layout;
    kv_format   format;
    int64_t     depth;
};

struct kv_plan {
    std::vector<kv_access>   accesses;
    std::vector<kv_layout *> restore;

    void build(const ggml_cgraph * graph);
    size_t prepare();
    void run(context & ctx) const;
};

kv_layout * kv_lookup(const ggml_tensor * tensor);
bool kv_transfer(const ggml_tensor * tensor, size_t offset, size_t size, void * dst, const void * src, uint8_t fill);

} // namespace ggml::spacemit
