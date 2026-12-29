// SPDX-License-Identifier: MIT

#include "spacemit-kv-cache.h"

#include "ggml-impl.h"
#include "ggml-spacemit.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t SPACEMIT_KV_ALIGN = 64;
constexpr uint32_t SPACEMIT_K_TILE  = 32;
constexpr uint32_t SPACEMIT_V_TILE  = 64;

struct spacemit_kv_layer {
    int32_t il = -1;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t dk = 0;
    uint32_t dv = 0;
    uint32_t n_embd_k = 0;
    uint32_t n_embd_v = 0;
};

struct spacemit_kv_cache {
    uint32_t kv_size = 0;
    bool packed = true;
    uint32_t valid_tokens = 0;
    std::vector<spacemit_kv_layer> layers;
    std::unordered_map<int32_t, size_t> layer_by_id;
    // Tokens outside [0, valid_tokens) that were written through the dense API
    // while the backing store is in packed layout. They are converted together
    // with the prefix before a dense graph path is used.
    std::vector<uint8_t> dirty;
};

struct spacemit_kv_binding {
    spacemit_kv_cache * cache = nullptr;
    uint32_t layer = 0;
    bool is_k = false;
};

std::mutex g_spacemit_kv_mutex;
std::unordered_map<const ggml_tensor *, spacemit_kv_binding> g_spacemit_kv_bindings;

static bool spacemit_kv_arch_supported(const char * arch) {
    if (!arch) {
        return false;
    }
    return strcmp(arch, "qwen3") == 0 ||
           strcmp(arch, "qwen35") == 0 ||
           strcmp(arch, "minicpm5_moe") == 0;
}

static bool spacemit_kv_layer_eligible(
        const ggml_backend_cache_layout_layer & layer,
        const ggml_backend_cache_layout_params & params) {
    if (!layer.k || !layer.v || !layer.k->data || !layer.v->data ||
        !layer.dev || layer.dev != params.dev) {
        return false;
    }
    const ggml_tensor & k = *layer.k;
    const ggml_tensor & v = *layer.v;
    if (k.type != GGML_TYPE_F16 || v.type != GGML_TYPE_F16 ||
        !ggml_is_contiguous(&k) || !ggml_is_contiguous(&v)) {
        return false;
    }
    if (k.ne[0] != layer.n_embd_k_gqa || k.ne[1] != params.kv_size ||
        k.ne[2] != params.n_stream || k.ne[3] != 1 ||
        v.ne[0] != layer.n_embd_v_gqa || v.ne[1] != params.kv_size ||
        v.ne[2] != params.n_stream || v.ne[3] != 1) {
        return false;
    }
    if (layer.n_head == 0 || layer.n_head_kv == 0 ||
        layer.n_head_kv > layer.n_head ||
        layer.n_embd_head_k == 0 || layer.n_embd_head_k > 256 || (layer.n_embd_head_k % 8) != 0 ||
        layer.n_embd_head_v != layer.n_embd_head_k || (layer.n_embd_head_v % 32) != 0 ||
        (layer.n_head % layer.n_head_kv) != 0 ||
        layer.n_embd_k_gqa != layer.n_head_kv * layer.n_embd_head_k ||
        layer.n_embd_v_gqa != layer.n_head_kv * layer.n_embd_head_v) {
        return false;
    }
    return true;
}

static spacemit_kv_cache * spacemit_kv_cache_create(const ggml_backend_cache_layout_params * params) {
    if (!params || !params->dev || !params->layers || params->n_layers == 0) {
        return nullptr;
    }
    if (!ggml_backend_spacemit_ime2_enabled() || !spacemit_kv_arch_supported(params->arch) ||
        params->no_alloc || !params->offload || params->other || params->reuse ||
        params->share || params->is_indexer || params->swa || params->v_trans ||
        params->n_stream != 1 || params->type_k != GGML_TYPE_F16 ||
        params->type_v != GGML_TYPE_F16 || params->kv_size < SPACEMIT_KV_ALIGN ||
        (params->kv_size % SPACEMIT_KV_ALIGN) != 0) {
        return nullptr;
    }

    auto cache = std::unique_ptr<spacemit_kv_cache>(new spacemit_kv_cache());
    cache->kv_size = params->kv_size;
    cache->packed = true;
    cache->valid_tokens = 0;
    cache->dirty.assign(params->kv_size, 0);
    cache->layers.reserve(params->n_layers);
    cache->layer_by_id.reserve(params->n_layers);

    for (uint32_t i = 0; i < params->n_layers; ++i) {
        const auto & src = params->layers[i];
        if (!spacemit_kv_layer_eligible(src, *params)) {
            return nullptr;
        }
        if (cache->layer_by_id.find(src.il) != cache->layer_by_id.end()) {
            return nullptr;
        }
        spacemit_kv_layer layer;
        layer.il = src.il;
        layer.k = src.k;
        layer.v = src.v;
        layer.n_head = src.n_head;
        layer.n_head_kv = src.n_head_kv;
        layer.dk = src.n_embd_head_k;
        layer.dv = src.n_embd_head_v;
        layer.n_embd_k = src.n_embd_k_gqa;
        layer.n_embd_v = src.n_embd_v_gqa;
        cache->layer_by_id.emplace(layer.il, cache->layers.size());
        cache->layers.push_back(layer);
    }

    {
        std::lock_guard<std::mutex> lock(g_spacemit_kv_mutex);
        for (const auto & layer : cache->layers) {
            if (g_spacemit_kv_bindings.find(layer.k) != g_spacemit_kv_bindings.end() ||
                g_spacemit_kv_bindings.find(layer.v) != g_spacemit_kv_bindings.end()) {
                return nullptr;
            }
        }
        for (uint32_t i = 0; i < cache->layers.size(); ++i) {
            const auto & layer = cache->layers[i];
            g_spacemit_kv_bindings.emplace(layer.k, spacemit_kv_binding{ cache.get(), i, true  });
            g_spacemit_kv_bindings.emplace(layer.v, spacemit_kv_binding{ cache.get(), i, false });
        }
    }

    GGML_LOG_INFO("%s: IME2 packed KV cache layout enabled (kv_size = %u, type_k = %s, type_v = %s)\n",
            __func__, params->kv_size, ggml_type_name(params->type_k), ggml_type_name(params->type_v));

    return cache.release();
}

static const ggml_tensor * spacemit_kv_root(const ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }
    while (tensor->view_src && tensor->view_src != tensor) {
        tensor = tensor->view_src;
    }
    return tensor;
}

static bool spacemit_kv_find_binding(
        const ggml_tensor * tensor,
        const ggml_tensor * & root,
        spacemit_kv_binding & binding) {
    root = spacemit_kv_root(tensor);
    if (!root) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_spacemit_kv_mutex);
    auto it = g_spacemit_kv_bindings.find(root);
    if (it == g_spacemit_kv_bindings.end()) {
        return false;
    }
    binding = it->second;
    return true;
}

static bool spacemit_kv_unpack_range(
        const spacemit_kv_cache & cache,
        const spacemit_kv_layer & layer,
        bool is_k,
        uint32_t token_start,
        uint32_t n_tokens,
        void * dst) {
    if (n_tokens == 0) {
        return true;
    }
    const ggml_tensor * root = is_k ? layer.k : layer.v;
    const uint32_t depth = is_k ? layer.dk : layer.dv;
    const uint32_t n_embd = is_k ? layer.n_embd_k : layer.n_embd_v;
    const uint32_t kv_size = cache.kv_size;
    const uint16_t * src = static_cast<const uint16_t *>(root->data);
    uint16_t * out = static_cast<uint16_t *>(dst);

    for (uint32_t ti = 0; ti < n_tokens; ++ti) {
        const uint32_t token = token_start + ti;
        uint16_t * row = out + (size_t) ti * n_embd;
        if (is_k) {
            const uint32_t t32 = token & 31;
            const uint32_t tile = token / SPACEMIT_K_TILE;
            for (uint32_t head = 0; head < layer.n_head_kv; ++head) {
                const size_t head_base = (size_t) head * kv_size * depth;
                const size_t tile_base = (size_t) tile * SPACEMIT_K_TILE * depth;
                uint16_t * dense_head = row + (size_t) head * depth;
                for (uint32_t d = 0; d < depth;) {
                    const uint32_t lane = d & 7;
                    const uint32_t run = std::min<uint32_t>(8 - lane, depth - d);
                    const uint16_t * packed = src + head_base + tile_base +
                        (size_t) (d / 8) * 256 + (size_t) t32 * 8 + lane;
                    memcpy(dense_head + d, packed, (size_t) run * sizeof(uint16_t));
                    d += run;
                }
            }
        } else {
            const uint32_t t64 = token & 63;
            const uint32_t tile = token / SPACEMIT_V_TILE;
            const size_t tile_in_tile = (size_t) (t64 / 8) * 256 + (t64 & 7);
            for (uint32_t head = 0; head < layer.n_head_kv; ++head) {
                const size_t head_base = (size_t) head * kv_size * depth;
                const size_t tile_base = (size_t) tile * SPACEMIT_V_TILE * depth;
                uint16_t * dense_head = row + (size_t) head * depth;
                for (uint32_t d = 0; d < depth; ++d) {
                    const size_t idx = head_base + tile_base +
                        (size_t) (d / 32) * 2048 + (size_t) (d & 31) * 8 + tile_in_tile;
                    dense_head[d] = src[idx];
                }
            }
        }
    }
    return true;
}

static bool spacemit_kv_pack_range(
        const spacemit_kv_cache & cache,
        const spacemit_kv_layer & layer,
        bool is_k,
        uint32_t token_start,
        uint32_t n_tokens,
        const void * src_dense) {
    if (n_tokens == 0) {
        return true;
    }
    ggml_tensor * root = is_k ? layer.k : layer.v;
    const uint32_t depth = is_k ? layer.dk : layer.dv;
    const uint32_t n_embd = is_k ? layer.n_embd_k : layer.n_embd_v;
    const uint32_t kv_size = cache.kv_size;
    const uint16_t * src = static_cast<const uint16_t *>(src_dense);
    uint16_t * dst = static_cast<uint16_t *>(root->data);

    for (uint32_t ti = 0; ti < n_tokens; ++ti) {
        const uint32_t token = token_start + ti;
        const uint16_t * row = src + (size_t) ti * n_embd;
        if (is_k) {
            const uint32_t t32 = token & 31;
            const uint32_t tile = token / SPACEMIT_K_TILE;
            for (uint32_t head = 0; head < layer.n_head_kv; ++head) {
                const size_t head_base = (size_t) head * kv_size * depth;
                const size_t tile_base = (size_t) tile * SPACEMIT_K_TILE * depth;
                const uint16_t * dense_head = row + (size_t) head * depth;
                for (uint32_t d = 0; d < depth;) {
                    const uint32_t lane = d & 7;
                    const uint32_t run = std::min<uint32_t>(8 - lane, depth - d);
                    uint16_t * packed = dst + head_base + tile_base +
                        (size_t) (d / 8) * 256 + (size_t) t32 * 8 + lane;
                    memcpy(packed, dense_head + d, (size_t) run * sizeof(uint16_t));
                    d += run;
                }
            }
        } else {
            const uint32_t t64 = token & 63;
            const uint32_t tile = token / SPACEMIT_V_TILE;
            const size_t tile_in_tile = (size_t) (t64 / 8) * 256 + (t64 & 7);
            for (uint32_t head = 0; head < layer.n_head_kv; ++head) {
                const size_t head_base = (size_t) head * kv_size * depth;
                const size_t tile_base = (size_t) tile * SPACEMIT_V_TILE * depth;
                const uint16_t * dense_head = row + (size_t) head * depth;
                for (uint32_t d = 0; d < depth; ++d) {
                    const size_t idx = head_base + tile_base +
                        (size_t) (d / 32) * 2048 + (size_t) (d & 31) * 8 + tile_in_tile;
                    dst[idx] = dense_head[d];
                }
            }
        }
    }
    return true;
}

static bool spacemit_kv_get_packed_range(
        const spacemit_kv_cache & cache,
        const spacemit_kv_layer & layer,
        bool is_k,
        size_t dense_off,
        size_t size,
        void * data) {
    if (size == 0) {
        return true;
    }
    const uint32_t n_embd = is_k ? layer.n_embd_k : layer.n_embd_v;
    const size_t row_bytes = (size_t) n_embd * sizeof(uint16_t);
    if ((dense_off % row_bytes) == 0 && (size % row_bytes) == 0) {
        const uint32_t token_start = (uint32_t) (dense_off / row_bytes);
        const uint32_t n_tokens = (uint32_t) (size / row_bytes);
        return spacemit_kv_unpack_range(cache, layer, is_k, token_start, n_tokens, data);
    }

    uint8_t * out = static_cast<uint8_t *>(data);
    size_t processed = 0;
    std::vector<uint16_t> row(n_embd);
    while (processed < size) {
        const size_t byte_pos = dense_off + processed;
        const size_t elem_pos = byte_pos / sizeof(uint16_t);
        const uint32_t token = (uint32_t) (elem_pos / n_embd);
        const uint32_t col = (uint32_t) (elem_pos % n_embd);
        const size_t row_off = (size_t) col * sizeof(uint16_t) + (byte_pos & 1);
        const size_t chunk = std::min<size_t>(size - processed, row_bytes - row_off);
        spacemit_kv_unpack_range(cache, layer, is_k, token, 1, row.data());
        memcpy(out + processed, reinterpret_cast<const uint8_t *>(row.data()) + row_off, chunk);
        processed += chunk;
    }
    return true;
}

static bool spacemit_kv_set_packed_range(
        const spacemit_kv_cache & cache,
        const spacemit_kv_layer & layer,
        bool is_k,
        size_t dense_off,
        size_t size,
        const void * data) {
    if (size == 0) {
        return true;
    }
    const uint32_t n_embd = is_k ? layer.n_embd_k : layer.n_embd_v;
    const size_t row_bytes = (size_t) n_embd * sizeof(uint16_t);
    if ((dense_off % row_bytes) == 0 && (size % row_bytes) == 0) {
        const uint32_t token_start = (uint32_t) (dense_off / row_bytes);
        const uint32_t n_tokens = (uint32_t) (size / row_bytes);
        return spacemit_kv_pack_range(cache, layer, is_k, token_start, n_tokens, data);
    }

    const uint8_t * in = static_cast<const uint8_t *>(data);
    size_t processed = 0;
    std::vector<uint16_t> row(n_embd);
    while (processed < size) {
        const size_t byte_pos = dense_off + processed;
        const size_t elem_pos = byte_pos / sizeof(uint16_t);
        const uint32_t token = (uint32_t) (elem_pos / n_embd);
        const uint32_t col = (uint32_t) (elem_pos % n_embd);
        const size_t row_off = (size_t) col * sizeof(uint16_t) + (byte_pos & 1);
        const size_t chunk = std::min<size_t>(size - processed, row_bytes - row_off);
        spacemit_kv_unpack_range(cache, layer, is_k, token, 1, row.data());
        memcpy(reinterpret_cast<uint8_t *>(row.data()) + row_off, in + processed, chunk);
        spacemit_kv_pack_range(cache, layer, is_k, token, 1, row.data());
        processed += chunk;
    }
    return true;
}

static void spacemit_kv_mark_dirty(
        spacemit_kv_cache & cache,
        uint32_t first,
        uint32_t last) {
    if (cache.kv_size == 0) {
        return;
    }
    first = std::min<uint32_t>(first, cache.kv_size - 1);
    last = std::min<uint32_t>(last, cache.kv_size - 1);
    for (uint32_t t = first; t <= last; ++t) {
        cache.dirty[t] = 1;
    }
}

static void spacemit_kv_note_dense_write(
        spacemit_kv_cache & cache,
        const spacemit_kv_layer & layer,
        bool is_k,
        size_t dense_off,
        size_t size) {
    if (size == 0 || cache.kv_size == 0) {
        return;
    }
    const uint32_t n_embd = is_k ? layer.n_embd_k : layer.n_embd_v;
    const size_t row_bytes = (size_t) n_embd * sizeof(uint16_t);
    const bool whole_rows = (dense_off % row_bytes) == 0 && (size % row_bytes) == 0;
    if (whole_rows) {
        const uint32_t t0 = (uint32_t) (dense_off / row_bytes);
        const uint32_t t1 = std::min<uint32_t>(
                (uint32_t) (t0 + size / row_bytes), cache.kv_size);
        if (t0 <= cache.valid_tokens) {
            if (t1 > cache.valid_tokens) {
                cache.valid_tokens = t1;
            }
            for (uint32_t t = t0; t < t1; ++t) {
                cache.dirty[t] = 0;
            }
        } else {
            spacemit_kv_mark_dirty(cache, t0, t1 - 1);
        }
        return;
    }

    const size_t first_elem = dense_off / sizeof(uint16_t);
    const size_t last_elem = (dense_off + size - 1) / sizeof(uint16_t);
    const uint32_t first_tkn = (uint32_t) std::min<size_t>(
            first_elem / n_embd, cache.kv_size - 1);
    const uint32_t last_tkn = (uint32_t) std::min<size_t>(
            last_elem / n_embd, cache.kv_size - 1);
    const uint32_t t0 = std::max<uint32_t>(first_tkn, cache.valid_tokens);
    if (t0 <= last_tkn) {
        spacemit_kv_mark_dirty(cache, t0, last_tkn);
    }
}

static void spacemit_kv_prepare_dense(spacemit_kv_cache * cache) {
    if (!cache || !cache->packed) {
        return;
    }
    const uint32_t prefix_tokens = std::min<uint32_t>(cache->valid_tokens, cache->kv_size);
    std::vector<uint32_t> extra;
    extra.reserve(cache->kv_size - prefix_tokens);
    for (uint32_t t = prefix_tokens; t < cache->kv_size; ++t) {
        if (cache->dirty[t]) {
            extra.push_back(t);
        }
    }
    const uint32_t n_tokens = prefix_tokens + (uint32_t) extra.size();
    std::vector<uint16_t> tmp;

    for (const auto & layer : cache->layers) {
        if (n_tokens > 0) {
            const uint32_t n_embd_k = layer.n_embd_k;
            tmp.resize((size_t) n_tokens * n_embd_k);
            if (prefix_tokens > 0) {
                spacemit_kv_unpack_range(*cache, layer, true, 0, prefix_tokens, tmp.data());
            }
            for (uint32_t i = 0; i < extra.size(); ++i) {
                spacemit_kv_unpack_range(*cache, layer, true, extra[i], 1,
                        tmp.data() + (size_t) (prefix_tokens + i) * n_embd_k);
            }
            uint16_t * dense_k = static_cast<uint16_t *>(layer.k->data);
            if (prefix_tokens > 0) {
                memcpy(dense_k, tmp.data(), (size_t) prefix_tokens * n_embd_k * sizeof(uint16_t));
            }
            for (uint32_t i = 0; i < extra.size(); ++i) {
                memcpy(dense_k + (size_t) extra[i] * n_embd_k,
                       tmp.data() + (size_t) (prefix_tokens + i) * n_embd_k,
                       (size_t) n_embd_k * sizeof(uint16_t));
            }
        }
        if (n_tokens > 0) {
            const uint32_t n_embd_v = layer.n_embd_v;
            tmp.resize((size_t) n_tokens * n_embd_v);
            if (prefix_tokens > 0) {
                spacemit_kv_unpack_range(*cache, layer, false, 0, prefix_tokens, tmp.data());
            }
            for (uint32_t i = 0; i < extra.size(); ++i) {
                spacemit_kv_unpack_range(*cache, layer, false, extra[i], 1,
                        tmp.data() + (size_t) (prefix_tokens + i) * n_embd_v);
            }
            uint16_t * dense_v = static_cast<uint16_t *>(layer.v->data);
            if (prefix_tokens > 0) {
                memcpy(dense_v, tmp.data(), (size_t) prefix_tokens * n_embd_v * sizeof(uint16_t));
            }
            for (uint32_t i = 0; i < extra.size(); ++i) {
                memcpy(dense_v + (size_t) extra[i] * n_embd_v,
                       tmp.data() + (size_t) (prefix_tokens + i) * n_embd_v,
                       (size_t) n_embd_v * sizeof(uint16_t));
            }
        }
    }

    cache->packed = false;
    cache->valid_tokens = 0;
    std::fill(cache->dirty.begin(), cache->dirty.end(), 0);
    GGML_LOG_INFO("%s: converted %u packed KV tokens to dense layout\n", __func__, n_tokens);
}

static bool spacemit_kv_plan_batch(
        spacemit_kv_cache * cache,
        const uint32_t * cells,
        uint32_t n_cells,
        uint32_t n_tokens,
        uint32_t * offset) {
    if (!cache || !cache->packed || !cells || !offset ||
        n_tokens == 0 || (n_tokens % SPACEMIT_KV_ALIGN) != 0 || n_cells != n_tokens) {
        return false;
    }
    const uint32_t start = cells[0];
    if ((start % SPACEMIT_KV_ALIGN) != 0 || start != cache->valid_tokens ||
        (uint64_t) start + n_tokens > (uint64_t) cache->kv_size) {
        return false;
    }
    for (uint32_t i = 0; i < n_cells; ++i) {
        if (cells[i] != start + i) {
            return false;
        }
    }
    const uint32_t end = start + n_tokens;
    for (uint32_t t = start; t < end; ++t) {
        cache->dirty[t] = 0;
    }
    cache->valid_tokens = end;
    *offset = start;
    return true;
}

static ggml_backend_cache_layout_t spacemit_kv_layout_create(
        const ggml_backend_cache_layout_params * params);

static void spacemit_kv_layout_free(ggml_backend_cache_layout_t layout) {
    if (!layout) {
        return;
    }
    auto * cache = static_cast<spacemit_kv_cache *>(layout->context);
    if (cache) {
        {
            std::lock_guard<std::mutex> lock(g_spacemit_kv_mutex);
            for (const auto & layer : cache->layers) {
                g_spacemit_kv_bindings.erase(layer.k);
                g_spacemit_kv_bindings.erase(layer.v);
            }
        }
        delete cache;
    }
    delete layout;
}

static bool spacemit_kv_layout_plan_batch(
        ggml_backend_cache_layout_t layout,
        const uint32_t * cells,
        uint32_t n_cells,
        uint32_t n_tokens,
        uint32_t * offset) {
    return spacemit_kv_plan_batch(
            static_cast<spacemit_kv_cache *>(layout->context),
            cells, n_cells, n_tokens, offset);
}

static void spacemit_kv_layout_prepare_dense(ggml_backend_cache_layout_t layout) {
    spacemit_kv_prepare_dense(static_cast<spacemit_kv_cache *>(layout->context));
}

static void spacemit_kv_layout_clear(ggml_backend_cache_layout_t layout) {
    auto * cache = static_cast<spacemit_kv_cache *>(layout->context);
    if (!cache) {
        return;
    }
    cache->packed = true;
    cache->valid_tokens = 0;
    std::fill(cache->dirty.begin(), cache->dirty.end(), 0);
}

static bool spacemit_kv_layout_is_native(ggml_backend_cache_layout_t layout) {
    const auto * cache = static_cast<const spacemit_kv_cache *>(layout->context);
    return cache && cache->packed;
}

static ggml_tensor * spacemit_kv_layout_get_view(
        ggml_backend_cache_layout_t layout,
        ggml_context * ctx,
        int32_t il,
        bool is_k) {
    auto * cache = static_cast<spacemit_kv_cache *>(layout->context);
    if (!cache || !cache->packed) {
        return nullptr;
    }
    auto it = cache->layer_by_id.find(il);
    if (it == cache->layer_by_id.end()) {
        return nullptr;
    }
    const auto & layer = cache->layers[it->second];
    ggml_tensor * root = is_k ? layer.k : layer.v;
    const uint32_t depth = is_k ? layer.dk : layer.dv;
    const size_t head_row = (size_t) depth * sizeof(ggml_fp16_t);
    ggml_tensor * view = ggml_view_3d(ctx, root, depth, cache->kv_size, layer.n_head_kv,
            head_row, head_row * cache->kv_size, 0);
    ggml_format_name(view, "%s_packed", root->name);
    return view;
}

const ggml_backend_cache_layout_i g_spacemit_kv_layout_i = {
    /* .create        = */ spacemit_kv_layout_create,
    /* .free          = */ spacemit_kv_layout_free,
    /* .plan_batch    = */ spacemit_kv_layout_plan_batch,
    /* .prepare_dense = */ spacemit_kv_layout_prepare_dense,
    /* .clear         = */ spacemit_kv_layout_clear,
    /* .is_native     = */ spacemit_kv_layout_is_native,
    /* .get_view      = */ spacemit_kv_layout_get_view,
};

static ggml_backend_cache_layout_t spacemit_kv_layout_create(
        const ggml_backend_cache_layout_params * params) {
    spacemit_kv_cache * cache = spacemit_kv_cache_create(params);
    if (!cache) {
        return nullptr;
    }
    return new ggml_backend_cache_layout{
        /* .iface   = */ &g_spacemit_kv_layout_i,
        /* .context = */ cache,
    };
}

} // namespace

const ggml_backend_cache_layout_i * ggml_spacemit_kv_cache_layout_i() {
    return &g_spacemit_kv_layout_i;
}

bool ggml_spacemit_kv_cache_get_tensor(
        const ggml_tensor * tensor,
        void *              data,
        size_t              offset,
        size_t              size) {
    const ggml_tensor * root = nullptr;
    spacemit_kv_binding binding;
    if (!spacemit_kv_find_binding(tensor, root, binding)) {
        return false;
    }
    const auto & layer = binding.cache->layers[binding.layer];
    const size_t dense_off = tensor->view_offs + offset;
    const size_t root_bytes = ggml_nbytes(root);
    if (dense_off > root_bytes || size > root_bytes - dense_off) {
        return false;
    }
    if (!binding.cache->packed) {
        memcpy(data, static_cast<const uint8_t *>(root->data) + dense_off, size);
        return true;
    }
    return spacemit_kv_get_packed_range(*binding.cache, layer, binding.is_k, dense_off, size, data);
}

bool ggml_spacemit_kv_cache_set_tensor(
        ggml_tensor * tensor,
        const void *  data,
        size_t        offset,
        size_t        size) {
    const ggml_tensor * root = nullptr;
    spacemit_kv_binding binding;
    if (!spacemit_kv_find_binding(tensor, root, binding)) {
        return false;
    }
    const auto & layer = binding.cache->layers[binding.layer];
    const size_t dense_off = tensor->view_offs + offset;
    const size_t root_bytes = ggml_nbytes(root);
    if (dense_off > root_bytes || size > root_bytes - dense_off) {
        return false;
    }
    if (!binding.cache->packed) {
        memcpy(static_cast<uint8_t *>(const_cast<ggml_tensor *>(root)->data) + dense_off, data, size);
        return true;
    }
    if (!spacemit_kv_set_packed_range(*binding.cache, layer, binding.is_k, dense_off, size, data)) {
        return false;
    }
    spacemit_kv_note_dense_write(*binding.cache, layer, binding.is_k, dense_off, size);
    return true;
}

bool ggml_spacemit_kv_cache_memset_tensor(
        ggml_tensor * tensor,
        uint8_t       value,
        size_t        offset,
        size_t        size) {
    const ggml_tensor * root = nullptr;
    spacemit_kv_binding binding;
    if (!spacemit_kv_find_binding(tensor, root, binding)) {
        return false;
    }
    if (size == 0) {
        return true;
    }
    const size_t dense_off = tensor->view_offs + offset;
    const size_t root_bytes = ggml_nbytes(root);
    if (dense_off > root_bytes || size > root_bytes - dense_off) {
        return false;
    }
    if (!binding.cache->packed) {
        memset(static_cast<uint8_t *>(const_cast<ggml_tensor *>(root)->data) + dense_off, value, size);
        return true;
    }
    if (value == 0 && dense_off == 0 && size == root_bytes) {
        memset(const_cast<ggml_tensor *>(root)->data, 0, root_bytes);
        return true;
    }
    constexpr size_t chunk_size = 1024 * 1024;
    const size_t buf_size = std::min<size_t>(size, chunk_size);
    std::vector<uint8_t> chunk(buf_size, value);
    for (size_t done = 0; done < size; ) {
        const size_t n = std::min<size_t>(size - done, buf_size);
        if (!ggml_spacemit_kv_cache_set_tensor(tensor, chunk.data(), offset + done, n)) {
            return false;
        }
        done += n;
    }
    return true;
}

bool ggml_spacemit_kv_cache_copy_tensor(
        const ggml_tensor * src,
        ggml_tensor *       dst) {
    const ggml_tensor * src_root = nullptr;
    const ggml_tensor * dst_root = nullptr;
    spacemit_kv_binding src_binding;
    spacemit_kv_binding dst_binding;
    const bool src_managed = spacemit_kv_find_binding(src, src_root, src_binding);
    const bool dst_managed = spacemit_kv_find_binding(dst, dst_root, dst_binding);
    if (!src_managed && !dst_managed) {
        return false;
    }
    if (src == dst) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(dst);
    if (ggml_nbytes(src) != nbytes) {
        return false;
    }
    constexpr size_t chunk_size = 4 * 1024 * 1024;
    std::vector<uint8_t> tmp(std::min<size_t>(nbytes, chunk_size));
    for (size_t done = 0; done < nbytes; ) {
        const size_t n = std::min<size_t>(nbytes - done, tmp.size());
        ggml_backend_tensor_get(src, tmp.data(), done, n);
        ggml_backend_tensor_set(dst, tmp.data(), done, n);
        done += n;
    }
    return true;
}