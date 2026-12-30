#include "spacemit-kv-cache.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ime_kernels.h"
#include "spacemit-env.h"

#include <algorithm>
#include <cstring>
#include <riscv_vector.h>

namespace ggml::spacemit {

constexpr int64_t tile_rows = 64;

#if defined(GGML_SPACEMIT_KV_LAYOUT_V1)
static bool kv_bind(ggml_backend_buffer_t buffer, const ggml_backend_cache_layout_desc * desc) {
    const auto depth = desc->head_dim_k;
    if (desc->v_transposed || desc->sliding_window || !desc->n_head_kv || (depth != 128 && depth != 256) ||
        depth != desc->head_dim_v || !desc->k || !desc->v || desc->k == desc->v || desc->k->ne[1] != desc->v->ne[1]) {
        return false;
    }
    auto & layouts = static_cast<buffer_context *>(buffer->context)->layouts;
    for (auto * t : { desc->k, desc->v }) {
        if (t->buffer != buffer || t->view_src || t->extra || t->op != GGML_OP_NONE || t->type != GGML_TYPE_F16 ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->ne[0] != int64_t(depth) * desc->n_head_kv ||
            t->ne[1] % tile_rows != 0 || layouts.count(t)) {
            return false;
        }
    }
    layouts.emplace(desc->k, kv_layout{ desc->k, kv_format::key,   depth });
    layouts.emplace(desc->v, kv_layout{ desc->v, kv_format::value, depth });
    return true;
}

static void kv_plan_batch(ggml_backend_buffer_t buffer, const uint32_t * cells, uint32_t count) {
    bool direct = count > 0 && count % tile_rows == 0 && cells[0] % tile_rows == 0;
    for (uint32_t i = 1; direct && i < count; ++i) {
        direct = cells[i] == cells[0] + i;
    }
    for (auto & entry : static_cast<buffer_context *>(buffer->context)->layouts) {
        auto & layout = entry.second;
        layout.allow_store = direct && cells[0] <= layout.packed_rows && count <= layout.root->ne[1] - cells[0];
    }
}

const ggml_backend_cache_layout_i kv_cache_layout = { kv_bind, kv_plan_batch };
#endif

static bool can_store(const ggml_tensor * op, const ggml_tensor * root) {
    const auto * rows = op->src[0];
    const auto * ids  = op->src[1];
    return op->src[2] == root && op->data == root->data && ggml_are_same_layout(op, root) &&
           rows->type == GGML_TYPE_F32 && rows->nb[0] == sizeof(float) && ggml_is_matrix(rows) &&
           rows->ne[0] == root->ne[0] && rows->ne[1] > 0 && rows->ne[1] % tile_rows == 0 &&
           ids->type == GGML_TYPE_I64 && ggml_is_vector(ids) && ggml_is_contiguous(ids) && ids->ne[0] == rows->ne[1];
}

static bool can_read(const ggml_tensor * op, const ggml_tensor * view, const ggml_tensor * root) {
    const int64_t depth = view->ne[0];
    return (depth == 128 || depth == 256) && spacemit_kernels::ime2::flash_attn_ext_f16_prepack_supported(op) &&
           (op->op_params[3] == GGML_PREC_F32 || op->op_params[3] == GGML_PREC_UNDEFINED) &&
           view->data == root->data && view->ne[1] <= root->ne[1] && view->ne[1] % tile_rows == 0 &&
           depth * view->ne[2] == root->ne[0] && view->nb[1] == root->nb[1] && view->nb[2] == depth * sizeof(ggml_fp16_t);
}

void kv_plan::build(const ggml_cgraph * graph) {
    accesses.clear();
    const auto & env = ggml::cpu::riscv64_spacemit::global_spine_env_info;
    if (!env.use_ime2 || env.vlen != 128) {
        return;
    }

    // Every consumer of a root must agree on its format, including aliases used by fused nodes.
    std::unordered_map<kv_layout *, size_t> index;
    for (int i = 0; i < graph->n_nodes; ++i) {
        auto * op = graph->nodes[i];
        if (ggml_op_is_empty(op->op) || ggml_is_empty(op) || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        for (int j = -1; j < GGML_MAX_SRC; ++j) {
            auto * t = j < 0 ? op : op->src[j];
            auto * layout = kv_lookup(t);
            if (!layout) {
                continue;
            }
            auto * root = layout->root;
            const auto pos = index.emplace(layout, accesses.size());
            if (pos.second) {
                accesses.push_back({ layout, kv_format::undecided, 0 });
            }
            auto & use = accesses[pos.first->second];
            if (op->op == GGML_OP_SET_ROWS && (j == -1 || j == 2) && can_store(op, root)) {
                continue;
            }
            if (op->op == GGML_OP_FLASH_ATTN_EXT && (j == 1 || j == 2) && can_read(op, t, root)) {
                const kv_format format = j == 1 ? kv_format::key : kv_format::value;
                if (use.format == kv_format::undecided || (use.format == format && use.depth == t->ne[0])) {
                    use = { layout, format, t->ne[0] };
                    continue;
                }
            }
            use = { layout, kv_format::dense, 0 };
        }
    }
}

size_t kv_plan::prepare() {
    restore.clear();
    size_t scratch = 0;
    for (const auto & use : accesses) {
        auto * layout = use.layout;
        const bool inferred = layout->native == kv_format::undecided;
        const bool bound = layout->allow_store && layout->native == use.format && layout->depth == use.depth;
        const auto format = (inferred || bound) && use.format != kv_format::undecided ? use.format : kv_format::dense;
        if (layout->packed_rows || format != kv_format::dense) {
            scratch = std::max(scratch, tile_rows * layout->root->nb[1]);
        }
        if (!layout->packed_rows) {
            layout->format = format;
            if (inferred) {
                layout->depth = use.depth;
            }
        } else if (layout->format != format || layout->depth != use.depth) {
            restore.push_back(layout);
        }
    }
    return scratch;
}

void kv_plan::run(context & ctx) const {
    for (auto * layout : restore) {
        layout->unpack(ctx);
    }
}

// Each 64-row block contains one panel per head. K stores [32 rows, 8 channels]
// per group; V interleaves eight rows for each of 32 channels.
size_t kv_layout::offset(size_t element) const {
    const size_t width = root->ne[0];
    const size_t row   = element / width;
    const size_t col   = element % width;
    const size_t base  = (row / tile_rows * width + col / depth * depth) * tile_rows;
    const size_t r     = row % tile_rows;
    const size_t d     = col % depth;
    if (format == kv_format::key) {
        return base + r / 32 * 32 * depth + d / 8 * 256 + r % 32 * 8 + d % 8;
    }
    return base + d / 32 * 2048 + r / 8 * 256 + d % 32 * 8 + r % 8;
}

bool kv_transfer(const ggml_tensor * tensor, size_t offset, size_t size, void * dst, const void * src, uint8_t fill) {
    const auto * layout = kv_lookup(tensor);
    if (!layout || !layout->packed_rows) {
        return false;
    }
    const auto * root = layout->root;
    const size_t limit = ggml_nbytes(root);
    GGML_ASSERT(tensor->view_offs <= limit && offset <= limit - tensor->view_offs);
    offset += tensor->view_offs;
    GGML_ASSERT(size <= limit - offset);
    auto * data = static_cast<uint8_t *>(root->data);
    const size_t packed = layout->packed_rows * root->nb[1];
    const size_t span = layout->format == kv_format::key ? 16 : 2;
    for (size_t i = 0; i < size;) {
        const size_t pos = offset + i;
        const size_t n = pos < packed ? std::min(size - i, span - pos % span) : size - i;
        auto * ptr = data + (pos < packed ? layout->offset(pos / 2) * 2 + pos % 2 : pos);
        if (dst) {
            memcpy(static_cast<uint8_t *>(dst) + i, ptr, n);
        } else if (src) {
            memcpy(ptr, static_cast<const uint8_t *>(src) + i, n);
        } else {
            memset(ptr, fill, n);
        }
        i += n;
    }
    return true;
}

static _Float16 * kv_dense_scratch(context & ctx, size_t elements) {
    const size_t bytes = elements * sizeof(_Float16);
    if (ctx.shared.data && ctx.shared.size >= bytes) {
        return static_cast<_Float16 *>(ctx.shared.data);
    }
    GGML_ASSERT(ctx.workspace && ctx.workspace_size >= bytes * ctx.nth);
    return static_cast<_Float16 *>(ctx.workspace) + ctx.ith * elements;
}

void kv_layout::unpack(context & ctx) {
    const int64_t width = root->ne[0];
    const size_t block = tile_rows * width;
    auto * data = static_cast<_Float16 *>(root->data);
    auto * tmp  = kv_dense_scratch(ctx, block);
    for (int64_t start = ctx.ith * tile_rows; start < packed_rows; start += ctx.nth * tile_rows) {
        for (int64_t r = 0; r < tile_rows; ++r) {
            for (int64_t c = 0; c < width; c += 32) {
                const auto * p = data + offset((start + r) * width + c);
                auto * out = tmp + r * width + c;
                if (format == kv_format::key) {
                    for (int j = 0; j < 4; ++j) {
                        memcpy(out + j * 8, p + j * 256, 16);
                    }
                } else {
                    __riscv_vse16_v_f16m1(out, __riscv_vlse16_v_f16m1(p, 16, 32), 32);
                }
            }
        }
        memcpy(data + start * width, tmp, block * sizeof(_Float16));
    }
    ctx.sync();
    if (ctx.ith == 0) {
        packed_rows = 0;
        format = kv_format::dense;
    }
    ctx.sync();
}

bool kv_layout::store(context & ctx, const ggml_tensor * op) {
    if (format == kv_format::dense) {
        return false;
    }
    const auto * rows = op->src[0];
    const auto * ids  = static_cast<const int64_t *>(op->src[1]->data);
    const int64_t start = ids[0];
    const int64_t count = rows->ne[1];
    bool direct = start >= 0 && start % tile_rows == 0 && start <= packed_rows && count <= root->ne[1] - start;
    for (int64_t i = 1; direct && i < count; ++i) {
        direct = ids[i] == start + i;
    }
    if (!direct) {
        if (packed_rows) {
            unpack(ctx);
        }
        return false;
    }

    const int64_t width = root->ne[0];
    const int64_t heads = width / depth;
    auto * data = static_cast<_Float16 *>(root->data) + start * width;
    auto * tmp  = kv_dense_scratch(ctx, tile_rows * depth);
    for (int64_t task = ctx.ith; task < count / tile_rows * heads; task += ctx.nth) {
        const int64_t row = task / heads * tile_rows;
        const int64_t col = task % heads * depth;
        auto * panel = data + task * tile_rows * depth;
        for (int r = 0; r < tile_rows; ++r) {
            const auto * src = reinterpret_cast<const float *>(static_cast<const char *>(rows->data) + (row + r) * rows->nb[1]) + col;
            for (int d = 0; d < depth; d += 128) {
                const auto x = __riscv_vle32_v_f32m4(src + d, 128);
                __riscv_vse16_v_f16m2(tmp + r * depth + d, __riscv_vfncvt_f_f_w_f16m2(x, 128), 128);
            }
        }
        const auto * src = reinterpret_cast<const char *>(tmp);
        if (format == kv_format::key) {
            spacemit_kernels::ime2::fa_pack_f16_k8(panel, src, depth * sizeof(_Float16), tile_rows, depth, 32);
        } else {
            spacemit_kernels::ime2::fa_pack_v_f16(panel, src, depth * sizeof(_Float16), tile_rows, depth);
        }
    }
    ctx.sync();
    if (ctx.ith == 0) {
        packed_rows = std::max(packed_rows, start + count);
    }
    return true;
}

} // namespace ggml::spacemit
