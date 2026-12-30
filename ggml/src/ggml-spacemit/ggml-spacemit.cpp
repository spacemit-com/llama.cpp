#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define GGML_COMMON_IMPL_CPP
#include "ggml-backend-impl.h"
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-spacemit.h"

#include "spacemit-session.h"
#include "spacemit-kernels.h"
#include "spacemit-opnode.h"
#include "spacemit-context.h"

#include "ime.h"
#include "repack.h"
#include "spacemit-env.h"
#include "spine_mem_pool.h"
#include "rvv_kernels.h"

#include "ggml-cpu.h"
#include "ggml-profile.h"

// spine-runtime C++ API (hard dependency)
#include <spert.hpp>
#define SPACEMIT_HAS_SPERT 1

using namespace ggml::cpu::riscv64_spacemit;

// global_spine_env_info is initialized from spert::backend_info(),
// GGML_SPACEMIT_WORKERS and SPACEMIT_PERFER_CORE_ID instead of parsing
// /proc/cpuinfo.

namespace ggml::cpu::riscv64_spacemit {

spine_env_info::spine_env_info() {
    // Query spine-runtime for hardware info
    spert::BackendInfo info = spert::backend_info();

    // Determine IME support from the CC core architecture id
    uint16_t arch = (uint16_t) info.core_arch_id;

    // A100 = 0xA064, A200 = 0xA0C8, X100 = 0x5064
    perfer_core_arch_id = spine_core_arch_id{ arch };

    use_ime1 = perfer_core_arch_id == spine_core_arch_id::core_arch_a60 ||
               perfer_core_arch_id == spine_core_arch_id::core_arch_x100;
    use_ime2 = perfer_core_arch_id == spine_core_arch_id::core_arch_a100;

    // num_cores from env, fallback to spert backend_info
    const char * workers_str = getenv("GGML_SPACEMIT_WORKERS");
    if (workers_str) {
        num_cores = atoi(workers_str);
        if (num_cores <= 0) num_cores = 1;
    } else {
        num_cores = (int) info.num_cores;
        if (num_cores <= 0) num_cores = 1;
    }

    // Optional core pinning: SPACEMIT_PERFER_CORE_ID lists preferred physical
    // CC-core ids (comma-separated, same semantics as the old ggml-cpu/spacemit
    // backend). The graph-compute stream is then bound to these cores and the
    // worker count is capped by the pool size.
    if (const char * perfer_str = getenv("SPACEMIT_PERFER_CORE_ID"); perfer_str && *perfer_str) {
        const int n_cpus = (int) sysconf(_SC_NPROCESSORS_CONF);
        std::vector<int> ids;
        std::string       list(perfer_str);
        size_t            start = 0;
        while (start <= list.size()) {
            size_t end = list.find(',', start);
            if (end == std::string::npos) {
                end = list.size();
            }
            std::string tok = list.substr(start, end - start);
            if (!tok.empty()) {
                int core_id = atoi(tok.c_str());
                if (core_id < 0 || (n_cpus > 0 && core_id >= n_cpus)) {
                    GGML_ABORT("invalid core id %d in SPACEMIT_PERFER_CORE_ID, should be between 0 and %d\n",
                               core_id, n_cpus - 1);
                }
                ids.push_back(core_id);
            }
            start = end + 1;
        }
        if (!ids.empty()) {
            perfer_core_ids = std::move(ids);
            if (num_cores > (int) perfer_core_ids.size()) {
                num_cores = (int) perfer_core_ids.size();
            }
        }
    }

    vlen = info.vlen;
    mem_backend = spine_mem_pool_backend::transparent_hugepage;
    const char * mem_backend_str = getenv("SPACEMIT_MEM_BACKEND");
    if (mem_backend_str) {
        if (strcmp(mem_backend_str, "hugepage") == 0) {
            mem_backend = spine_mem_pool_backend::transparent_hugepage;
        } else if (strcmp(mem_backend_str, "posix") == 0) {
            mem_backend = spine_mem_pool_backend::posix_memalign;
        } else if (strcmp(mem_backend_str, "hugetlb") == 0) {
            mem_backend = spine_mem_pool_backend::hugetlb_1g;
        }
    }

    // Allocate init_barrier (needed by ime.cpp kernel barriers)
    init_barrier = new spine_barrier_t[spine_init_barrier_count];
    spine_barrier_init(init_barrier, spine_init_barrier_count, 2);

    std::string core_ids_str = "auto";
    if (!perfer_core_ids.empty()) {
        core_ids_str.clear();
        for (int core_id : perfer_core_ids) {
            core_ids_str += std::to_string(core_id) + ",";
        }
        core_ids_str.pop_back();
    }
    GGML_LOG_INFO("ggml-spacemit: num_cores=%d, core_ids=%s, arch_id=0x%x, vlen=%zu, shared_mem=%zu, use_ime1=%d, use_ime2=%d\n",
                  num_cores, core_ids_str.c_str(), (unsigned) arch, info.vlen, info.shared_mem_size, use_ime1, use_ime2);
}

spine_env_info::~spine_env_info() {
    delete[] init_barrier;
    init_barrier = nullptr;
}

spine_env_info global_spine_env_info;

}  // namespace ggml::cpu::riscv64_spacemit

//** static config

//** helpers

static inline bool op_is_compute(ggml_tensor * node) {
    return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

static spacemit_op_code op_remap_to_spacemit(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_MUL_MAT:    return SPACEMIT_OP_MUL_MAT;
        case GGML_OP_MUL_MAT_ID: return SPACEMIT_OP_MUL_MAT_ID;
        case GGML_OP_ADD:        return SPACEMIT_OP_ADD;
        case GGML_OP_RMS_NORM:   return SPACEMIT_OP_RMS_NORM;
        case GGML_OP_ROPE:       return SPACEMIT_OP_ROPE;
        case GGML_OP_SOFT_MAX:   return SPACEMIT_OP_SOFTMAX;
        case GGML_OP_RESHAPE:    return SPACEMIT_OP_RESHAPE;
        case GGML_OP_VIEW:       return SPACEMIT_OP_VIEW;
        case GGML_OP_PERMUTE:    return SPACEMIT_OP_PERMUTE;
        case GGML_OP_TRANSPOSE:  return SPACEMIT_OP_TRANSPOSE;
        case GGML_OP_NONE:       return SPACEMIT_OP_NONE;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_SILU: return SPACEMIT_OP_UNARY_SILU;
                case GGML_UNARY_OP_GELU: return SPACEMIT_OP_UNARY_GELU;
                default:                 break;
            }
            break;
        default:
            break;
    }
    return SPACEMIT_OP_INVALID;
}

//** op fusion helpers
//
// Fusion patterns, matched on the graph when the opnode list is built:
//   1. RMS_NORM + MUL    -> SPACEMIT_OP_RMS_NORM_MUL (one opnode at the rms position)
//   2. CONCAT + SSM_CONV -> SPACEMIT_OP_CONCAT_STATE at the concat position (partial write)
//                           + SPACEMIT_OP_SSM_CONV_CONCAT at the ssm_conv position (reads the
//                           concat inputs directly; the concat only materialized its trailing
//                           columns). Both halves must keep their original node positions: the
//                           graph allocator plans buffer reuse on the node order.
//
// Fused opnodes are dispatched by ggml_spacemit_compute_opnode through the
// tensor traits of their primary node (compute_forward_fused).
//
// SSM fusion is planned once when building the opnode list.

// RMS_NORM followed by MUL (rms, weight) that can run as one fused RVV kernel.
static bool rms_norm_mul_fusable(const ggml_tensor * rms, const ggml_tensor * mul) {
    if (mul->op != GGML_OP_MUL || (mul->src[0] != rms && mul->src[1] != rms)) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    return x && w && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
           mul->type == GGML_TYPE_F32 && mul->nb[0] == sizeof(float) &&
           w->type == GGML_TYPE_F32 && w->nb[0] == sizeof(float) &&
           w->ne[0] == rms->ne[0] && ggml_are_same_shape(x, mul);
}

// concat(conv_states, transpose(qkv), dim 0) as built by build_conv_state: contiguous F32 rows, the
// second input laid out transposed (column-major) so the fused kernel reads it column by column.
static bool is_transposed_concat_f32(const ggml_tensor * t) {
    if (t->op != GGML_OP_CONCAT || ggml_get_op_params_i32(t, 0) != 0) {
        return false;
    }
    const ggml_tensor * s0 = t->src[0];
    const ggml_tensor * s1 = t->src[1];
    return t->type == GGML_TYPE_F32 && s0->type == GGML_TYPE_F32 && s1->type == GGML_TYPE_F32 &&
           t->nb[0] == sizeof(float) && s0->nb[0] == sizeof(float) && s1->nb[1] == sizeof(float) &&
           s1->nb[0] != sizeof(float) && s0->ne[1] == t->ne[1] && s1->ne[1] == t->ne[1] && s0->ne[2] == t->ne[2] &&
           s1->ne[2] == t->ne[2] && t->ne[3] == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
}

// First column of concat c covered by view v, or -1 if v is not a plain window of whole rows' trailing
// columns (same row/plane strides, starting in row 0).
static int64_t concat_view_first_col(const ggml_tensor * c, const ggml_tensor * v) {
    if (v->type != c->type || v->nb[0] != c->nb[0] || (v->ne[1] > 1 && v->nb[1] != c->nb[1]) ||
        (v->ne[2] > 1 && v->nb[2] != c->nb[2]) || v->ne[3] != 1 || v->view_offs / c->nb[1] != 0) {
        return -1;
    }
    const int64_t col = (int64_t) ((v->view_offs % c->nb[1]) / c->nb[0]);
    if (col + v->ne[0] > c->ne[0] || v->ne[1] > c->ne[1] || v->ne[2] > c->ne[2]) {
        return -1;
    }
    return col;
}

// SSM_CONV op param set by graph_optimize when the concat inputs are kept allocated until the ssm_conv
static constexpr int SSM_CONV_PARAM_INPUTS_KEPT = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1;

static const ggml_tensor * tensor_storage_root(const ggml_tensor * t);
static ggml_tensor * ssm_conv_cache_store_match(const ggml_cgraph * graph, int ci, int si,
                                                ggml_tensor * ssm, int * copy_index);

// MUL_MAT op param set by graph_optimize when the im2col input is kept allocated until the product runs
static constexpr int MUL_MAT_PARAM_IM2COL_INPUT_KEPT = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1;

// The only node that reads the storage of t, directly or through views.
// Returns null if there is none or more than one, if t is a view, or if t or any view of t is a graph output or written in place.
static ggml_tensor * sole_reader(const ggml_cgraph * graph, const ggml_tensor * t, int * idx) {
    if (t->view_src || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    ggml_tensor * reader = nullptr;
    for (int i = 0; i < graph->n_nodes + graph->n_leafs; ++i) {
        ggml_tensor * n = i < graph->n_nodes ? graph->nodes[i] : graph->leafs[i - graph->n_nodes];
        if (n != t && tensor_storage_root(n) == t) {
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_op_is_empty(n->op)) {
                return nullptr;
            }
            continue;
        }
        if (i >= graph->n_nodes) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = n->src[j];
            if (s && tensor_storage_root(s) == t) {
                if (reader && reader != n) {
                    return nullptr;
                }
                reader = n;
                *idx   = i;
            }
        }
    }
    return reader;
}

// Verify against the full-graph hash set that neither col nor any view of col is exposed outside mm.
static bool im2col_only_consumed_by_product(const ggml_cgraph * graph, const ggml_tensor * col,
                                            const ggml_tensor * mm) {
    const auto & tensors = graph->visited_hash_set;
    if (tensors.size == 0) {
        return false;
    }
    for (size_t i = 0; i < tensors.size; ++i) {
        if (!ggml_bitset_get(tensors.used, i)) {
            continue;
        }
        const ggml_tensor * t = tensors.keys[i];
        if (t != col && t != mm->src[0] && tensor_storage_root(t) == col) {
            return false;
        }
        if (t == mm || t == mm->src[0]) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (t->src[j] && tensor_storage_root(t->src[j]) == col) {
                return false;
            }
        }
    }
    return true;
}

// Match im2col -> reshape -> mul_mat when the product is the only reader of the im2col matrix and can pack panels directly.
// Nothing may be computed between the two nodes, so the input still holds what the im2col would have read.
static ggml_tensor * conv2d_im2col_product(const ggml_cgraph * graph, int ci, int * mm_idx) {
    const ggml_tensor * col = graph->nodes[ci];
    if (col->op != GGML_OP_IM2COL) {
        return nullptr;
    }
    ggml_tensor * mm = sole_reader(graph, col, mm_idx);
    if (!mm || *mm_idx < ci || !mm->src[0] || mm->src[0]->view_src != col ||
        (mm->src[1] && tensor_storage_root(mm->src[1]) == col) || !ggml_spacemit_conv2d_im2col_fusable(mm)) {
        return nullptr;
    }
    for (int i = ci + 1; i < *mm_idx; ++i) {
        if (op_is_compute(graph->nodes[i])) {
            return nullptr;
        }
    }
    return mm;
}

static bool tensor_data_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a->data || !b->data || ggml_is_empty(a) || ggml_is_empty(b)) {
        return false;
    }
    const uintptr_t x = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b->data);
    return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
}

// build_conv_state_store's rollback window: [3, Kw, channels, sequences],
// Kw=min(tokens,4). Windows overlap by two columns; their union is exactly
// [tokens-(Kw-1), tokens+3), in every channel/sequence of the concat. Restrict
// this extension to the model's four-slot layout rather than accepting
// arbitrary strided aliases of a partially materialized tensor.
static int64_t concat_mtp_window_first_col(const ggml_tensor * c, const ggml_tensor * v) {
    const int64_t tokens = c->src[1]->ne[0];
    const int64_t kw = std::min<int64_t>(tokens, 4);
    if (tokens < 1 || v->op != GGML_OP_VIEW || v->view_src != c || v->type != c->type ||
        v->ne[0] != 3 || v->ne[1] != kw || v->ne[2] != c->ne[1] || v->ne[3] != c->ne[2] ||
        v->nb[0] != sizeof(float) || v->nb[1] != sizeof(float) ||
        v->nb[2] != c->nb[1] || v->nb[3] != c->nb[2] ||
        v->view_offs != (size_t) (tokens - (kw - 1)) * sizeof(float) ||
        c->ne[0] != tokens + 3 || c->nb[1] < (size_t) c->ne[0] * sizeof(float) ||
        c->nb[2] < (size_t) c->ne[1] * c->nb[1]) {
        return -1;
    }
    return tokens - (kw - 1);
}

// SET_ROWS reads src[0] and writes its separate destination src[2]. For the
// new rollback-window path accept only these read-only consumers; in-place
// aliases (CPY/SET_ROWS destinations, SCALE_INPLACE, etc.) and further view
// transformations must retain the full concat. Also reject writes to either
// concat input between its original copy and the fused convolution: allocation
// dependencies extend lifetimes, but do not prevent an explicit in-place write.
static bool concat_mtp_consumers_readonly(const ggml_cgraph * graph, const ggml_tensor * c,
                                         int ci, int ssm_idx) {
    const ggml_tensor * input0 = tensor_storage_root(c->src[0]);
    const ggml_tensor * input1 = tensor_storage_root(c->src[1]);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * t = graph->nodes[i];
        if (t->view_src == c && concat_mtp_window_first_col(c, t) < 0) {
            return false;
        }
        if (i > ci && i < ssm_idx && !ggml_op_is_empty(t->op) &&
            (tensor_storage_root(t) == input0 || tensor_storage_root(t) == input1)) {
            return false;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = t->src[j];
            if (s && s->view_src == c &&
                (concat_mtp_window_first_col(c, s) < 0 || t->op != GGML_OP_SET_ROWS || j != 0 ||
                 t->view_src == c || !t->src[2] || t->src[2]->type != GGML_TYPE_F32 ||
                 t->src[2]->ne[0] != 3 || t->src[2]->ne[1] != 4 ||
                 t->src[2]->ne[2] != c->ne[1] || t->src[2]->ne[3] != c->ne[2])) {
                return false;
            }
        }
    }
    return true;
}



// concat -> ssm_conv fusion analysis: SSM_CONV reads the two concat inputs directly and CONCAT only
// writes the trailing columns that are read back through views (the conv state update). Returns the
// single ssm_conv consumer (with its graph index) and the first column any view reads back. Fails if
// the concat has any other consumer (or a second ssm_conv) that needs the full concat output.
// With need_kept, also fails unless graph_optimize kept the concat inputs allocated for the ssm_conv.
static bool ssm_conv_concat_fusable(const ggml_cgraph * graph, int ci, bool need_kept,
                                    ggml_tensor ** ssm_out, int * ssm_idx_out, int64_t * col0_out,
                                    int * cache_copy_idx_out) {
    ggml_tensor * c = graph->nodes[ci];
    if (!is_transposed_concat_f32(c) || c->src[0]->ne[0] != 3) {
        return false;
    }

    ggml_tensor * ssm    = nullptr;
    int           ssm_idx = -1;
    int64_t       col0    = c->ne[0];  // min column read back through views

    bool mtp_window = false;
    auto view_first_col = [&](const ggml_tensor * v) {
        const int64_t plain_col = concat_view_first_col(c, v);
        if (plain_col >= 0) {
            return plain_col;
        }
        const int64_t col = concat_mtp_window_first_col(c, v);
        mtp_window |= col >= 0;
        return col;
    };

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * t = graph->nodes[i];

        if (t->view_src == c) {
            const int64_t col = view_first_col(t);
            if (col < 0) {
                return false;
            }
            col0 = std::min(col0, col);
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * s = t->src[j];
            if (s == nullptr) {
                continue;
            }
            if (s == c) {
                if (t->op == GGML_OP_SSM_CONV && j == 0 && t->src[1] && t->src[1]->ne[0] == 4 &&
                    (!need_kept || ggml_get_op_params_i32(t, SSM_CONV_PARAM_INPUTS_KEPT) == 1)) {
                    if (ssm != nullptr) {
                        return false;  // more than one ssm_conv consumer
                    }
                    ssm     = t;
                    ssm_idx = i;
                } else if (t->view_src != c) {
                    return false;  // some other consumer needs the full concat output
                }
            } else if (s->view_src == c) {
                const int64_t col = view_first_col(s);
                if (col < 0) {
                    return false;
                }
                col0 = std::min(col0, col);
            }
        }
    }

    if (ssm == nullptr || ssm_idx <= ci) {
        return false;
    }

    if (mtp_window && !concat_mtp_consumers_readonly(graph, c, ci, ssm_idx)) {
        return false;
    }

    int cache_copy_idx = -1;
    if (tensor_storage_root(c->src[0])->op == GGML_OP_NONE && (!need_kept || graph->uid != 0)) {
        ssm_conv_cache_store_match(graph, ci, ssm_idx, ssm, &cache_copy_idx);
    }

    // Both inputs are now read at SSM instead of at CONCAT. Allocation
    // dependencies preserve their lifetime, but an intervening in-place write
    // must retain the ordinary CONCAT snapshot, including external aliases.
    for (int i = ci + 1; i < ssm_idx; ++i) {
        const ggml_tensor * t = graph->nodes[i];
        if (i == cache_copy_idx || !op_is_compute(const_cast<ggml_tensor *>(t))) {
            continue;
        }
        for (const ggml_tensor * input : {c->src[0], c->src[1]}) {
            if (tensor_storage_root(t) == tensor_storage_root(input) ||
                (need_kept && tensor_data_overlaps(t, input))) {
                return false;
            }
        }
        if (cache_copy_idx >= 0 && i > cache_copy_idx) {
            const ggml_tensor * cache_copy = graph->nodes[cache_copy_idx];
            for (const auto * input : t->src) {
                if (input && (tensor_storage_root(input) == tensor_storage_root(cache_copy) ||
                              (need_kept && tensor_data_overlaps(input, cache_copy)))) {
                    return false;
                }
            }
        }
    }

    // The fused kernels re-check their layouts at compute time and abort on a mismatch (there is no
    // fallback once the concat half has materialized only its trailing columns), so the gate must be
    // a superset of forward_concat_dim0_transposed_f32 + forward_ssm_conv_concat_f32: types, element
    // strides and the n_t / d_inner shape agreement between the concat and the ssm_conv output.
    const ggml_tensor * w = ssm->src[1];
    if (ssm->type != GGML_TYPE_F32 || ssm->nb[0] != sizeof(float) ||
        w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        c->src[1]->ne[0] != ssm->ne[1] || c->ne[1] != ssm->ne[0]) {
        return false;
    }

    *ssm_out     = ssm;
    *ssm_idx_out = ssm_idx;
    *col0_out    = col0;
    *cache_copy_idx_out = cache_copy_idx;
    return true;
}

static constexpr int GDN_PARAM_CACHE_ONLY = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1;

static const ggml_tensor * tensor_storage_root(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static size_t tensor_storage_offset(const ggml_tensor * t) {
    size_t offset = 0;
    while (t && t->view_src) {
        offset += t->view_offs;
        t = t->view_src;
    }
    return offset;
}

static bool same_storage_range(const ggml_tensor * a, const ggml_tensor * b) {
    return tensor_storage_root(a) == tensor_storage_root(b) &&
           tensor_storage_offset(a) == tensor_storage_offset(b) && ggml_nbytes(a) == ggml_nbytes(b);
}

static int next_compute_index(const ggml_cgraph * graph, int i) {
    for (++i; i < graph->n_nodes; ++i) {
        if (op_is_compute(graph->nodes[i])) {
            return i;
        }
    }
    return -1;
}


static ggml_tensor * ssm_conv_cache_store_match(const ggml_cgraph * graph, int ci, int si,
                                                ggml_tensor * ssm, int * copy_index) {
    ggml_tensor * cat = graph->nodes[ci];
    const ggml_tensor * st = cat->src[0];
    const ggml_tensor * q = cat->src[1];
    const ggml_tensor * w = ssm->src[1];
    const int64_t channels = cat->ne[1];
    const int64_t tokens = q->ne[0];
    if (channels <= 0 || tokens <= 0 || cat->ne[0] != tokens + 3 || cat->ne[2] != 1 || cat->ne[3] != 1 ||
        !ggml_is_contiguous(cat) || !ggml_is_contiguous(st) || st->ne[0] != 3 ||
        st->ne[1] != channels || st->ne[2] != 1 || st->ne[3] != 1 ||
        q->ne[1] != channels || q->ne[2] != 1 || q->ne[3] != 1 ||
        ssm->ne[0] != channels || ssm->ne[1] != tokens || ssm->ne[2] != 1 || ssm->ne[3] != 1 ||
        !ggml_is_contiguous(ssm) || w->ne[1] != channels || w->ne[2] != 1 || w->ne[3] != 1) {
        return nullptr;
    }
    const int pi = next_compute_index(graph, ci);
    if (pi < 0 || pi >= si) {
        return nullptr;
    }
    ggml_tensor * copy = graph->nodes[pi];
    const ggml_tensor * last = copy->src[0];
    const ggml_tensor * cache = tensor_storage_root(copy);
    const size_t state_bytes = 3 * channels * sizeof(float);
    if (copy->op != GGML_OP_CPY || copy->type != GGML_TYPE_F32 || !last || !copy->src[1] ||
        !ggml_is_contiguous(copy) || ggml_nbytes(copy) != state_bytes ||
        last->type != GGML_TYPE_F32 || last->ne[0] != 3 || last->ne[1] != channels ||
        last->ne[2] != 1 || last->ne[3] != 1 || last->nb[0] != sizeof(float) || last->nb[1] != cat->nb[1] ||
        tensor_storage_root(last) != cat || tensor_storage_offset(last) != (size_t) tokens * sizeof(float) ||
        !cache || cache->op != GGML_OP_NONE || !cache->buffer || !cache->data ||
        !same_storage_range(st, copy) || tensor_storage_root(q) == cache ||
        tensor_storage_root(w) == cache || (copy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    for (int i = 0; i < graph->n_nodes + graph->n_leafs; ++i) {
        const ggml_tensor * t = i < graph->n_nodes ? graph->nodes[i] : graph->leafs[i - graph->n_nodes];
        if (tensor_storage_root(t) == cat && (t->flags & GGML_TENSOR_FLAG_OUTPUT) && !ggml_is_empty(t)) {
            return nullptr;
        }
        if (!op_is_compute(const_cast<ggml_tensor *>(t))) {
            continue;
        }
        if (t != cat && tensor_storage_root(t) == cat) {
            return nullptr;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (t->src[j] && tensor_storage_root(t->src[j]) == cat &&
                !(t == ssm && j == 0) && !(t == copy && j == 0)) {
                return nullptr;
            }
        }
    }
    *copy_index = pi;
    return copy;
}

// Match the cache write and ensure merging its execution into GDN preserves
// the local ordering. Cross-split readers are checked separately during planning.
static ggml_tensor * gdn_cache_store_match(const ggml_cgraph * graph, int gi, int * copy_index = nullptr) {
    ggml_tensor * gdn = graph->nodes[gi];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(gdn, 0) != 1 || gdn->src[6]) {
        return nullptr;
    }
    for (int j = 0; j < 6; ++j) {
        if (!gdn->src[j] || gdn->src[j]->type != GGML_TYPE_F32) {
            return nullptr;
        }
    }
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * st = gdn->src[5];
    const int64_t heads = v->ne[1];
    if (heads != 32) {
        return nullptr;
    }
    const size_t attention_bytes = 128 * (size_t) heads * v->ne[2] * sizeof(float);
    const size_t state_bytes = 128 * 128 * (size_t) heads * sizeof(float);
    if (v->ne[0] != 128 || v->ne[2] < 1 || v->ne[3] != 1 ||
        gdn->src[3]->ne[0] != 1 || !ggml_is_contiguous(gdn) || !ggml_is_contiguous(st) ||
        st->ne[0] != 128 || st->ne[1] != 128 || st->ne[2] != heads || st->ne[3] != 1 ||
        ggml_nbytes(gdn) != attention_bytes + state_bytes) {
        return nullptr;
    }
    const int ci = next_compute_index(graph, gi);
    if (ci < 0) {
        return nullptr;
    }
    ggml_tensor * copy = graph->nodes[ci];
    const ggml_tensor * cache = tensor_storage_root(copy);
    if (copy->op != GGML_OP_CPY || copy->type != GGML_TYPE_F32 || !copy->src[0] || !copy->src[1] ||
        !ggml_is_contiguous(copy) || !ggml_is_contiguous(copy->src[0]) ||
        ggml_nbytes(copy) != state_bytes || ggml_nbytes(copy->src[0]) != state_bytes ||
        tensor_storage_root(copy->src[0]) != gdn || tensor_storage_offset(copy->src[0]) != attention_bytes ||
        !cache || cache->op != GGML_OP_NONE || !cache->buffer || !cache->data || !same_storage_range(st, copy)) {
        return nullptr;
    }
    for (int i = 0; i < graph->n_nodes + graph->n_leafs; ++i) {
        const ggml_tensor * t = i < graph->n_nodes ? graph->nodes[i] : graph->leafs[i - graph->n_nodes];
        if (tensor_storage_root(t) == gdn && (t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            tensor_storage_offset(t) + ggml_nbytes(t) > attention_bytes) {
            return nullptr;
        }
        if (!op_is_compute(const_cast<ggml_tensor *>(t))) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * input = t->src[j];
            if (input && tensor_storage_root(input) == gdn &&
                tensor_storage_offset(input) + ggml_nbytes(input) > attention_bytes && !(t == copy && j == 0)) {
                return nullptr;
            }
        }
    }
    if (copy_index) {
        *copy_index = ci;
    }
    return copy;
}

// A null node in this plan marks an operation consumed by the fusion. Keep
// the convolution at its original position so allocator lifetimes still hold.
static std::unordered_map<int, spacemit_opnode> build_ssm_fusion_plan(const ggml_cgraph * graph) {
    std::unordered_map<int, spacemit_opnode> plan;
    for (int ci = 0; ci < graph->n_nodes; ++ci) {
        ggml_tensor * cat = graph->nodes[ci];
        if (cat->op != GGML_OP_CONCAT || !op_is_compute(cat)) {
            continue;
        }
        ggml_tensor * ssm = nullptr;
        int si = -1;
        int64_t col0 = 0;
        int cache_copy_idx = -1;
        if (!ssm_conv_concat_fusable(graph, ci, true, &ssm, &si, &col0, &cache_copy_idx)) {
            continue;
        }
        if (cache_copy_idx >= 0) {
            plan.try_emplace(ci);
            plan.try_emplace(cache_copy_idx);
            plan.try_emplace(si, ssm, std::vector<ggml_tensor *>{}, SPACEMIT_OP_SSM_CONV_PERSISTENT,
                             std::vector<ggml_tensor *>{graph->nodes[cache_copy_idx]});
            continue;
        }

        auto & node = plan.try_emplace(ci, cat, std::vector<ggml_tensor *>{}, SPACEMIT_OP_CONCAT_STATE).first->second;
        node.kernel_params[0] = (int32_t) col0;
        plan.try_emplace(si, ssm, std::vector<ggml_tensor *>{}, SPACEMIT_OP_SSM_CONV_CONCAT);
    }
    return plan;
}

// A null node marks the skipped im2col; the product keeps its position.
static void add_conv2d_fusion_plan(const ggml_cgraph * graph, std::unordered_map<int, spacemit_opnode> & plan) {
    for (int ci = 0; ci < graph->n_nodes; ++ci) {
        if (graph->nodes[ci]->op != GGML_OP_IM2COL || !op_is_compute(graph->nodes[ci])) {
            continue;
        }
        int           mi = -1;
        ggml_tensor * mm = conv2d_im2col_product(graph, ci, &mi);
        if (mm && op_is_compute(mm) && ggml_get_op_params_i32(mm, MUL_MAT_PARAM_IM2COL_INPUT_KEPT) == 1) {
            plan.try_emplace(ci);
            plan.try_emplace(mi, mm, std::vector<ggml_tensor *>{}, SPACEMIT_OP_MUL_MAT_IM2COL);
        }
    }
}

// Opt-in experiment: the sibling FFN projections (gate/up) of a split SwiGLU share one activation,
// so cast it once and drive both GEMMs from that pack. Delay the first projection until the second
// one's position: both outputs are live there, and a future output write is never pulled earlier
// than the allocator's original node order.

// Pure predicate over an already-built graph: i0/i1 are the two projections, i2 the split SwiGLU.
static bool ffn_projections_fusable(const ggml_cgraph * graph, int i0, int i1, int i2) {
    const ggml_tensor * first  = graph->nodes[i0];
    const ggml_tensor * second = graph->nodes[i1];
    const ggml_tensor * glu    = graph->nodes[i2];
    if (!ggml_spacemit_ffn_f16_eligible(first, second) ||
        glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0 ||
        !((glu->src[0] == first && glu->src[1] == second) ||
          (glu->src[0] == second && glu->src[1] == first))) {
        return false;
    }
    // Reject exposed intermediates, views and every consumer except the split SwiGLU.
    for (int j = 0; j < graph->n_nodes; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        if (t->view_src == first || t->view_src == second) {
            return false;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if ((t->src[k] == first || t->src[k] == second) && t != glu) {
                return false;
            }
        }
    }
    return true;
}

// The weighted RMS and sigmoid branches meet at the final MUL.
static int gated_rms_end(const ggml_cgraph * graph, int scale_idx, int & gate_idx) {
    const ggml_tensor * scale = graph->nodes[scale_idx];
    if (scale->ne[0] != 128 || !ggml_node_has_n_uses(graph, scale_idx, 1)) {
        return -1;
    }
    gate_idx = next_compute_index(graph, scale_idx);
    if (gate_idx < 0) {
        return -1;
    }
    const ggml_tensor * gate = graph->nodes[gate_idx];
    if (gate->op != GGML_OP_UNARY || ggml_get_unary_op(gate) != GGML_UNARY_OP_SIGMOID ||
        !ggml_node_has_n_uses(graph, gate_idx, 1)) {
        return -1;
    }
    const int end = next_compute_index(graph, gate_idx);
    if (end < 0) {
        return -1;
    }
    const ggml_tensor * dst = graph->nodes[end];
    const ggml_tensor * z   = gate->src[0];
    if (dst->op != GGML_OP_MUL || dst->src[0] != scale || dst->src[1] != gate ||
        !z || z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) ||
        gate->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(scale, dst) || !ggml_are_same_shape(z, dst) || !ggml_are_same_shape(gate, dst)) {
        return -1;
    }
    return end;
}

// Eight adjacent stream views, folded in the original left-to-right order.
static int add_streams_end(const ggml_cgraph * graph, int start) {
    const auto * first = graph->nodes[start];
    const auto * x = first->src[0];
    if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || !ggml_is_matrix(x) || !x->view_src ||
        x->nb[0] != sizeof(float) || x->nb[1] != 8 * x->nb[0] * x->ne[0] ||
        x->view_offs != 0 || !x->data || x->data != x->view_src->data ||
        (size_t) x->ne[1] > ggml_nbytes(x->view_src) / x->nb[1]) {
        return -1;
    }
    const ggml_tensor * prev = x;
    int i = start;
    for (int j = 1; j < 8; ++j) {
        if (i < 0) {
            return -1;
        }
        const auto * add = graph->nodes[i];
        const auto * v = add->src[1];
        if (add->op != GGML_OP_ADD || add->type != x->type || add->src[0] != prev ||
            !ggml_are_same_shape(x, add) || !ggml_is_contiguous(add) ||
            !v || v->view_src != x->view_src || v->type != x->type || !ggml_are_same_shape(x, v) ||
            v->nb[0] != x->nb[0] || v->nb[1] != x->nb[1] ||
            v->view_offs != x->view_offs + j * x->ne[0] * sizeof(float) ||
            v->data != (const char *) x->data + v->view_offs || tensor_data_overlaps(add, x->view_src)) {
            return -1;
        }
        if (j < 7) {
            if (!ggml_node_has_n_uses(graph, i, 1)) {
                return -1;
            }
            prev = add;
            i = next_compute_index(graph, i);
        }
    }
    return i;
}

// SET_ROWS sees [heads * depth, slots], while attention sees a permuted
// [depth, slots, heads] view. Require the same origin and both exact strides.
static bool fa_store_matches(const ggml_tensor * store, const ggml_tensor * view, int64_t tokens) {
    const ggml_tensor * rows = store->src[0];
    const ggml_tensor * idx  = store->src[1];
    return store->type == GGML_TYPE_F16 && ggml_is_matrix(store) && ggml_is_contiguous(store) &&
           rows->type == GGML_TYPE_F32 && ggml_is_matrix(rows) && rows->nb[0] == sizeof(float) &&
           rows->ne[0] == store->ne[0] && rows->ne[1] == tokens && idx->type == GGML_TYPE_I64 &&
           ggml_is_vector(idx) && ggml_is_contiguous(idx) && idx->ne[0] == tokens &&
           view->data == store->data && view->ne[0] * view->ne[2] == store->ne[0] &&
           view->ne[1] <= store->ne[1] && view->ne[1] >= tokens && view->nb[1] == store->nb[1] &&
           view->nb[2] == view->ne[0] * sizeof(ggml_fp16_t);
}

static bool fa_stores_fusable(const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * fa) {
    if (!ggml_spacemit_fa_prepack_supported(fa) || !fa_store_matches(k, fa->src[1], fa->src[0]->ne[1]) ||
        !fa_store_matches(v, fa->src[2], fa->src[0]->ne[1]) || tensor_data_overlaps(k, v)) {
        return false;
    }
    // The two updates will execute in parallel. Neither may clobber the
    // other's source or the indices being checked by the other workers.
    for (const auto * dst : { k, v }) {
        for (const auto * src : { k->src[0], k->src[1], v->src[0], v->src[1] }) {
            if (tensor_data_overlaps(dst, src)) {
                return false;
            }
        }
    }
    return true;
}

// Only fold the immediately preceding producer: the allocator may recycle
// its inputs as soon as the next compute node starts.
static bool fa_k_producer(const spacemit_opnode & prev, const ggml_tensor * k, const ggml_tensor * v,
                          const ggml_tensor * view) {
    if (prev.opcode != SPACEMIT_OP_RMS_NORM_MUL_ROPE) {
        return false;
    }
    const ggml_tensor * rot = prev.dst();
    if (k->src[0]->view_src != rot || k->src[0]->data != rot->data || !ggml_is_contiguous(k->src[0]) ||
        rot->ne[0] != view->ne[0] || rot->ne[1] != view->ne[2] || rot->ne[2] != k->src[0]->ne[1] ||
        rot->ne[3] != 1 || tensor_data_overlaps(rot, v->src[0]) ||
        tensor_data_overlaps(rot, k->src[1]) || tensor_data_overlaps(rot, v->src[1])) {
        return false;
    }
    for (const auto * src : prev.get_inputs()) {
        if (tensor_data_overlaps(k, src) || tensor_data_overlaps(v, src)) {
            return false;
        }
    }
    return true;
}

static bool try_fuse_node(const ggml_cgraph * graph, int & i, std::vector<spacemit_opnode> & nodes) {
    ggml_tensor * n = graph->nodes[i];

    // Find the next compute node, skipping empty (NONE) nodes. test-backend-ops
    // inserts NONE sentinels between ops for out-of-bounds detection, which must
    // not break fusion adjacency. Production graphs have no such sentinels.
    int next_idx = -1;
    for (int j = i + 1; j < graph->n_nodes; ++j) {
        if (op_is_compute(graph->nodes[j])) {
            next_idx = j;
            break;
        }
    }
    ggml_tensor * next_node = (next_idx >= 0) ? graph->nodes[next_idx] : nullptr;

    // Eval callbacks use uid-zero graph slices and may inspect an unmarked tail.
    if (n->op == GGML_OP_GATED_DELTA_NET && graph->uid != 0 && ggml_get_op_params_i32(n, GDN_PARAM_CACHE_ONLY) == 1) {
        int copy_index = -1;
        if (ggml_tensor * copy = gdn_cache_store_match(graph, i, &copy_index)) {
            nodes.emplace_back(n, std::vector<ggml_tensor *>{}, SPACEMIT_OP_GDN_STATE_STORE,
                               std::vector<ggml_tensor *>{copy});
            i = copy_index;
            return true;
        }
    }

    if (n->op == GGML_OP_ADD) {
        const int end = add_streams_end(graph, i);
        if (end >= 0) {
            nodes.emplace_back(n, std::vector<ggml_tensor *>{graph->nodes[end]}, SPACEMIT_OP_ADD_STREAMS);
            i = end;
            return true;
        }
    }

    if (n->op == GGML_OP_DSV4_HC_POST && n->ne[2] >= 8 && next_node &&
        next_node->op == GGML_OP_RMS_NORM && next_node->src[0] == n) {
        const int end = next_compute_index(graph, next_idx);
        const int idxs[] = { next_idx, end };
        const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (end >= 0 && ggml_can_fuse_ext(graph, idxs, ops, 2)) {
            ggml_tensor * mul = graph->nodes[end];
            const ggml_tensor * w = mul->src[0] == next_node ? mul->src[1] : mul->src[0];
            if (rms_norm_mul_fusable(next_node, mul) && ggml_is_contiguous(mul) &&
                ggml_is_contiguous(w) && ggml_is_matrix(w) && w->ne[1] == n->ne[1]) {
                nodes.emplace_back(n, std::vector<ggml_tensor *>{next_node, mul}, SPACEMIT_OP_HC_POST_RMS,
                                   std::vector<ggml_tensor *>{mul});
                i = end;
                return true;
            }
        }
    }

    if (n->op == GGML_OP_SET_ROWS && next_node && next_node->op == GGML_OP_SET_ROWS) {
        const int end = next_compute_index(graph, next_idx);
        if (end >= 0 && graph->nodes[end]->op == GGML_OP_FLASH_ATTN_EXT &&
            fa_stores_fusable(n, next_node, graph->nodes[end])) {
            // Keep FA as the primary node so its normal workspace sizing applies.
            ggml_tensor * fa = graph->nodes[end];
            spacemit_opnode attention(fa, {n, next_node}, SPACEMIT_OP_SET_ROWS_FA, {n, next_node});
            if (!nodes.empty() && fa_k_producer(nodes.back(), n, next_node, fa->src[1])) {
                const auto & prev = nodes.back();
                attention.add_fused(prev.node);
                attention.add_fused(prev.fused[0]);
                attention.add_fused(prev.fused[1], true);
                nodes.pop_back();
            }
            nodes.push_back(std::move(attention));
            i = end;
            return true;
        }
    }

    // Pattern 1: RMS_NORM + MUL, optionally followed by RoPE.
    if (n->op == GGML_OP_RMS_NORM && next_node && next_node->op == GGML_OP_MUL) {
        const int          idxs[2] = { i, next_idx };
        const enum ggml_op ops[2]  = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse_ext(graph, idxs, ops, 2) && rms_norm_mul_fusable(n, next_node)) {
            const int rot_idx = next_compute_index(graph, next_idx);
            const int chain[] = { i, next_idx, rot_idx };
            const ggml_op pattern[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
            if (rot_idx >= 0 && global_spine_env_info.use_ime2 && global_spine_env_info.vlen == 128 &&
                ggml_can_fuse_ext(graph, chain, pattern, 3)) {
                ggml_tensor * rot = graph->nodes[rot_idx];
                const ggml_tensor * x = n->src[0];
                const ggml_tensor * w = next_node->src[0] == n ? next_node->src[1] : next_node->src[0];
                // The allocator may reuse the input for the final result. Only exact
                // row-for-row reuse is safe when skipping both intermediate stores.
                if (rot->src[0] == next_node && rot->type == GGML_TYPE_F32 && !rot->view_src &&
                    (rot->ne[0] == 128 || rot->ne[0] == 256) && rot->ne[2] > 1 &&
                    ggml_is_vector(w) && ggml_is_contiguous(rot) && !tensor_data_overlaps(rot, w) &&
                    (!tensor_data_overlaps(rot, x) || (rot->data == x->data && ggml_is_contiguous(x)))) {
                    nodes.emplace_back(n, std::vector<ggml_tensor *>{next_node, rot}, SPACEMIT_OP_RMS_NORM_MUL_ROPE);
                    i = rot_idx;
                    return true;
                }
            }
            spacemit_opnode node(n, {next_node}, SPACEMIT_OP_RMS_NORM_MUL);
            int gate_idx;
            const int end = gated_rms_end(graph, next_idx, gate_idx);
            if (end >= 0) {
                const ggml_tensor * x = n->src[0];
                const ggml_tensor * w = next_node->src[0] == n ? next_node->src[1] : next_node->src[0];
                ggml_tensor * gate = graph->nodes[gate_idx];
                ggml_tensor * dst  = graph->nodes[end];
                if (ggml_is_vector(w) && ggml_is_contiguous(x) &&
                    !tensor_data_overlaps(dst, w) && !tensor_data_overlaps(dst, gate->src[0]) &&
                    (x->data == dst->data || !tensor_data_overlaps(dst, x))) {
                    node.opcode = SPACEMIT_OP_GATED_RMS;
                    node.add_fused(gate);
                    node.add_fused(dst);
                    next_idx = end;
                }
            }
            nodes.push_back(std::move(node));
            i = next_idx;
            return true;
        }
    }

    // Pattern 3: adjacent parallel FFN projections, then split SwiGLU. There is no intervening
    // compute node, so replacing the pair keeps execution at the second projection's position.
    // The first output has no reader until SwiGLU, which stays unchanged and separate.
    if (n->op == GGML_OP_MUL_MAT && next_idx >= 0) {
        int glu_idx = -1;
        for (int j = next_idx + 1; j < graph->n_nodes; ++j) {
            if (op_is_compute(graph->nodes[j])) {
                glu_idx = j;
                break;
            }
        }
        if (getenv("GGML_SPACEMIT_FFN_TRACE") != nullptr) {
            GGML_LOG_INFO("ffn_trace: i=%d op=%s next=%s glu=%s\n", i, ggml_op_name(n->op),
                          ggml_op_name(next_node->op),
                          glu_idx >= 0 ? ggml_op_name(graph->nodes[glu_idx]->op) : "none");
        }
        if (glu_idx >= 0 && ffn_projections_fusable(graph, i, next_idx, glu_idx)) {
            spacemit_opnode node(graph->nodes[next_idx], {}, SPACEMIT_OP_MUL_MAT_FFN);
            node.add_fused(n, true);
            nodes.push_back(std::move(node));
            i = next_idx;  // skip past the first projection; SwiGLU is still emitted normally
            return true;
        }
    }

    return false;
}

//** buffer interface
//
// Reuses spine_mem_pool_alloc/free for allocation and repack for init_tensor/set_tensor.
// Pattern adapted from ggml-cpu/spacemit/ime.cpp buffer management.

using ggml::spacemit::buffer_context;

static void ggml_backend_spacemit_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);

    auto * ctx = static_cast<buffer_context *>(buffer->context);
    spine_mem_pool_free(ctx->base);
    delete ctx;
}

static void * ggml_backend_spacemit_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);

    void * base = static_cast<buffer_context *>(buffer->context)->base;
    GGML_ASSERT(base != nullptr);
    return base;
}

static enum ggml_status ggml_backend_spacemit_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                                                   ggml_tensor *         tensor) {
    tensor->extra =
        (void *) const_cast<ggml::spacemit::tensor_traits_base *>(ggml_spacemit_get_optimal_repack_type(tensor));

#if defined(RISCV64_SPACEMIT_IME2) && !defined(GGML_BACKEND_CACHE_LAYOUT_VERSION)
    if (global_spine_env_info.use_ime2 && !tensor->view_src && !tensor->extra && tensor->op == GGML_OP_NONE &&
        tensor->type == GGML_TYPE_F16 && ggml_is_matrix(tensor) && ggml_is_contiguous(tensor) &&
        tensor->ne[0] % 128 == 0 && tensor->ne[1] % 64 == 0 && buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
        auto * ctx = static_cast<buffer_context *>(buffer->context);
        ctx->layouts.emplace(tensor, ggml::spacemit::kv_layout{ tensor });
    }
#endif
    GGML_UNUSED(buffer);

    return GGML_STATUS_SUCCESS;
}

#if defined(RISCV64_SPACEMIT_IME2)
ggml::spacemit::kv_layout * ggml::spacemit::kv_lookup(const ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }
    const auto * root = tensor->view_src ? tensor->view_src : tensor;
    if (root->type != GGML_TYPE_F16 || !root->buffer || root->buffer->usage != GGML_BACKEND_BUFFER_USAGE_ANY ||
        root->buffer->iface.get_base != ggml_backend_spacemit_buffer_get_base) {
        return nullptr;
    }
    auto & layouts = static_cast<buffer_context *>(root->buffer->context)->layouts;
    auto it = layouts.find(root);
    return it == layouts.end() ? nullptr : &it->second;
}

static size_t spacemit_view_byte_offset(const ggml_tensor * tensor) {
    size_t total = 0;
    for (const ggml_tensor * t = tensor; t && t->view_src; t = t->view_src) {
        GGML_ASSERT(t->view_offs <= SIZE_MAX - total);
        total += t->view_offs;
    }
    return total;
}
#endif

static void ggml_backend_spacemit_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                                                         ggml_tensor *         tensor,
                                                         uint8_t               value,
                                                         size_t                offset,
                                                         size_t                size) {
    GGML_ASSERT(tensor);
    const size_t logical_size = ggml_nbytes(tensor);
    GGML_ASSERT(offset <= logical_size && size <= logical_size - offset);
#if defined(RISCV64_SPACEMIT_IME2)
    if (ggml::spacemit::kv_transfer(tensor, offset, size, nullptr, nullptr, value)) {
        return;
    }
    if (const auto * root = ggml_spacemit_q6_compact_root(tensor)) {
        ggml::cpu::riscv64_spacemit::q6_compact_slice(root, tensor->view_offs + offset, size, nullptr, nullptr, value);
        return;
    }
    if (const auto * root = ggml_spacemit_q8_0_ime2_root(tensor)) {
        const size_t view_offs = spacemit_view_byte_offset(tensor);
        GGML_ASSERT(offset <= SIZE_MAX - view_offs);
        ggml::cpu::riscv64_spacemit::q8_0_32_slice(root, view_offs + offset, size, nullptr, nullptr, value);
        return;
    }
#endif
    memset((char *) tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_spacemit_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);

    auto * ctx = static_cast<buffer_context *>(buffer->context);
    memset(ctx->base, value, buffer->size);
    for (auto & entry : ctx->layouts) {
        entry.second.packed_rows = 0;
        entry.second.allow_store = false;
        entry.second.format = ggml::spacemit::kv_format::dense;
    }
}

static void ggml_backend_spacemit_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                      ggml_tensor *         tensor,
                                                      const void *          data,
                                                      size_t                offset,
                                                      size_t                size) {
    const size_t logical_size = ggml_nbytes(tensor);
    GGML_ASSERT(offset <= logical_size && size <= logical_size - offset);
#if defined(RISCV64_SPACEMIT_IME2)
    if (ggml::spacemit::kv_transfer(tensor, offset, size, nullptr, data, 0)) {
        return;
    }
    if (const auto * root = ggml_spacemit_q6_compact_root(tensor)) {
        if (tensor != root || offset != 0 || size != logical_size) {
            ggml::cpu::riscv64_spacemit::q6_compact_slice(root, tensor->view_offs + offset, size, nullptr, data, 0);
            return;
        }
    }
    if (const auto * root = ggml_spacemit_q8_0_ime2_root(tensor)) {
        if (tensor != root || offset != 0 || size != logical_size) {
            const size_t view_offs = spacemit_view_byte_offset(tensor);
            GGML_ASSERT(offset <= SIZE_MAX - view_offs);
            ggml::cpu::riscv64_spacemit::q8_0_32_slice(root, view_offs + offset, size, nullptr, data, 0);
            return;
        }
    }
#endif

    if (!tensor->extra && (tensor->type == GGML_TYPE_BF16 || tensor->type == GGML_TYPE_F32) &&
        ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        tensor->extra =
            (void *) const_cast<ggml::spacemit::tensor_traits_base *>(ggml_spacemit_get_optimal_repack_type(tensor));
    }

    if (tensor->extra) {
        GGML_ASSERT(offset == 0);
        GGML_ASSERT(size == ggml_nbytes(tensor));
        auto ok = ggml_riscv64_spacemit_repack_tensor(tensor, data, size);
        GGML_ASSERT(ok == 0);
    } else {
        memcpy((char *) tensor->data + offset, data, size);
    }

    GGML_UNUSED(buffer);
}

static void ggml_backend_spacemit_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                     const ggml_tensor *   tensor,
                                                     void *                data,
                                                     size_t                offset,
                                                     size_t                size) {
    const size_t logical_size = ggml_nbytes(tensor);
    GGML_ASSERT(offset <= logical_size && size <= logical_size - offset);
#if defined(RISCV64_SPACEMIT_IME2)
    if (ggml::spacemit::kv_transfer(tensor, offset, size, data, nullptr, 0)) {
        return;
    }
    if (const auto * root = ggml_spacemit_q6_compact_root(tensor)) {
        if (tensor != root || offset != 0 || size != logical_size) {
            ggml::cpu::riscv64_spacemit::q6_compact_slice(root, tensor->view_offs + offset, size, data, nullptr, 0);
            return;
        }
    }
    if (const auto * root = ggml_spacemit_q8_0_ime2_root(tensor)) {
        if (tensor != root || offset != 0 || size != logical_size) {
            const size_t view_offs = spacemit_view_byte_offset(tensor);
            GGML_ASSERT(offset <= SIZE_MAX - view_offs);
            ggml::cpu::riscv64_spacemit::q8_0_32_slice(root, view_offs + offset, size, data, nullptr, 0);
            return;
        }
    }
#endif
    // A view carries a logical F32 byte offset. Read that range after
    // unpacking the parent when the scheduler copies the view to the CPU.
    if (tensor->view_src && tensor->view_src->extra && ggml_spacemit_is_f32_as_q8_0(tensor->view_src)) {
        GGML_ASSERT(tensor->view_offs <= ggml_nbytes(tensor->view_src));
        ggml_backend_spacemit_buffer_get_tensor(buffer, tensor->view_src, data, tensor->view_offs + offset, size);
        return;
    }
    if (tensor->extra) {
        if (offset == 0 && size == logical_size) {
            ggml_riscv64_spacemit_unpack_tensor(tensor, data, size);
        } else {
            std::vector<uint8_t> logical_data(logical_size);
            ggml_riscv64_spacemit_unpack_tensor(tensor, logical_data.data(), logical_size);
            memcpy(data, logical_data.data() + offset, size);
        }
    } else {
        memcpy(data, (const char *) tensor->data + offset, size);
    }
    GGML_UNUSED(buffer);
}

static const ggml_backend_buffer_i ggml_backend_spacemit_buffer_i = {
    /* .free_buffer     = */ ggml_backend_spacemit_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_spacemit_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_spacemit_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_spacemit_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_spacemit_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_spacemit_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_spacemit_buffer_clear,
    /* .reset           = */ nullptr,
};

//** buffer type interface

static const char * ggml_backend_spacemit_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "SPACEMIT";
    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_spacemit_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                                                              size_t size) {
    void * base = spine_mem_pool_alloc(size, 64);
    if (base == nullptr) {
        return nullptr;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_spacemit_buffer_i, new buffer_context{ base, {} }, size);
}

static size_t ggml_backend_spacemit_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 64;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_spacemit_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return SIZE_MAX;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_spacemit_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_spacemit_nbytes(buft, tensor);
}

static bool ggml_backend_spacemit_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;
    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_spacemit_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_spacemit_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_spacemit_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr, // default: alloc_buffer + linear allocator
    /* .get_alignment    = */ ggml_backend_spacemit_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_spacemit_buffer_type_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_spacemit_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr, // default: per-tensor get_alloc_size
    /* .is_host          = */ ggml_backend_spacemit_buffer_type_is_host,
};

static ggml_backend_buffer_type_t ggml_backend_spacemit_buffer_type(ggml_backend_dev_t dev) {
    static struct ggml_backend_buffer_type buft_s = {
        /* .iface   = */ ggml_backend_spacemit_buffer_type_interface,
        /* .device  = */ nullptr,
        /* .context = */ nullptr,
    };
    if (buft_s.device == nullptr) {
        buft_s.device = dev;
    }
    return &buft_s;
}

static bool ggml_backend_buffer_is_spacemit(const struct ggml_backend_buffer * b) {
    return b && b->buft->iface.get_name == ggml_backend_spacemit_buffer_type_get_name;
}

//** backend interface

spacemit_session::~spacemit_session() {
    free(workspace);
}

static const char * ggml_backend_spacemit_name(ggml_backend_t backend) {
    auto sess = static_cast<spacemit_session *>(backend->context);
    return sess->c_name();
}

static void ggml_backend_spacemit_free(ggml_backend_t backend) {
    // The device registry owns the shared session.
    delete backend;
}

static ggml_status ggml_backend_spacemit_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto sess = static_cast<spacemit_session *>(backend->context);
    // Serialize hardware use across backend handles. The Stream itself remains
    // graph-scoped so idle contexts do not retain CC hardware resources.
    std::lock_guard<std::mutex> stream_lock(sess->stream_mutex);

    GGML_LOG_DEBUG("ggml-spacemit: %s graph-compute n_nodes %d\n", sess->c_name(), graph->n_nodes);

    // Build (or reuse) the opnode list for this graph. The graph uid identifies a
    // stable shape-class, so the list is only rebuilt when the topology changes.
    // try_fuse_node folds matching patterns into fused opnodes and consumes their
    // nodes; non-matching nodes are appended as single ops.
    spacemit_session::graph_cache_entry * cached = nullptr;
    if (graph->uid != 0) {
        for (auto & entry : sess->cached_graphs) {
            if (entry.uid == graph->uid) {
                cached = &entry;
                break;
            }
        }
    }
    const int n_threads = sess->num_cores > 0 ? sess->num_cores : 1;
    size_t workspace_size = 0;
    if (cached == nullptr) {
        if (graph->uid != 0) {
            cached = &sess->cached_graphs[sess->next_graph_cache];
            sess->next_graph_cache = (sess->next_graph_cache + 1) % sess->cached_graphs.size();
        } else {
            cached = &sess->uncached_graph;
        }
        // Scheduler split UIDs are unique; never inspect tensors in an unmatched entry.
        cached->uid = 0;
        cached->nodes.clear();
        cached->nodes.reserve(graph->n_nodes);
        auto ssm_plan = build_ssm_fusion_plan(graph);
        add_conv2d_fusion_plan(graph, ssm_plan);
        for (int i = 0; i < graph->n_nodes; ++i) {
            ggml_tensor * n = graph->nodes[i];
            if (!op_is_compute(n)) {
                continue;
            }
            const auto ssm = ssm_plan.find(i);
            if (ssm != ssm_plan.end()) {
                if (ssm->second.node) {
                    cached->nodes.push_back(std::move(ssm->second));
                }
                continue;
            }
            if (try_fuse_node(graph, i, cached->nodes)) {
                continue;
            }
            cached->nodes.emplace_back(n);
        }

        int n_fused = 0;
        for (const auto & node : cached->nodes) {
            if (!node.fused.empty() || node.opcode != SPACEMIT_OP_INVALID) {
                n_fused++;
            }
        }
        GGML_LOG_DEBUG("ggml-spacemit: %s graph %llu: %zu opnodes, %d fused\n", sess->c_name(),
                       (unsigned long long) graph->uid, cached->nodes.size(), n_fused);

#if defined(RISCV64_SPACEMIT_IME2)
        cached->kv.build(graph);
#endif
        for (auto & node : cached->nodes) {
            size_t node_workspace_size = 0;
            if (ggml_spacemit_get_work_size(n_threads, node.node, &node_workspace_size)) {
                workspace_size = std::max(workspace_size, node_workspace_size);
            }
            // Fused ops may need additional scratch; ask the same traits that will compute it.
            node.traits = ggml_spacemit_get_tensor_traits(node.node);
            if (node.traits) {
                workspace_size = std::max(workspace_size, node.traits->fused_workspace_bytes(node));
            }
        }
    }
    const size_t shared_mem_size = spert::backend_info().shared_mem_size;
#if defined(RISCV64_SPACEMIT_IME2)
    const size_t kv_scratch = cached->kv.prepare();
    if (kv_scratch > shared_mem_size) {
        workspace_size = std::max(workspace_size, kv_scratch * n_threads);
    }
#endif
    if (sess->workspace_size < workspace_size) {
        void * new_workspace = realloc(sess->workspace, workspace_size);
        if (new_workspace == nullptr) {
            GGML_LOG_ERROR("ggml-spacemit: failed to allocate work buffer (%zu bytes)\n", workspace_size);
            return GGML_STATUS_ALLOC_FAILED;
        }
        sess->workspace      = new_workspace;
        sess->workspace_size = workspace_size;
    }
    cached->uid = graph->uid;
    const auto & opnodes = cached->nodes;

    auto * workspace = static_cast<uint8_t *>(sess->workspace);

    spert::StreamConfig stream_cfg;
    stream_cfg.n_cores = (uint32_t) sess->num_cores;
    {
        const auto & pool = global_spine_env_info.perfer_core_ids;
        stream_cfg.core_ids.assign(pool.begin(),
                                   pool.begin() + std::min<size_t>(pool.size(), stream_cfg.n_cores));
    }
    spert::Stream stream(stream_cfg);
    if (!stream.valid()) {
        GGML_LOG_ERROR("ggml-spacemit: failed to create spert stream\n");
        return GGML_STATUS_FAILED;
    }

    auto * contexts = sess->contexts.data();
    auto fut = stream.launch(
        spert::Grid{(uint32_t)n_threads},
        [&opnodes, cached, workspace_size = sess->workspace_size, workspace, contexts, shared_mem_size](spert::Context * runtime) {
            // Match the old ggml-cpu/spacemit path: use the complete
            // worker-local TCM buffer directly.  alloc_shared() is a
            // dynamic sub-allocation API and is not equivalent here; it
            // adds allocator bookkeeping and can select a different shared
            // pool block layout than the original RVV kernels expect.
            auto shared = shared_mem_size > 0 ? runtime->shared_buffer() : spert::SharedBufferView{};
            if (shared_mem_size > 0 && (!shared || shared.size < shared_mem_size)) {
                throw std::runtime_error("ggml-spacemit: worker shared buffer unavailable");
            }

            const uint32_t ith = runtime->program_id(0);
            auto & ctx = contexts[ith];
            ctx.reset(*runtime, ith, runtime->grid_dim(0), workspace, workspace_size, shared);

#if defined(RISCV64_SPACEMIT_IME2)
            cached->kv.run(ctx);
#endif
            for (const auto & node : opnodes) {
                ggml_tensor * op = node.node;

                ggml_profile_log_spacemit_op_begin(op, (int) ith, (int) runtime->grid_dim(0));

                if (!ggml_spacemit_compute_opnode(ctx, node)) {
                    throw std::runtime_error(std::string("ggml-spacemit: failed to dispatch op ") +
                                             ggml_op_desc(op) + " (" + ggml_type_name(op->type) + ")");
                }
                ggml_profile_log_spacemit_op_end(op, (int) ith, (int) runtime->grid_dim(0));

                // Every core must finish the current node before any core starts
                // the next one. A bounded pointer look-ahead is not sufficient:
                // dependencies can be farther away or hidden behind aliases/views.
                ctx.sync();
            }

            // Flush each worker before returning to the runtime pool.
            ggml_profile_flush_tls();
            ctx.clear();
        }
    );

    const spert::Status status = fut.sync();

    if (status != spert::Status::Ok) {
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_spacemit_synchronize(ggml_backend_t backend) {
    // graph_compute waits on its launch future before returning, so there is
    // no outstanding asynchronous work to synchronize here.
    GGML_UNUSED(backend);
}

// Pattern 2 (CONCAT + SSM_CONV) makes the ssm_conv read the concat inputs, so they must stay allocated until
// the ssm_conv has run. The fusion is only taken for ssm_convs marked here, i.e. graphs allocated by the scheduler.
static void ggml_backend_spacemit_graph_optimize(ggml_backend_t backend, ggml_cgraph * graph,
                                                 ggml_backend_graph_optimize_params * params) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (graph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) {
            ggml_set_op_params_i32(graph->nodes[i], GDN_PARAM_CACHE_ONLY, 0);
        }
        if (graph->nodes[i]->op == GGML_OP_SSM_CONV) {
            ggml_set_op_params_i32(graph->nodes[i], SSM_CONV_PARAM_INPUTS_KEPT, 0);
        }
        if (graph->nodes[i]->op == GGML_OP_MUL_MAT) {
            ggml_set_op_params_i32(graph->nodes[i], MUL_MAT_PARAM_IM2COL_INPUT_KEPT, 0);
        }
    }
    if (params == nullptr || params->add_alloc_dep == nullptr || params->is_split_export == nullptr) {
        return;
    }
    // A terminal output view can live outside this split without a compute edge
    // for the scheduler to report as an export. The hash set spans the full graph.
    std::unordered_set<const ggml_tensor *> output_roots;
    const auto & tensors = graph->visited_hash_set;
    for (size_t i = 0; i < tensors.size; ++i) {
        if (ggml_bitset_get(tensors.used, i) && (tensors.keys[i]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            output_roots.insert(tensor_storage_root(tensors.keys[i]));
        }
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * c = graph->nodes[i];
        if (c->op == GGML_OP_GATED_DELTA_NET && tensors.size && output_roots.count(c) == 0 &&
            !params->is_split_export(params->exports, c) && gdn_cache_store_match(graph, i)) {
            ggml_set_op_params_i32(c, GDN_PARAM_CACHE_ONLY, 1);
        }
        int mm_idx = -1;
        if (c->op == GGML_OP_IM2COL && tensors.size && output_roots.count(c) == 0 &&
            !params->is_split_export(params->exports, c)) {
            if (ggml_tensor * mm = conv2d_im2col_product(graph, i, &mm_idx)) {
                if (im2col_only_consumed_by_product(graph, c, mm)) {
                    params->add_alloc_dep(params->user_data, c->src[1], mm);
                    ggml_set_op_params_i32(mm, MUL_MAT_PARAM_IM2COL_INPUT_KEPT, 1);
                }
            }
        }
        ggml_tensor * ssm     = nullptr;
        int           ssm_idx = -1;
        int64_t       col0    = 0;
        int           cache_copy_idx = -1;
        if (c->op == GGML_OP_CONCAT && !params->is_split_export(params->exports, c) &&
                ssm_conv_concat_fusable(graph, i, false, &ssm, &ssm_idx, &col0, &cache_copy_idx)) {
            params->add_alloc_dep(params->user_data, c->src[0], ssm);
            params->add_alloc_dep(params->user_data, c->src[1], ssm);
            ggml_set_op_params_i32(ssm, SSM_CONV_PARAM_INPUTS_KEPT, 1);
        }
    }

    GGML_UNUSED(backend);
}

static struct ggml_backend_i spacemit_backend_i = {
    /* .get_name                = */ ggml_backend_spacemit_name,
    /* .free                    = */ ggml_backend_spacemit_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_spacemit_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_spacemit_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ ggml_backend_spacemit_graph_optimize,
};

static ggml_guid_t ggml_backend_spacemit_guid() {
    static ggml_guid guid = { 0x8b, 0x68, 0xed, 0xbf, 0xef, 0x23, 0x2e, 0x4a,
                              0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22 };
    return &guid;
}

bool ggml_backend_is_spacemit(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_spacemit_name;
}

//** device interface

static ggml_backend_t ggml_backend_spacemit_device_init(ggml_backend_dev_t dev, const char * params) {
    auto sess = static_cast<spacemit_session *>(dev->context);

    return new ggml_backend{
        /* .guid      = */ ggml_backend_spacemit_guid(),
        /* .interface = */ spacemit_backend_i,
        /* .device    = */ dev,
        /* .context   = */ sess,
    };

    GGML_UNUSED(params);
}

static const char * ggml_backend_spacemit_device_get_name(ggml_backend_dev_t dev) {
    auto sess = static_cast<spacemit_session *>(dev->context);
    return sess->c_name();
}

static const char * ggml_backend_spacemit_device_get_description(ggml_backend_dev_t dev) {
    return "Spacemit K3/X200 AI Engine";
    GGML_UNUSED(dev);
}

static void ggml_backend_spacemit_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // SPACEMIT backend shares host memory (weights are in DRAM accessible by CC cores).
    // Report available system memory so the scheduler assigns tensors to us.
    size_t vfree = 0, vtotal = 0;
    ggml_backend_dev_t cpu_dev = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    if (cpu_dev && cpu_dev->iface.get_memory) {
        cpu_dev->iface.get_memory(cpu_dev, &vfree, &vtotal);
    }
    *free  = vfree;
    *total = vtotal;
    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_spacemit_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
    GGML_UNUSED(dev);
}

static void ggml_backend_spacemit_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_spacemit_device_get_name(dev);
    props->description = ggml_backend_spacemit_device_get_description(dev);
    props->type        = ggml_backend_spacemit_device_get_type(dev);
    ggml_backend_spacemit_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        // the model is mmapped in host memory, then copied into spine pool buffers
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_buffer_type_t ggml_backend_spacemit_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_spacemit_buffer_type(dev);
}

static bool ggml_backend_spacemit_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    // all srcs and dst must be on our buffer type
    auto check_buf = [&](const ggml_tensor * t) -> bool {
        if (!t || !t->buffer) return true;  // unallocated is OK
        return ggml_backend_buffer_is_spacemit(t->buffer);
    };

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && !check_buf(op->src[i])) {
            return false;
        }
    }
    if (!check_buf(op)) {
        return false;
    }

    bool supp = false;
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            supp = true;
            break;

        case GGML_OP_ARANGE:
        case GGML_OP_SCALE:
        case GGML_OP_IM2COL:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_ROPE:
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
        case GGML_OP_GET_ROWS:
        case GGML_OP_CONCAT:
        case GGML_OP_CPY:
        case GGML_OP_SET_ROWS:
        case GGML_OP_CONT:
        case GGML_OP_REPEAT:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_L2_NORM:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_PAD:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SET:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_SSM_CONV:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_CLAMP:
            supp = ggml_spacemit_get_tensor_traits(op) != nullptr;
            break;

        default:
            break;
    }

    return supp;

    GGML_UNUSED(dev);
}

static bool ggml_backend_spacemit_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_spacemit_buffer_type_get_name;
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_spacemit_device_i = {
    /* .get_name             = */ ggml_backend_spacemit_device_get_name,
    /* .get_description      = */ ggml_backend_spacemit_device_get_description,
    /* .get_memory           = */ ggml_backend_spacemit_device_get_memory,
    /* .get_type             = */ ggml_backend_spacemit_device_get_type,
    /* .get_props            = */ ggml_backend_spacemit_device_get_props,
    /* .init_backend         = */ ggml_backend_spacemit_device_init,
    /* .get_buffer_type      = */ ggml_backend_spacemit_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_spacemit_device_supports_op,
    /* .supports_buft        = */ ggml_backend_spacemit_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//** backend registry

#define GGML_SPACEMIT_MAX_DEVICES 1

struct ggml_spacemit_registry {
    ggml_spacemit_registry(ggml_backend_reg_t reg);
    ~ggml_spacemit_registry();

    ggml_backend_device devices[GGML_SPACEMIT_MAX_DEVICES];
};

ggml_spacemit_registry::ggml_spacemit_registry(ggml_backend_reg_t reg) {
    GGML_LOG_INFO("ggml-spacemit: Spacemit backend (experimental) : allocating new registry\n");

    for (size_t i = 0; i < GGML_SPACEMIT_MAX_DEVICES; i++) {
        devices[i].iface = ggml_backend_spacemit_device_i;
        devices[i].reg   = reg;

        auto * sess = new spacemit_session();

        // populate session from spert backend_info and env
        spert::BackendInfo info = spert::backend_info();
        sess->num_cores = global_spine_env_info.num_cores;
        sess->arch_id   = static_cast<int64_t>(global_spine_env_info.perfer_core_arch_id);
        sess->vlen      = (int64_t) info.vlen;
        sess->use_ime1  = global_spine_env_info.use_ime1;
        sess->use_ime2  = global_spine_env_info.use_ime2;
        sess->contexts.resize(sess->num_cores);

        sess->name = "SPACEMIT" + std::to_string(i);

        devices[i].context = sess;
    }
}

ggml_spacemit_registry::~ggml_spacemit_registry() {
    for (size_t i = 0; i < GGML_SPACEMIT_MAX_DEVICES; i++) {
        auto sess = static_cast<spacemit_session *>(devices[i].context);
        delete sess;
    }
}

static const char * ggml_backend_spacemit_reg_get_name(ggml_backend_reg_t reg) {
    return "SPACEMIT";
    GGML_UNUSED(reg);
}

static bool ggml_spacemit_disabled(void) {
    const char * str = getenv("GGML_SPACEMIT_BACKEND");
    return str == nullptr || strcmp(str, "1") != 0;
}

static size_t ggml_backend_spacemit_reg_get_device_count(ggml_backend_reg_t reg) {
    if (ggml_spacemit_disabled()) {
        return 0;
    }
    return GGML_SPACEMIT_MAX_DEVICES;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_spacemit_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto hreg = static_cast<ggml_spacemit_registry *>(reg->context);

    if (hreg == nullptr) {
        return nullptr;
    }

    if (index >= GGML_SPACEMIT_MAX_DEVICES || !hreg->devices[index].context) {
        return nullptr;
    }

    return &hreg->devices[index];
}

#if defined(GGML_SPACEMIT_KV_LAYOUT_V1)
static const ggml_backend_cache_layout_i * ggml_backend_spacemit_get_cache_layout(ggml_backend_buffer_t buffer) {
    if (!buffer || buffer->iface.get_base != ggml_backend_spacemit_buffer_get_base ||
        buffer->usage != GGML_BACKEND_BUFFER_USAGE_ANY || !global_spine_env_info.use_ime2 || global_spine_env_info.vlen != 128) {
        return nullptr;
    }
    return &ggml::spacemit::kv_cache_layout;
}
#endif

static void * ggml_backend_spacemit_get_proc_address(ggml_backend_reg_t reg, const char * name) {
#if defined(GGML_SPACEMIT_KV_LAYOUT_V1)
    if (strcmp(name, "ggml_backend_get_cache_layout") == 0) {
        return (void *) ggml_backend_spacemit_get_cache_layout;
    }
#endif
    return NULL;
    GGML_UNUSED(reg);
    GGML_UNUSED(name);
}

static void ggml_spacemit_init(ggml_backend_reg * reg) {
    if (ggml_spacemit_disabled()) {
        return;
    }

    reg->context = new ggml_spacemit_registry(reg);
}

static const struct ggml_backend_reg_i ggml_backend_spacemit_reg_i = {
    /* .get_name         = */ ggml_backend_spacemit_reg_get_name,
    /* .get_device_count = */ ggml_backend_spacemit_reg_get_device_count,
    /* .get_device       = */ ggml_backend_spacemit_reg_get_device,
    /* .get_proc_address = */ ggml_backend_spacemit_get_proc_address,
};

ggml_backend_reg_t ggml_backend_spacemit_reg(void) {
    static bool initialized = false;

    static ggml_backend_reg reg = { /* .api_version = */ GGML_BACKEND_API_VERSION,
                                    /* .iface       = */ ggml_backend_spacemit_reg_i,
                                    /* .context     = */ NULL };

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_spacemit_init(&reg);
        }
        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_spacemit_init(void) {
    ggml_backend_reg_t reg = ggml_backend_spacemit_reg();
    if (!reg) {
        return nullptr;
    }

    if (ggml_spacemit_disabled()) {
        return nullptr;
    }

    ggml_backend_dev_t dev = ggml_backend_spacemit_reg_get_device(reg, 0);
    if (!dev) {
        return nullptr;
    }

    return ggml_backend_spacemit_device_init(dev, nullptr);
}

GGML_BACKEND_DL_IMPL(ggml_backend_spacemit_reg)
