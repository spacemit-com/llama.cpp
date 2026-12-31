#pragma once

#include "ggml.h"

#include <spert.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

struct spacemit_opnode;  // forward declaration (defined in spacemit-opnode.h)

namespace ggml::spacemit {

inline constexpr size_t cache_line_size_f32 = 64 / sizeof(float);

struct context {
    spert::Context *        runtime       = nullptr;
    uint32_t                ith           = 0;
    uint32_t                nth           = 0;
    void *                  workspace     = nullptr;
    size_t                  workspace_size = 0;
    spert::SharedBufferView shared        = {};
    const context *         workers       = nullptr;
    size_t                  tcm_limit     = 0;

    void reset(spert::Context & runtime_in, uint32_t ith_in, uint32_t nth_in,
               void * workspace_in, size_t workspace_size_in, spert::SharedBufferView shared_in, const context * workers_in) {
        runtime        = &runtime_in;
        ith            = ith_in;
        nth            = nth_in;
        workspace      = workspace_in;
        workspace_size = workspace_size_in;
        shared         = shared_in;
        workers        = workers_in;
        tcm_limit      = shared.size;
    }

    void clear() {
        runtime        = nullptr;
        ith            = 0;
        nth            = 0;
        workspace      = nullptr;
        workspace_size = 0;
        shared         = {};
        workers        = nullptr;
        tcm_limit      = 0;
    }

    void sync() { runtime->sync(); }

    // Worker spans are fixed for this launch. Only their common capacity survives a request.
    size_t common_tcm_size() {
        if (workers) {
            sync();
            for (uint32_t i = 0; i < nth; ++i) {
                const auto & span = workers[i].shared;
                if (!span.data || uintptr_t(span.data) % 64 || span.size > UINTPTR_MAX - uintptr_t(span.data)) {
                    tcm_limit = 0;
                    break;
                }
                if (span.size < tcm_limit) {
                    tcm_limit = span.size;
                }
            }
            workers = nullptr;
        }
        return tcm_limit;
    }
};

class tensor_traits_base {
  public:
    virtual ~tensor_traits_base() = default;

    virtual bool work_size(int n_threads, const ggml_tensor * op, size_t & size) const = 0;
    virtual bool compute_forward(context & ctx, ggml_tensor * op) const                 = 0;
    // Fused multi-op dispatch, keyed on spacemit_op_code. Default is "not supported".
    virtual bool compute_forward_fused(context & ctx, const spacemit_opnode & node) const {
        GGML_UNUSED(ctx);
        GGML_UNUSED(node);
        return false;
    }
    // Scratch bytes for fused ops, computed from the actual opnode. Default is 0 (no scratch).
    virtual size_t fused_workspace_bytes(const spacemit_opnode & node) const {
        GGML_UNUSED(node);
        return 0;
    }
    virtual int  repack(ggml_tensor * tensor, const void * data, size_t size) const     = 0;

    // Override for repacked tensors; the default copies raw bytes.
    virtual void unpack(const ggml_tensor * tensor, void * data, size_t size) const {
        memcpy(data, tensor->data, size);
    }
};

}  // namespace ggml::spacemit
