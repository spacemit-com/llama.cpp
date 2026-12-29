// SPDX-License-Identifier: MIT

#pragma once

#include "ggml-backend-impl.h"

const ggml_backend_cache_layout_i * ggml_spacemit_kv_cache_layout_i();

bool ggml_spacemit_kv_cache_get_tensor(
        const ggml_tensor * tensor,
        void *              data,
        size_t              offset,
        size_t              size);

bool ggml_spacemit_kv_cache_set_tensor(
        ggml_tensor * tensor,
        const void *  data,
        size_t        offset,
        size_t        size);

bool ggml_spacemit_kv_cache_memset_tensor(
        ggml_tensor * tensor,
        uint8_t       value,
        size_t        offset,
        size_t        size);

bool ggml_spacemit_kv_cache_copy_tensor(
        const ggml_tensor * src,
        ggml_tensor *       dst);
