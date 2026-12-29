// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_spacemit_init(void);

GGML_BACKEND_API bool ggml_backend_is_spacemit(ggml_backend_t backend);

GGML_BACKEND_API bool ggml_backend_spacemit_ime2_enabled(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_spacemit_reg(void);

#ifdef __cplusplus
}
#endif
