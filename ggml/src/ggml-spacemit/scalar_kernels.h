#pragma once

#include "spacemit-context.h"
#include "ggml.h"

namespace spacemit_kernels::scalar {

size_t repack_size_f32(const ggml_tensor * tensor);
int repack_f32(ggml_tensor * tensor, const void * data, size_t size);

size_t repack_size_bf16(const ggml_tensor * tensor);
int repack_bf16(ggml_tensor * tensor, const void * data, size_t size);

void forward_l2_norm_f32   (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_fill          (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_cumsum_f32    (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_pad_f32       (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_tri_f32       (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_diag_f32      (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_set_f32       (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_mul_mat       (ggml::spacemit::context & ctx, ggml_tensor * op, bool repacked_weights);
void forward_flash_attn_ext(ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_norm_f16       (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_rms_norm_f16   (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_solve_tri_f32 (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_ssm_conv_f32  (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_argsort_f32  (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_clamp_f32    (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_top_k_f32    (ggml::spacemit::context & ctx, ggml_tensor * op);
void forward_lightning_indexer_f32(ggml::spacemit::context & ctx, ggml_tensor * op);

} // namespace spacemit_kernels::scalar
