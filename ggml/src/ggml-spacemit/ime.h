#pragma once

#include "ggml-alloc.h"
#include "spacemit-context.h"

const ggml::spacemit::tensor_traits_base * ggml_spacemit_get_optimal_repack_type(const ggml_tensor * cur);
bool ggml_spacemit_is_f32_as_q8_0(const ggml_tensor * tensor);
const ggml_tensor * ggml_spacemit_q6_compact_root(const ggml_tensor * tensor);
const ggml_tensor * ggml_spacemit_q8_0_ime2_root(const ggml_tensor * tensor);
const ggml::spacemit::tensor_traits_base * ggml_spacemit_get_tensor_traits(const ggml_tensor * op);
bool ggml_spacemit_get_work_size(int n_threads, const ggml_tensor * op, size_t * size);
bool ggml_spacemit_compute_forward(ggml::spacemit::context & ctx, ggml_tensor * op,
                                   const ggml::spacemit::tensor_traits_base * traits = nullptr);
int ggml_riscv64_spacemit_repack_tensor(ggml_tensor * tensor, const void * data, size_t size);
void ggml_riscv64_spacemit_unpack_tensor(const ggml_tensor * tensor, void * data, size_t size);
size_t ggml_spacemit_nbytes(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor);

#if defined(RISCV64_SPACEMIT_IME2)
bool ggml_spacemit_w8a8_rope_eligible(const ggml_tensor * mm, const ggml_tensor * rms,
                                      const ggml_tensor * mul, const ggml_tensor * rope);
#endif

// Up-gate (FFN) fusion: eligibility and workspace sizing.
bool   ggml_spacemit_ffn_f16_eligible(const ggml_tensor * first, const ggml_tensor * second);
size_t ggml_spacemit_ffn_f16_workspace(const ggml_tensor * first, const ggml_tensor * second);

// conv2d fusion: mul_mat(reshape(im2col(x)), kernel) that can pack its panels from x.
bool ggml_spacemit_conv2d_im2col_fusable(const ggml_tensor * mm);
