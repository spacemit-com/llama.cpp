#pragma once

#include "ggml.h"

namespace ggml::spacemit {
struct context;
}

namespace ggml::cpu::riscv64_spacemit {

bool use_int8_prefill(const ggml_tensor * t);
bool int8_prefill_norm_pack(const ggml_tensor * rms, ggml_tensor * mul, const ggml_tensor * next,
                            ggml::spacemit::context & ctx);
bool int8_prefill_compute(const ggml_tensor * weights, const ggml_tensor * input, ggml_tensor * output,
                          ggml::spacemit::context & ctx);

} // namespace ggml::cpu::riscv64_spacemit
