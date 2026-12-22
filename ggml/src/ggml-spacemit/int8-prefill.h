#pragma once

#include "ggml.h"

namespace ggml::spacemit {
struct context;
}

namespace ggml::cpu::riscv64_spacemit {

bool int8_prefill_compute(const ggml_tensor * weights, const ggml_tensor * input, ggml_tensor * output,
                          ggml::spacemit::context & ctx);

} // namespace ggml::cpu::riscv64_spacemit
