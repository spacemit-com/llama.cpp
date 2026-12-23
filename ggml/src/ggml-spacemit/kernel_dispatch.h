#pragma once

#define GGML_COMMON_DECL_CPP
#include "repack.h"

#include <packed_ptr.hpp>
#include <spert.hpp>

#include <cstddef>
#include <cstdint>

namespace ggml::cpu::riscv64_spacemit {

using gemm_activation_view = mlir::speir::ConstPackedPtr<float, mlir::speir::Tile2D<1, 1>>;
using gemm_weight_view = mlir::speir::ConstPackedPtr<Q41Block<32, 32, 2>, mlir::speir::Tile2D<1, 1>>;
using gemm_output_view = mlir::speir::PackedPtr<float, mlir::speir::Tile2D<1, 1>>;
using gemm_byte_view = mlir::speir::PackedPtr<int8_t, mlir::speir::Tile2D<1, 1>>;

struct gemm_shape {
    size_t m;
    size_t n;
    size_t k;
};

struct gemm_input {
    gemm_activation_view activation;
    size_t activation_stride;
    gemm_weight_view weights;
    size_t weight_stride;
    bool fixed_zp_8;
};

struct gemm_output {
    gemm_output_view data;
    size_t stride;
};

struct gemm_buffer {
    gemm_byte_view data;
    size_t size;
};

struct gemm_context {
    spert::Context & runtime;
    uint32_t ith;
    uint32_t nth;
    gemm_buffer workspace;
    gemm_buffer tcm;
    bool reuse_a;
    bool retain_a = false;
};

bool gemm_int8_prefill(const gemm_input & input, const gemm_output & output,
                       gemm_shape shape, gemm_context & ctx);

}  // namespace ggml::cpu::riscv64_spacemit
