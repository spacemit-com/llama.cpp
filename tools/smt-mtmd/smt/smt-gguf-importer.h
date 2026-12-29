#pragma once

#include "onnxruntime_cxx_api.h"

#include <cstdint>
#include <string>
#include <vector>

namespace smt_media {

struct qwen_vision_positions {
    Ort::Value table{nullptr};
    int32_t head_dim = 0;
    bool folded_rope = false;

    std::vector<Ort::Value> make_inputs(int32_t width, int32_t height) const;
};

struct vision_import {
    Ort::Model model;
    std::string architecture;
    int32_t image_stride;
    int32_t default_max_tokens;
    int32_t hidden_size;
    qwen_vision_positions positions;
};

vision_import import_vision_gguf(const std::string & path);

}  // namespace smt_media
