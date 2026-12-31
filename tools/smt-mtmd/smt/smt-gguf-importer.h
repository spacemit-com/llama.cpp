#pragma once

#include "onnxruntime_cxx_api.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace smt_media {

struct vision_positions {
    virtual ~vision_positions() = default;
    virtual size_t input_count() const = 0;
    virtual std::vector<Ort::Value> make_inputs(int32_t width, int32_t height) const = 0;
};

struct vision_import {
    Ort::Model model;
    std::string architecture;
    int32_t image_stride;
    int32_t default_max_tokens;
    int32_t hidden_size;
    std::unique_ptr<vision_positions> positions;
};

vision_import import_vision_gguf(const std::string & path);

}  // namespace smt_media
