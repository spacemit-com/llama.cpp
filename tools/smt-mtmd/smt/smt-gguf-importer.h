#pragma once

#include "onnxruntime_cxx_api.h"

#include <cstdint>
#include <string>

namespace smt_media {

struct vision_import {
    Ort::Model model;
    std::string architecture;
    int32_t image_size;
    int32_t hidden_size;
};

vision_import import_vision_gguf(const std::string & path);

}  // namespace smt_media
