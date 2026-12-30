#pragma once

#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace smt_media {

class vision_weights {
    std::unique_ptr<FILE, int (*)(FILE *)> file;
    gguf_context_ptr ctx;
    bool f16_only = false;

    int64_t key(const char * name, gguf_type type) const {
        const auto id = gguf_find_key(ctx.get(), name);
        if (id < 0 || gguf_get_kv_type(ctx.get(), id) != type) {
            throw std::runtime_error(std::string("Missing or invalid vision GGUF key: ") + name);
        }
        return id;
    }

  public:
    explicit vision_weights(const std::string & path) : file(ggml_fopen(path.c_str(), "rb"), std::fclose) {
        if (file) {
            ctx.reset(gguf_init_from_file_ptr(file.get(), {true, nullptr}));
        }
        if (!ctx) {
            throw std::runtime_error("Cannot read vision GGUF: " + path);
        }
        const bool mmproj = has_key("general.type") ? string("general.type") == "mmproj" :
                             string("clip.projector_type") == "minicpmo5";
        if (string("general.architecture") != "clip" || !mmproj) {
            throw std::runtime_error("Expected a standalone vision GGUF");
        }
    }

    void require_f16() { f16_only = true; }
    int64_t tensor_count() const { return gguf_get_n_tensors(ctx.get()); }
    bool has_tensor(const std::string & name) const { return gguf_find_tensor(ctx.get(), name.c_str()) >= 0; }
    bool has_key(const char * name) const { return gguf_find_key(ctx.get(), name) >= 0; }

    int64_t first_dim(const std::string & name) const {
        const auto id = gguf_find_tensor(ctx.get(), name.c_str());
        if (id < 0) {
            throw std::runtime_error("Missing vision GGUF tensor: " + name);
        }
        return gguf_get_tensor_ne(ctx.get(), id)[0];
    }

    bool flag(const char * name) const {
        return gguf_get_val_bool(ctx.get(), key(name, GGUF_TYPE_BOOL));
    }

    float real(const char * name) const {
        return gguf_get_val_f32(ctx.get(), key(name, GGUF_TYPE_FLOAT32));
    }

    const void * array(const char * name, gguf_type type, size_t size) const {
        const auto id = key(name, GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(ctx.get(), id) != type || gguf_get_arr_n(ctx.get(), id) != size) {
            throw std::runtime_error(std::string("Invalid vision GGUF array: ") + name);
        }
        return gguf_get_arr_data(ctx.get(), id);
    }

    std::string string(const char * name) const {
        return gguf_get_val_str(ctx.get(), key(name, GGUF_TYPE_STRING));
    }

    uint32_t number(const char * name) const {
        return gguf_get_val_u32(ctx.get(), key(name, GGUF_TYPE_UINT32));
    }

    void read(const std::string & name, const std::vector<int64_t> & dims, void * dst, size_t count) const {
        const auto id = gguf_find_tensor(ctx.get(), name.c_str());
        if (id < 0) {
            throw std::runtime_error("Missing vision GGUF tensor: " + name);
        }
        const auto type = gguf_get_tensor_type(ctx.get(), id);
        if (f16_only && type != GGML_TYPE_F16) {
            throw std::runtime_error("Expected F16 vision weights: " + name);
        }
        if (type != GGML_TYPE_F16 && type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) {
            throw std::runtime_error("Unsupported vision GGUF weight type for " + name);
        }
        // GGUF lists the contiguous dimension first. ONNX lists it last.
        const auto * ne = gguf_get_tensor_ne(ctx.get(), id);
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if (ne[i] != (i < dims.size() ? dims[dims.size() - 1 - i] : 1)) {
                throw std::runtime_error("Unexpected vision GGUF tensor shape: " + name);
            }
        }
        const auto base = gguf_get_data_offset(ctx.get());
        const auto offset = gguf_get_tensor_offset(ctx.get(), id);
        const auto limit = static_cast<size_t>(std::numeric_limits<long>::max());
        const size_t size = ggml_type_size(type);
        if (base > limit || offset > limit - base || gguf_get_tensor_size(ctx.get(), id) != count * size ||
            std::fseek(file.get(), static_cast<long>(base + offset), SEEK_SET) != 0) {
            throw std::runtime_error("Cannot read vision GGUF tensor: " + name);
        }
        if (type == GGML_TYPE_F16) {
            if (std::fread(dst, size, count, file.get()) != count) {
                throw std::runtime_error("Cannot read vision GGUF tensor: " + name);
            }
            return;
        }
        // Convert one chunk at a time directly into the FP16 initializer.
        constexpr size_t chunk = 4096;
        float fp32[chunk];
        ggml_bf16_t bf16[chunk];
        ggml_fp16_t fp16[chunk];
        for (size_t i = 0; i < count; i += chunk) {
            const size_t n = std::min(chunk, count - i);
            void * data = type == GGML_TYPE_F32 ? static_cast<void *>(fp32) : static_cast<void *>(bf16);
            if (std::fread(data, size, n, file.get()) != n) {
                throw std::runtime_error("Cannot read vision GGUF tensor: " + name);
            }
            if (type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(bf16, fp32, n);
            }
            ggml_fp32_to_fp16_row(fp32, fp16, n);
            std::memcpy(static_cast<uint8_t *>(dst) + i * sizeof(ggml_fp16_t), fp16, n * sizeof(ggml_fp16_t));
        }
    }
};

}  // namespace smt_media
