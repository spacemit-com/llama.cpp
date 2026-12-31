// SMT vision wrapper for llama-mtmd-cli.
// Replaces CLIP/GGUF vision encoding with the SpacemiT SMT ONNX vision engine.

#pragma once

#include "smt-vision-preprocess.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct mtmd_decoder_pos;

struct smt_vision_context {
    smt_vision_context(const smt_vision_context &)             = delete;
    smt_vision_context & operator=(const smt_vision_context &) = delete;
    ~smt_vision_context();

    // Use mmproj_path only when config_dir is empty.
    static std::unique_ptr<smt_vision_context> create(const std::string & config_dir, bool warmup = true,
                                                      const std::string & mmproj_path = {},
                                                      int32_t image_min_tokens = -1, int32_t image_max_tokens = -1);

    // Encode a preprocessed image binary file using ONNX vision engine
    // Returns image embedding vector (n_tokens * hidden_size floats)
    std::vector<float> encode_image(const std::string & binary_path);

    std::vector<float> encode_image_mem(const uint8_t * data, size_t len, int32_t width = 0, int32_t height = 0);

    std::vector<float> encode_minicpm(const std::vector<uint8_t> & data, const std::vector<float> & separators,
                                      std::vector<mtmd_decoder_pos> & positions, int32_t & n_pos);

    // Get the hidden size (embedding dimension)
    int64_t hidden_size() const;

    // Get the vocab size
    int64_t vocab_size() const;

    // Get the token embedding file path
    const std::string & token_embedding_path() const;

    // Get the model architecture name
    const std::string & architecture() const;

    // Fixed input size or zero for a per-image grid.
    int32_t input_width() const;
    int32_t input_height() const;

    // Get image preprocess config for external SMT preprocessing.
    const smt_vision_preprocess_config & preprocess_config() const;

  private:
    smt_vision_context() = default;
    struct impl;
    std::unique_ptr<impl> pimpl_;
};
