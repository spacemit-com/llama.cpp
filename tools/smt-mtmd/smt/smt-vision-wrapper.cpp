// SMT vision wrapper for llama.cpp SpacemiT integration.

#include "smt-vision-wrapper.h"

#include "smt-gguf-importer.h"
#include "smt-media-common.h"
#include "smt-profile.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace {

using smt_media::extract_double_value;
using smt_media::extract_int64_value;
using smt_media::extract_number_array;
using smt_media::extract_string_array;
using smt_media::extract_string_map;
using smt_media::extract_string_value;
using smt_media::find_closing_brace;
using smt_media::get_ep_thread_num;
using smt_media::get_io_names;
using smt_media::has_spacemit_ep_affinity;
using smt_media::make_name_ptrs;
using smt_media::normalize_path;
using smt_media::read_file_to_string;
using smt_media::trim_ascii;

class smt_ort_vision_engine {
  public:
    smt_ort_vision_engine(std::string                                  model_path,
                          std::unordered_map<std::string, std::string> ep_config,
                          std::string                                  arch_name) :
        model_path_(std::move(model_path)),
        ep_config_(std::move(ep_config)),
        arch_name_(std::move(arch_name)),
        env_(ORT_LOGGING_LEVEL_WARNING, "smt-vision") {}

    Ort::Session & create_session(const Ort::Model * model, smt_media::qwen_vision_positions positions,
                                  const smt_vision_preprocess_config & config) {
        positions_    = std::move(positions);
        image_stride_ = config.image_stride;
        max_tokens_   = config.image_max_tokens;
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        provider_options_ = smt_media::make_provider_options(ep_config_, 1, 1);

        const int intra_thread_num = get_ep_thread_num(provider_options_, "SPACEMIT_EP_INTRA_THREAD_NUM", 1);
        const int inter_thread_num = get_ep_thread_num(provider_options_, "SPACEMIT_EP_INTER_THREAD_NUM", 1);
        if (!has_spacemit_ep_affinity(provider_options_)) {
            session_options_.SetIntraOpNumThreads(intra_thread_num);
            session_options_.SetInterOpNumThreads(inter_thread_num);
        } else {
            std::cerr << "[SMT][vision] detected SPACEMIT_EP_INTRA_THREAD_AFFINITY, skip ORT session thread pinning"
                      << " to avoid conflicting with EP-managed affinity\n";
        }

        if (model) {
            input_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        }
        session_ = smt_media::create_spacemit_session(env_, model_path_, session_options_, provider_options_, model);
        std::cerr << "[SMT][vision] Spacemit EP enabled (";
        for (const auto & pair : provider_options_) {
            std::cerr << ", " << pair.first << "=" << pair.second;
        }
        std::cerr << ")\n";

        input_names_      = get_io_names(session_, true);
        output_names_     = get_io_names(session_, false);
        input_names_raw_  = make_name_ptrs(input_names_);
        output_names_raw_ = make_name_ptrs(output_names_);

        const size_t expected_inputs = positions_.table ? (positions_.folded_rope ? 4 : 3) : 1;
        if (input_names_raw_.size() != expected_inputs || output_names_raw_.empty()) {
            throw std::runtime_error("Unexpected SMT vision ONNX IO signature");
        }

        return session_;
    }

    void query_input_layout(std::vector<int64_t> & input_shape, size_t & expected_bytes,
                            int32_t width = 0, int32_t height = 0) {
        auto type_info   = session_.GetInputTypeInfo(0);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        input_shape      = tensor_info.GetShape();

        if (tensor_info.GetElementType() != input_type_) {
            throw std::runtime_error("Unexpected SMT vision input tensor type");
        }

        if (image_stride_ > 0) {
            const int stride = image_stride_;
            if (width <= 0 || height <= 0) {
                throw std::runtime_error("Vision GGUF requires an encoded image or explicit width and height");
            }
            if (width % stride || height % stride ||
                (int64_t) (width / stride) * (height / stride) > max_tokens_) {
                throw std::runtime_error("Invalid image dimensions or token budget: " +
                                         std::to_string(width) + "x" + std::to_string(height));
            }
            input_shape = {1, height, width, 3};
        }
        size_t input_size = input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ? 1 : sizeof(float);
        for (const int64_t dim : input_shape) {
            if (dim <= 0) {
                throw std::runtime_error("SMT vision input tensor must have static positive shape");
            }
            if (input_size > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
                throw std::runtime_error("SMT vision input tensor is too large");
            }
            input_size *= static_cast<size_t>(dim);
        }

        expected_bytes = input_size;
    }

    Ort::Value set_input_tensor_from_memory(const uint8_t * data, size_t len, int32_t width, int32_t height) {
        std::vector<int64_t> input_shape;
        size_t               expected_bytes = 0;
        query_input_layout(input_shape, expected_bytes, width, height);

        if (data == nullptr || len != expected_bytes) {
            throw std::runtime_error("SMT vision input size mismatch: expected " + std::to_string(expected_bytes) +
                                     ", actual " + std::to_string(len));
        }

        if (input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
            // Run is synchronous and ORT's non-owning input tensor API requires a mutable pointer.
            auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            return Ort::Value::CreateTensor<uint8_t>(cpu, const_cast<uint8_t *>(data), len, input_shape.data(), input_shape.size());
        }
        input_data_.resize(expected_bytes / sizeof(float));
        std::memcpy(input_data_.data(), data, expected_bytes);
        return smt_media::make_tensor_f32(input_shape, input_data_);
    }

    Ort::Value set_input_tensor(const std::string & input_binary_path) {
        std::vector<int64_t> input_shape;
        size_t               expected_bytes = 0;
        query_input_layout(input_shape, expected_bytes);

        std::ifstream file(input_binary_path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            throw std::runtime_error("failed to open SMT vision input binary: " + input_binary_path);
        }

        const std::streamoff actual_bytes = file.tellg();
        if (actual_bytes < 0 || static_cast<size_t>(actual_bytes) != expected_bytes) {
            throw std::runtime_error("SMT vision input binary size mismatch: expected " +
                                     std::to_string(expected_bytes) + ", actual " +
                                     std::to_string(actual_bytes < 0 ? 0 : static_cast<size_t>(actual_bytes)));
        }

        Ort::AllocatorWithDefaultOptions allocator;
        auto tensor = Ort::Value::CreateTensor(allocator, input_shape.data(), input_shape.size(), input_type_);
        file.seekg(0, std::ios::beg);
        file.read(static_cast<char *>(tensor.GetTensorMutableRawData()), static_cast<std::streamsize>(expected_bytes));
        if (!file) {
            throw std::runtime_error("failed to read SMT vision input binary: " + input_binary_path);
        }
        return tensor;
    }

    Ort::Value make_zero_input_tensor() {
        std::vector<int64_t> input_shape;
        size_t expected_bytes = 0;
        const int side = image_stride_ * std::min(12, (int) std::sqrt(max_tokens_));
        query_input_layout(input_shape, expected_bytes, side, side);
        Ort::AllocatorWithDefaultOptions allocator;
        auto tensor = Ort::Value::CreateTensor(allocator, input_shape.data(), input_shape.size(), input_type_);
        std::memset(tensor.GetTensorMutableRawData(), 0, expected_bytes);
        return tensor;
    }

    static std::vector<int64_t> normalize_output_shape(std::vector<int64_t> shape) {
        if (shape.size() == 3 && shape[0] == 1) {
            shape = { shape[1], shape[2] };
        }
        return shape;
    }

    static std::vector<float> output_to_vector(const Ort::Value & output) {
        auto tensor_info = output.GetTensorTypeAndShapeInfo();
        if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("Expected float32 output from SMT vision model");
        }
        std::vector<int64_t> shape = normalize_output_shape(tensor_info.GetShape());
        if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
            throw std::runtime_error("Unexpected output shape from SMT vision encoder");
        }
        const size_t  total = static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[1]);
        const float * data  = output.GetTensorData<float>();
        return std::vector<float>(data, data + total);
    }

    std::vector<float> run_session(Ort::Value & input_tensor) {
        Ort::Value * inputs = &input_tensor;
        if (positions_.table) {
            const auto shape = input_tensor.GetTensorTypeAndShapeInfo().GetShape();
            if (cached_width_ != shape[2] || cached_height_ != shape[1]) {
                cached_inputs_ = positions_.make_inputs((int32_t) shape[2], (int32_t) shape[1]);
                cached_width_  = (int32_t) shape[2];
                cached_height_ = (int32_t) shape[1];
            }
            cached_inputs_[0] = std::move(input_tensor);
            inputs = cached_inputs_.data();
        }
        auto output_tensors = session_.Run(Ort::RunOptions{ nullptr }, input_names_raw_.data(), inputs,
                                           input_names_raw_.size(), output_names_raw_.data(), output_names_raw_.size());
        if (positions_.table) {
            input_tensor = std::move(cached_inputs_[0]);
        }

        if (output_tensors.empty()) {
            throw std::runtime_error("SMT vision ONNX returned no outputs");
        }

        const size_t n_outputs = output_tensors.size();

        if (n_outputs == 1) {
            return output_to_vector(output_tensors[0]);
        }

        if (arch_name_ != "Qwen3VL") {
            std::cerr << "[SMT][vision] warning: ONNX model has " << n_outputs << " outputs but architecture '"
                      << arch_name_ << "' is not deepstack-aware; only the first output is used\n";
            return output_to_vector(output_tensors[0]);
        }

        int64_t                    n_tokens = 0;
        int64_t                    n_embd   = 0;
        std::vector<const float *> out_data(n_outputs, nullptr);

        for (size_t i = 0; i < n_outputs; ++i) {
            auto tensor_info = output_tensors[i].GetTensorTypeAndShapeInfo();
            if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw std::runtime_error("Expected float32 output from SMT vision model");
            }

            std::vector<int64_t> shape = normalize_output_shape(tensor_info.GetShape());
            if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
                throw std::runtime_error("Unexpected output shape from SMT vision encoder");
            }

            if (i == 0) {
                n_tokens = shape[0];
                n_embd   = shape[1];
            } else if (shape[0] != n_tokens || shape[1] != n_embd) {
                throw std::runtime_error("SMT vision outputs have mismatched shapes");
            }

            out_data[i] = output_tensors[i].GetTensorData<float>();
        }

        const size_t tokens   = static_cast<size_t>(n_tokens);
        const size_t embd     = static_cast<size_t>(n_embd);
        const size_t row_size = embd * n_outputs;

        std::vector<float> result(tokens * row_size);
        for (size_t t = 0; t < tokens; ++t) {
            for (size_t o = 0; o < n_outputs; ++o) {
                std::memcpy(result.data() + t * row_size + o * embd, out_data[o] + t * embd, embd * sizeof(float));
            }
        }
        return result;
    }

  private:
    std::string                                  model_path_;
    std::unordered_map<std::string, std::string> ep_config_;
    std::string                                  arch_name_;
    std::unordered_map<std::string, std::string> provider_options_;
    Ort::Env                                     env_;
    Ort::SessionOptions                          session_options_;
    Ort::Session                                 session_{ nullptr };
    std::vector<std::string>                     input_names_;
    std::vector<std::string>                     output_names_;
    std::vector<const char *>                    input_names_raw_;
    std::vector<const char *>                    output_names_raw_;
    std::vector<float>                           input_data_;
    smt_media::qwen_vision_positions              positions_;
    std::vector<Ort::Value>                       cached_inputs_;
    int32_t                                      cached_width_  = 0;
    int32_t                                      cached_height_ = 0;
    int32_t                                      image_stride_ = 0;
    int32_t                                      max_tokens_   = 0;
    ONNXTensorElementDataType                    input_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
};

struct smt_vision_config {
    std::vector<std::string>                     architectures;
    std::string                                  vision_model_path;
    std::unordered_map<std::string, std::string> ep_config;
    int64_t                                      hidden_size  = 0;
    int32_t                                      input_width  = 0;
    int32_t                                      input_height = 0;
    smt_vision_preprocess_config                 preprocess_config;
};

static bool is_gguf_path(const std::string & path) {
    return path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0;
}

static std::string canonicalize_vision_architecture(std::string arch) {
    const std::string trimmed = trim_ascii(arch);
    if (trimmed == "Qwen3_5ForConditionalGeneration" || trimmed == "Qwen3VLMoeForConditionalGeneration") {
        return "Qwen3VL";
    }
    return trimmed;
}

static void warn_legacy_spacemit_ep_config_if_needed(const std::string & text, const char * section_name) {
    smt_media::warn_legacy_spacemit_ep_config_if_needed(text, "vision", section_name);
}

static void apply_legacy_spacemit_ep_config(const std::string & text, smt_vision_config & config) {
    int32_t intra_thread_num = config.ep_config.count("SPACEMIT_EP_INTRA_THREAD_NUM") ?
                                   (int32_t) std::stoll(config.ep_config.at("SPACEMIT_EP_INTRA_THREAD_NUM")) :
                                   4;
    int32_t inter_thread_num = config.ep_config.count("SPACEMIT_EP_INTER_THREAD_NUM") ?
                                   (int32_t) std::stoll(config.ep_config.at("SPACEMIT_EP_INTER_THREAD_NUM")) :
                                   1;
    smt_media::apply_legacy_spacemit_ep_config(text, config.ep_config, intra_thread_num, inter_thread_num);
}

static bool load_smt_vision_config(const std::string & config_dir, smt_vision_config & config) {
    const std::string config_path = config_dir + "/config.json";
    const std::string content     = read_file_to_string(config_path);
    if (content.empty()) {
        std::cerr << "Error: Failed to read config file: " << config_path << "\n";
        return false;
    }

    const size_t vision_start = content.find("\"vision_model\":");
    if (vision_start == std::string::npos) {
        return false;
    }
    const size_t vision_block_start = content.find('{', vision_start);
    const size_t vision_block_end   = find_closing_brace(content, vision_block_start);
    if (vision_block_start == std::string::npos || vision_block_end == std::string::npos) {
        std::cerr << "Error: Invalid 'vision_model' block.\n";
        return false;
    }
    const std::string vision_block = content.substr(vision_block_start, vision_block_end - vision_block_start + 1);

    const size_t text_start = content.find("\"text_model\":");
    if (text_start == std::string::npos) {
        std::cerr << "Error: 'text_model' section not found.\n";
        return false;
    }
    const size_t text_block_start = content.find('{', text_start);
    const size_t text_block_end   = find_closing_brace(content, text_block_start);
    if (text_block_start == std::string::npos || text_block_end == std::string::npos) {
        std::cerr << "Error: Invalid 'text_model' block.\n";
        return false;
    }
    const std::string text_block = content.substr(text_block_start, text_block_end - text_block_start + 1);

    std::string  preprocess_block;
    const size_t preprocess_start = content.find("\"vision_preprocess\":");
    if (preprocess_start != std::string::npos) {
        const size_t preprocess_block_start = content.find('{', preprocess_start);
        const size_t preprocess_block_end   = find_closing_brace(content, preprocess_block_start);
        if (preprocess_block_start == std::string::npos || preprocess_block_end == std::string::npos) {
            std::cerr << "Error: Invalid 'vision_preprocess' block.\n";
            return false;
        }
        preprocess_block = content.substr(preprocess_block_start, preprocess_block_end - preprocess_block_start + 1);
    }

    warn_legacy_spacemit_ep_config_if_needed(vision_block, "vision_model");
    warn_legacy_spacemit_ep_config_if_needed(content, "top-level config");

    config.vision_model_path = normalize_path(config_dir, extract_string_value(vision_block, "model_path"));
    config.hidden_size       = extract_int64_value(text_block, "hidden_size", 0);
    config.architectures     = extract_string_array(content, "architectures");
    if (!is_gguf_path(config.vision_model_path)) {
        const int64_t input_size = extract_int64_value(vision_block, "input_size", 0);
        const int64_t width      = extract_int64_value(vision_block, "input_width", input_size);
        const int64_t height     = extract_int64_value(vision_block, "input_height", input_size);
        if (width < 0 || height < 0 || width > INT32_MAX || height > INT32_MAX || (width == 0) != (height == 0)) {
            std::cerr << "Error: vision_model.input_width/input_height must both be set and positive.\n";
            return false;
        }
        config.input_width       = static_cast<int32_t>(width);
        config.input_height      = static_cast<int32_t>(height);
    }
    config.ep_config         = extract_string_map(vision_block, "ep_config");
    if (!preprocess_block.empty()) {
        config.preprocess_config.rescale_factor = (float) extract_double_value(preprocess_block, "rescale_factor", 1.0);
        const auto image_mean                   = extract_number_array(preprocess_block, "image_mean");
        const auto image_std                    = extract_number_array(preprocess_block, "image_std");
        if (image_mean.size() == 3 && image_std.size() == 3) {
            for (size_t i = 0; i < 3; ++i) {
                config.preprocess_config.image_mean[i] = (float) image_mean[i];
                config.preprocess_config.image_std[i]  = (float) image_std[i];
            }
            config.preprocess_config.has_normalize_config = true;
        }
    }
    apply_legacy_spacemit_ep_config(vision_block, config);

    // 从顶层配置读取 ep_config（如果 vision_model 块中没有设置）
    auto top_ep_config = extract_string_map(content, "ep_config");
    for (const auto & pair : top_ep_config) {
        if (config.ep_config.find(pair.first) == config.ep_config.end()) {
            config.ep_config[pair.first] = pair.second;
        }
    }
    apply_legacy_spacemit_ep_config(content, config);

    if (config.vision_model_path.empty()) {
        std::cerr << "Error: Missing required key 'vision_model.model_path'.\n";
        return false;
    }
    if (config.hidden_size <= 0) {
        std::cerr << "Error: Missing or invalid required key 'text_model.hidden_size'.\n";
        return false;
    }
    if (config.architectures.empty()) {
        std::cerr << "Error: Missing required key 'architectures'.\n";
        return false;
    }
    return true;
}

}  // namespace

struct smt_vision_context::impl {
    smt_vision_config                      config;
    std::unique_ptr<smt_ort_vision_engine> vision_engine;
    std::string                            arch_name;
};

namespace {

static void warmup_vision_engine(smt_ort_vision_engine & vision_engine, const std::string & arch_name) {
    std::cerr << "[SMT][vision] warmup ONNX session";
    if (!arch_name.empty()) {
        std::cerr << " for " << arch_name;
    }
    std::cerr << "\n";

    Ort::Value input_tensor = vision_engine.make_zero_input_tensor();
    (void) vision_engine.run_session(input_tensor);
}

}  // namespace

smt_vision_context::~smt_vision_context() = default;

std::unique_ptr<smt_vision_context> smt_vision_context::create(const std::string & config_dir, bool warmup,
                                                               const std::string & mmproj_path,
                                                               int32_t image_min_tokens, int32_t image_max_tokens) {
    auto ctx    = std::unique_ptr<smt_vision_context>(new smt_vision_context());
    ctx->pimpl_ = std::make_unique<impl>();
    auto & d    = *ctx->pimpl_;

    if (config_dir.empty()) {
        d.config.vision_model_path = mmproj_path;
    } else if (!load_smt_vision_config(config_dir, d.config)) {
        throw std::runtime_error("Failed to load SMT config from: " + config_dir);
    }

    if (!d.config.architectures.empty()) {
        d.arch_name = canonicalize_vision_architecture(d.config.architectures[0]);
    }

    const auto & path = d.config.vision_model_path;
    if (path.empty()) {
        throw std::runtime_error("SMT vision requires a model path");
    }
    Ort::Model imported{nullptr};
    smt_media::qwen_vision_positions positions;
    if (config_dir.empty() || is_gguf_path(path)) {
        auto vision = smt_media::import_vision_gguf(path);
        const bool fastvlm_alias = d.arch_name == "FastVLM" && vision.architecture == "LlavaQwen2ForCausalLM";
        if (!d.arch_name.empty() && d.arch_name != vision.architecture && !fastvlm_alias) {
            throw std::runtime_error("SMT config architecture does not match the vision GGUF: " + d.arch_name);
        }
        if (d.config.hidden_size && d.config.hidden_size != vision.hidden_size) {
            throw std::runtime_error("SMT config dimensions do not match the vision GGUF");
        }
        d.config.ep_config.try_emplace("SPACEMIT_EP_INTRA_THREAD_NUM", "4");
        if (vision.architecture == "LlavaQwen2ForCausalLM") {
            d.config.ep_config.try_emplace("SPACEMIT_EP_DISABLE_QUICK_GELU", "1");
        }
        auto & cfg = d.config.preprocess_config;
        cfg.image_stride     = vision.image_stride;
        cfg.image_max_tokens = image_max_tokens > 0 ? image_max_tokens : vision.default_max_tokens;
        cfg.image_min_tokens = image_min_tokens > 0 ? image_min_tokens : std::min(8, cfg.image_max_tokens);
        if (cfg.image_min_tokens > cfg.image_max_tokens || cfg.image_max_tokens > INT32_MAX / cfg.image_stride / cfg.image_stride) {
            throw std::runtime_error("Invalid vision image token limits");
        }
        positions             = std::move(vision.positions);
        d.arch_name           = vision.architecture;
        d.config.hidden_size  = vision.hidden_size;
        imported              = std::move(vision.model);
        std::cerr << "[SMT][vision] imported GGUF " << path << " as in-memory ONNX for " << d.arch_name << "\n";
    }
    d.vision_engine = std::make_unique<smt_ort_vision_engine>(path, d.config.ep_config, d.arch_name);
    (void) d.vision_engine->create_session(imported ? &imported : nullptr, std::move(positions), d.config.preprocess_config);
    if (warmup && smt_media::needs_spacemit_warmup(d.config.ep_config)) {
        warmup_vision_engine(*d.vision_engine, d.arch_name);
    }

    return ctx;
}

std::vector<float> smt_vision_context::encode_image(const std::string & binary_path) {
    auto & d = *pimpl_;

    ggml_trace_log_begin("encode_image", "Vision", NULL);

    ggml_trace_log_begin("set_input_tensor", "Vision", NULL);
    Ort::Value input_tensor = d.vision_engine->set_input_tensor(binary_path);
    ggml_trace_log_end("set_input_tensor", "Vision", NULL);

    ggml_trace_log_begin("vision_session_run", "Vision", NULL);
    std::vector<float> result = d.vision_engine->run_session(input_tensor);
    ggml_trace_log_end("vision_session_run", "Vision", NULL);

    ggml_trace_log_end("encode_image", "Vision", NULL);
    ggml_profile_flush_tls();
    return result;
}

std::vector<float> smt_vision_context::encode_image_mem(const uint8_t * data, size_t len, int32_t width, int32_t height) {
    auto & d = *pimpl_;

    ggml_trace_log_begin("encode_image", "Vision", NULL);

    ggml_trace_log_begin("set_input_tensor", "Vision", NULL);
    Ort::Value input_tensor = d.vision_engine->set_input_tensor_from_memory(data, len, width, height);
    ggml_trace_log_end("set_input_tensor", "Vision", NULL);

    ggml_trace_log_begin("vision_session_run", "Vision", NULL);
    std::vector<float> result = d.vision_engine->run_session(input_tensor);
    ggml_trace_log_end("vision_session_run", "Vision", NULL);

    ggml_trace_log_end("encode_image", "Vision", NULL);
    ggml_profile_flush_tls();
    return result;
}

int64_t smt_vision_context::hidden_size() const {
    return pimpl_->config.hidden_size;
}

int32_t smt_vision_context::input_width() const {
    return pimpl_->config.input_width;
}

int32_t smt_vision_context::input_height() const {
    return pimpl_->config.input_height;
}

int64_t smt_vision_context::vocab_size() const {
    return 0;
}

const std::string & smt_vision_context::token_embedding_path() const {
    static const std::string empty;
    return empty;
}

const std::string & smt_vision_context::architecture() const {
    return pimpl_->arch_name;
}

const smt_vision_preprocess_config & smt_vision_context::preprocess_config() const {
    return pimpl_->config.preprocess_config;
}
