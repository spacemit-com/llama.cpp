#include "smt-gguf-importer.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace smt_media {
namespace {

using shape = std::vector<int64_t>;
using names = std::vector<std::string>;
using attrs = std::vector<Ort::OpAttr>;
using half  = Ort::Float16_t;

struct qwen_layout {
    int channels;
    int blocks;
    int heads;
    int ffn;
    int projection;
    bool deepstack;

    int head_dim() const { return channels / heads; }
    int output_width() const { return projection * (deepstack ? 4 : 1); }
    bool fold_rope() const { return channels == 768; }
    bool has_merger(int layer) const { return deepstack && (layer == 8 || layer == 16 || layer == 24); }
};

class vision_weights {
    std::unique_ptr<FILE, int (*)(FILE *)> file;
    gguf_context_ptr ctx;
    std::string projector;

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
        if (string("general.architecture") != "clip" || string("general.type") != "mmproj") {
            throw std::runtime_error("Expected a standalone vision GGUF");
        }
        projector = string("clip.projector_type");
    }

    const std::string & projector_type() const {
        return projector;
    }

    std::string string(const char * name) const {
        return gguf_get_val_str(ctx.get(), key(name, GGUF_TYPE_STRING));
    }

    uint32_t number(const char * name) const {
        return gguf_get_val_u32(ctx.get(), key(name, GGUF_TYPE_UINT32));
    }

    qwen_layout read_qwen_layout() const {
        const auto hidden = number("clip.vision.projection_dim");
        const auto width  = number("clip.vision.embedding_length");
        qwen_layout layout;
        if (hidden == 1024) {
            layout = {768, 12, 12, 3072, 1024, false};
        } else if (hidden == 2048 && width == 1152) {
            layout = {1152, 27, 16, 4304, 2048, true};
        } else if (hidden == 2048 || hidden == 2560) {
            layout = {1024, 24, 16, 4096, (int) hidden, false};
        } else {
            throw std::runtime_error("Unsupported Qwen vision projection width");
        }
        if (number("clip.vision.image_size") != 768 || number("clip.vision.patch_size") != 16 ||
            number("clip.vision.spatial_merge_size") != 2 || width != (uint32_t) layout.channels ||
            number("clip.vision.attention.head_count") != (uint32_t) layout.heads ||
            number("clip.vision.block_count") != (uint32_t) layout.blocks ||
            number("clip.vision.feed_forward_length") != (uint32_t) layout.ffn ||
            !gguf_get_val_bool(ctx.get(), key("clip.has_vision_encoder", GGUF_TYPE_BOOL)) ||
            !gguf_get_val_bool(ctx.get(), key("clip.use_gelu", GGUF_TYPE_BOOL)) ||
            gguf_get_n_tensors(ctx.get()) != 12 * layout.blocks + 10 + (layout.deepstack ? 18 : 0) ||
            gguf_get_val_f32(ctx.get(), key("clip.vision.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32)) != 1e-6f) {
            throw std::runtime_error("Unsupported Qwen vision layout");
        }
        const auto layers = gguf_find_key(ctx.get(), "clip.vision.is_deepstack_layers");
        if (layers >= 0) {
            if (gguf_get_kv_type(ctx.get(), layers) != GGUF_TYPE_ARRAY ||
                gguf_get_arr_type(ctx.get(), layers) != GGUF_TYPE_BOOL ||
                gguf_get_arr_n(ctx.get(), layers) != (size_t) layout.blocks) {
                throw std::runtime_error("Invalid Qwen DeepStack metadata");
            }
            const auto * flags = static_cast<const uint8_t *>(gguf_get_arr_data(ctx.get(), layers));
            for (int i = 0; i < layout.blocks; ++i) {
                if ((flags[i] != 0) != layout.has_merger(i)) {
                    throw std::runtime_error("Unexpected Qwen DeepStack layer");
                }
            }
        }
        for (const auto * field : {"clip.vision.image_mean", "clip.vision.image_std"}) {
            const auto id = key(field, GGUF_TYPE_ARRAY);
            if (gguf_get_arr_type(ctx.get(), id) != GGUF_TYPE_FLOAT32 || gguf_get_arr_n(ctx.get(), id) != 3) {
                throw std::runtime_error("Invalid Qwen RGB normalization");
            }
            const auto * rgb = static_cast<const float *>(gguf_get_arr_data(ctx.get(), id));
            if (rgb[0] != 0.5f || rgb[1] != 0.5f || rgb[2] != 0.5f) {
                throw std::runtime_error("Unsupported Qwen RGB normalization");
            }
        }
        return layout;
    }

    void read(const std::string & name, const shape & dims, half * dst, size_t count) const {
        const auto id = gguf_find_tensor(ctx.get(), name.c_str());
        if (id < 0) {
            throw std::runtime_error("Missing vision GGUF tensor: " + name);
        }
        const auto type = gguf_get_tensor_type(ctx.get(), id);
        if (projector == "fastvlm" && type != GGML_TYPE_F16) {
            throw std::runtime_error("FastVLM requires F16 weights: " + name);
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
        for (size_t i = 0; i < count; i += chunk) {
            const size_t n = std::min(chunk, count - i);
            void * data = type == GGML_TYPE_F32 ? static_cast<void *>(fp32) : static_cast<void *>(bf16);
            if (std::fread(data, size, n, file.get()) != n) {
                throw std::runtime_error("Cannot read vision GGUF tensor: " + name);
            }
            if (type == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(bf16, fp32, n);
            }
            for (size_t j = 0; j < n; ++j) {
                dst[i + j] = half(fp32[j]);
            }
        }
    }
};

void integer(attrs & a, const char * name, int64_t value) {
    a.emplace_back(name, &value, 1, ORT_OP_ATTR_INT);
}

void integers(attrs & a, const char * name, const shape & values) {
    a.emplace_back(name, values.data(), static_cast<int>(values.size()), ORT_OP_ATTR_INTS);
}

Ort::ValueInfo port(const char * name, const shape & dims, ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    Ort::TensorTypeAndShapeInfo tensor(type, dims);
    return Ort::ValueInfo(name, Ort::TypeInfo::CreateTensorInfo(tensor.GetConst()).GetConst());
}

class vision_graph {
  protected:
    vision_graph(const vision_weights & weights, int opset) : weights(weights), opset(opset) {}

    const vision_weights &           weights;
    const int                        opset;
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::Graph                       graph;
    int                              next_id = 0;

    std::string id() {
        return "smt_" + std::to_string(next_id++);
    }

    std::string op(const std::string & type, const names & inputs, attrs a = {}, names outputs = {}) {
        if (outputs.empty()) {
            outputs.push_back(id());
        }
        Ort::Node node(type, type == "Gelu" && opset < 20 ? "com.microsoft" : "", id(), inputs, outputs, a);
        graph.AddNode(node);
        return outputs.front();
    }

    // Model Editor requires at least 128 bytes for external data. Leave shape constants and scalars inline.
    static constexpr size_t external_min_bytes = 128;

    Ort::Value fp16_tensor(const shape & dims) {
        size_t bytes = sizeof(half);
        for (int64_t dim : dims) {
            if (dim <= 0 || static_cast<uint64_t>(dim) > std::numeric_limits<size_t>::max() / bytes) {
                throw std::runtime_error("Invalid vision tensor size");
            }
            bytes *= static_cast<size_t>(dim);
        }
        if (bytes < external_min_bytes) {
            return Ort::Value::CreateTensor<half>(allocator, dims.data(), dims.size());
        }

        OrtAllocator * owner = allocator;
        auto release = [owner](void * ptr) { owner->Free(owner, ptr); };
        std::unique_ptr<void, decltype(release)> data(owner->Alloc(owner, bytes), release);
        if (!data) {
            throw std::bad_alloc();
        }
        auto tensor = Ort::Value::CreateTensor(owner, data.get(), bytes, dims.data(), dims.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        data.release();
        return tensor;
    }

    std::string add(const std::string & name, Ort::Value value) {
        const bool external = value.GetTensorSizeInBytes() >= external_min_bytes;
        graph.AddInitializer(name, value, external);
        return name;
    }

    std::string constant(const shape & data) {
        const int64_t size = data.size();
        auto value = Ort::Value::CreateTensor<int64_t>(allocator, &size, 1);
        std::copy(data.begin(), data.end(), value.GetTensorMutableData<int64_t>());
        return add(id(), std::move(value));
    }

    Ort::Value load(const std::string & name, const shape & dims) {
        auto t = fp16_tensor(dims);
        weights.read(name, dims, t.GetTensorMutableData<half>(), t.GetTensorTypeAndShapeInfo().GetElementCount());
        return t;
    }

    std::string weight(const std::string & name, const shape & dims) {
        return add(name, load(name, dims));
    }

    std::string reshape(const std::string & x, const shape & dims) {
        return op("Reshape", {x, constant(dims)});
    }

    std::string transpose(const std::string & x, const shape & perm) {
        attrs a;
        integers(a, "perm", perm);
        return op("Transpose", {x}, std::move(a));
    }

    std::string linear(const std::string & x, const std::string & p, int in, int out) {
        attrs a;
        integer(a, "transB", 1);
        return op("Gemm", {x, weight(p + ".weight", {out, in}), weight(p + ".bias", {out})}, std::move(a));
    }

    std::string scalar(float x) {
        auto t = Ort::Value::CreateTensor<half>(allocator, nullptr, 0);
        *t.GetTensorMutableData<half>() = half(x);
        return add(id(), std::move(t));
    }

    std::string pixels(const shape & output_shape, const qwen_layout * layout = nullptr) {
        std::vector<Ort::ValueInfo> inputs, outputs;
        inputs.push_back(port("pixel_values", {1, -1, -1, 3}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8));
        if (layout) {
            const auto fp16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
            const shape rope = {-1, 1, layout->head_dim()};
            inputs.push_back(port("position", {-1, layout->channels}, fp16));
            if (layout->fold_rope()) {
                inputs.push_back(port("cosines", rope, fp16));
                inputs.push_back(port("sines", rope, fp16));
            } else {
                inputs.push_back(port("angles", rope, fp16));
            }
        }
        outputs.push_back(port("image_embeds", output_shape));
        graph.SetInputs(inputs);
        graph.SetOutputs(outputs);
        attrs to_half;
        integer(to_half, "to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        return op("Cast", {"pixel_values"}, std::move(to_half));
    }

    Ort::Model finish(const std::string & x) {
        attrs to_float;
        integer(to_float, "to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        op("Cast", {x}, std::move(to_float), {"image_embeds"});
        Ort::Model model({{"", opset}, {"com.microsoft", 1}});
        model.AddGraph(graph);
        return model;
    }
};

class fastvlm_graph : public vision_graph {
    std::string conv(const std::string & x, const std::string & w, const std::string & b, int k, int stride, int groups) {
        attrs a;
        integer(a, "group", groups);
        integers(a, "kernel_shape", {k, k});
        integers(a, "strides", {stride, stride});
        integers(a, "pads", shape(4, k / 2));
        return op("Conv", {x, w, b}, std::move(a));
    }

    std::string conv(const std::string & x, const std::string & p, int in, int out, int k = 1, int stride = 1, int groups = 1) {
        const auto w = weight(p + ".weight", {out, in / groups, k, k});
        return conv(x, w, weight(p + ".bias", {out}), k, stride, groups);
    }

    std::string gelu(const std::string & x) {
        return op("Gelu", {x});
    }

    std::string residual(const std::string & x, const std::string & y, const std::string & p, int c) {
        return op("Add", {x, op("Mul", {weight(p, {c, 1, 1}), y})});
    }

    std::string conv_ffn(const std::string & x, const std::string & p, int c) {
        auto kernel = load(p + "conv.conv.weight", {c, 1, 7, 7});
        auto bias = load(p + "conv.bn.bias", {c});
        const auto gamma = load(p + "conv.bn.weight", {c});
        const auto mean = load(p + "conv.bn.running_mean", {c});
        const auto var = load(p + "conv.bn.running_var", {c});

        // Fold inference batch normalization into each depthwise kernel in FP32.
        auto *       w = kernel.GetTensorMutableData<half>();
        auto *       b = bias.GetTensorMutableData<half>();
        const auto * g = gamma.GetTensorData<half>();
        const auto * m = mean.GetTensorData<half>();
        const auto * v = var.GetTensorData<half>();
        for (int i = 0; i < c; ++i) {
            const float variance = v[i].ToFloat();
            if (variance < 0.0f || !std::isfinite(variance)) {
                throw std::runtime_error("Invalid FastVLM batch normalization variance: " + p);
            }
            const float scale = g[i].ToFloat() / std::sqrt(variance + 1e-5f);
            b[i] = half(b[i].ToFloat() - m[i].ToFloat() * scale);
            for (int j = i * 49; j < (i + 1) * 49; ++j) {
                w[j] = half(w[j].ToFloat() * scale);
            }
        }
        const auto y = conv(x, add(p + "weight", std::move(kernel)), add(p + "bias", std::move(bias)), 7, 1, c);
        return conv(gelu(conv(y, p + "fc1", c, 4 * c)), p + "fc2", 4 * c, c);
    }

    std::string attention(const std::string & x, const std::string & p, int c) {
        auto y = op("LayerNormalization", {transpose(x, {0, 2, 3, 1}), weight(p + "norm.weight", {c}), weight(p + "norm.bias", {c})});
        y = reshape(y, {1, -1, c});

        const std::string mixer = p + "token_mixer.";
        const auto w = weight(mixer + "qkv.weight", {3 * c, c});
        y = op("MatMul", {y, transpose(w, {1, 0})});
        y = transpose(reshape(y, {1, -1, 3, c / 32, 32}), {2, 0, 3, 1, 4});
        names qkv = {id(), id(), id()};
        attrs split;
        integer(split, "axis", 0);
        op("Split", {y, constant({1, 1, 1})}, std::move(split), qkv);
        const auto axis = constant({0});
        for (auto & t : qkv) {
            t = op("Squeeze", {t, axis});
        }
        const auto q = op("Mul", {qkv[0], scalar(1.0f / std::sqrt(32.0f))});
        const auto k = transpose(qkv[1], {0, 1, 3, 2});
        const auto probs = op("Softmax", {op("MatMul", {q, k})});
        y = transpose(op("MatMul", {probs, qkv[2]}), {0, 2, 1, 3});
        y = linear(reshape(y, {-1, c}), mixer + "proj", c, c);
        y = transpose(reshape(y, {1, -1, c}), {0, 2, 1});
        return residual(x, op("Reshape", {y, op("Shape", {x})}), p + "layer_scale_1", c);
    }

  public:
    explicit fastvlm_graph(const vision_weights & weights) : vision_graph(weights, 17) {}

    Ort::Model build() {
        auto x = op("Mul", {pixels({1, -1, 896}), scalar(1.0f / 255.0f)});
        // Standard Conv expects NCHW. ORT can cancel this transpose when lowering Conv to NHWC.
        x = transpose(x, {0, 3, 1, 2});
        x = gelu(conv(x, "v.patch_embed.0.reparam_conv", 3, 96, 3, 2));
        x = gelu(conv(x, "v.patch_embed.1.reparam_conv", 96, 96, 3, 2, 96));
        x = gelu(conv(x, "v.patch_embed.2.reparam_conv", 96, 96));

        const int depths[] = {2, 12, 24, 4, 2};
        int layer = 0;
        for (int stage = 0; stage < 5; ++stage) {
            const int c = 96 << stage;
            const bool use_attn = stage >= 3;
            if (stage > 0) {
                const auto p = "v.network." + std::to_string(layer++) + ".proj.";
                x = gelu(conv(x, p + "0.lkb_reparam", c / 2, c, 7, 2, c / 2));
                x = gelu(conv(x, p + "1.reparam_conv", c, c));
            }
            if (use_attn) {
                x = conv(x, "v.network." + std::to_string(layer++) + ".reparam_conv", c, c, 7, 1, c);
            }
            for (int block = 0; block < depths[stage]; ++block) {
                const auto p = "v.network." + std::to_string(layer) + "." + std::to_string(block) + ".";
                x = use_attn ? attention(x, p, c) : conv(x, p + "token_mixer.reparam_conv", c, c, 3, 1, c);
                const auto y = conv_ffn(x, p + "convffn.", c);
                x = residual(x, y, p + (use_attn ? "layer_scale_2" : "layer_scale"), c);
            }
            ++layer;
        }

        x = conv(x, "v.conv_exp.reparam_conv", 1536, 3072, 3, 1, 1536);
        auto se = op("GlobalAveragePool", {x});
        se = op("Relu", {conv(se, "v.conv_exp.se.reduce", 3072, 192)});
        se = op("Sigmoid", {conv(se, "v.conv_exp.se.expand", 192, 3072)});
        x = gelu(op("Mul", {x, se}));
        x = transpose(reshape(x, {1, 3072, -1}), {0, 2, 1});
        x = gelu(linear(reshape(x, {-1, 3072}), "mm.0", 3072, 896));
        x = linear(x, "mm.2", 896, 896);
        return finish(reshape(x, {1, -1, 896}));
    }
};

class qwen_graph : public vision_graph {
    const qwen_layout layout;

    std::string patches(const std::string & x, int c) {
        // A still image supplies both temporal slices. Merge 2x2 groups in row-major order.
        // Copy W, then H/32 with zero markers so each reshape infers only one spatial dimension.
        const auto rows   = reshape(x, {-1, 32, 0, 3});
        const auto blocks = reshape(rows, {0, 2, 16, -1, 2, 16, 3});
        auto patch = transpose(blocks, {0, 3, 1, 4, 6, 2, 5});
        patch = reshape(patch, {-1, 256});
        attrs concat;
        integer(concat, "axis", 1);
        patch = op("Concat", {patch, patch}, std::move(concat));
        const auto a = load("v.patch_embd.weight", {c, 3, 16, 16});
        const auto b = load("v.patch_embd.weight.1", {c, 3, 16, 16});
        const shape dims = {c, 1536};
        auto kernel = fp16_tensor(dims);
        auto * dst = kernel.GetTensorMutableData<half>();
        const auto * t0 = a.GetTensorData<half>();
        const auto * t1 = b.GetTensorData<half>();
        for (int i = 0; i < c * 3; ++i) {
            std::copy_n(t0 + i * 256, 256, dst + i * 512);
            std::copy_n(t1 + i * 256, 256, dst + i * 512 + 256);
        }
        attrs gemm;
        integer(gemm, "transB", 1);
        return op("Gemm", {reshape(patch, {-1, 1536}), add(id(), std::move(kernel)),
                           weight("v.patch_embd.bias", {c})}, std::move(gemm));
    }

    std::string norm(const std::string & x, const std::string & p, int c) {
        attrs a;
        const float eps = 1e-6f;
        a.emplace_back("epsilon", &eps, 1, ORT_OP_ATTR_FLOAT);
        return op("LayerNormalization", {x, weight(p + ".weight", {c}), weight(p + ".bias", {c})}, std::move(a));
    }

    std::string attention(const std::string & x, const std::string & p, int c,
                          const std::string & cos, const std::string & sin) {
        const int d = layout.head_dim();
        const auto qkv = reshape(linear(x, p + "attn_qkv", c, 3 * c), {-1, 3, layout.heads, d});
        names parts = {id(), id(), id()};
        attrs split;
        integer(split, "axis", 1);
        op("Split", {qkv, constant({1, 1, 1})}, std::move(split), parts);
        for (int i = 0; i < 3; ++i) {
            auto & t = parts[i];
            t = reshape(t, {-1, layout.heads, d});
            if (i < 2) {
                names v = {id(), id()};
                attrs halves;
                integer(halves, "axis", 2);
                op("Split", {t, constant({d / 2, d / 2})}, std::move(halves), v);
                attrs concat;
                integer(concat, "axis", 2);
                const auto rot = op("Concat", {op("Neg", {v[1]}), v[0]}, std::move(concat));
                t = op("Add", {op("Mul", {t, cos}), op("Mul", {rot, sin})});
            }
            t = reshape(transpose(t, {1, 0, 2}), {1, layout.heads, -1, d});
        }
        const auto scale = scalar(1.0f / std::sqrt(std::sqrt((float) d)));
        const auto q = op("Mul", {parts[0], scale});
        const auto k = op("Mul", {transpose(parts[1], {0, 1, 3, 2}), scale});
        const auto probs = op("Softmax", {op("MatMul", {q, k})});
        const auto out = transpose(op("MatMul", {probs, parts[2]}), {0, 2, 1, 3});
        return linear(reshape(out, {-1, c}), p + "attn_out", c, c);
    }

    std::string merger(const std::string & x, int layer) {
        const int c = layout.channels;
        if (layer < 0) {
            auto y = reshape(norm(x, "v.post_ln", c), {-1, 4 * c});
            y = op("Gelu", {linear(y, "mm.0", 4 * c, 4 * c)});
            return linear(y, "mm.2", 4 * c, layout.projection);
        }
        const auto p = "v.deepstack." + std::to_string(layer) + ".";
        auto y = norm(reshape(x, {-1, 4 * c}), p + "norm", 4 * c);
        y = op("Gelu", {linear(y, p + "fc1", 4 * c, 4 * c)});
        return linear(y, p + "fc2", 4 * c, layout.projection);
    }

  public:
    qwen_graph(const vision_weights & weights, qwen_layout layout) : vision_graph(weights, 20), layout(layout) {}

    vision_import build() {
        const int c = layout.channels;
        const auto input = pixels({-1, layout.output_width()}, &layout);
        const auto offset = scalar(127.5f);
        const auto normalized = op("Div", {op("Sub", {input, offset}), offset});
        auto x = op("Add", {patches(normalized, c), "position"});
        const auto cos = layout.fold_rope() ? "cosines" : op("Cos", {"angles"});
        const auto sin = layout.fold_rope() ? "sines" : op("Sin", {"angles"});
        names features;
        for (int i = 0; i < layout.blocks; ++i) {
            const auto p = "v.blk." + std::to_string(i) + ".";
            x = op("Add", {x, attention(norm(x, p + "ln1", c), p, c, cos, sin)});
            auto y = linear(norm(x, p + "ln2", c), p + "ffn_up", c, layout.ffn);
            attrs a;
            a.emplace_back("approximate", "tanh", 4, ORT_OP_ATTR_STRING);
            y = op("Gelu", {y}, std::move(a));
            x = op("Add", {x, linear(y, p + "ffn_down", layout.ffn, c)});
            if (layout.has_merger(i)) {
                features.push_back(merger(x, i));
            }
        }
        auto output = merger(x, -1);
        if (!features.empty()) {
            // DeepStack extends each token row, with the final projection first.
            features.insert(features.begin(), output);
            attrs concat;
            integer(concat, "axis", 1);
            output = op("Concat", features, std::move(concat));
        }
        return {finish(output), "Qwen3VL", 32, 46 * 46, layout.output_width(),
                {load("v.position_embd.weight", {48 * 48, c}), layout.head_dim(), layout.fold_rope()}};
    }
};

}  // namespace

std::vector<Ort::Value> qwen_vision_positions::make_inputs(int32_t width, int32_t height) const {
    const int gw = width / 16;
    const int gh = height / 16;
    const int n = gw * gh;
    const int c = (int) table.GetTensorTypeAndShapeInfo().GetShape()[1];
    const auto * src = table.GetTensorData<half>();
    const shape dims = {n, c};
    const shape rope = {n, 1, head_dim};
    Ort::AllocatorWithDefaultOptions alloc;
    auto pos = Ort::Value::CreateTensor<half>(alloc, dims.data(), dims.size());
    auto angles = Ort::Value::CreateTensor<half>(alloc, rope.data(), rope.size());
    auto * p = pos.GetTensorMutableData<half>();
    auto * dst = angles.GetTensorMutableData<half>();
    const int quarter = head_dim / 4;
    std::vector<float> inv_freq(quarter);
    for (int j = 0; j < quarter; ++j) {
        inv_freq[j] = std::pow(10000.0f, -j / (float) quarter);
    }
    for (int i = 0; i < n; ++i) {
        const int y = (i / 4 / (gw / 2)) * 2 + i / 2 % 2;
        const int x = (i / 4 % (gw / 2)) * 2 + i % 2;
        // Bilinear interpolation of the learned 48x48 grid with aligned corners.
        const float fy = y * 47.0f / (gh - 1);
        const float fx = x * 47.0f / (gw - 1);
        const int y0 = static_cast<int>(fy);
        const int x0 = static_cast<int>(fx);
        const float dy = fy - y0;
        const float dx = fx - x0;
        for (int k = 0; k < 4; ++k) {
            const int row = std::min(47, y0 + k / 2);
            const int col = std::min(47, x0 + k % 2);
            const float w = half((k < 2 ? 1 - dy : dy) * (k % 2 ? dx : 1 - dx)).ToFloat();
            for (int j = 0; j < c; ++j) {
                const float v = src[(row * 48 + col) * c + j].ToFloat();
                const auto term = half(v * w);
                p[j] = k == 0 ? term : half(p[j].ToFloat() + term.ToFloat());
            }
        }
        p += c;
        for (int j = 0; j < head_dim / 2; ++j) {
            dst[i * head_dim + j] = dst[i * head_dim + j + head_dim / 2] = half((j < quarter ? y : x) * inv_freq[j % quarter]);
        }
    }

    std::vector<Ort::Value> inputs;
    inputs.emplace_back(nullptr);
    inputs.push_back(std::move(pos));
    inputs.push_back(std::move(angles));
    // Match the folded FP16 RoPE tables in the 0.8B reference graph.
    if (folded_rope) {
        auto sin = Ort::Value::CreateTensor<half>(alloc, rope.data(), rope.size());
        auto * si = sin.GetTensorMutableData<half>();
        for (int i = 0; i < n * head_dim; ++i) {
            const float angle = dst[i].ToFloat();
            dst[i] = half(std::cos(angle));
            si[i]  = half(std::sin(angle));
        }
        inputs.push_back(std::move(sin));
    }
    return inputs;
}

vision_import import_vision_gguf(const std::string & path) {
    vision_weights weights(path);
    const auto & projector = weights.projector_type();
    if (projector == "qwen3vl_merger") {
        return qwen_graph(weights, weights.read_qwen_layout()).build();
    }
    if (projector != "fastvlm" || weights.number("clip.vision.image_size") != 512 ||
        weights.number("clip.vision.projection_dim") != 896) {
        throw std::runtime_error("Expected FastVLM-0.5B vision GGUF (512 px, 896 features)");
    }
    return {fastvlm_graph(weights).build(), "LlavaQwen2ForCausalLM", 64, 576, 896, {}};
}

}  // namespace smt_media
