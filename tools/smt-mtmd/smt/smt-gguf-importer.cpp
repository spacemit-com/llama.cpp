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

class vision_weights {
    std::unique_ptr<FILE, int (*)(FILE *)> file;
    gguf_context_ptr ctx;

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
    }

    std::string string(const char * name) const {
        return gguf_get_val_str(ctx.get(), key(name, GGUF_TYPE_STRING));
    }

    uint32_t number(const char * name) const {
        return gguf_get_val_u32(ctx.get(), key(name, GGUF_TYPE_UINT32));
    }

    void read(const std::string & name, const shape & dims, half * dst, size_t count) const {
        const auto id = gguf_find_tensor(ctx.get(), name.c_str());
        if (id < 0) {
            throw std::runtime_error("Missing vision GGUF tensor: " + name);
        }
        if (gguf_get_tensor_type(ctx.get(), id) != GGML_TYPE_F16) {
            throw std::runtime_error("FastVLM requires F16 weights: " + name);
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
        if (base > limit || offset > limit - base || gguf_get_tensor_size(ctx.get(), id) != count * sizeof(half) ||
            std::fseek(file.get(), static_cast<long>(base + offset), SEEK_SET) != 0 ||
            std::fread(dst, sizeof(half), count, file.get()) != count) {
            throw std::runtime_error("Cannot read vision GGUF tensor: " + name);
        }
    }
};

void integer(attrs & a, const char * name, int64_t value) {
    a.emplace_back(name, &value, 1, ORT_OP_ATTR_INT);
}

void integers(attrs & a, const char * name, const shape & values) {
    a.emplace_back(name, values.data(), static_cast<int>(values.size()), ORT_OP_ATTR_INTS);
}

Ort::ValueInfo port(const char * name, const shape & dims) {
    Ort::TensorTypeAndShapeInfo tensor(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, dims);
    return Ort::ValueInfo(name, Ort::TypeInfo::CreateTensorInfo(tensor.GetConst()).GetConst());
}

class fastvlm_graph {
    const vision_weights &           weights;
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
        Ort::Node node(type, type == "Gelu" ? "com.microsoft" : "", id(), inputs, outputs, a);
        graph.AddNode(node);
        return outputs.front();
    }

    std::string add(const std::string & name, Ort::Value value) {
        graph.AddInitializer(name, value, false);
        return name;
    }

    std::string constant(const shape & data) {
        const int64_t size = data.size();
        auto value = Ort::Value::CreateTensor<int64_t>(allocator, &size, 1);
        std::copy(data.begin(), data.end(), value.GetTensorMutableData<int64_t>());
        return add(id(), std::move(value));
    }

    Ort::Value load(const std::string & name, const shape & dims) {
        auto t = Ort::Value::CreateTensor<half>(allocator, dims.data(), dims.size());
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

    std::string linear(const std::string & x, const std::string & p, int in, int out) {
        attrs a;
        integer(a, "transB", 1);
        return op("Gemm", {x, weight(p + ".weight", {out, in}), weight(p + ".bias", {out})}, std::move(a));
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

    std::string attention(const std::string & x, const std::string & p, int c, int side) {
        const int n = side * side;
        auto y = op("LayerNormalization", {transpose(x, {0, 2, 3, 1}), weight(p + "norm.weight", {c}), weight(p + "norm.bias", {c})});
        y = reshape(y, {1, n, c});

        const std::string mixer = p + "token_mixer.";
        const auto w = weight(mixer + "qkv.weight", {3 * c, c});
        y = op("MatMul", {y, transpose(w, {1, 0})});
        y = transpose(reshape(y, {1, n, 3, c / 32, 32}), {2, 0, 3, 1, 4});
        names qkv = {id(), id(), id()};
        attrs split;
        integer(split, "axis", 0);
        op("Split", {y, constant({1, 1, 1})}, std::move(split), qkv);
        const auto axis = constant({0});
        for (auto & t : qkv) {
            t = op("Squeeze", {t, axis});
        }
        auto scale = Ort::Value::CreateTensor<half>(allocator, nullptr, 0);
        *scale.GetTensorMutableData<half>() = half(1.0f / std::sqrt(32.0f));
        const auto q = op("Mul", {qkv[0], add(id(), std::move(scale))});
        const auto k = transpose(qkv[1], {0, 1, 3, 2});
        const auto probs = op("Softmax", {op("MatMul", {q, k})});
        y = transpose(op("MatMul", {probs, qkv[2]}), {0, 2, 1, 3});
        y = linear(reshape(y, {n, c}), mixer + "proj", c, c);
        y = transpose(reshape(y, {1, n, c}), {0, 2, 1});
        return residual(x, reshape(y, {1, c, side, side}), p + "layer_scale_1", c);
    }

  public:
    explicit fastvlm_graph(const vision_weights & weights) : weights(weights) {}

    Ort::Model build() {
        std::vector<Ort::ValueInfo> inputs, outputs;
        inputs.push_back(port("pixel_values", {1, 3, 512, 512}));
        outputs.push_back(port("image_embeds", {1, 64, 896}));
        graph.SetInputs(inputs);
        graph.SetOutputs(outputs);

        attrs to_half;
        integer(to_half, "to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        auto x = op("Cast", {"pixel_values"}, std::move(to_half));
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
                x = use_attn ? attention(x, p, c, 128 >> stage) : conv(x, p + "token_mixer.reparam_conv", c, c, 3, 1, c);
                const auto y = conv_ffn(x, p + "convffn.", c);
                x = residual(x, y, p + (use_attn ? "layer_scale_2" : "layer_scale"), c);
            }
            ++layer;
        }

        x = conv(x, "v.conv_exp.reparam_conv", 1536, 3072, 3, 1, 1536);
        attrs pool;
        integers(pool, "kernel_shape", {8, 8});
        integers(pool, "strides", {8, 8});
        auto se = op("AveragePool", {x}, std::move(pool));
        se = op("Relu", {conv(se, "v.conv_exp.se.reduce", 3072, 192)});
        se = op("Sigmoid", {conv(se, "v.conv_exp.se.expand", 192, 3072)});
        x = gelu(op("Mul", {x, se}));
        x = transpose(reshape(x, {1, 3072, 64}), {0, 2, 1});
        x = gelu(linear(reshape(x, {64, 3072}), "mm.0", 3072, 896));
        x = linear(x, "mm.2", 896, 896);
        attrs to_float;
        integer(to_float, "to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        op("Cast", {reshape(x, {1, 64, 896})}, std::move(to_float), {"image_embeds"});

        Ort::Model model({{"", 17}, {"com.microsoft", 1}});
        model.AddGraph(graph);
        return model;
    }
};

}  // namespace

vision_import import_vision_gguf(const std::string & path) {
    vision_weights weights(path);
    if (weights.string("general.architecture") != "clip" || weights.string("general.type") != "mmproj" ||
        weights.string("clip.projector_type") != "fastvlm" || weights.number("clip.vision.image_size") != 512 ||
        weights.number("clip.vision.projection_dim") != 896) {
        throw std::runtime_error("Expected FastVLM-0.5B vision GGUF (512 px, 896 features)");
    }
    return {fastvlm_graph(weights).build(), "LlavaQwen2ForCausalLM", 512, 896};
}

}  // namespace smt_media
