#include "smt-vision-graph.h"

#include <algorithm>
#include <cmath>

namespace smt_media {
namespace {

class fastvlm_graph : public vision_graph {
    std::string conv(const std::string & x, const std::string & w, const std::string & b, int k, int stride, int groups) {
        node_attrs a;
        a.integer("group", groups);
        a.integers("kernel_shape", {k, k});
        a.integers("strides", {stride, stride});
        a.integers("pads", shape(4, k / 2));
        return node("Conv", {x, w, b}, std::move(a));
    }

    std::string conv(const std::string & x, const std::string & p, int in, int out, int k = 1, int stride = 1, int groups = 1) {
        const auto w = weight(p + ".weight", {out, in / groups, k, k});
        return conv(x, w, weight(p + ".bias", {out}), k, stride, groups);
    }

    std::string gelu(const std::string & x) {
        return node("Gelu", {x});
    }

    std::string residual(const std::string & x, const std::string & y, const std::string & p, int c) {
        return node("Add", {x, node("Mul", {weight(p, {c, 1, 1}), y})});
    }

    std::string conv_ffn(const std::string & x, const std::string & p, int c) {
        auto kernel = load(p + "conv.conv.weight", {c, 1, 7, 7});
        auto bias = load(p + "conv.bn.bias", {c});
        const auto gamma = load(p + "conv.bn.weight", {c});
        const auto mean = load(p + "conv.bn.running_mean", {c});
        const auto var = load(p + "conv.bn.running_var", {c});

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
        const auto y = conv(x, initializer(p + "weight", std::move(kernel)), initializer(p + "bias", std::move(bias)), 7, 1, c);
        return conv(gelu(conv(y, p + "fc1", c, 4 * c)), p + "fc2", 4 * c, c);
    }

    std::string attention(const std::string & x, const std::string & p, int c) {
        auto y = node("LayerNormalization", {transpose(x, {0, 2, 3, 1}), weight(p + "norm.weight", {c}), weight(p + "norm.bias", {c})});
        y = reshape(y, {1, -1, c});

        const std::string mixer = p + "token_mixer.";
        const auto w = weight(mixer + "qkv.weight", {3 * c, c});
        y = node("MatMul", {y, transpose(w, {1, 0})});
        y = transpose(reshape(y, {1, -1, 3, c / 32, 32}), {2, 0, 3, 1, 4});
        auto qkv = split(y, {1, 1, 1}, 0);
        for (auto & t : qkv) {
            t = squeeze(t, {0});
        }
        const auto q = node("Mul", {qkv[0], scalar(1.0f / std::sqrt(32.0f))});
        const auto k = transpose(qkv[1], {0, 1, 3, 2});
        const auto probs = node("Softmax", {node("MatMul", {q, k})});
        y = transpose(node("MatMul", {probs, qkv[2]}), {0, 2, 1, 3});
        y = linear(reshape(y, {-1, c}), mixer + "proj", c, c);
        y = transpose(reshape(y, {1, -1, c}), {0, 2, 1});
        return residual(x, node("Reshape", {y, node("Shape", {x})}), p + "layer_scale_1", c);
    }

  public:
    explicit fastvlm_graph(const vision_weights & weights) : vision_graph(weights, 17) {}

    Ort::Model build() {
        auto x = node("Mul", {pixels({1, -1, 896}), scalar(1.0f / 255.0f)});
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
        auto se = node("GlobalAveragePool", {x});
        se = node("Relu", {conv(se, "v.conv_exp.se.reduce", 3072, 192)});
        se = node("Sigmoid", {conv(se, "v.conv_exp.se.expand", 192, 3072)});
        x = gelu(node("Mul", {x, se}));
        x = transpose(reshape(x, {1, 3072, -1}), {0, 2, 1});
        x = gelu(linear(reshape(x, {-1, 3072}), "mm.0", 3072, 896));
        x = linear(x, "mm.2", 896, 896);
        return finish(reshape(x, {1, -1, 896}));
    }
};

}  // namespace

vision_import import_fastvlm(vision_weights & weights) {
    if (weights.number("clip.vision.image_size") != 512 || weights.number("clip.vision.projection_dim") != 896 ||
        weights.tensor_count() != 588) {
        throw std::runtime_error("Expected FastVLM-0.5B vision GGUF (512 px, 896 features)");
    }
    weights.require_f16();
    return {fastvlm_graph(weights).build(), "LlavaQwen2ForCausalLM", 64, 576, 896, {}};
}

}  // namespace smt_media
