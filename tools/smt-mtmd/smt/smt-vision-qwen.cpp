#include "smt-vision-graph.h"

#include <algorithm>
#include <cmath>

namespace smt_media {
namespace {

struct qwen_layout {
    int channels;
    int blocks;
    int heads;
    int ffn;
    int projection;
    int grid;
    std::vector<int> mergers;
    bool folded_rope;

    int head_dim() const { return channels / heads; }
    int output_width() const { return projection * (1 + (int) mergers.size()); }
    bool has_merger(int layer) const {
        return std::binary_search(mergers.begin(), mergers.end(), layer);
    }
};

std::vector<int> read_mergers(const vision_weights & weights, int blocks) {
    const char * name = "clip.vision.is_deepstack_layers";
    const auto * flags = weights.has_key(name) ? static_cast<const uint8_t *>(weights.array(name, GGUF_TYPE_BOOL, blocks)) : nullptr;
    std::vector<int> layers;
    for (int i = 0; i < blocks; ++i) {
        const auto p = "v.deepstack." + std::to_string(i) + ".";
        int count = 0;
        for (const auto * part : {"norm", "fc1", "fc2"}) {
            count += weights.has_tensor(p + part + ".weight");
            count += weights.has_tensor(p + part + ".bias");
        }
        if ((count != 0 && count != 6) || (flags && (flags[i] != 0) != (count == 6))) {
            throw std::runtime_error("Inconsistent Qwen DeepStack tensors at layer " + std::to_string(i));
        }
        if (count == 6) {
            layers.push_back(i);
        }
    }
    return layers;
}

qwen_layout read_layout(const vision_weights & weights) {
    const auto channels   = weights.number("clip.vision.embedding_length");
    const auto blocks     = weights.number("clip.vision.block_count");
    const auto heads      = weights.number("clip.vision.attention.head_count");
    const auto ffn        = weights.number("clip.vision.feed_forward_length");
    const auto projection = weights.number("clip.vision.projection_dim");
    const auto image_size = weights.number("clip.vision.image_size");
    const auto patch      = weights.number("clip.vision.patch_size");
    const auto merge      = weights.number("clip.vision.spatial_merge_size");
    const bool small = channels == 768 && blocks == 12 && heads == 12 && ffn == 3072 && projection == 1024;
    const bool dense = channels == 1024 && blocks == 24 && heads == 16 && ffn == 4096 && (projection == 2048 || projection == 2560);
    const bool moe   = channels == 1152 && blocks == 27 && heads == 16 && ffn == 4304 && projection == 2048;
    if ((!small && !dense && !moe) || image_size != 768 || patch != 16 || merge != 2 ||
        !weights.flag("clip.use_gelu") || weights.real("clip.vision.attention.layer_norm_epsilon") != 1e-6f) {
        throw std::runtime_error("Unsupported Qwen vision layout");
    }
    for (const char * name : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        const auto * rgb = static_cast<const float *>(weights.array(name, GGUF_TYPE_FLOAT32, 3));
        if (rgb[0] != 0.5f || rgb[1] != 0.5f || rgb[2] != 0.5f) {
            throw std::runtime_error("Unsupported Qwen RGB normalization");
        }
    }
    auto layers = read_mergers(weights, (int) blocks);
    if (layers.size() != (moe ? 3u : 0u) || weights.tensor_count() != 12 * blocks + 10 + 6 * (int) layers.size()) {
        throw std::runtime_error("Unsupported Qwen merger layout or tensor count");
    }
    return {(int) channels, (int) blocks, (int) heads, (int) ffn, (int) projection,
            (int) (image_size / patch), std::move(layers), small};
}

struct qwen_positions final : vision_positions {
    Ort::Value table;
    int grid;
    int head_dim;
    bool folded_rope;

    qwen_positions(Ort::Value value, const qwen_layout & layout) :
        table(std::move(value)), grid(layout.grid), head_dim(layout.head_dim()), folded_rope(layout.folded_rope) {}

    size_t input_count() const override { return folded_rope ? 4 : 3; }
    std::vector<Ort::Value> make_inputs(int32_t width, int32_t height) const override;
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
        patch = concat({patch, patch}, 1);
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
        node_attrs gemm;
        gemm.integer("transB", 1);
        return node("Gemm", {reshape(patch, {-1, 1536}), initializer(id(), std::move(kernel)),
                           weight("v.patch_embd.bias", {c})}, std::move(gemm));
    }

    std::string norm(const std::string & x, const std::string & p, int c) {
        node_attrs a;
        a.real("epsilon", 1e-6f);
        return node("LayerNormalization", {x, weight(p + ".weight", {c}), weight(p + ".bias", {c})}, std::move(a));
    }

    std::string attention(const std::string & x, const std::string & p, int c,
                          const std::string & cos, const std::string & sin) {
        const int d = layout.head_dim();
        const auto qkv = reshape(linear(x, p + "attn_qkv", c, 3 * c), {-1, 3, layout.heads, d});
        auto parts = split(qkv, {1, 1, 1}, 1);
        for (int i = 0; i < 3; ++i) {
            auto & t = parts[i];
            t = reshape(t, {-1, layout.heads, d});
            if (i < 2) {
                const auto v = split(t, {d / 2, d / 2}, 2);
                const auto rot = concat({node("Neg", {v[1]}), v[0]}, 2);
                t = node("Add", {node("Mul", {t, cos}), node("Mul", {rot, sin})});
            }
            t = reshape(transpose(t, {1, 0, 2}), {1, layout.heads, -1, d});
        }
        const auto scale = scalar(1.0f / std::sqrt(std::sqrt((float) d)));
        const auto q = node("Mul", {parts[0], scale});
        const auto k = node("Mul", {transpose(parts[1], {0, 1, 3, 2}), scale});
        const auto probs = node("Softmax", {node("MatMul", {q, k})});
        const auto out = transpose(node("MatMul", {probs, parts[2]}), {0, 2, 1, 3});
        return linear(reshape(out, {-1, c}), p + "attn_out", c, c);
    }

    std::string merger(const std::string & x, int layer) {
        const int c = layout.channels;
        if (layer < 0) {
            auto y = reshape(norm(x, "v.post_ln", c), {-1, 4 * c});
            y = node("Gelu", {linear(y, "mm.0", 4 * c, 4 * c)});
            return linear(y, "mm.2", 4 * c, layout.projection);
        }
        const auto p = "v.deepstack." + std::to_string(layer) + ".";
        auto y = norm(reshape(x, {-1, 4 * c}), p + "norm", 4 * c);
        y = node("Gelu", {linear(y, p + "fc1", 4 * c, 4 * c)});
        return linear(y, p + "fc2", 4 * c, layout.projection);
    }

  public:
    qwen_graph(const vision_weights & weights, qwen_layout layout) : vision_graph(weights, 20), layout(layout) {}

    vision_import build() {
        const int c = layout.channels;
        const auto rgb = pixels({-1, layout.output_width()});
        const auto fp16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        const shape rope = {-1, 1, layout.head_dim()};
        input("position", {-1, c}, fp16);
        if (layout.folded_rope) {
            input("cosines", rope, fp16);
            input("sines", rope, fp16);
        } else {
            input("angles", rope, fp16);
        }
        const auto offset = scalar(127.5f);
        const auto normalized = node("Div", {node("Sub", {rgb, offset}), offset});
        auto x = node("Add", {patches(normalized, c), "position"});
        const auto cos = layout.folded_rope ? "cosines" : node("Cos", {"angles"});
        const auto sin = layout.folded_rope ? "sines" : node("Sin", {"angles"});
        names features;
        for (int i = 0; i < layout.blocks; ++i) {
            const auto p = "v.blk." + std::to_string(i) + ".";
            x = node("Add", {x, attention(norm(x, p + "ln1", c), p, c, cos, sin)});
            auto y = linear(norm(x, p + "ln2", c), p + "ffn_up", c, layout.ffn);
            node_attrs a;
            a.text("approximate", "tanh");
            y = node("Gelu", {y}, std::move(a));
            x = node("Add", {x, linear(y, p + "ffn_down", layout.ffn, c)});
            if (layout.has_merger(i)) {
                features.push_back(merger(x, i));
            }
        }
        auto output = merger(x, -1);
        if (!features.empty()) {
            // DeepStack extends each token row, with the final projection first.
            features.insert(features.begin(), output);
            output = concat(features, 1);
        }
        auto table = load("v.position_embd.weight", {layout.grid * layout.grid, c});
        return {finish(output), "Qwen3VL", 32, 46 * 46, layout.output_width(),
                std::make_unique<qwen_positions>(std::move(table), layout)};
    }
};

std::vector<Ort::Value> qwen_positions::make_inputs(int32_t width, int32_t height) const {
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
        const float fy = y * float(grid - 1) / (gh - 1);
        const float fx = x * float(grid - 1) / (gw - 1);
        const int y0 = static_cast<int>(fy);
        const int x0 = static_cast<int>(fx);
        const float dy = fy - y0;
        const float dx = fx - x0;
        for (int k = 0; k < 4; ++k) {
            const int row = std::min(grid - 1, y0 + k / 2);
            const int col = std::min(grid - 1, x0 + k % 2);
            const float w = half((k < 2 ? 1 - dy : dy) * (k % 2 ? dx : 1 - dx)).ToFloat();
            for (int j = 0; j < c; ++j) {
                const float v = src[(row * grid + col) * c + j].ToFloat();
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

}  // namespace

vision_import import_qwen(const vision_weights & weights) {
    return qwen_graph(weights, read_layout(weights)).build();
}

}  // namespace smt_media
