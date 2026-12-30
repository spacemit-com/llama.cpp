#include "smt-vision-graph.h"
#include "smt-vision-wrapper.h"
#include "mtmd-image.h"
#include "wuffs/wuffs-image.h"

#include <algorithm>
#include <cmath>

namespace smt_media {
namespace {

constexpr int channels   = 1152;
constexpr int heads      = 16;
constexpr int ffn        = 4304;
constexpr int output_dim = 2048;
constexpr int blocks     = 27;
constexpr int image_size = 448;
constexpr int patch      = 14;
constexpr int stride     = 4 * patch;
constexpr int buckets    = 70;

struct minicpm_positions final : vision_positions {
    Ort::Value table;

    explicit minicpm_positions(Ort::Value value) : table(std::move(value)) {}

    size_t input_count() const override { return 2; }

    std::vector<Ort::Value> make_inputs(int32_t width, int32_t height) const override {
        if (width <= 0 || height <= 0 || width % stride || height % stride || int64_t(width) * height > INT32_MAX) {
            throw std::invalid_argument("MiniCPM-o expects a 56-pixel grid");
        }
        const int gw = width / patch;
        const int gh = height / patch;
        const shape dims = {gw * gh, channels};
        Ort::AllocatorWithDefaultOptions alloc;
        auto pos = Ort::Value::CreateTensor<half>(alloc, dims.data(), dims.size());
        auto * dst = pos.GetTensorMutableData<half>();
        const auto * src = table.GetTensorData<half>();
        // The two nested 2x2 mergers use the same patch order as patches().
        for (int y = 0; y < gh; y += 4) {
            for (int x = 0; x < gw; x += 4) {
                for (int group = 0; group < 4; ++group) {
                    for (int i = 0; i < 4; ++i) {
                        const int row = (y + group / 2 * 2 + i / 2) * buckets / gh;
                        const int col = (x + group % 2 * 2 + i % 2) * buckets / gw;
                        std::copy_n(src + (row * buckets + col) * channels, channels, dst);
                        dst += channels;
                    }
                }
            }
        }
        std::vector<Ort::Value> inputs;
        inputs.emplace_back(nullptr);
        inputs.push_back(std::move(pos));
        return inputs;
    }
};

class minicpm_graph : public vision_graph {
    const bool swapped;
    const int merger_layer;
    const float eps;

    std::string patches(const std::string & x) {
        // Order patches by output cell, 2x2 window, then position within the window.
        const auto rows = reshape(x, {-1, stride, 0, 3});
        auto tiles = reshape(rows, {0, 4, patch, -1, 4, patch, 3});
        tiles = transpose(tiles, {0, 3, 1, 4, 6, 2, 5});
        constexpr int dim = 3 * patch * patch;
        tiles = transpose(reshape(tiles, {-1, 2, 2, 2, 2, dim}), {0, 1, 3, 2, 4, 5});
        const auto kernel = weight("v.patch_embd.weight", {channels, 3, patch, patch});
        node_attrs a;
        a.integer("transB", 1);
        return node("Gemm", {reshape(tiles, {-1, dim}), reshape(kernel, {channels, dim}),
                             weight("v.patch_embd.bias", {channels})}, std::move(a));
    }

    std::string norm(const std::string & x, const std::string & p, int c = channels) {
        node_attrs a;
        a.real("epsilon", eps);
        return node("LayerNormalization", {x, weight(p + ".weight", {c}), weight(p + ".bias", {c})}, std::move(a));
    }

    std::string attention(const std::string & x, const std::string & p, bool window) {
        constexpr int d = channels / heads;
        const auto y = norm(x, p + "ln1");
        const auto project = [&](const char * name) {
            auto z = linear(y, p + name, channels, channels);
            z = reshape(z, {window ? -1 : 1, window ? 4 : -1, heads, d});
            return transpose(z, {0, 2, 1, 3});
        };
        const auto scale = scalar(1.0f / std::sqrt(std::sqrt((float) d)));
        const auto q = node("Mul", {project("attn_q"), scale});
        const auto k = node("Mul", {transpose(project("attn_k"), {0, 1, 3, 2}), scale});
        const auto probs = node("Softmax", {node("MatMul", {q, k})});
        const auto out = transpose(node("MatMul", {probs, project("attn_v")}), {0, 2, 1, 3});
        return node("Add", {x, linear(reshape(out, {-1, channels}), p + "attn_out", channels, channels)});
    }

    std::string gelu(const std::string & x) {
        node_attrs a;
        a.text("approximate", "tanh");
        return node("Gelu", {x}, std::move(a));
    }

    std::string merge_windows(const std::string & input) {
        const std::string p = "v.vit_merger.";
        const auto x = attention(input, p, true);
        node_attrs a;
        a.integer("keepdims", 0);
        const auto mean = node("ReduceMean", {reshape(x, {-1, 4, channels}), constant({1})}, std::move(a));
        auto y = norm(reshape(x, {-1, 4 * channels}), p + "ds_ln", 4 * channels);
        y = gelu(linear(y, p + "ds_ffn_up", 4 * channels, 4 * ffn));
        return node("Add", {mean, linear(y, p + "ds_ffn_down", 4 * ffn, channels)});
    }

  public:
    minicpm_graph(const vision_weights & w, int layer) :
        vision_graph(w, 20), swapped(w.first_dim("v.blk.0.ffn_down.weight") == channels),
        merger_layer(layer), eps(w.real("clip.vision.attention.layer_norm_epsilon")) {}

    vision_import build() {
        if (!(eps > 0.0f) || !std::isfinite(eps)) {
            throw std::runtime_error("Invalid MiniCPM-o layer normalization epsilon");
        }
        const auto rgb = pixels({-1, output_dim});
        input("position", {-1, channels}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        const auto offset = scalar(127.5f);
        const auto normalized = node("Div", {node("Sub", {rgb, offset}), offset});
        auto x = node("Add", {patches(normalized), "position"});
        for (int i = 0; i < blocks; ++i) {
            const auto p = "v.blk." + std::to_string(i) + ".";
            x = attention(x, p, false);
            auto y = norm(x, p + "ln2");
            y = gelu(linear(y, p + (swapped ? "ffn_down" : "ffn_up"), channels, ffn));
            x = node("Add", {x, linear(y, p + (swapped ? "ffn_up" : "ffn_down"), ffn, channels)});
            if (i == merger_layer) {
                x = merge_windows(x);
            }
        }
        x = reshape(norm(x, "v.post_ln"), {-1, 4 * channels});
        x = norm(x, "mm.input_norm", 4 * channels);
        x = node("Gelu", {linear(x, "mm.up", 4 * channels, 4 * channels)});
        x = linear(x, "mm.down", 4 * channels, output_dim);
        auto table = load("v.position_embd.weight", {buckets * buckets, channels});
        return {finish(x), "MiniCPMO", stride, 128, output_dim, std::make_unique<minicpm_positions>(std::move(table))};
    }
};

}  // namespace

vision_import import_minicpm(const vision_weights & w) {
    const auto projection = w.number("clip.vision.projection_dim");
    const int layer = *static_cast<const int32_t *>(w.array("clip.vision.wa_layer_indexes", GGUF_TYPE_INT32, 1));
    const int64_t expected = blocks * 16 + 27 + (w.has_tensor("v.tok_embd_sep") ? 1 : 0);
    if (w.tensor_count() != expected || w.number("clip.vision.image_size") != image_size || w.number("clip.vision.patch_size") != patch ||
        w.number("clip.vision.projector.scale_factor") != 4 || w.number("clip.vision.embedding_length") != channels ||
        w.number("clip.vision.block_count") != blocks || w.number("clip.vision.attention.head_count") != heads ||
        w.number("clip.vision.feed_forward_length") != ffn || !w.flag("clip.use_gelu") ||
        (w.has_key("clip.vision.max_slice_nums") && w.number("clip.vision.max_slice_nums") != 9) ||
        (projection != 0 && projection != output_dim) || layer < 0 || layer >= blocks) {
        throw std::runtime_error("Unsupported MiniCPM-o 5.5 vision layout");
    }
    for (const char * key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        const auto * values = static_cast<const float *>(w.array(key, GGUF_TYPE_FLOAT32, 3));
        if (values[0] != 0.5f || values[1] != 0.5f || values[2] != 0.5f) {
            throw std::runtime_error("Unexpected MiniCPM-o 5.5 image normalization");
        }
    }
    return minicpm_graph(w, layer).build();
}

}  // namespace smt_media

std::vector<float> smt_vision_context::encode_minicpm(const std::vector<uint8_t> & data,
                                                       const std::vector<float> & separators,
                                                       std::vector<mtmd_decoder_pos> & positions, int32_t & n_pos) {
    int width = 0, height = 0;
    std::unique_ptr<uint8_t, decltype(&wuffs_image_free)> rgb(
        wuffs_image_load_rgb_from_memory(data.data(), data.size(), &width, &height), wuffs_image_free);
    if (!rgb || width <= 0 || height <= 0 || int64_t(width) * height > INT32_MAX / 3) {
        throw std::invalid_argument("Invalid MiniCPM-o image");
    }
    mtmd_image_u8 img;
    img.set_size({width, height}, false);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto * pixel = rgb.get() + (y * width + x) * 3;
            img.set_pixel(x, y, {pixel[0], pixel[1], pixel[2]});
        }
    }
    rgb.reset();
    mtmd_hparams hp;
    hp.image_size = smt_media::image_size;
    hp.patch_size = smt_media::patch;
    hp.n_merge = 4;
    hp.image_pad_rf = PAD_NONE;
    auto canvas = mtmd_image_preprocessor_minicpmv(hp).preprocess_canvas(img);
    const size_t dim = hidden_size();
    std::vector<float> out;
    out.reserve(canvas.positions.size() * dim);
    for (size_t i = 0; i < canvas.tiles.size(); ++i) {
        const auto & tile = canvas.tiles[i];
        const auto & pixels = tile.get_ro_buf();
        const auto size = tile.get_size();
        auto features = encode_image_mem(pixels.data(), pixels.size(), size.width, size.height);
        const auto stride = preprocess_config().image_stride;
        if (features.size() != dim * (size.width / stride) * (size.height / stride)) {
            throw std::runtime_error("MiniCPM-o tile and vision token counts do not match");
        }
        out.insert(out.end(), features.begin(), features.end());
        for (int row : canvas.suffixes[i]) {
            if (row < 0 || size_t(row + 1) * dim > separators.size()) {
                throw std::runtime_error("Missing MiniCPM-o separator embedding");
            }
            const auto start = separators.begin() + row * dim;
            out.insert(out.end(), start, start + dim);
        }
    }
    if (out.size() != canvas.positions.size() * dim) {
        throw std::runtime_error("MiniCPM-o canvas and vision token counts do not match");
    }
    positions = std::move(canvas.positions);
    n_pos = canvas.n_pos;
    return out;
}
