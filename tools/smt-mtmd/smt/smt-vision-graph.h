#pragma once

#include "smt-gguf-importer.h"
#include "smt-gguf-weights.h"
#include "smt-onnx-graph.h"

namespace smt_media {

class vision_graph : protected onnx_graph {
    const vision_weights & weights;

  protected:
    vision_graph(const vision_weights & source, int opset) : onnx_graph(opset), weights(source) {}

    Ort::Value load(const std::string & name, const shape & dims) {
        auto t = fp16_tensor(dims);
        weights.read(name, dims, t.GetTensorMutableData<half>(), t.GetTensorTypeAndShapeInfo().GetElementCount());
        return t;
    }

    std::string weight(const std::string & name, const shape & dims) {
        return initializer(name, load(name, dims));
    }

    std::string linear(const std::string & x, const std::string & p, int in, int out) {
        node_attrs a;
        a.integer("transB", 1);
        return node("Gemm", {x, weight(p + ".weight", {out, in}), weight(p + ".bias", {out})}, std::move(a));
    }

    std::string pixels(const shape & dims) {
        input("pixel_values", {1, -1, -1, 3}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
        output("image_embeds", dims, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        return cast("pixel_values", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    }

    Ort::Model finish(const std::string & x) {
        cast(x, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "image_embeds");
        return onnx_graph::finish();
    }
};

vision_import import_fastvlm(vision_weights & weights);
vision_import import_minicpm(const vision_weights & weights);
vision_import import_qwen(const vision_weights & weights);

}  // namespace smt_media
