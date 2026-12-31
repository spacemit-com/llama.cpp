#include "smt-vision-graph.h"

namespace smt_media {

vision_import import_vision_gguf(const std::string & path) {
    vision_weights weights(path);
    const auto projector = weights.string("clip.projector_type");
    if (!weights.flag("clip.has_vision_encoder")) {
        throw std::runtime_error("GGUF has no vision encoder");
    }
    if (projector == "qwen3vl_merger") {
        return import_qwen(weights);
    }
    if (projector == "minicpmo5" || projector == "minicpmo5_5") {
        return import_minicpm(weights);
    }
    if (projector == "fastvlm") {
        return import_fastvlm(weights);
    }
    throw std::runtime_error("Unsupported vision projector: " + projector);
}

}  // namespace smt_media
