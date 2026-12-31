#pragma once

#include "onnxruntime_cxx_api.h"

#include <cstdint>
#include <string>
#include <vector>

namespace smt_media {

using shape = std::vector<int64_t>;
using names = std::vector<std::string>;
using half  = Ort::Float16_t;

struct node_attrs {
    std::vector<Ort::OpAttr> values;
    void integer(const char * name, int64_t value);
    void integers(const char * name, const shape & data);
    void real(const char * name, float value);
    void text(const char * name, const char * value);
};

class onnx_graph {
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::Graph graph;
    int opset;
    int next_id = 0;
    std::vector<Ort::ValueInfo> inputs;
    std::vector<Ort::ValueInfo> outputs;

    void insert(const std::string & type, const names & args, const names & results, node_attrs attrs);

  public:
    explicit onnx_graph(int version) : opset(version) {}

    std::string id();
    void input(const std::string & name, const shape & dims, ONNXTensorElementDataType type);
    void output(const std::string & name, const shape & dims, ONNXTensorElementDataType type);
    std::string node(const std::string & type, const names & args, node_attrs attrs = {});
    names split(const std::string & x, const shape & lengths, int axis);
    std::string concat(const names & values, int axis);
    std::string reshape(const std::string & x, const shape & dims);
    std::string transpose(const std::string & x, const shape & perm);
    std::string squeeze(const std::string & x, const shape & axes);
    std::string cast(const std::string & x, ONNXTensorElementDataType type, const std::string & result = {});
    std::string constant(const shape & data);
    std::string scalar(float value);
    Ort::Value fp16_tensor(const shape & dims);
    std::string initializer(const std::string & name, Ort::Value value);
    Ort::Model finish();
};

}  // namespace smt_media
