#include "smt-onnx-graph.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace smt_media {

void node_attrs::integer(const char * name, int64_t value) {
    values.emplace_back(name, &value, 1, ORT_OP_ATTR_INT);
}

void node_attrs::integers(const char * name, const shape & data) {
    values.emplace_back(name, data.data(), static_cast<int>(data.size()), ORT_OP_ATTR_INTS);
}

void node_attrs::real(const char * name, float value) {
    values.emplace_back(name, &value, 1, ORT_OP_ATTR_FLOAT);
}

void node_attrs::text(const char * name, const char * value) {
    values.emplace_back(name, value, static_cast<int>(std::strlen(value)), ORT_OP_ATTR_STRING);
}

static Ort::ValueInfo port(const std::string & name, const shape & dims, ONNXTensorElementDataType type) {
    Ort::TensorTypeAndShapeInfo tensor(type, dims);
    return Ort::ValueInfo(name, Ort::TypeInfo::CreateTensorInfo(tensor.GetConst()).GetConst());
}

void onnx_graph::input(const std::string & name, const shape & dims, ONNXTensorElementDataType type) {
    inputs.push_back(port(name, dims, type));
}

void onnx_graph::output(const std::string & name, const shape & dims, ONNXTensorElementDataType type) {
    outputs.push_back(port(name, dims, type));
}

std::string onnx_graph::id() {
    return "smt_" + std::to_string(next_id++);
}

void onnx_graph::insert(const std::string & type, const names & args, const names & results, node_attrs attrs) {
    Ort::Node op(type, type == "Gelu" && opset < 20 ? "com.microsoft" : "", id(), args, results, attrs.values);
    graph.AddNode(op);
}

std::string onnx_graph::node(const std::string & type, const names & args, node_attrs attrs) {
    const auto result = id();
    insert(type, args, {result}, std::move(attrs));
    return result;
}

names onnx_graph::split(const std::string & x, const shape & lengths, int axis) {
    names results;
    for (size_t i = 0; i < lengths.size(); ++i) {
        results.push_back(id());
    }
    node_attrs attrs;
    attrs.integer("axis", axis);
    insert("Split", {x, constant(lengths)}, results, std::move(attrs));
    return results;
}

std::string onnx_graph::concat(const names & values, int axis) {
    node_attrs attrs;
    attrs.integer("axis", axis);
    return node("Concat", values, std::move(attrs));
}

std::string onnx_graph::squeeze(const std::string & x, const shape & axes) {
    return node("Squeeze", {x, constant(axes)});
}

std::string onnx_graph::cast(const std::string & x, ONNXTensorElementDataType type, const std::string & result) {
    node_attrs attrs;
    attrs.integer("to", type);
    if (result.empty()) {
        return node("Cast", {x}, std::move(attrs));
    }
    insert("Cast", {x}, {result}, std::move(attrs));
    return result;
}

// Model Editor requires at least 128 bytes for external data. Leave shape constants and scalars inline.
static constexpr size_t external_min_bytes = 128;

Ort::Value onnx_graph::fp16_tensor(const shape & dims) {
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

std::string onnx_graph::initializer(const std::string & name, Ort::Value value) {
    const bool external = value.GetTensorSizeInBytes() >= external_min_bytes;
    graph.AddInitializer(name, value, external);
    return name;
}

std::string onnx_graph::constant(const shape & data) {
    const int64_t size = data.size();
    auto value = Ort::Value::CreateTensor<int64_t>(allocator, &size, 1);
    std::copy(data.begin(), data.end(), value.GetTensorMutableData<int64_t>());
    return initializer(id(), std::move(value));
}

std::string onnx_graph::reshape(const std::string & x, const shape & dims) {
    return node("Reshape", {x, constant(dims)});
}

std::string onnx_graph::transpose(const std::string & x, const shape & perm) {
    node_attrs a;
    a.integers("perm", perm);
    return node("Transpose", {x}, std::move(a));
}

std::string onnx_graph::scalar(float x) {
    auto t = Ort::Value::CreateTensor<half>(allocator, nullptr, 0);
    *t.GetTensorMutableData<half>() = half(x);
    return initializer(id(), std::move(t));
}

Ort::Model onnx_graph::finish() {
    graph.SetInputs(inputs);
    graph.SetOutputs(outputs);
    Ort::Model model({{"", opset}, {"com.microsoft", 1}});
    model.AddGraph(graph);
    return model;
}

}  // namespace smt_media
