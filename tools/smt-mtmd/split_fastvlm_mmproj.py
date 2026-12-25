"""Extract a FastVLM-0.5B F16 vision sidecar from gguf-org/fastvlm-gguf."""

import argparse
from pathlib import Path

import gguf


def split(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    reader = gguf.GGUFReader(source)
    tensors = {}
    for tensor in reader.tensors:
        name = tensor.name
        if name.startswith("model.vision_tower.vision_tower.model."):
            name = "v." + name[len("model.vision_tower.vision_tower.model."):]
            if name == "v.head.proj" or name.endswith(".num_batches_tracked"):
                continue
        elif name.startswith("model.mm_projector."):
            name = "mm." + name[len("model.mm_projector."):]
        else:
            continue
        if tensor.tensor_type != gguf.GGMLQuantizationType.F16:
            raise ValueError(f"Expected F16 tensor: {tensor.name}")
        tensors[name] = tensor.data

    required = {
        "v.patch_embed.0.reparam_conv.weight": (96, 3, 3, 3),
        "v.conv_exp.reparam_conv.weight": (3072, 1, 3, 3),
        "mm.0.weight": (896, 3072),
        "mm.2.weight": (896, 896),
    }
    if any(name not in tensors or tensors[name].shape != dims for name, dims in required.items()):
        raise ValueError("Expected the combined FastVLM-0.5B checkpoint with vision tower and projector")

    writer = gguf.GGUFWriter(output, "clip")
    writer.add_type("mmproj")
    writer.add_bool("clip.has_vision_encoder", True)
    writer.add_string("clip.projector_type", "fastvlm")
    writer.add_uint32("clip.vision.image_size", 512)
    writer.add_uint32("clip.vision.projection_dim", 896)
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    split(args.source, args.output)
