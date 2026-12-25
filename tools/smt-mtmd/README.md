# FastVLM-0.5B F16 vision GGUF

Build [llama-server with SMT](../../docs/spacemit-mtmd.md) using an ONNX Runtime package with the Model Editor API. The importer builds the vision encoder and projector in memory once per session. The image path uses the existing FastVLM RGB preprocessing (512 x 512, CHW, float32 in [0, 1]) and returns 64 embeddings of width 896. The text GGUF still runs through llama.cpp.

## Prepare the projector

The [FastVLM-0.5B F16 checkpoint](https://huggingface.co/gguf-org/fastvlm-gguf/blob/54f3bab9929892d642139c61335e6dc655a619e0/fastvlm-0.5b-f16.gguf) combines text and vision weights. Run this once on the host from the repository root with the gguf-py dependencies installed.

```sh
PYTHONPATH=gguf-py python3 tools/smt-mtmd/split_fastvlm_mmproj.py \
    fastvlm-0.5b-f16.gguf mmproj-F16.gguf
```

The script copies the F16 vision and projection tensors without converting their values. It omits the classification head and batch counters. The SMT layout shortens the original prefixes `model.vision_tower.vision_tower.model.` and `model.mm_projector.` to `v.` and `mm.` to fit GGML tensor names. It uses `general.architecture=clip`, `general.type=mmproj`, `clip.projector_type=fastvlm`, `clip.vision.image_size=512`, and `clip.vision.projection_dim=896`.

This layout is specific to FastVLM-0.5B. Quantized vision weights, other projector types and the combined checkpoint are unsupported as direct inputs. The importer folds inference batch normalization into the depthwise kernels on load.

## Run

Copy the two GGUF files to the board and use the SMT backend explicitly.

```sh
export GGML_SPACEMIT_BACKEND=1
llama-server -m fastvlm-text-0.5B-Q4_1.gguf --device SPACEMIT0 -ngl 99 \
    --media-backend smt --mmproj mmproj-F16.gguf -t 8 -np 1 -c 4096
```

With `--media-backend auto`, an explicit `--mmproj` still selects native mtmd. With `--media-backend smt`, an explicit `--mmproj` takes precedence over `vision_model.model_path` in an optional `--smt-config-dir`. Without a configuration file the importer uses four EP threads and disables QuickGELU.

To use the configuration alone, set `vision_model.model_path` to the relative GGUF path in the existing FastVLM `config.json`. Keep `architectures` set to `["LlavaQwen2ForCausalLM"]` and `text_model.hidden_size` set to 896. Existing `ep_config` values, including the thread count and affinity, take precedence over the defaults. An ONNX path continues to load the exported model.

```sh
llama-server -m fastvlm-text-0.5B-Q4_1.gguf --device SPACEMIT0 -ngl 99 \
    --media-backend smt --smt-config-dir . -t 8 -np 1 -c 4096
```

Check for `[SMT][vision] imported GGUF` followed by `Spacemit EP enabled` in the startup log.
