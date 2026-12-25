# SMT vision GGUF importer

Build [llama-server with SMT](../../docs/spacemit-mtmd.md) using an ONNX Runtime package with the Model Editor API. The importer loads a standalone vision GGUF and builds the encoder and projector as an in-memory ONNX graph once per session. The text GGUF still runs through llama.cpp.

## FastVLM-0.5B F16

Use the text GGUF with a matching standalone F16 `mmproj.gguf` containing both the vision encoder and the projector. The examples use `mmproj.gguf` as the filename. Pass the actual path of the downloaded file.

The importer expects the FastVLM-0.5B tensor layout with `v.` names for the vision encoder and `mm.` names for the projector, including `v.patch_embed.0.reparam_conv.weight`, `mm.0.weight` and `mm.2.weight`. It checks the following GGUF metadata.

| Key | Expected value |
| --- | --- |
| `general.architecture` | `clip` |
| `general.type` | `mmproj` |
| `clip.projector_type` | `fastvlm` |
| `clip.vision.image_size` | `512` |
| `clip.vision.projection_dim` | `896` |

The importer folds inference batch normalization into the depthwise kernels on load. The existing FastVLM preprocessing produces a 512 x 512 RGB image in CHW order with float32 values in [0, 1]. The graph returns 64 embeddings of width 896. Quantized vision weights, other projector layouts and combined text and vision checkpoints are unsupported.

## Run

Run the server with the SMT backend and the paths to both GGUF files.

```sh
export GGML_SPACEMIT_BACKEND=1
llama-server -m fastvlm-text-0.5B-Q4_1.gguf --device SPACEMIT0 -ngl 99 \
    --media-backend smt --mmproj mmproj.gguf -t 8 -np 1 -c 4096
```

With `--media-backend smt` or `auto`, `--smt-config-dir` takes precedence over both an explicit `--mmproj` and a projector automatically selected by `-hf`. The server uses the configured model even when another projector is available. An invalid configuration does not fall back to that projector.

Without `--smt-config-dir`, use `--media-backend smt --mmproj mmproj.gguf` to run the importer with four EP threads and QuickGELU disabled. In this case `auto` selects native mtmd for a projector. Explicit `--media-backend mtmd` always uses native mtmd.

To configure a vision GGUF, set `vision_model.model_path` to the relative GGUF path in the existing FastVLM `config.json`. Keep `architectures` set to `["LlavaQwen2ForCausalLM"]` and `text_model.hidden_size` set to 896. Existing `ep_config` values, including the thread count and affinity, take precedence over the defaults. An ONNX path continues to load the exported model.

```sh
llama-server -m fastvlm-text-0.5B-Q4_1.gguf --device SPACEMIT0 -ngl 99 \
    --media-backend smt --smt-config-dir . -t 8 -np 1 -c 4096
```

Check for `[SMT][vision] imported GGUF` followed by `Spacemit EP enabled` in the startup log.
