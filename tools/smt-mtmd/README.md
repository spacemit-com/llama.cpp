# SMT vision GGUF importer

Build [llama-server with SMT](../../docs/spacemit-mtmd.md) using an ONNX Runtime package with the Model Editor API. The importer loads a standalone vision GGUF and builds the encoder and projector as an in-memory ONNX graph once per session. The text GGUF still runs through llama.cpp.

## Input and weights

FastVLM, Qwen and MiniCPM-o GGUF files produce a dynamic graph with a UINT8 RGB input of shape `[1, H, W, 3]`. The same session accepts different image sizes. The server resizes the image and the graph applies normalization. The importer ignores `input_size`, `input_width` and `input_height` in the configuration. File-based ONNX models keep their existing preprocessing, input layout and resolution settings.

| Vision GGUF | Alignment | Default token range | Visual tokens at width W and height H |
| --- | ---: | --- | --- |
| FastVLM-0.5B | 64 pixels | 8 to 576 | `(W / 64) * (H / 64)` |
| Qwen3.5 and Qwen3-VL | 32 pixels | 8 to 2116 | `(W / 32) * (H / 32)` |
| MiniCPM-o 5.5 | 56 pixels | up to 128 per tile | `(W / 56) * (H / 56)` per tile, plus separators |

For FastVLM and Qwen, use `--image-min-tokens` and `--image-max-tokens` to control the target range per image. The server uses the mtmd resize policy to fit the source aspect ratio to the model's grid, even when neither option is set. Rounding may change the token count. The maximum takes priority. Leave enough context for all images, the prompt and the reply. When passing raw RGB bytes to `encode_image_mem` for a GGUF model, supply the aligned width and height.

The loader reads GGUF metadata first, then reads each tensor into an ORT initializer or a temporary buffer for a layout conversion. Large initializers use ORT-owned external data to avoid another copy into the serialized tensor representation. The importer closes the file after graph construction and releases the model after session creation. The execution provider controls packing and the lifetime of runtime weights. Combined text and vision checkpoints and quantized vision weights are unsupported.

## MiniCPM-o 5.5 image input

Use the text and vision files from [OpenBMB/MiniCPM-o-5_5-gguf](https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-gguf). Run from the model directory.

```sh
llama-server -m MiniCPM-o-5_5-Q4_K_M.gguf --device SPACEMIT0 -ngl 99 \
    --media-backend smt --mmproj vision/MiniCPM-o-5_5-vision-F16.gguf \
    -c 4096 -np 1 -b 1024 -ub 256 -t 8 -tb 8 -fa on --jinja --reasoning off
```

The SMT importer accepts `minicpmo5` and `minicpmo5_5` projectors with two 2x2 merges and a 2048-wide output. The original OpenBMB file omits `general.type` and the four separator embeddings. The server reads the separators from the paired text model. For the original `qwen35moe` text GGUF named `MiniCPM-o-5_5`, the default RoPE section order is `zyxt`. An explicit GGUF section order takes precedence.

Send standard `image_url` content parts to `/v1/chat/completions`. The mtmd MiniCPM preprocessor creates an overview and up to nine slices, using a target resolution of 448 pixels. Each tile runs through the same SMT session. The canvas positions and separators cover the full group. `--image-max-tokens` limits each tile and can reject a tile if set too low. This path supports images and text only.

## Qwen3.5 and Qwen3-VL

Use a standalone vision GGUF with `clip.projector_type` set to `qwen3vl_merger`, 16-pixel patches and 2x2 spatial merging. F16, BF16 and F32 tensors can coexist in the file. The importer converts BF16 and F32 weights to FP16 in chunks at load time. The text model can have a different precision.

| Model | Vision width | Blocks | Embedding width for the server |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 768 | 12 | 1024 |
| Qwen3.5-2B | 1024 | 24 | 2048 |
| Qwen3.5-4B | 1024 | 24 | 2560 |
| Qwen3-VL-30B-A3B | 1152 | 27 | 8192 |

```sh
llama-server -m qwen3_5_2b-text-q41.gguf --device SPACEMIT0 \
    --media-backend smt --mmproj mmproj-F16.gguf \
    --image-min-tokens 8 --image-max-tokens 576 -t 8 -np 1 -c 4096
```

Both 512 x 288 and 288 x 512 yield 144 tokens, with different position grids. The graph normalizes RGB with `(x - 127.5) / 127.5` and groups patches. The importer keeps the learned position table and caches the interpolated positions and rotary inputs for the last grid. Qwen3-VL-30B-A3B concatenates the main projection and DeepStack projections from blocks 8, 16 and 24 in each token row.

For `--smt-config-dir`, set `vision_model.model_path` to the GGUF file and use the embedding width above for `text_model.hidden_size`.

A Qwen3.5-2B configuration can use this `config.json`.

```json
{
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "vision_model": {
    "model_path": "./mmproj-F16.gguf"
  },
  "text_model": {
    "hidden_size": 2048
  }
}
```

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

The importer folds inference batch normalization into the depthwise kernels on load. The graph scales RGB pixels by 1/255 and transposes to NCHW before the first ONNX Conv. Attention restores each feature map using its actual spatial dimensions. Global average pooling computes channel weights over the entire final grid.

The 512 in the GGUF metadata identifies the supported checkpoint. With the default budget, a 512 x 512 image yields 64 embeddings and a 1536 x 1536 image yields 576. Each embedding has width 896. Use `--image-max-tokens 64` to limit the cost of larger images.

## Run

Run the server with the SMT backend and the paths to both GGUF files.

```sh
export GGML_SPACEMIT_BACKEND=1
llama-server -m fastvlm-text-0.5B-Q4_1.gguf --device SPACEMIT0 \
    --media-backend smt --mmproj mmproj.gguf -t 8 -np 1 -c 4096
```

With `--media-backend smt` or `auto`, `--smt-config-dir` takes precedence over both an explicit `--mmproj` and a projector automatically selected by `-hf`. The server uses the configured model even when another projector is available. An invalid configuration does not fall back to that projector.

Without `--smt-config-dir`, use `--media-backend smt --mmproj mmproj.gguf` to run the importer with four EP threads. FastVLM disables QuickGELU by default. In this case `auto` selects native mtmd for a projector. Explicit `--media-backend mtmd` always uses native mtmd.

To configure a vision GGUF, set `vision_model.model_path` to the relative GGUF path in the existing FastVLM `config.json`. Keep `architectures` set to `["LlavaQwen2ForCausalLM"]` and `text_model.hidden_size` set to 896. Existing `ep_config` values, including the thread count and affinity, take precedence over the defaults. An ONNX path continues to load the exported model.

```sh
llama-server -m fastvlm-text-0.5B-Q4_1.gguf --device SPACEMIT0 \
    --media-backend smt --smt-config-dir . -t 8 -np 1 -c 4096
```

Check for `[SMT][vision] imported GGUF` followed by `Spacemit EP enabled` in the startup log.
