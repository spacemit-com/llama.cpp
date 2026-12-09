> [!IMPORTANT]
> This document describes how to build and run llama.cpp with the SpacemiT SMT backend enabled.
>
> To develop a new multimodal model (how to split a HF VLM into GGUF + ONNX and
> extend the SMT inference pipeline), see
> [spacemit-mtmd-model-development.md](spacemit-mtmd-model-development.md).

## Build

Run the commands from the repository root. The Linux build options and dependency versions below follow [the SpacemiT MTMD workflow](../.github/workflows/build-spacemit-mtmd.yml) and its [shared variables](../.github/variables.env).

To build with SMT support, you need:

- the SpacemiT RISC-V toolchain
- `RISCV_ROOT_PATH` pointing to that toolchain
- the SpacemiT spine-runtime (spert) package unpacked locally
- `SPERT_DIR` pointing to the unpacked spine-runtime directory
- the SpacemiT ORT package unpacked locally
- `SPACEMIT_ORT_DIR` pointing to the unpacked ORT directory

Download and unpack the required packages:

```bash
wget https://github.com/spacemit-com/toolchain/releases/download/v1.1.2/spacemit-toolchain-linux-glibc-x86_64-v1.1.2.tar.xz
wget https://github.com/spacemit-com/spine-runtime/releases/download/0.6.3/spine-runtime.riscv64.0.6.3.tar.gz
wget https://github.com/spacemit-com/onnxruntime/releases/download/2.0.6/spacemit-ort.riscv64.2.0.6.tar.gz

mkdir -p spacemit_toolchain
tar -xJf spacemit-toolchain-linux-glibc-x86_64-v1.1.2.tar.xz -C spacemit_toolchain --strip-components=1
tar -xzf spine-runtime.riscv64.0.6.3.tar.gz
tar -xzf spacemit-ort.riscv64.2.0.6.tar.gz
```

The standalone `ggml-spacemit` backend is enabled with `-DGGML_SPACEMIT=ON`. The CI configuration also enables `-DGGML_CPU_RISCV64_SPACEMIT=ON` for the existing SpacemiT CPU kernels; the two options can be used together.

`SPERT_DIR` must contain `include/` and `lib/`. `SPACEMIT_ORT_DIR` must contain `include/`, `lib/`, and `samples/`.

Then build:

```bash
export RISCV_ROOT_PATH=${PWD}/spacemit_toolchain
export SPERT_DIR=${PWD}/spine-runtime.riscv64.0.6.3
export SPACEMIT_ORT_DIR=${PWD}/spacemit-ort.riscv64.2.0.6

cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SPACEMIT=ON \
    -DGGML_CPU_RISCV64_SPACEMIT=ON \
    -DGGML_CPU_REPACK=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_CURL=OFF \
    -DGGML_RVV=ON \
    -DGGML_RV_ZVFH=ON \
    -DGGML_RV_ZFH=ON \
    -DGGML_RV_ZICBOP=ON \
    -DGGML_RV_ZIHINTPAUSE=ON \
    -DGGML_RV_ZBA=ON \
    -DCMAKE_INSTALL_PREFIX=build/installed \
    -DCMAKE_TOOLCHAIN_FILE=${PWD}/cmake/riscv64-spacemit-linux-gnu-gcc.cmake \
    -DLLAMA_SERVER_SMT_MTMD=ON \
    -DSPACEMIT_ORT_DIR=${SPACEMIT_ORT_DIR} \
    -DSPERT_DIR=${SPERT_DIR}

cmake --build build --parallel "$(nproc)" --config Release

cmake --install build --config Release
```

## Run

After installation, you can start `llama-server` with SMT vision like this:

```bash
./build/installed/bin/llama-server \
  -m multimodal_llm_files/fastvlm-text-0.5B-Q4_1.gguf \
  --vision-backend smt \
  --smt-config-dir ./multimodal_llm_files/ \
  -t 8 \
  --host 0.0.0.0 \
  --port 8080 \
  --warmup
```
