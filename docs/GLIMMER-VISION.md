# Glimmer 1.5 vision

## Native RTX 5060M CUDA encoder (recommended on Blackwell)

For NVIDIA RTX 5060M (`sm_120`) GPUs, Scoria provides a standalone native CUDA
vision library (`libscoria_glimmer_vision_5060m.so`) with zero `llama.cpp` or
`libmtmd.so` runtime dependency. It parses the `mmproj-Muse-Glimmer*.gguf` file
directly, performs Lanczos-3 preprocessing on CPU, and runs the 50-layer ViT
and adapter MLP using NVRTC + cuBLASLt (and optional PTX 8.7 NVFP4).

```sh
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSCORIA_CUDA=ON
cmake --build build --target scoria-serve scoria_glimmer_vision_5060m -j16
```

Select it with `--vision-device 5060m` (when `libscoria_glimmer_vision_5060m.so`
is next to `scoria-serve`, `tools/serve.py` automatically prefers it and falls
back to `libscoria_glimmer_vision.so` if absent). You can persist the default
for `scoria ui` via `scoria config --vision-device 5060m`.

Precision mode is controlled by `SCORIA_GLIMMER_VISION_MODE`:

- `fp8` (default): cuBLASLt FP8 E4M3 across patch embed, all 50 ViT blocks, and adapter MLP
- `bf16`: cuBLASLt BF16 Tensor Cores across all layers (reference precision check)
- `nvfp4`: PTX 8.7 `mxf4nvf4` `m16n8k64` across all 50 ViT blocks, FP8 for patch embed and adapter MLP

## CPU / llama.cpp mtmd adapter

For CPU encoding or Vulkan offload, Scoria uses llama.cpp's mtmd library.
The language model and optional DFlash draft stay in the Scoria HIP worker.
The encoder runs on CPU by default.

Build a Glimmer-capable llama.cpp checkout with shared libraries. These commands
assume sibling checkouts and run from the Scoria directory. Set GGML_VULKAN to
OFF for a CPU-only build. Use matching llama.cpp headers and shared libraries.

```sh
cmake -S ../llama.cpp -B ../llama.cpp/build-vk -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON
cmake --build ../llama.cpp/build-vk --target mtmd -j4
cmake -S . -B build -DSCORIA_LLAMA_DIR="$PWD/../llama.cpp" \
    -DSCORIA_MTMD_LIB_DIR="$PWD/../llama.cpp/build-vk/bin"
cmake --build build --target scoria-serve scoria_glimmer_vision -j4
```

The Unsloth Q8_0 projector at revision
`3fd47b689ebdc2e160b537717cae869a85e1811a` uses the label
`muse-glimmer-1.5`. For llama.cpp checkouts that only recognize
`muse-glimmer`, the local compatibility change in
`tools/mtmd/mtmd-model.cpp` is the following line immediately before
`model.proj_type = projector_type_from_string(proj_type);`. Apply it before
building mtmd if the loader reports an unknown projector type.

```cpp
if (proj_type == "muse-glimmer-1.5") proj_type = "muse-glimmer";
```

The Python server needs NumPy and Pillow in addition to the Glimmer tokenizer
dependencies. Pass the matching projector explicitly or place a single
`mmproj-Muse-Glimmer*.gguf` beside the text GGUF.

```sh
python tools/serve.py "$MODEL" --ctx 524288 --model-id muse-glimmer-1.5-30b \
    --dflash "$DRAFT" --mmproj "$PROJECTOR"
```

Add `--vision-device 5060m` to use the native CUDA library (or the RTX 5060
Laptop GPU in the linked ggml backend when only `libscoria_glimmer_vision.so`
is present). Startup fails if the requested device is absent. Use
`--no-vision` for text only. Check `/v1/models` for the vision capability.
Pi's Scoria model entry should list both `text` and `image` as inputs when
vision is enabled. Send images as OpenAI image_url content parts with data URLs.

## Sharing a single RX 7900 XTX

Build the Vulkan adapter above and start with `--vision-device xtx`. Leave
at least 3 GiB free for vision. Reduce the text context or choose CPU vision
if the adapter reports insufficient memory. The projector loads on the first
embedding cache miss, handles all remaining images in that request, then
releases its Vulkan context before text processing resumes. This includes
time spent fetching subsequent remote images, so prefer data URLs. Fully
cached requests skip the upload. A single uncached image still pays for
one upload. Rebuild `scoria_glimmer_vision` after updating the Python
frontend to enable grouping with an older installation.

To compare both modes on the same adapter with RAM and disk caches off,
run the following command while the GPU is idle.

```sh
python bench/glimmer_vision_hot.py "$MODEL" "$PROJECTOR"
```

On an RX 7900 XTX with a Q8_0 projector, four synthetic images at mixed
resolutions took 4.380 s with separate loads and 1.482 s with grouping
(2.96× in one run). Prompt IDs, row hashes and embedding bytes matched
exactly. A cold single image took 1.582 s. The driver reported about
1,996 MiB used immediately after release and 35–36 MiB one second later
for both single and grouped calls, versus 26 MiB before the first encode.
The benchmark measures image preparation alone, without the HIP text worker.
