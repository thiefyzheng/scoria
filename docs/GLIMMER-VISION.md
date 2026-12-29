# Glimmer 1.5 vision

Scoria uses llama.cpp's mtmd library for Glimmer image preprocessing and projection.
The language model and optional DFlash draft stay in the Scoria HIP worker.
The encoder runs on CPU by default. CUDA is optional.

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

Add `--vision-device 5060m` to select the RTX 5060 Laptop GPU in the linked
ggml backend. Startup fails if the requested device is absent. Use
`--no-vision` for text only. Check `/v1/models` for the vision capability.
Pi's Scoria model entry should list both `text` and `image` as inputs when
vision is enabled. Send images as OpenAI image_url content parts with data URLs.
