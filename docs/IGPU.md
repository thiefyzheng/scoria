# Integrated GPU and Intel NPU vision

Use `--vision-device igpu` to run the vision tower's large matrix products on an integrated GPU. The text worker still uses HIP. CPU vision stays the default.

## Build and run

The optional Linux build needs a Vulkan loader, recent Vulkan-Hpp headers with `VK_KHR_cooperative_matrix`, and a `glslc` that accepts `GL_KHR_cooperative_matrix`. Both shaders are compiled at build time. The portable shader runs on a Vulkan 1.1 integrated GPU with a compute queue and host-visible coherent storage buffers.

```bash
bin/scoria build --igpu -j 4
bin/scoria serve "$model" --vision-device igpu
```

For an existing build, configure with `cmake -S . -B build -DSCORIA_VULKAN_VISION=ON`. Add `-DSCORIA_CUDA=ON` to build the optional RTX encoders too. The UI accepts `bin/scoria ui --vision-device igpu`. For Qwen4, point `--model-dir` at a checkpoint with visual weights or use a pack containing the vision tower. Glimmer and Nano use their respective GGUF projectors. If automatic discovery fails, pass `--mmproj` explicitly.

## Hardware selection

The encoder enumerates integrated GPUs and prefers Intel when multiple devices match. Set `SCORIA_IGPU_NAME` to a case-sensitive substring of the Vulkan device name to select a specific integrated GPU. The startup log identifies the actual device and kernel. Selection fails if no compatible device is visible. Grant the process access to the appropriate render node and install the vendor's Vulkan driver.

* **Intel cooperative matrices.** On supported Intel devices the encoder uses 8-lane subgroups, 8×8×16 FP16 matrix operations and FP32 accumulation. Each subgroup computes a 32×32 projection tile. The Nano and Glimmer attention kernel keeps scores in workgroup memory for up to 1,536 patches per attention window. Longer windows use CPU attention. Glimmer's local and global layers can take different paths within one image.
* **Portable tiled compute.** Other integrated GPUs use packed FP16 buffers, FP32 arithmetic and a shared-memory tile. This path does not need native half arithmetic, subgroup operations or cooperative matrices. Set `SCORIA_IGPU_PORTABLE=1` to exercise it on Intel. Attention runs on the CPU.
* **Host work.** Both paths keep preprocessing, normalizations, activations and some short projections on the host. Qwen4 keeps PyTorch attention and replaces aligned linear layers. The first encode packs projection weights into persistent shared memory. Allow space for both host weights and packed weights. Device buffer limits may restrict large images.

Only Intel Arrow Lake hardware was available for local verification. Other vendors' drivers and performance remain unverified.

## Reproduce

Run from the Scoria root in the ML environment. The Glimmer CPU comparison requires the mtmd adapter. The RTX and Qwen4 comparison needs the original Qwen4 visual checkpoint.

```bash
build/test_igpu
SCORIA_IGPU_PORTABLE=1 build/test_igpu
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export SCORIA_NANO_VISION_THREADS=8
export SCORIA_NANO_VISION_MODE=bf16 SCORIA_GLIMMER_VISION_MODE=bf16
python bench/igpu_vision.py nano "$nano" --projector "$nano_projector"
python bench/igpu_vision.py glimmer "$glimmer" --projector "$glimmer_projector"
python bench/igpu_vision.py qwen "$qwen_checkpoint"
```

Each benchmark generates the same deterministic square RGB pattern, warms up once per size and reports the median of three uncached image encodes. Timings include preprocessing and host output. They exclude loading, the first encode, text prefill and generation. Cosine similarity compares flattened embeddings against each model's CPU output. This measures numerical agreement on one pattern per size. It does not measure image understanding.

For a separate image-chat smoke test, start a fresh Nano server on port 18099 with low effort, then run `python bench/nano_vision_chat.py`. The test repeats a red circle and then replaces it with a green circle of the same size. It checks both the answer and reported prompt reuse.

## Local results

Core Ultra 7 255H, Intel Graphics (ARL) with Mesa Xe, RTX 5060 Laptop GPU in BF16 mode. Times are warm medians in milliseconds. Both cosine columns use CPU as the reference. Qwen4 uses the BF16 PyTorch CPU encoder, Nano uses native CPU code and Glimmer uses CPU mtmd.

| Model | Input | CPU | Intel | RTX | CPU time / Intel time | Intel cosine | RTX cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | 256×256 | 2,863.2 | 1,239.6 | 253.3 | 2.31× | 0.999986 | 0.998596 |
| Nano | 512×512 | 18,462.5 | 4,712.9 | 1,139.4 | 3.92× | 0.999901 | 0.997276 |
| Glimmer | 256×256 | 4,177.1 | 2,530.2 | 322.1 | 1.65× | 0.992122 | 0.989672 |
| Glimmer | 512×512 | 13,591.5 | 9,396.8 | 1,147.1 | 1.45× | 0.986716 | 0.988379 |
| Qwen4 | 256×256 | 490.3 | 823.7 | 48.1 | 0.60× | 0.999165 | 0.996628 |
| Qwen4 | 512×512 | 1,884.0 | 2,078.6 | 244.3 | 0.91× | 0.999437 | 0.997759 |

On this setup the RTX was fastest in every comparison. When reserving the RTX for text offload, the Intel path improved Nano and Glimmer latency. Qwen4 ran faster on CPU. Keep the CPU option available when testing other integrated GPUs.

The forced portable path also ran all three models on Intel using a 112×112 source image. Its cosine similarity to CPU was 0.999998 for Nano, 0.993564 for Glimmer and 0.999783 for Qwen4. Qwen4 resized this small image to its minimum patch budget. These were smoke checks, separate from the timed table.

The live Nano test returned red, red and green with 0, 99 and 0 reused tokens out of 99. The second request's text prefill took 0.42 ms. The same-size image replacement correctly invalidated the previous checkpoint.

## Intel NPU vision

Select `--vision-device npu` for Qwen4, Nano or Glimmer in serve or UI. This experimental backend runs patch projection, attention, feed-forward layers and the output projector on Intel AI Boost via OpenVINO. CPU code handles image preparation, position tables and Nano image separators. The text engine remains on its configured devices.

Install the Intel NPU driver and matching compiler and grant access to the accelerator. Run these commands from a configured Scoria checkout with the usual vision dependencies in the serving environment.

```bash
uv venv --python 3.12 .venv-npu
uv pip install --python .venv-npu/bin/python openvino==2026.5.1
cmake --build build --target scoria_npu_preproc
bin/scoria serve "$nano" --vision-device npu --mmproj "$nano_projector"
```

The worker uses `.venv-npu/bin/python` if present, otherwise the server interpreter. Set `SCORIA_NPU_PYTHON` to override it. A matching Level Zero driver and compiler can also be placed in the worker environment's `lib/npu` directory. Only the worker prepends it to its library search path. Device enumeration alone does not verify compilation. Run `python bench/npu_vision_probe.py "$qwen_checkpoint"` in the OpenVINO environment with the driver libraries on its search path for a projection smoke test.

Nano and Glimmer require the matching GGUF projector. Qwen4 needs the original BF16 visual shards and safetensors index under `--model-dir`. A standalone text pack is insufficient. The worker checks that OpenVINO assigns each compiled graph to the NPU.

Graphs specialize to the image patch grid. The worker keeps one grid resident, so alternating sizes can repeatedly incur compilation. Cold starts can take minutes and large grids may exceed driver or memory limits. Set `SCORIA_NPU_CACHE` to a directory to opt into OpenVINO's disk cache. Allow several GB per model and grid. The driver may also maintain its own cache.

To reproduce the comparisons, use the same environment variables and commands above with `--devices cpu npu 5060m` appended to each Python benchmark.

### NPU versus RTX 5060 Laptop GPU

On the same Core Ultra 7 255H host, the NPU used OpenVINO 2026.5.1 and FP16 graphs. The RTX used BF16. Each entry is the median of three warm image encodes after one warm-up, in milliseconds. These runs used the deterministic RGB patterns described above and included the worker round trip. Cosine compares each flattened output to the CPU reference. The earlier Vulkan table used a separate timing run.

| Model | Input | NPU ms | RTX ms | NPU time / RTX time | NPU cosine | RTX cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 256×256 | 221.5 | 61.4 | 3.60× | 0.995376 | 0.996628 |
| Qwen4 | 512×512 | 1,230.8 | 331.9 | 3.71× | 0.998191 | 0.997759 |
| Nano | 256×256 | 1,161.4 | 334.3 | 3.47× | 0.999881 | 0.998596 |
| Nano | 512×512 | 4,852.6 | 1,417.2 | 3.42× | 0.996903 | 0.997276 |
| Glimmer | 256×256 | 1,503.2 | 412.6 | 3.64× | 0.982312 | 0.989672 |
| Glimmer | 512×512 | 6,383.9 | 1,568.9 | 4.07× | 0.948982 | 0.988379 |

Prefer the RTX for latency. The NPU frees RTX memory for text work when the application reuses a patch grid. For the 512×512 images the first call took about 21 seconds for Qwen4, 98 seconds for Nano and 111 seconds for Glimmer, including compilation.

Glimmer is experimental. Scaling its residual stream and adjusting normalization epsilon kept the output finite, but its 512×512 embedding agreement was substantially lower than the RTX result. Use CPU or RTX for accuracy-sensitive Glimmer workloads. Only Nano received a live NPU chat check. It correctly answered red, red and green and reused 0, 99 and 0 of 99 prompt tokens respectively.
