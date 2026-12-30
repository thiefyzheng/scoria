# Scoria Technical Reference & Benchmarks

[← Back to README](../README.md) · [Website](https://scoria.wzh.ng/) · [Agent Setup](AGENT-SETUP.md) · [Optional Packs (HF)](https://huggingface.co/thiefyzheng/Qwen4-35B-A3B-scoria)

Detailed benchmarks, kernel microbenchmarks, eGPU PCIe 4.0 ×4 design notes, browser model loader reference, `.scoria` pack catalog and conversion recipes, hardware presets, and repository layout.

---

## Benchmarks

Single **AMD RX 7900 XTX** (24 GiB, `gfx1100`), **PCIe 4.0 ×4** (~7 GB/s), no second-GPU offload.

### Qwen4-35B-A3B (MoE + MTP-3)

| Workload | scoria (direct GGUF) | scoria (`.scoria` `iq5`) | Reference (`llama.cpp` Vulkan / RDNA3 engines) |
|---|---:|---:|---:|
| Plain decode (8K / short) | **157 / 167 tok/s** (`UD-Q4_K_XL` / `UD-Q4_K_M`) | **~163** / ~174 tok/s (OC) | ~94 tok/s (`llama.cpp` Vk) · 63–70 tok/s (`rdna-boosts` / `Avalon` on ×4) |
| Speculative decode (MTP 3, 8K code / 24-prompt) | **256.4 tok/s** (`UD-Q4_K_M`) · **196.4 tok/s** (`UD-Q4_K_XL`) | **~209 tok/s** (190–290 range) | ~114 tok/s (`llama.cpp` Vk) · 54–70 tok/s (`rdna-boosts` / `Avalon` on ×4) |
| Prefill — 2K / 8K (plain / MTP 3) | **5,563 / 5,933 tok/s** (`UD-Q4_K_M`, MTP 3: **5,883**) | **5,334 / 5,760 tok/s** (`iq5`) | 3,514 / 3,455 tok/s (`llama.cpp` Vk) · 1.5–2.3K (`rdna-boosts` / `Avalon` on ×4) |
| Long-context KV-stream prefill (61K / 131K / 250K) | — | **5,221 / 4,597 / 3,782** tok/s (MTP 3: 3,126 @ 250K) | — |
| 1M context decode (Host-RAM KV stream) | — | **74.8 tok/s** (22.3 GiB VRAM, bit-exact) | — |

### Muse Glimmer 1.5 30B (Dense + DFlash-2, direct GGUF)

**v0.3.0 DFlash-2 + HIP graphs (1M ctx, per-32 INT8 global KV):**

Warm CLI 3-run medians (`UD-Q4_K_XL` + `Q4_K_M` DFlash-2, 128 greedy tokens, `1,048,576` context allocated, grouped WMMA verify/draft attention, 8-wave split-K Q4_K GEMM, 16-node greedy trees, and HIP graph capture/replay):

| Prompt | Pre-v0.3.0 | v0.3.0 (graphs off) | v0.3.0 (graphs on) | Gain |
|---:|---:|---:|---:|---:|
| 512 | 88.1 tok/s | 119.0 tok/s | **121.4 tok/s** | +38% |
| 8192 | 67.0 tok/s | 112.2 tok/s | **114.9 tok/s** | +71% |
| 32768 | 36.0 tok/s | 94.8 tok/s | **97.1 tok/s** | **2.70×** |

Production server 16-prompt mixed suite (`bench/glimmer_tree.py`): **`147.1 tok/s`** (up from `126.7` before full 16-node greedy trees and `145.3` before HIP graphs; coding `132.0`, reasoning `146.9`, prose `129.6`, repetitive `183.9`; 100% deterministic token parity; set `SCORIA_GLIMMER_GRAPH=off` to disable graphs).

**Earlier pre-v0.3.0 (`ca94115`-era) cross-engine comparison:**

3-run server medians (`bench/glimmer_engines.py`, `UD-Q4_K_XL` + `Q4_K_M` DFlash-2, 128 generated tokens, cold prefix, adaptive verification, `ctx=9216`):

| Prompt | Engine | Prefill tok/s | Decode tok/s | Wall seconds | Drafts / Acc |
|---:|---|---:|---:|---:|---:|
| 512 | **scoria-draft** | **1,414.8** | 86.3 | 1.834 | 224 / 89 |
| 512 | scoria-plain | **1,418.7** | 41.5 | 3.421 | — |
| 512 | `rdna-boosts r689` (draft) | 840.5 | **112.7** | **1.737** | 138 / 92 |
| 512 | `rdna-boosts r689` (plain) | 855.6 | 48.5 | 3.221 | — |
| 512 | `rdna-boosts r536` (draft) | 1,056.5 | 78.2 | 2.111 | 430 / 96 |
| 512 | `Avalon` (draft) | 860.3 | 81.6 | 2.154 | 125 / 95 |
| 8192 | **scoria-draft** | **1,302.1** | 77.3 | **7.937** | 231 / 94 |
| 8192 | scoria-plain | **1,304.5** | 39.0 | 9.535 | — |
| 8192 | `rdna-boosts r689` (draft) | 811.7 | **89.9** | 11.553 | 153 / 85 |
| 8192 | `rdna-boosts r689` (plain) | 818.9 | 47.7 | 12.671 | — |
| 8192 | `rdna-boosts r536` (draft) | 1,086.9 | 65.1 | 9.491 | 499 / 91 |
| 8192 | `Avalon` (draft) | 884.4 | 71.0 | 11.054 | 138 / 84 |

Scoria leads prefill by **+32–68%**, leads 8K wall time by **3.6 s** vs `r689` default (**1.8 s** vs `GGML_CUDA_MMB_KQUANT_I8=0`: 958/987 pp, 109.8/88.2 tg, 1.693/9.765 s wall, 1-run diag), and preserves 100% deterministic greedy parity across plain and draft modes; `rdna-boosts r689` (`v20-96585a55b-r689`, legacy pool `NO_VMM` on ROCm 7.2.53211) led decode in that earlier comparison. CLI 3-pair A/B medians at `C=256` hit **1,310.4 tok/s** 8K prefill (**1.75×** over prior Scoria, 100% exact token parity across all 9 pairs); `--prefill 512` hits **1,361.8 tok/s** at 8K. See [GLIMMER-PERFORMANCE.md](GLIMMER-PERFORMANCE.md) and [glimmer-engines.csv](glimmer-engines.csv).

### Kernel Microbenchmarks (`gfx1100`)

See [PREFILL-RESULTS.md](PREFILL-RESULTS.md) for the full breakdown:

| Kernel | Shape / Setup | Throughput / Latency |
|---|---|---|
| Decode `lm_head` GEMV (`q6g32` default / `i8g64`) | `248320 × 2048` (`M=1`) | **0.427 ms (967 GB/s)** / 0.575 ms (913 GB/s) |
| Prefill dense WMMA (`gemm_i8g64`) | `M=1024, 12288 × 2048` | 714.9 µs (**72.1 TFLOPS**) |
| Prefill grouped MoE (`g4u5d5` / `g5u5d5` / `Q5_K` / `IQ5_KS`) | `E=32, M=128` (32 tok/expert) | 183 / 225 / 226 / 261 µs |
| Prefill chunked WY/UT GDN (`gdn_pf`) | `M=1024` | 852 µs/layer (25.6 ms for 30 layers) |
| Prefill Flash-QSA WMMA (`qsa_attn_pf`) | `M=1024, sel=2048` (FP16 / INT8 KV) | 2.60 ms / 2.06 ms per layer |

---

## Built for eGPUs (PCIe 4.0 ×4 / OCuLink / USB4)

Scoria was built and benchmarked end-to-end on a single RX 7900 XTX attached over a **PCIe 4.0 ×4 (~7 GB/s)** link — the same bandwidth envelope as OCuLink and USB4 eGPU docks.

- **Zero offloading cliff:** Generic engines that spill MoE experts or dense layers across PCIe collapse to ~40–70 tok/s on ×4 links. Scoria keeps all 40 Qwen4 layers + MTP (or all 52 Glimmer 1.5 layers + DFlash-2 + up to 1M INT8 global KV) 100% resident in 24 GiB VRAM.
- **Minimal steady-state PCIe traffic:** During decode, Qwen4-35B-A3B only fetches its host-RAM PLE embedding lookups (~16 KiB/token), and Muse Glimmer 1.5 30B transfers essentially zero weight or KV traffic over PCIe.
- **Long-context KV streaming stays fast on ×4:** For Qwen4 beyond VRAM KV capacity (up to 1M context), sparse QSA attention only reads the top-2048 selected tokens per step through a direct-mapped GPU hot-group cache in VRAM, sustaining **74.8 tok/s at 1M context** (bit-exact) and **3,782–5,221 tok/s** long-context prefill over PCIe 4.0 ×4.
- **Honest trade-off:** Only cold startup feels the ×4 link (~6–7 s `.scoria` `mmap` upload, ~10–15 s direct streaming GGUF repack). Once loaded, steady-state prefill and decode match an internal ×16 slot. Pair `--cache-dir` (SSD prefix cache) with `--idle-unload 0` (the default) to avoid unnecessary reloads.

---

## Engine & Serving Capabilities

- **GGUF-first (zero extra disk space):** Point `scoria-run`, `scoria-serve`, or `tools/serve.py` directly at any single- or multi-shard `qwen4exp` or `muse-glimmer` GGUF (`UD-Q4_K_M`, `UD-Q4_K_XL`, `Q4_K_M`, finetunes, etc.). Scoria streams and repacks weights into its SoA VRAM layout on the fly during upload (~10–15 s, ~128 MiB staging RAM, no `.scoria` file written), `mmap`s Qwen4's host PLE table zero-copy (`Q8_0`, `IQ4_NL`, `Q5_1`, `F16`, `BF16`), and for **Muse Glimmer 1.5 30B** loads the Inkling2 tokenizer directly from the GGUF, supports single-GPU **DFlash-2** speculative decoding (grouped WMMA verify/draft attention, 8-wave split-K Q4_K GEMM, 16-node greedy tree verification, exact GPU top-16 selector, and HIP graph capture/replay), 16:1 GQA FP16 WMMA Flash Attention (`gqa_attn_pf_wmma`) + swizzled `v_perm_b32` Q4_K prefill GEMMs, GPU prefix rewind, per-image hash prefix reuse, **1M context** on 24 GiB (per-32 INT8 global KV, ~23.25 GiB VRAM), and optional `mtmd` vision ([GLIMMER-VISION.md](GLIMMER-VISION.md)).
- **Optional `.scoria` packs for max quality & instant load (`--profile iq5`):** `i8g64` dense layers, `q6g32` `lm_head`, f16 hyper-connection `up` weights in layers 0–9, `Q4_K` MTP draft experts, and routed experts in ik_llama.cpp's non-linear `IQ5_KS`/`IQ5_K` grids (5.31 bpw — lower KLD than Unsloth's `UD-Q4_K_XL` at the same size, plus ~6–7 s pure `mmap` startup). Also supports `q4g32`/`q5g64` (`g4u5d5`, `g5u5d5`). The 20.3 GiB PLE n-gram table stays in host RAM.
- **Up to 1M context on 24 GiB + 8K macro-batch prefill:** 64K–128K fits in VRAM with INT8 KV. Above 128K (or with `--kv-stream` / `--profile iq5` / `--profile desktop`), QSA's sparse KV cache streams from pinned host RAM through a direct-mapped GPU hot-group cache with zero accuracy loss ([EXP-KV-STREAM.md](EXP-KV-STREAM.md)). Prefill runs in 8,192-token macro batches (`BM=128` grouped MoE) with VRAM KV staging (borrowing MTP experts' VRAM when MTP is loaded and restoring them byte-exact afterward), hitting **5,760 tok/s @ 8K** and **3,782 tok/s @ 250K** (**3,126 tok/s @ 250K** with MTP 3, ~80 s; [EXP-PREFILL-UB.md](EXP-PREFILL-UB.md)).
- **OpenAI-compatible server, think budgets & SSD prefix cache:** `scoria-serve` + `tools/serve.py` support streaming chat completions, thinking tags, `--think-budget` (and per-request `think_budget`) to cleanly close runaway `<think>` blocks and resume without re-prefilling, `stop` sequences, Qwen4 `tool_calls` (JSON and XML, with case-variant name mapping and `<tool_call>=NAME>` recovery), instant cancel on disconnect, `/unload` & `/load` (`--idle-unload`), built-in MTP draft vocab (`data/draft-vocab/qwen4-mtp.txt`), a content-addressed 512-token SSD prefix cache (`--cache-dir`, saved asynchronously after replies so TTFT isn't blocked), live pack/update notices, and `python3 tools/serve.py --update`.
- **Multimodal & optional second-GPU offload:** 3D mRoPE + OpenAI `image_url` support. Vision (ViT) runs lazily on **CPU by default** directly from the `.scoria` pack (zero XTX VRAM, zero safetensors shards needed, pure ROCm build with no CUDA dependency), with an optional GPU vision mode (`--vision-device cuda` when built with `-DSCORIA_CUDA=ON`). Second-card prefill offload (`SCORIA_5060M_LAYERS`) is strictly **opt-in**, supports `iq5` and `g5u5d5`/`g4u5d5` packs, and has only been tested on a secondary NVIDIA GPU (RTX 5060M) so far ([EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md)).
- **Dashboard & chat UI:** `tools/dashboard.py` (`:8095`) tracks live prefill/decode activity, prefix-cache hit rates, SSD block usage, and VRAM load/unload controls; `tools/chat_ui.py` (`:8096`) is a lightweight browser UI with reasoning and tool-call rendering, aligned Chat/Dashboard navigation, and the browser model loader.

---

## Browser Model Loader

Start `tools/serve.py` with your initial model and optionally `--lazy-load` to defer GPU allocation. Run `python3 tools/dashboard.py` and open [Chat](http://127.0.0.1:8095/). Choose **Model** to select weights, context length (up to 1M tokens) and KV precision, then **Load model**. The same panel is available in `tools/chat_ui.py`.

The picker lists same-family GGUFs and, for Qwen4, Scoria packs beside the initial model. It also checks sibling quantization folders in repositories laid out like `*-GGUF/UD-Q4_K_XL/`. Only the first shard is selectable. To specify the choices yourself, repeat `--web-model PATH` on the server command line. The initial model stays available. Use trusted weights compatible with the startup tokenizer, vision and draft settings. Restart the server to change model families or refresh the list.

Changes affect all clients until server restart. The API model ID stays the same. Keep both services on trusted interfaces because callers can reload the engine. A busy server rejects changes during chat generation.

---

## Optional `.scoria` Packs (Qwen4-35B-A3B)

> **One-liner setup (Linux + ROCm, zero `sudo`):** `curl -fsSL https://scoria.wzh.ng/install.sh | bash` ([inspect script](../site/install.sh))
> — or run `python3 tools/serve.py --setup` (`--dry-run` to preview) to scan your RAM/VRAM and pull the matching `.scoria` pack from Hugging Face.

```bash
# Download the optional tuned iq5 pack + tokenizer files from Hugging Face
python3 tools/serve.py --setup --yes --dir ./Qwen4-35B-A3B-scoria

# Serve OpenAI-compatible API (CPU vision + 24h SSD prefix cache)
python3 tools/serve.py ./Qwen4-35B-A3B-scoria/qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria \
    --model-dir ./Qwen4-35B-A3B-scoria --profile iq5 --port 8090 \
    --cache-dir ./kvcache --cache-mb 32768 --cache-ttl 86400
```

For maximum quality with `Q5_K` experts repacked from a GGUF + INT8 KV streaming:

```bash
python3 convert/convert.py --model Qwen4-35B-A3B --out model-q5k.scoria \
    --profile q5k-max --experts-gguf Qwen4-Q5_K-00001-of-XXXXX.gguf
python3 tools/serve.py model-q5k.scoria --profile q5k-max --port 8090
```

### Pack Catalog ([Hugging Face](https://huggingface.co/thiefyzheng/Qwen4-35B-A3B-scoria))

| pack | status | experts | profile | use |
|---|---|---|---|---|
| `qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64` (48 GB) | **default** | IQ5_KS / IQ5_K, 5.31 bpw | `iq5` | dedicated XTX (iGPU or headless), ≥ 48 GiB RAM |
| `qwen4-35b-a3b-g4u5d5-i8g64` (47 GB) | supported | gate `q4g32`, up/down `q5g64`, 5.00 bpw | `desktop`, `ram32` | XTX driving the desktop (~21.5 GiB VRAM), or 32 GiB RAM |
| `qwen4-35b-a3b-g5u5d5-i8g64` (47 GB) | deprecated (archival) | `q5g64`, 5.25 bpw | `q5-stream` | superseded by the default pack: higher KLD at the same speed |

Default pack vs BF16 (24 chunks × 512 tokens of held-out code and wikitext, full-model next-token KLD; full research in [notes/QUANT-RESEARCH.md](notes/QUANT-RESEARCH.md)):

| experts | bpw | code KLD | code top-1 | wiki KLD | wiki top-1 |
|---|---:|---:|---:|---:|---:|
| `q5g64` (`g5u5d5`) | 5.25 | 0.01689 | 95.96% | 0.04173 | 92.39% |
| Unsloth UD-Q4_K_XL experts | 5.32 | 0.01619 | 95.83% | 0.03575 | 92.86% |
| **`iqks3-dk20-hcu10-h6-mq4` (default)** | **5.31** | **0.01408** | **96.24%** | **0.03244** | **93.07%** |

The default pack's name: `iqks3` = experts in **IQ5_KS** for all **3** projections as the base; `dk20` = **d**own in IQ5_**K** (5.5 bpw) in the first **20** layers; `hcu10` = the **h**yper-**c**onnection `input_mix_weight_up` tensors in f16 in the first **10** layers; `h6` = lm_**h**ead in `q6g32`; `mq4` = the **M**TP draft layer's experts in **Q4**_K; `i8g64` = all other GPU matrices int8. Recipe and imatrix (`imatrix/imatrix-mix-v2.pt`): [Hugging Face model card](https://huggingface.co/thiefyzheng/Qwen4-35B-A3B-scoria).

### How the older pack names work

A pack name such as `qwen4-35b-a3b-g4u5d5-i8g64.scoria` spells out how each part of the model is quantized:

| part | meaning |
|---|---|
| `g4` `u5` `d5` | bits for the routed experts' **g**ate, **u**p and **d**own projections. `4` = `q4g32` (4-bit, one f16 scale per 32 weights, 4.5 bpw); `5` = `q5g64` (5-bit, one f16 scale per 64 weights, 5.25 bpw) |
| `i8g64` | all other GPU matrices (attention, GDN, shared expert, `lm_head`): int8 with one f16 scale per 64 weights |

The experts are about 90% of the GPU weights, so the `g/u/d` digits decide the pack's size and quality. `g4u5d5` averages 5.0 bpw by giving gate the 4-bit format because up is the more sensitive half. Whole-pack quality against BF16 (`ref/ref_kld.py`, 6 × 512 tokens of wikitext-2 test): `g5u5d5` KLD `0.0460` (92.0% top-1, PPL ratio `1.003`), `g4u5d5` KLD `0.0610` (90.4% top-1, PPL ratio `1.004`). Per-tensor encodings and RAM/VRAM placement: [FORMAT.md](FORMAT.md).

### Converting finetuned / uncensored / custom Qwen4-35B-A3B checkpoints

Any Hugging Face BF16 `Qwen4-35B-A3B` derivative works with `convert/convert.py`:

```bash
# 5.31 bpw default (iq5): IQ5_KS/IQ5_K experts. Needs: imatrix/imatrix-mix-v2.pt from the HF repo
# (setup.py does not fetch it), plus ik_llama.cpp and llama.cpp built as shared libraries pointed to
# by SCORIA_IK_LIB / SCORIA_GGML_LIB (their quantizers write the IQ5_KS/IQ5_K and Q4_K blocks).
python3 convert/convert.py --model /path/to/custom-Qwen4-35B-A3B --out custom-iq5.scoria --profile iq5 \
    --imatrix imatrix-mix-v2.pt

# 5.00 bpw (g4u5d5, -1 GiB VRAM for desktop/ram32; add --head-enc q6g32 to save another 106 MiB)
python3 convert/convert.py --model /path/to/custom-Qwen4-35B-A3B --out custom-g4u5d5.scoria \
    --expert-gate q4g32 --expert-up q5g64 --expert-down q5g64

# 5.25 bpw all-q5g64 (q5-stream; deprecated, superseded by iq5)
python3 convert/convert.py --model /path/to/custom-Qwen4-35B-A3B --out custom-q5.scoria --profile q5-stream
```

---

## Hardware Presets & Optional Second-GPU Offload

- **No-iGPU desktop (`--profile desktop`):** When your single RX 7900 XTX also drives your display compositor, `--profile desktop` keeps full FP16 KV streaming in host RAM while shrinking the GPU hot-group cache to 2048 groups (**-510 MiB VRAM**, 256K default context). Pair it with the `g4u5d5` pack for **~21.5 GiB** total VRAM:

```bash
python3 tools/serve.py ./Qwen4-35B-A3B-scoria/qwen4-35b-a3b-g4u5d5-i8g64.scoria \
    --model-dir ./Qwen4-35B-A3B-scoria --profile desktop --port 8090
```

- **32 GiB host RAM (`--profile ram32`):** Disables `mlock` on the 20.3 GiB PLE table (`--no-lock`) and keeps a VRAM-only 65K INT8 KV cache (zero pinned host KV):

```bash
python3 tools/serve.py ./Qwen4-35B-A3B-scoria/qwen4-35b-a3b-g4u5d5-i8g64.scoria \
    --model-dir ./Qwen4-35B-A3B-scoria --profile ram32 --port 8090
```

- **Optional second-GPU offload (opt-in, NVIDIA only tested so far):** If you have a secondary NVIDIA GPU alongside your RX 7900 XTX, you can opt into CUDA vision (`--vision-device cuda`) and secondary-GPU prefill layer offload (tested on an RTX 5060M, compatible with `iq5` and `g5u5d5`/`g4u5d5` packs):

```bash
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSCORIA_CUDA=ON && cmake --build build -j
SCORIA_5060M_LAYERS=10 python3 tools/serve.py \
    ./Qwen4-35B-A3B-scoria/qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria \
    --model-dir ./Qwen4-35B-A3B-scoria --profile iq5 --vision-device cuda --port 8090
```

Existing `.scoria` packs remain compatible across engine updates (the pack header format is versioned in [FORMAT.md](FORMAT.md)). The Python scripts look for checkpoints, `llama.cpp`, and data in the parent directory of this repo; set `SCORIA_WORKSPACE` to override.

---

## Repository Layout

- `bin/` — unified `scoria` CLI launcher (`bin/scoria`, symlinked to `~/.local/bin/scoria` by `site/install.sh`)
- `src/` — core engine (`model.cpp`, `glimmer_model.cpp`, `glimmer_dflash2.cpp`, `glimmer_graph.h`, `glimmer_vision.cpp`, `scoria_run.cpp`, `scoria_serve.cpp`), HIP kernels (`src/kernels/`), and optional CUDA offload (`cuda_stage.cpp`, `vision_5060m.cpp`)
- `convert/` — BF16 safetensors (and optional GGUF K-quant / ik_llama.cpp IQ5 experts) to `.scoria` pack ([FORMAT.md](FORMAT.md))
- `docs/` — technical reference ([TECHNICAL.md](TECHNICAL.md)), architecture ([DESIGN.md](DESIGN.md)), pack format ([FORMAT.md](FORMAT.md)), setup guide ([AGENT-SETUP.md](AGENT-SETUP.md)), model integration ([ADDING-A-MODEL.md](ADDING-A-MODEL.md)), Glimmer docs ([GLIMMER-PERFORMANCE.md](GLIMMER-PERFORMANCE.md), [GLIMMER-VISION.md](GLIMMER-VISION.md)), and experiment reports ([PREFILL-RESULTS.md](PREFILL-RESULTS.md), [EXP-PREFILL-UB.md](EXP-PREFILL-UB.md), [EXP-KV-STREAM.md](EXP-KV-STREAM.md), [EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md), [QUANT-RESEARCH.md](notes/QUANT-RESEARCH.md))
- `tools/` — unified CLI (`cli.py`), OpenAI server (`serve.py`), GGUF Inkling2 tokenizer (`gguf_tokenizer.py`), hardware setup wizard (`setup.py`), live pack manifest (`packs.json` / `packs.py`), dashboard (`dashboard.py`), browser chat (`chat_ui.py`), vision wrappers (`vision_5060m.py`, `glimmer_vision.py`), systemd templates, and benchmark scripts
- `ref/` — CPU reference forward pass and KLD scoring harness
- `tests/`, `bench/` — HIP kernel unit tests, Python pytest suite (`tests/py/`, 222+ tests), fresh-install Podman container test (`tests/container/`), Glimmer tree suite (`bench/glimmer_tree.py`), and microbenchmarks
