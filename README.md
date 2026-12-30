# <img src="docs/logo.svg" alt="scoria logo" width="28" height="28" align="absmiddle"> scoria

A C++/HIP inference engine written from scratch for running **Qwen4-35B-A3B** (`qwen4exp`) on a single **AMD RX 7900 XTX** (`gfx1100`).

Experimental [Muse Glimmer 1.5 support](docs/glimmer.md) includes GGUF loading, DFlash-2 and OpenAI-compatible tool calls.

Inspired by [Basalt](https://github.com/jesdga95/basalt), but built specifically for RDNA 3 — no FP8/FP4 hardware, just WMMA FP16, Infinity Cache, and hand-tuned HIP kernels. Experimental and actively developed.

## Performance (single RX 7900 XTX, 24 GiB)

| Workload | scoria | Reference (`llama.cpp` Vulkan, same card) |
|---|---:|---:|
| Plain decode | ~174 tok/s | ~94 tok/s |
| Speculative decode (MTP) | 190–290 tok/s | — |
| Prefill — 512 / 2K / 8K / 32K | 3,079 / 4,492 / **4,817** / **5,050** tok/s | 2,791 / 3,514 / 3,455 / — tok/s |
| 1M context decode (Host-RAM KV stream) | 74.8 tok/s (22.3 GiB VRAM, bit-exact) | — |

Key kernel microbenchmarks on `gfx1100` (see [docs/PREFILL-RESULTS.md](docs/PREFILL-RESULTS.md) for the full breakdown):

| Kernel | Shape / Setup | Throughput / Latency |
|---|---|---|
| Decode `lm_head` GEMV (`M=1` / `M=4`) | `248320 × 2048` `i8g64` | 0.575 ms (**913 GB/s**, 95% peak) / 0.600 ms (875 GB/s) |
| Prefill dense WMMA (`gemm_i8g64`) | `M=1024, 12288 × 2048` | 714.9 us (**72.1 TFLOPS**) |
| Prefill grouped MoE (`g4u5d5` / `g5u5d5` / `Q5_K`) | `E=32, M=128` (32 tok/expert) | 183.2 us / 224.8 us / 226.1 us |
| Prefill chunked WY/UT GDN (`gdn_pf`) | `M=1024` | 852.2 us/layer (25.6 ms for 30 layers) |
| Prefill Flash-QSA WMMA (`qsa_attn_pf`) | `M=1024, sel=2048` (FP16 / INT8 KV) | 2.60 ms / 2.06 ms per layer |

End-to-end agentic coding benchmark (real `pi` harness, 5-task multi-file Python SWE suite graded against hidden edge-case `pytest` suites on the same RX 7900 XTX):

| Engine & Quant (24 GiB XTX) | Context | Hidden SWE Pass | Wall-Clock | Avg Decode | Prefix Reuse |
|---|---:|---:|---:|---:|---:|
| **scoria `q5-stream`** (`--kv 8 --mtp 3`) | **262K** | **5 / 5 (100%)** | **171.6 s** | **224.6 tok/s** | **95.9%** |
| `llama.cpp` Vulkan `UD-Q4_K_XL` (`q8_0` KV) | 32K | 5 / 5 (100%) | 210.3 s | 87.2 tok/s | 92.0% |
| `llama.cpp` Vulkan `UD-Q5_K_XL` (`--n-cpu-moe 10`) | 32K | 4 / 5 (80%) | 380.2 s | 34.3 tok/s | 92.0% |

## What's in the box

- **Quantization & memory layout:** `i8g64` dense layers; MoE experts in ik_llama.cpp's non-linear `IQ5_KS`/`IQ5_K` grids (the default pack, 5.31 bpw, lower KLD than Unsloth's UD-Q4_K_XL at the same size), `q4g32`/`q5g64` (`g4u5d5`, `g5u5d5`) or repacked llama.cpp K-quants (`Q4_K`/`Q5_K`/`Q6_K`), and the 20.3 GiB PLE n-gram table kept in host RAM.
- **Up to 1M context on 24 GiB:** 64K–128K fits in VRAM with INT8 KV. Above 128K (or with `--kv-stream` / `--profile iq5` / `--profile q5-stream`), QSA's sparse KV cache streams from pinned host RAM through a direct-mapped GPU hot-group cache with zero accuracy loss ([docs/EXP-KV-STREAM.md](docs/EXP-KV-STREAM.md)).
- **OpenAI-compatible server & SSD prefix cache:** `scoria-serve` + `tools/serve.py` support streaming chat completions, thinking tags, `stop` sequences, Qwen4 `tool_calls` (JSON and XML), instant cancel on disconnect, on-demand VRAM unload/reload (`/unload`, `/load`, `--idle-unload`), and a content-addressed 512-token SSD prefix cache (`--cache-dir`) with LRU/TTL and automatic pinning for repeated system/tool prefixes.
- **Multimodal & optional second-GPU offload:** 3D mRoPE + OpenAI `image_url` support. Vision (ViT) runs lazily on **CPU by default** (zero XTX VRAM, pure ROCm build with no CUDA dependency), with an optional GPU vision mode (`--vision-device cuda` when built with `-DSCORIA_CUDA=ON`). Second-card prefill offload (`SCORIA_5060M_LAYERS`) is strictly **opt-in** and has only been tested on a secondary NVIDIA GPU (RTX 5060M) so far ([docs/EXP-5060M-COMBINED.md](docs/EXP-5060M-COMBINED.md)).
- **Dashboard & chat UI:** `tools/dashboard.py` tracks live prefill/decode activity, prefix-cache hit rates, SSD block usage, and VRAM load/unload controls; `tools/chat_ui.py` is a lightweight browser UI with reasoning and tool-call rendering.

## Experimental NemoChonk Nano 95B A7B Preview

Use the first shard of the two-file `UD-Q4_K_XL` release. Scoria opens its sibling
automatically. This path requires Q8_0 dense weights and MXFP4 experts. The
`UD-IQ2_XXS` variant uses incompatible quantizations.

```bash
model=../NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
build/scoria-run "$model" --ids 1,1000,2000 --gen 6
python3 tools/serve.py "$model" --port 18096 --effort low
```

The OpenAI chat endpoint uses model ID `nemochonk-nano-95b-a7b` and the embedded
Tekken tokenizer and chat template. Supported reasoning efforts are `low`,
`high` and `max`. Text only, one sequence at a time, up to 2,048 tokens
including generation. At this length the attention indexer would select the
entire causal prefix. Longer contexts require sparse selection.

HIP runs matrix products, recurrent updates, multi-query attention and
feed-forward activations. The CPU handles expert selection, residual stream
mixing, routed output reduction and sampling. Use a host with at least 64 GiB RAM for the memory-mapped
checkpoint. Each request starts with empty sequence state. There is no prefix
cache or speculative decoding for this model.

### Nano expert cache

Scoria keeps dense matrices on the GPU and caches MXFP4 up/down pairs across
tokens and requests in one process. A miss transfers 3.1875 MiB. The least
recently used pair is evicted when the cache is full.

- `SCORIA_NANO_CACHE_MIB` sets the VRAM budget in MiB (default 16384, 0
  disables caching). Scoria reserves room for dense matrices and 2 GiB of
  headroom, rounds down to whole slots, and halves the allocation on GPU
  out-of-memory errors. Check stderr for actual capacity.
- `SCORIA_NANO_OVERLAP=1` (default) stages missed pairs in 31.875 MiB of
  pinned RAM on a separate HIP stream. Resident pairs run in groups while
  the next copy is in flight. Set to `0` for synchronous transfers. Caches
  smaller than ten pairs always use synchronous transfers.
- `SCORIA_NANO_CACHE_STATS=1` writes hits, misses, expert transfer bytes,
  evictions and per-layer hit/miss counts to stderr after each token.

Run the GPU checks and compare two identical greedy requests in each mode:

```bash
cmake --build build --target test_nano
build/test_nano
SCORIA_NANO_GGUF="$model" pytest -q tests/py/test_nano.py
python3 bench/nano_cache.py "$model" --mib 16384 --tokens 48
```

The benchmark excludes the first generated token from decode throughput
because prefill produces it. Pass two repeats the same routes and measures
warm-cache reuse. Results depend on the prompt, available VRAM and PCIe link.

For a cross-engine comparison, see [Nano benchmarks](docs/NANO.md).

## Requirements

- **GPU:** Single AMD RX 7900 XTX (24 GiB, `gfx1100`) with ROCm / HIP and `cmake >= 3.21`. No CUDA or second GPU required.
  - *Desktop VRAM note (no iGPU):* If your RX 7900 XTX also drives your desktop compositor (~0.5–2 GiB VRAM), use the smaller `g4u5d5` pack with `--profile desktop`: the default `iq5` pack needs the whole card.
- **Host RAM:** 48–64 GiB+ recommended (20.3 GiB for the mlocked PLE table, plus mapped host RAM when KV streaming is active).
- **Python:** `pip install -r requirements.txt` for conversion, tokenization, serving, and CPU vision.

## Quick start

> **One-liner setup (Linux + ROCm, zero `sudo`):** `curl -fsSL https://scoria.wzh.ng/install.sh | bash` ([inspect script](site/install.sh))
> — or run `python tools/serve.py --setup` (`--dry-run` to preview) to scan your RAM/VRAM and pull the matching `.scoria` pack from Hugging Face.
> Using an AI coding agent (Claude Code, Pi, Codex, Cursor)? Point it at [docs/AGENT-SETUP.md](docs/AGENT-SETUP.md).

```bash
# 1. Build (pure ROCm/HIP, no CUDA)
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build -j

# 2. Download the default pack (or convert the BF16 checkpoint yourself:
#    python convert/convert.py --model Qwen4-35B-A3B --out model-iq5.scoria --profile iq5 --imatrix imatrix-mix-v2.pt
#    -- needs SCORIA_IK_LIB / SCORIA_GGML_LIB and imatrix-mix-v2.pt; see "Converting your own checkpoint" below)
python tools/serve.py --setup --yes --dir ./Qwen4-35B-A3B-scoria

# 3. Serve OpenAI-compatible API (CPU vision + 24h SSD prefix cache)
python tools/serve.py ./Qwen4-35B-A3B-scoria/qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria \
    --model-dir ./Qwen4-35B-A3B-scoria --profile iq5 --port 8090 \
    --cache-dir ./kvcache --cache-mb 32768 --cache-ttl 86400

# 4. Optional live stats & VRAM control dashboard
python tools/dashboard.py --port 8095 --backend http://127.0.0.1:8090
```

For maximum quality with `Q5_K` experts repacked from a GGUF + INT8 KV streaming:

```bash
python convert/convert.py --model Qwen4-35B-A3B --out model-q5k.scoria \
    --profile q5k-max --experts-gguf Qwen4-Q5_K-00001-of-XXXXX.gguf
python tools/serve.py model-q5k.scoria --profile q5k-max --port 8090
```

### Packs

| pack | status | experts | profile | use |
|---|---|---|---|---|
| `qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64` (48 GB) | **default** | IQ5_KS / IQ5_K, 5.31 bpw | `iq5` | dedicated XTX (iGPU or headless), ≥ 48 GiB RAM |
| `qwen4-35b-a3b-g4u5d5-i8g64` (43 GB) | supported | gate `q4g32`, up/down `q5g64`, 5.00 bpw | `desktop`, `ram32` | XTX driving the desktop, or 32 GiB RAM |
| `qwen4-35b-a3b-g5u5d5-i8g64` (44 GB) | deprecated, kept for archival | `q5g64`, 5.25 bpw | `q5-stream` | superseded by the default pack: higher KLD at the same speed |

Default pack vs BF16 (24 chunks × 512 tokens of held-out code and wikitext, full-model next-token KLD; the
research is in [docs/notes/QUANT-RESEARCH.md](docs/notes/QUANT-RESEARCH.md)):

| experts | bpw | code KLD | code top-1 | wiki KLD | wiki top-1 |
|---|---:|---:|---:|---:|---:|
| `q5g64` (`g5u5d5`) | 5.25 | 0.01689 | 95.96% | 0.04173 | 92.39% |
| Unsloth UD-Q4_K_XL experts | 5.32 | 0.01619 | 95.83% | 0.03575 | 92.86% |
| **`iqks3-dk20-hcu10-h6-mq4` (default)** | **5.31** | **0.01408** | **96.24%** | **0.03244** | **93.07%** |

The default pack's name: `iqks3` = experts in **IQ5_KS** for all **3** projections as the base; `dk20` = **d**own in
IQ5_**K** (5.5 bpw) in the first **20** layers; `hcu10` = the **h**yper-**c**onnection `input_mix_weight_**u**p` tensors in
f16 in the first **10** layers; `h6` = lm_**h**ead in `q6g32`; `mq4` = the **M**TP draft layer's experts in **Q4**_K;
`i8g64` = all other GPU matrices int8. Recipe and imatrix: [Hugging Face model card](https://huggingface.co/thiefyzheng/Qwen4-35B-A3B-scoria).

### How the older pack names work

A pack name such as `qwen4-35b-a3b-g5u5d5-i8g64.scoria` spells out how each part of the model is quantized:

| part | meaning |
|---|---|
| `g5` `u5` `d5` | bits for the routed experts' **g**ate, **u**p and **d**own projections. `4` = `q4g32` (4-bit, one f16 scale per 32 weights, 4.5 bpw); `5` = `q5g64` (5-bit, one f16 scale per 64 weights, 5.25 bpw) |
| `i8g64` | all other GPU matrices (attention, GDN, shared expert, `lm_head`): int8 with one f16 scale per 64 weights |

The experts are about 90% of the GPU weights, so the `g/u/d` digits decide the pack's size and quality. `g5u5d5`
(used by `--profile q5-stream`) puts all experts at 5.25 bpw. `g4u5d5` averages 5.0 bpw: it gives gate the
4-bit format because up is the more sensitive half. The format details are in [docs/FORMAT.md](docs/FORMAT.md).

Quality of the published packs, whole pack against the BF16 model (`ref/ref_kld.py`, 6 × 512 tokens of
wikitext-2 test, CPU reference):

| pack | experts | dense | PLE table (host RAM) | KLD | top-1 | PPL ratio |
|---|---|---|---|---:|---:|---:|
| `qwen4-35b-a3b-g5u5d5-i8g64` (`q5-stream`) | `q5g64`, 5.25 bpw | `i8g64` | `q8_0` | 0.0460 | 92.0% | 1.003 |
| `qwen4-35b-a3b-g4u5d5-i8g64` | gate `q4g32`, up/down `q5g64`, 5.00 bpw | `i8g64` | `q8_0` | 0.0610 | 90.4% | 1.004 |

Per-tensor encodings and RAM/VRAM placement: [docs/FORMAT.md](docs/FORMAT.md). Converter commands: below.

### Converting finetuned / uncensored / custom Qwen4-35B-A3B checkpoints

Any Hugging Face BF16 `Qwen4-35B-A3B` derivative works with `convert/convert.py`:

```bash
# 5.31 bpw default (iq5): IQ5_KS/IQ5_K experts. Needs: imatrix/imatrix-mix-v2.pt from the HF repo (setup.py does not
# fetch it), ik_llama.cpp and llama.cpp built as shared libraries, pointed to by SCORIA_IK_LIB / SCORIA_GGML_LIB
# (their quantizers write the IQ5_KS/IQ5_K and Q4_K blocks)
python convert/convert.py --model /path/to/custom-Qwen4-35B-A3B --out custom-iq5.scoria --profile iq5 \
    --imatrix imatrix-mix-v2.pt

# 5.25 bpw all-q5g64 (q5-stream; deprecated, superseded by iq5)
python convert/convert.py --model /path/to/custom-Qwen4-35B-A3B --out custom-q5.scoria --profile q5-stream

# 5.00 bpw (g4u5d5, -1 GiB VRAM for desktop/ram32; add --head-enc q6g32 to save another 106 MiB at +0.00095 KLD)
python convert/convert.py --model /path/to/custom-Qwen4-35B-A3B --out custom-g4u5d5.scoria \
    --expert-gate q4g32 --expert-up q5g64 --expert-down q5g64
```

### No-iGPU / Desktop VRAM & 32 GiB RAM presets

- **No-iGPU desktop (`--profile desktop`):** When your single RX 7900 XTX also drives your display compositor, `--profile desktop` keeps full FP16 KV streaming in host RAM while shrinking the GPU hot-group cache to 2048 groups (**-510 MiB VRAM**, 256K default context). Pair it with a `g4u5d5` pack for **~21.5 GiB** total VRAM:

```bash
python tools/serve.py model-q5.scoria --profile desktop --port 8090
```

- **32 GiB host RAM (`--profile ram32`):** Disables `mlock` on the 20.3 GiB PLE table (`--no-lock`) and keeps a VRAM-only 65K INT8 KV cache (zero pinned host KV):

```bash
python tools/serve.py model-q5.scoria --profile ram32 --port 8090
```

### Optional second-GPU offload (opt-in, NVIDIA only tested so far)

If you have a secondary NVIDIA GPU alongside your RX 7900 XTX, you can opt into CUDA vision (`--vision-device cuda`) and secondary-GPU prefill layer offload (tested on an RTX 5060M):

```bash
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSCORIA_CUDA=ON && cmake --build build -j
SCORIA_5060M_LAYERS=10 python tools/serve.py model-q5.scoria --profile q5-stream \
    --kv 8 --kv-cache-g 4096 --vision-device cuda --port 8090
```

### Updating

```bash
git pull && cmake --build build -j
```

Existing `.scoria` packs remain compatible across engine updates (the pack header format is versioned in [docs/FORMAT.md](docs/FORMAT.md)). The Python scripts look for checkpoints, `llama.cpp`, and data in the parent directory of this repo; set `SCORIA_WORKSPACE` to override.

## Repo layout

- `src/` — core engine (`model.cpp`, `scoria_run.cpp`, `scoria_serve.cpp`), HIP kernels (`src/kernels/`), and optional CUDA offload (`cuda_stage.cpp`, `vision_5060m.cpp`)
- `convert/` — BF16 safetensors (and optional GGUF K-quant experts) to `.scoria` pack ([docs/FORMAT.md](docs/FORMAT.md))
- `docs/` — architecture ([DESIGN.md](docs/DESIGN.md)), pack format ([FORMAT.md](docs/FORMAT.md)), and experiment reports ([PREFILL-RESULTS.md](docs/PREFILL-RESULTS.md), [EXP-KV-STREAM.md](docs/EXP-KV-STREAM.md), [EXP-5060M-COMBINED.md](docs/EXP-5060M-COMBINED.md))
- `tools/` — OpenAI server (`serve.py`), dashboard (`dashboard.py`), browser chat (`chat_ui.py`), vision wrapper (`vision_5060m.py`), systemd user units, and benchmark scripts
- `ref/` — CPU reference forward pass and KLD scoring harness
- `tests/`, `bench/` — HIP kernel unit tests, Python pytest suite (`tests/py/`), and microbenchmarks

More detail in [docs/DESIGN.md](docs/DESIGN.md), [docs/FORMAT.md](docs/FORMAT.md), [docs/PREFILL-RESULTS.md](docs/PREFILL-RESULTS.md), [docs/EXP-KV-STREAM.md](docs/EXP-KV-STREAM.md), and [docs/EXP-5060M-COMBINED.md](docs/EXP-5060M-COMBINED.md).
