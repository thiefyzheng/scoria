# <img src="docs/logo.svg" alt="scoria logo" width="28" height="28" align="absmiddle"> scoria

A **GGUF-first** C++/HIP inference engine written from scratch for running **Qwen4-35B-A3B** (`qwen4exp`) and **Muse Glimmer 1.5 30B** (`muse-glimmer`) on a single **AMD RX 7900 XTX** (`gfx1100`, 24 GiB, Linux + ROCm — no CUDA required). Inspired by [Basalt](https://github.com/jesdga95/basalt), built specifically for RDNA 3 and eGPU bandwidth.

[Website](https://scoria.wzh.ng/) · [Technical Reference & Benchmarks](docs/TECHNICAL.md) · [Agent Setup](docs/AGENT-SETUP.md) · [Optional Packs (HF)](https://huggingface.co/thiefyzheng/Qwen4-35B-A3B-scoria)

## Performance at a glance

Measured on a single RX 7900 XTX (24 GiB) over **PCIe 4.0 ×4** (~7 GB/s), no second-GPU offload:

| Model | 8K prefill | Speculative decode | Max context | Format |
|---|---:|---:|---:|---|
| **Qwen4-35B-A3B** (MoE + MTP-3) | **5,933 tok/s** | **256 tok/s** (`UD-Q4_K_M`) · ~209 (`iq5`) | **1M** (KV stream) | Direct GGUF / optional `.scoria` |
| **Muse Glimmer 1.5 30B** (Dense + DFlash-2) | **1,302 tok/s** | **114.9 tok/s** (8K CLI) · **147.1 tok/s** (mixed srv) | **1M** (INT8 KV) | Direct GGUF |

Full comparison tables, kernel microbenchmarks, and v0.3.0 DFlash-2 + HIP graph numbers: [docs/TECHNICAL.md#benchmarks](docs/TECHNICAL.md#benchmarks) and [docs/GLIMMER-PERFORMANCE.md](docs/GLIMMER-PERFORMANCE.md).

## Highlights

- **GGUF-first (zero conversion, zero extra disk):** Streams and repacks weights straight into VRAM (~10–15 s). Glimmer reads its Inkling2 tokenizer directly from the GGUF.
- **Built for eGPUs (PCIe 4.0 ×4 / OCuLink / USB4):** Developed and benchmarked on a PCIe 4.0 ×4 (~7 GB/s) link. 100% VRAM residency avoids the 40–70 tok/s offloading cliff (~16 KiB/tok over PCIe for Qwen4 PLE, ~0 for Glimmer; only cold startup feels the ×4 bus). See [eGPU notes](docs/TECHNICAL.md#built-for-egpus-pcie-40-4--oculink--usb4).
- **1M context on a single 24 GiB card:** Sparse host-RAM KV streaming for Qwen4 (bit-exact) and per-32 INT8 global KV for Glimmer 1.5.
- **OpenAI API & WebUI:** Streaming completions, tool calls, `--think-budget`, SSD prefix cache, live dashboard (`:8095`), browser chat UI, and an in-browser model loader (weights, context up to 1M, KV precision).
- **Optional `.scoria` packs (Qwen4):** 5.31 bpw `IQ5_KS`/`IQ5_K` packs on Hugging Face for lower KLD than `UD-Q4_K_XL` and ~7 s startup.

## Experimental NemoChonk Nano 95B A7B Preview

Use the first shard of the two-file `UD-Q4_K_XL` release. Scoria opens its sibling
automatically. This path requires Q8_0 dense weights and MXFP4 experts. The
`UD-IQ2_XXS` variant uses incompatible quantizations.

```bash
model=../NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
bin/scoria run "$model" --ids 1,1000,2000 --gen 6
bin/scoria serve "$model" --port 18096 --effort low
```

The OpenAI chat endpoint uses model ID `nemochonk-nano-95b-a7b` and the embedded
Tekken tokenizer and chat template. Supported reasoning efforts are `low`,
`high` and `max`. Nano supports text, function tools and image input with a compatible Pixtral projector.
See [Vulkan iGPU and Intel NPU vision offload](docs/IGPU.md) for Qwen4, Nano and Glimmer. Experimental sparse attention
allows up to 524,288 tokens including generation. In the model dialog choose
262144 or 524288 and leave KV precision on Auto. Prompt lookup is optional.
For a dedicated server try `scoria serve "$model" --ctx 262144 --nano-lookup`.
See [Nano memory costs and validation limits](docs/NANO.md#long-context-and-speculation)
before sending a large prompt.

HIP runs the dense backbone (SoA Q8_0 + F32), Codex's verified mixer kernels
(`src/kernels/nano.h`: conv, delta, gate_norm, attention), and a global Tier-1
SoA `uint4` MXFP4 expert cache. Shortcut-MoE dispatches routing and latent
projections before attention/GDN + shared FFN to overlap host dispatch. Tier-3
cache misses execute on the CPU with AVX2 `vpshufb` (`src/nano_cpu.cpp`, 14T
default) while GPU cache hits run concurrently. With Vulkan enabled,
`--nano-misses igpu` moves the two miss projections to an integrated GPU.
See [CPU use and throughput](docs/NANO.md#integrated-gpu-expert-misses).
When built with
`-DSCORIA_CUDA=ON`, up to 4 full MoE layers stay resident in an optional static
RTX 5060M vault (`src/nano_5060m.cpp`). Use a host with at least 64 GiB RAM for
the memory-mapped checkpoint. The server reuses matching prefixes and batches pairs of input tokens.
Optional prompt lookup and experimental neural drafting are described in
[Nano decoding](docs/NANO.md#long-context-and-speculation).

### Nano expert cache & offload

Scoria keeps dense matrices on the GPU and shares a global SoA `uint4` LRU
cache across all non-5060M MoE layers. Promoting a missed pair uploads
3.1875 MiB (up to 2 misses per layer while filling, 1 once full with a 2-miss
admission filter for caches >= 64 slots).

- `SCORIA_NANO_CACHE_MIB` (alias `SCORIA_NANO_CACHE_MB`) sets the XTX VRAM
  budget in MiB (default 16384, 0 disables caching). Scoria reserves 1.5 GiB
  after dense uploads, rounds down to whole slots, and halves the allocation
  on GPU out-of-memory errors. Check stderr for actual capacity.
- `SCORIA_NANO_5060M` sets the number of static MoE layers offloaded to the
  RTX 5060M (0..4, default 4 when built with `-DSCORIA_CUDA=ON`).
- `SCORIA_NANO_FP16_5060M=1` uses FP16 staging I/O for the RTX 5060M vault.
- `SCORIA_NANO_OVERLAP=0|1` is accepted and validated for compatibility with
  earlier scripts.
- `SCORIA_NANO_CACHE_STATS=1` writes per-step hits, misses, promoted bytes,
  evictions and per-layer hit/miss counts to stderr.
- `SCORIA_NANO_STATS=1` prints load time and end-to-end throughput summaries.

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

- **GPU:** Single AMD RX 7900 XTX (24 GiB, `gfx1100`) with ROCm / HIP and `cmake >= 3.21`. *(Driving a desktop from the same card? Use `--profile desktop` + `g4u5d5`; see [hardware presets](docs/TECHNICAL.md#hardware-presets--optional-second-gpu-offload).)*
- **Host RAM:** 48–64 GiB+ recommended for Qwen4 (`32 GiB` supported via `--profile ram32`).
- **Python:** `pip install -r requirements.txt` for serving, tokenization, conversion, and CPU vision.

## Quick start

```bash
# 1. Install unified CLI symlink & build (pure ROCm/HIP, no CUDA)
ln -sf "$PWD/bin/scoria" ~/.local/bin/scoria
scoria build
pip install -r requirements.txt

# 2. Serve Muse Glimmer 1.5 30B + DFlash-2 directly from GGUF (1M ctx, tokenizer embedded)
scoria serve /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    --dflash /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --ctx 1048576 --kv 8 --port 8090

# Or serve Qwen4-35B-A3B directly from GGUF (pass the first shard if multi-shard)
scoria serve /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --model-dir /path/to/tokenizer-dir --profile iq5 --port 8090 \
    --cache-dir ./kvcache --cache-mb 32768 --cache-ttl 86400

# 3. Live stats dashboard, chat UI (with model loader) & server status
scoria dashboard --port 8095 --backend http://127.0.0.1:8090
scoria status
```

> **Optional `.scoria` pack setup (Qwen4):** `curl -fsSL https://scoria.wzh.ng/install.sh | bash` ([inspect](site/install.sh)) or `scoria setup`.
> **Update later:** `scoria update`.
> **Using a coding agent?** Point it at [docs/AGENT-SETUP.md](docs/AGENT-SETUP.md).

## CLI

`bin/scoria` (symlinked to `~/.local/bin/scoria` by `site/install.sh` or `ln -sf "$PWD/bin/scoria" ~/.local/bin/scoria`) forwards all flags verbatim to the underlying binaries and Python tools:

| Command | Description |
|---|---|
| `scoria build [--cuda] [-j N]` | Configure and build HIP binaries (`cmake`) |
| `scoria serve [args...]` | Start the OpenAI-compatible HTTP server (`tools/serve.py`) |
| `scoria ui [args...]` | Start WebUI + API server with no model loaded (`--models-dir`, `--open`) |
| `scoria run [args...]` | Run native CLI inference (`build/scoria-run`) |
| `scoria dashboard [args...]` | Start live telemetry dashboard & browser chat (`tools/dashboard.py`) |
| `scoria chat [args...]` | Start standalone browser chat UI (`tools/chat_ui.py`) |
| `scoria status [--url URL] [--json]` | Check live server health, model, phase, and context |
| `scoria info [args...]` | Inspect a `.scoria` pack (`build/scoria-info`) |
| `scoria setup` / `update` / `convert` | Pack wizard, self-updater, and checkpoint converter |
| `scoria paths [--json]` | Show resolved XDG directories and active model search paths |
| `scoria config [args...]` | View or update `~/.config/scoria/config.json` |
| `scoria version` / `help [cmd]` | Print version or subcommand help |

Default XDG directories: config `~/.config/scoria/config.json`, models `~/.local/share/scoria/models`, request log `~/.local/state/scoria/serve-log.jsonl`, and cache `~/.cache/scoria` (SSD KV cache under `kvcache/` when configured).

Environment overrides: `SCORIA_PYTHON` (Python interpreter; auto-detects `.venv` or sibling `venv-conv`), `SCORIA_URL` (default `http://127.0.0.1:8090` for `scoria status`), `SCORIA_MODELS_DIR`, `SCORIA_LOG`, and `SCORIA_CACHE_DIR`.

With `scoria ui`, select Muse Glimmer and click **Load model**. Automatic acceleration uses a single
`dflash-Muse-Glimmer-1.5-30B-*.gguf` drafter in the model directory. With multiple matches, choose one
from **Acceleration**. With none, the loader shows standard decoding. Choose **Off** to save GPU memory.
The chat header shows the loaded configuration. Check drafted tokens on the dashboard for actual use.

## Documentation

- [docs/TECHNICAL.md](docs/TECHNICAL.md) — full benchmarks, kernel numbers, eGPU design, browser loader, `.scoria` packs & conversion, presets, and repo layout
- [docs/GLIMMER-PERFORMANCE.md](docs/GLIMMER-PERFORMANCE.md) — Muse Glimmer 1.5 + DFlash-2 + HIP graph benchmarks
- [docs/GLIMMER-VISION.md](docs/GLIMMER-VISION.md) — optional `mtmd` vision setup for Glimmer 1.5
- [docs/DESIGN.md](docs/DESIGN.md) — engine architecture and kernel design
- [docs/FORMAT.md](docs/FORMAT.md) — `.scoria` pack format and encodings
- [docs/AGENT-SETUP.md](docs/AGENT-SETUP.md) — step-by-step runbook for AI coding agents
- [docs/ADDING-A-MODEL.md](docs/ADDING-A-MODEL.md) — guide for adding a new model architecture

## Vision and multi-image requests

Qwen vision groups uncached images within a request up to 1,048,576 resized
pixels per batch. Duplicate image URLs are encoded once. On memory pressure
the server splits batches and can retry a single CUDA image on CPU.
Independent chat requests still run sequentially.

For Muse Glimmer on an RX 7900 XTX, try `scoria ui --vision-device xtx`
with the Vulkan-backed mtmd adapter built and the matching projector beside
the GGUF. This experimental mode loads the projector for each uncached image,
copies the embeddings to host memory, then releases the projector. It checks
for 3 GiB of free GPU memory before loading. Leave additional headroom for
large images. Reduce text context or select CPU vision if memory is tight.
The text model stays resident. CPU remains the default. Vulkan embeddings
can differ slightly from CPU embeddings.
