# scoria

A lean, single-model inference engine for **Qwen4-35B-A3B** (`qwen4exp`) on the **AMD RX 7900 XTX** (gfx1100), in
C++/HIP. Inspired by [Basalt](https://github.com/jesdga95/basalt) (Blackwell/NVFP4); written from scratch for RDNA 3,
which has no FP8/FP4 units.

**Status: experimental, under active development.** On one XTX:

- **Decode:** ~174 tok/s plain, 190–290 tok/s with MTP speculative decoding (depends on sampling and text).
- **Context:** 64K–128K in VRAM with int8 KV; up to **1M context** (74.8 tok/s at 1M, 97–99% decode speed on real prompts, bit-exact) via Host-RAM QSA KV streaming + GPU hot-group cache (auto for `--ctx > 131072` or `SCORIA_KV_STREAM=1`, see [EXP-KV-STREAM.md](EXP-KV-STREAM.md)).
- **Formats:** int8 dense layers; q4/q5 (`g4u5d5`, `g5u5d5`) or llama.cpp K-quant (Q4_K/Q5_K/Q6_K) experts; the 20 GB PLE n-gram table in host RAM.
- **Prefill:** **3.1K–4.6K tok/s** (3,079 tok/s at 512, 4,492 at 2K, 4,586 at 8K, 4,495 at 32K — ~7.3 s for 32K tokens)
  via chunked WMMA GEMMs, grouped MoE, chunked WY/UT GDN, and chunked MTP KV prefill, **10–33% faster** than llama.cpp Vulkan on the same card (2,791 / 3,514 / 3,455 tok/s at 512 / 2K / 8K with UD-Q4_K_XL).
- **Multimodal (XTX-only default + opt-in 5060M):** 3D mRoPE + OpenAI `image_url` support. By default, vision runs on **CPU** (lazy-loaded BF16 ViT, zero XTX VRAM, zero CUDA dependencies). Optional CUDA co-processor support (`-DSCORIA_CUDA=ON`) adds a standalone RTX 5060M ViT (`--vision-device cuda`) and 10–12 layer FP8+NVFP4 prefill offload (`SCORIA_5060M_LAYERS=10`, see [EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md)).
- **Serving & Prefix Cache:** `scoria-serve` + `tools/serve.py` provide an OpenAI-compatible server with live/host-RAM or **content-addressed 512-token SSD prefix caching** (`--cache-dir`, LRU + TTL, auto-pinning for system/tool harness prefixes, multi-turn vision prefix reuse), on-demand VRAM unload/reload (`/unload`, `/load`, `--idle-unload`), and a live stats & VRAM control dashboard (`tools/dashboard.py`).

## Prerequisites

- **GPU:** AMD RX 7900 XTX (24 GiB, `gfx1100`) with ROCm / HIP toolchain (`cmake >= 3.21`). No CUDA required for the default build.
- **Host RAM:** ≥ 48–64 GiB recommended (the 20.3 GiB PLE n-gram table is mlocked in host RAM, plus mapped host RAM for KV streaming).
- **Python (conversion & serving):** `pip install -r requirements.txt` (uses the HF Qwen4-35B-A3B checkpoint for conversion, tokenizer/chat template, and CPU vision).

## Layout

- `src/`: the engine (`model.cpp`, optional `cuda_stage.cpp` / `vision_5060m.cpp`) and its kernels (`src/kernels/`); `scoria-run` (ids in, logits or tokens out) and `scoria-serve`
- `convert/`: BF16 safetensors (plus optionally a GGUF's experts) to a `.scoria` pack ([FORMAT.md](FORMAT.md))
- `ref/`: CPU reference forward pass and the KLD harness used to score quantizations
- `tools/`: OpenAI-compatible server (`serve.py`), live stats & VRAM dashboard (`dashboard.py`), CPU/CUDA vision wrapper (`vision_5060m.py`), browser chat (`chat_ui.py`), `systemd --user` service templates (`scoria-serve.service`, `scoria-dashboard.service`), and benchmarking scripts
- `bench/`, `tests/`: kernel microbenchmarks and unit tests

[DESIGN.md](DESIGN.md) covers the architecture and decisions; [EXP-KV-STREAM.md](EXP-KV-STREAM.md) and [EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md) cover 1M KV streaming and optional dual-GPU offload; MORNING.md and HANDOFF-prefill.md are working notes.

## Build and run (XTX-only default)

```bash
# Pure ROCm/HIP build (no CUDA required)
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build -j

# Convert BF16 checkpoint -> .scoria pack (all-q5g64 5.25 bpw, recommended all-rounder)
python convert/convert.py --model Qwen4-35B-A3B --out model-q5.scoria --profile q5-stream

# Serve on OpenAI-compatible HTTP API (CPU vision enabled by default, 24h SSD prefix cache)
python tools/serve.py model-q5.scoria --profile q5-stream --port 8090 \
    --cache-dir ~/qwen4/kvcache --cache-mb 32768 --cache-ttl 86400

# Optional: max-quality Q5_K experts from a GGUF + INT8 KV streaming
python convert/convert.py --model Qwen4-35B-A3B --out model-q5k.scoria --profile q5k-max --experts-gguf Qwen4-Q5_K-00001-of-XXXXX.gguf
python tools/serve.py model-q5k.scoria --profile q5k-max --port 8090

# Live stats, prefill/decode activity, and manual VRAM unload/reload dashboard
python tools/dashboard.py --port 8095 --backend http://127.0.0.1:8090
```

### Opt-in dual-GPU (RX 7900 XTX + RTX 5060M)

```bash
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSCORIA_CUDA=ON && cmake --build build -j
SCORIA_5060M_LAYERS=10 python tools/serve.py model-q5.scoria --profile q5-stream \
    --kv 8 --kv-cache-g 4096 --vision-device cuda --port 8090
```

The Python tools look for the model, llama.cpp checkout and data in the directory *above* this repo. Set
`SCORIA_WORKSPACE` to point them elsewhere.
