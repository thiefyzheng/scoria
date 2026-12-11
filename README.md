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
- **Multimodal & optional 5060M offload:** 3D mRoPE + OpenAI `image_url` support with a standalone CUDA ViT encoder (`libscoria_vision.so`, BF16/FP8/NVFP4) and optional 10–12 layer FP8+NVFP4 prefill pipeline offload on an RTX 5060M (`SCORIA_5060M_LAYERS=10`, see [EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md)).
- **Serving & Prefix Cache:** `scoria-serve` + `tools/serve.py` provide an OpenAI-compatible server with live/host-RAM or **content-addressed 512-token SSD prefix caching** (`--cache-dir`, LRU + TTL, auto-pinning for system/tool harness prefixes, multi-turn vision prefix reuse), on-demand VRAM unload/reload (`/unload`, `/load`, `--idle-unload`), and a live stats & VRAM control dashboard (`tools/dashboard.py`).

## Layout

- `src/`: the engine (`model.cpp`, `cuda_stage.cpp`, `vision_5060m.cpp`) and its kernels (`src/kernels/`); `scoria-run` (ids in, logits or tokens out) and `scoria-serve`
- `convert/`: BF16 safetensors (plus optionally a GGUF's experts) to a `.scoria` pack ([FORMAT.md](FORMAT.md))
- `ref/`: CPU reference forward pass and the KLD harness used to score quantizations
- `tools/`: OpenAI-compatible server (`serve.py`), live stats & VRAM dashboard (`dashboard.py`), 5060M vision wrapper (`vision_5060m.py`), browser chat (`chat_ui.py`), `systemd --user` service templates (`scoria-serve.service`, `scoria-dashboard.service`), and benchmarking scripts
- `bench/`, `tests/`: kernel microbenchmarks and unit tests

[DESIGN.md](DESIGN.md) covers the architecture and decisions; [EXP-KV-STREAM.md](EXP-KV-STREAM.md) and [EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md) cover 1M KV streaming and dual-GPU offload; MORNING.md and HANDOFF-prefill.md are working notes.

## Build and run

```
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build -j
# Optional: build the RTX 5060M vision encoder shared library
g++ -O3 -std=c++20 -shared -fPIC -I/usr/local/cuda/include src/vision_5060m.cpp -o build/libscoria_vision.so \
    /usr/local/cuda/lib64/libcudart.so /usr/local/cuda/lib64/libcublasLt.so /usr/local/cuda/lib64/libnvrtc.so -lcuda

# All-rounder (all-q5g64 5.25 bpw + KV streaming, up to 256K-1M ctx):
python convert/convert.py --model Qwen4-35B-A3B --out model-q5.scoria --profile q5-stream
python tools/serve.py model-q5.scoria --profile q5-stream --port 8090 --cache-dir ~/qwen4/kvcache --cache-mb 32768 --cache-ttl 86400

# Max quality (Q5_K 5.5 bpw experts from GGUF + INT8 KV streaming + 4096-group cache):
python convert/convert.py --model Qwen4-35B-A3B --out model-q5k.scoria --profile q5k-max --experts-gguf Qwen4-Q5_K-00001-of-XXXXX.gguf
python tools/serve.py model-q5k.scoria --profile q5k-max --port 8090

# Live stats, prefill/decode activity, and manual VRAM unload/reload dashboard:
python tools/dashboard.py --port 8095 --backend http://127.0.0.1:8090
```

The Python tools look for the model, llama.cpp checkout and data in the directory *above* this repo. Set
`SCORIA_WORKSPACE` to point them elsewhere.
