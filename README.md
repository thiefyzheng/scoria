# scoria

A lean, single-model inference engine for **Qwen4-35B-A3B** (`qwen4exp`) on the **AMD RX 7900 XTX** (gfx1100), in
C++/HIP. Inspired by [Basalt](https://github.com/jesdga95/basalt) (Blackwell/NVFP4); written from scratch for RDNA 3,
which has no FP8/FP4 units.

**Status: experimental, under active development.** On one XTX:

- **Decode:** ~174 tok/s plain, 190–290 tok/s with MTP speculative decoding (depends on sampling and text).
- **Context:** 64K with int8 KV.
- **Formats:** int8 dense layers; q4/q5 or llama.cpp K-quant (Q4_K/Q5_K/Q6_K) experts; the 20 GB PLE n-gram table
  in host RAM.
- **Prefill:** **3.1K–4.6K tok/s** (3,079 tok/s at 512, 4,492 at 2K, 4,586 at 8K, 4,495 at 32K — ~7.3 s for 32K tokens)
  via chunked WMMA GEMMs, grouped MoE, and chunked WY/UT GDN, **10–33% faster** than llama.cpp Vulkan on the same card (2,791 / 3,514 / 3,455 tok/s at 512 / 2K / 8K with UD-Q4_K_XL).

## Layout

- `src/`: the engine (`model.cpp`) and its kernels (`src/kernels/`); `scoria-run` (ids in, logits or tokens out) and
  `scoria-serve`
- `convert/`: BF16 safetensors (plus optionally a GGUF's experts) to a `.scoria` pack ([FORMAT.md](FORMAT.md))
- `ref/`: CPU reference forward pass and the KLD harness used to score quantizations
- `tools/`: OpenAI-compatible server (`serve.py`), browser chat (`chat_ui.py`) and benchmarking scripts
- `bench/`, `tests/`: kernel microbenchmarks and unit tests

[DESIGN.md](DESIGN.md) covers the architecture and decisions; MORNING.md and HANDOFF-prefill.md are working notes.

## Build and run

```
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build -j
python convert/convert.py --model Qwen4-35B-A3B --out model.scoria --expert-gate q4g32 --expert-up q5g64 --expert-down q5g64
python tools/serve.py model.scoria --port 8090 --ctx 65536
```

The Python tools look for the model, llama.cpp checkout and data in the directory *above* this repo. Set
`SCORIA_WORKSPACE` to point them elsewhere.
