# scoria

A lean, single-model inference engine for **Qwen4-35B-A3B** (`qwen4exp`) on the **AMD RX 7900 XTX** (gfx1100), in C++/HIP.
Inspired by [Basalt](https://github.com/jesdga95/basalt) (Blackwell/NVFP4); written from scratch for RDNA 3, which has no FP8/FP4 units.

Status: design + microbenchmarks. See [DESIGN.md](DESIGN.md).

- `bench/` — gfx1100 kernel microbenchmarks (GEMV bandwidth, Infinity Cache residency)
- `tools/` — baseline harnesses (llama.cpp server decode timing, expert-offload sweep)
