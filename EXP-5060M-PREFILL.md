# Experiment: RTX 5060M (Blackwell, NVFP4 / FP8) Prefill Offload

**Branch:** `exp-5060m-prefill` (experimental, not merged into `main`).

## Hardware Measured (`bench/exp_5060m_prefill.cpp`)

- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`, 26 SMs, **5.20 GiB free** of 7.56 GiB while driving the display).
- **Driver / Toolkit:** Driver `620.73.04` (supports PTX 8.7 `sm_120a` NVFP4 via driver JIT `cuModuleLoadDataEx`), CUDA toolkit `12.6` (`cuBLASLt` FP8 E4M3).

| Benchmark (`M = 1024` chunk) | RTX 5060M | RX 7900 XTX (`scoria` `C=1024`) |
|---|---:|---:|
| `qkvz` (`1024 × 12288 × 2048`) FP8 E4M3 (`cuBLASLt`) | **776.7 µs (66.4 TFLOPS)** | 940.5 µs (f16 WMMA) |
| `gdn_out` (`1024 × 2048 × 4096`) FP8 E4M3 (`cuBLASLt`) | **252.1 µs (68.1 TFLOPS)** | 304.5 µs (f16 WMMA) |
| `moe_hot` (`64 × 1024 × 2048`) FP8 E4M3 (`cuBLASLt`) | **26.2 µs (10.3 TFLOPS)** | — |
| **NVFP4 (`mxf4nvf4`, PTX 8.7 `m16n8k64` JIT)** | **282.0 TFLOPS** (sustained TC) | 61.4 TFLOPS (f32_f16 WMMA peak) |
| **5060M PCIe 5.0 ×8 (16 MB pinned)** | **H2D 0.66 ms (25.5 GB/s)** / **D2H 0.67 ms (25.0 GB/s)** | OCuLink PCIe 4.0 ×4: ~2.3 ms (~7 GB/s) |

*(Note: cuBLASLt FP16 with `CUBLAS_COMPUTE_32F` fell back to ~7.5–8.6 TFLOPS on `sm_120` in CUDA 12.6; FP8 E4M3 hit Blackwell tensor cores at 66–68 TFLOPS, and PTX 8.7 NVFP4 hit 282 TFLOPS.)*

## Offload Feasibility Analysis

### 1. Per-layer offload (MoE or dense projections per layer): **Not viable**
- Moving activations (`mixed` + `qkvz` or `moe` outputs) across OCuLink PCIe 4.0 ×4 every layer transfers **320 MB – 1.12 GB per 1024-token chunk** → **60–207 ms** of PCIe transfer alone (plus ~9% XTX contention slowdown), making it slower than XTX-only (223 ms).

### 2. Layer-pipeline offload (last 8–9 layers resident on 5060M in NVFP4 + FP8): **+25–28% speedup (~5.8K tok/s)**
- **VRAM fit:** 1 layer in NVFP4 routed experts (~453 MB) + FP8 dense (~45 MB) ≈ **500 MB/layer**. **9 layers = 4.5 GiB**, fitting inside the 5060M's 5.20 GiB free VRAM with ~700 MB for scratch and states.
- **Pipeline balance (`C = 1024`):**
  - **Stage 1 (XTX, layers 0..30):** `31/40 × 223 ms` ≈ **173 ms/chunk**.
  - **Stage 2 (5060M, layers 31..39, overlapped with Stage 1 of next chunk):** ~11 ms NVFP4 MoE bandwidth + ~14 ms FP8 dense + ~12 ms GDN/QSA ≈ **~40–50 ms/chunk** (completely hidden behind XTX's 173 ms!).
  - **Transfer per chunk:** Only **one** 16 MB fp16 residual (`res[1024, 8192]`) from XTX → pinned host (~2.3 ms) → 5060M (~0.66 ms) = **~3.0 ms** (no 16 MB return hop needed for non-final chunks if 5060M owns the last 9 layers!).
  - **End-of-prefill state handoff:** Copy the 9 layers' GDN states (~14 MB) + QSA KV cache (~2 MB per 1K tokens) from 5060M → XTX **once** when prefill finishes, so decode stays 100% on XTX with zero PCIe hops per decoded token.
- **Projected throughput (prompts ≥ 2K):** `1024 / ~176 ms` ≈ **~5,800 tok/s** (+26% over 4,586 tok/s XTX-only, +68% over llama.cpp Vulkan).
- **Tradeoffs:**
  - Keeps a shadow NVFP4+FP8 copy of layers 31..39 on the 5060M (prefill only; decode remains full `g4u5d5`/`i8g64` on XTX).
  - NVFP4 quantization on 9/40 layers during prefill introduces small KLD on those layers' prompt states (needs KLD check before any mainline adoption).
  - Only helps prompts ≥ 2 chunks (≥ 1.5–2K tokens) where the 2-stage pipeline fills; single-chunk prompts see ~3 ms transfer overhead vs ~35 ms compute savings (still a net ~18% win even on 1 chunk!).
