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
  - Keeps a shadow NVFP4+FP8 copy of layers 30..39 on the 5060M (prefill only; decode remains full `g4u5d5`/`i8g64` on XTX).
  - NVFP4 quantization on 8–10/40 layers during prefill introduces small KLD on those layers' prompt states.
  - Only helps multi-chunk prompts (≥ 4K tokens) where the 2-stage pipeline amortizes the final chunk drain.

## Measured End-to-End Results (Working Implementation)

Implemented in `src/cuda_stage.{h,cpp}` + `src/kernels/cuda_stage_kernels.h` (opt-in via `SCORIA_5060M_LAYERS=N`, zero `nvcc` dependency — compiled as C++ with `libnvrtc`, `libcublasLt`, and PTX 8.7 `mxf4nvf4` driver JIT).

### Architecture
- **Stage 1 (RX 7900 XTX):** Runs layers `0 .. (40 - N - 1)` in chunked WMMA (`C = 1024`), converts the `1024 × 8192` residual to fp16 (16 MB), copies to a double-buffered pinned host slot, and hands off asynchronously to a CUDA worker thread.
- **Stage 2 (RTX 5060M):** Runs the final `N` layers (`(40 - N) .. 39`) overlapped with XTX's next chunk:
  - Dense projections (`hc`, `qkvz`, `ab`, `gdn_out`, `qkvi`, `qsa_o`, `router`, `shared_expert`): `cuBLASLt` FP8 E4M3 (`alpha = 1 / 448²` to keep FP16 output normalized).
  - Routed MoE (`gate_up`, `down`): hand-written PTX 8.7 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (verified bit-exact `max_err = 0.0` in `tests/test_nvfp4_5060m.cpp`), with `64×` weight / `8×` activation pre-scale so `UE4M3` block scales stay out of subnormals.
  - Full GDN recurrence + QSA top-512 sparse attention kernels compiled via NVRTC.
- **End-of-prefill handoff:** On the final chunk, drains the 5060M worker, copies the last token's residual (16 KB) + offloaded layers' GDN states and QSA KV caches back to XTX, and runs `final hc + lm_head` + subsequent decode 100% on XTX.

### Throughput (`qwen4-35b-a3b-g4u5d5-i8g64.scoria`, `C = 1024`, FP16 KV)

| Prompt | llama.cpp Vulkan | XTX-only (`main`) | 5060M 8 layers (`32..39`) | 5060M 9 layers (`31..39`) | 5060M 10 layers (`30..39`) | Gain vs XTX-only | Gain vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** (`8192`) | 3,514 tok/s | 4,586 tok/s (1.79 s) | 5,135 tok/s (1.60 s) | — | **5,302 tok/s (1.55 s)** | **+15.6%** | **+50.9%** |
| **32K** (`32768`) | 3,455 tok/s | 4,495 tok/s (7.29 s) | 5,235 tok/s (6.26 s) | 5,417 tok/s (6.05 s) | **5,551 tok/s (5.90 s)** | **+23.5%** | **+60.7%** |

- **5060M VRAM free (of 7.56 GiB, at 32K ctx):** 8 layers = 1.02 GiB free; 9 layers = 0.46 GiB free; 10 layers = 0.12 GiB free (after aliasing non-overlapping scratch buffers and shrinking `lt_ws` to 4 MB).
- **Load time:** ~10–12 s on 16 CPU threads to convert the last 8–10 layers' `q4g32`/`q5g64` experts to NVFP4 and upload to 5060M.
- **Short prompts (`≤ 2K`):** Pipeline drain overhead exceeds the layer savings (`C=512` 2K = 3,891 tok/s vs 4,492 tok/s XTX-only; 1K single-chunk = 3,252 tok/s vs 3,963 tok/s XTX-only). The 2-stage pipeline is a win for prompts `≥ 4K`.

### Correctness & Decode Handoff
- **NVFP4 `m16n8k64` unit test (`tests/test_nvfp4_5060m.cpp`):** `max_err = 0.000e+00 (EXACT PASS)`.
- **96-token logits vs XTX-only:** 1 layer (layer 39) = top-4 exact match, `KLD = 0.035`; 8 layers (`32..39`, with `UE4M3` pre-scale) = top-3 preserved, `KLD = 0.249` (dominated by 4-bit activation quantization across 8 layers).
- **1024-token prefill + 32-token greedy decode handoff (`--gen 32`):**
  - **8 layers (`32..39`):** **32 / 32 generated tokens bit-for-bit identical** to XTX-only (158.5 tok/s decode on XTX).
  - **10 layers (`30..39`):** First 13 tokens identical, one near-tie swap, then reconverges identically (157.7 tok/s decode on XTX).
