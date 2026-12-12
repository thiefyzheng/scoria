# Prefill Optimization Results

## Summary

Replaced the M=8 batched-decode prefill loop with a dedicated **chunked WMMA prefill path** (`Model::prefill_chunk`, auto-sized `C = 1024` / `512` from free VRAM) using `v_wmma_f32_16x16x16_f16_w32` on gfx1100. Prefill speed jumped from **462–473 tok/s** to **3,079–4,586 tok/s** (**6.7–9.9× speedup**), beating `llama.cpp` Vulkan (`UD-Q4_K_XL`) on the RX 7900 XTX by **+10% to +33%** across 512–8K prompt lengths while running on scoria's higher-precision 5.0 bpw `g4u5d5` + `i8g64` pack. All 5 correctness gates pass.

## Benchmarks: Before → After vs llama.cpp (RX 7900 XTX, VRAM 1350 MHz)

Pack: `qwen4-35b-a3b-g4u5d5-i8g64.scoria` (fp16 KV at 8K–32K ctx).
Reference: `llama.cpp` Vulkan (`build-vk`, `GGML_VK_VISIBLE_DEVICES=1`, `UD-Q4_K_XL`, `-fa 1 -ot "ple_embedding=CPU"`).

| Prompt length | scoria before (`M=8`) | scoria after (`C=1024`) | Speedup | llama.cpp Vulkan (XTX) | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| **512** | 461.6 tok/s (1.109 s) | **3,078.5 tok/s** (0.166 s) | **6.67×** | 2,791.4 tok/s | **+10.3%** |
| **2,048** | 472.5 tok/s (4.335 s) | **4,492.1 tok/s** (0.456 s) | **9.51×** | 3,513.9 tok/s | **+27.8%** |
| **8,192** | 464.8 tok/s (17.626 s) | **4,586.4 tok/s** (1.786 s) | **9.87×** | 3,454.7 tok/s | **+32.8%** |
| **32,768** | ~465 tok/s (~70 s) | **4,495.1 tok/s** (7.290 s) | **~9.7×** | — | flat to 32K |

- **End-to-end server (`scoria-serve`, `--ctx 65536 --mtp 6`, int8 KV):** 2,240-token prompt prefilled (including MTP KV cache population) in **708.7 ms** (**3,161 tok/s**, down from ~4.8 s), followed by **298.1 tok/s** speculative decode.
- **Decode non-regression (`code1024.ids`, `--ctx 8192`, teacher-forced):** 165.0 tok/s before → **164.1 tok/s** after (within run-to-run noise).

## What Landed (Step by Step)

1. **Chunked prefill driver (`Model::prefill_chunk`, `PMAX = 512`)** in `src/model.cpp` / `src/model.h`, wired into `Generator::prefill()` (`src/spec.h`) for prompts > 16 tokens, with `--prefill` flag in `src/scoria_run.cpp` and `--engine-bin` option in `tools/serve.py`.
   - Allocates a shared ~132 MiB `PrefillBuf` lazily on first prefill (aliasing non-overlapping MoE, GDN, and QSA scratch buffers) and budgets 144 MiB into the `kv8_` VRAM auto-selection so 64K ctx + MTP never OOMs.
   - `lm_head` + final `hc` mixer run **only on the last token** of the final chunk.
   - Pipelined H2D staging (`ev_io` event sync + raw bf16 embedding upload + 8-thread CPU PLE gather with O(1) `eos_` segment tracking) overlaps CPU staging with GPU compute of the previous chunk.
2. **WMMA dense GEMMs (`src/kernels/gemm_pf.h`, `tests/test_gemm_pf.cpp`):**
   - `gemm_i8g64` (`BM=128, BN=64, BK=64`, 256 threads = 8 waves, 1-pass coalesced 64B `W` loads, 128-bit LDS loads/stores): **40.4 TFLOPS** on `qkvz` (`12288×2048`), rel err `2.76e-4`.
   - `gemm_i8g64_t` (`BM=64, BN=32, BK=64`) for hyper-connection `down_inject`, `gemm_bf16` for router & GDN `a|b`.
3. **Grouped MoE WMMA GEMM (`src/kernels/moe_pf.h`):**
   - GPU counting sort (`bucket_experts_pf`) emitting compact up-to-64-token tiles per expert (`BM=64`).
   - `moe_gateup_pf` (256 threads = 8 waves): threads 0..127 dequantize gate weights while threads 128..255 dequantize up weights simultaneously (1 barrier/K-step), using packed fp16 exponent-trick dequantization and 128-bit LDS loads/stores; supports `q4g32`, `q5g64`, and K-quants (`q4k`/`q5k`/`q6k`).
   - `moe_down_pf` (`BM=64, BN=128`, 256 threads) writes per-`(token, slot)` outputs; `moe_reduce_pf` sums the 8 slots in fixed order + shared expert output (zero float atomics, deterministic).
4. **Chunked WY/UT GDN prefill (`src/kernels/gdn_pf.h`, `tests/test_gdn_pf.cpp`):**
   - Parallel conv1d + SiLU + L2 norm + gating over the chunk, chunk-size-64 WY/UT preparation (`A = (I + L)^{-1}` in f32, WMMA for `KK^T`, `QK^T`, `W`, `U_raw`), and 64-block (`dim3(32, 2)`, 256 threads = 1 wave on 96 CUs) WMMA state recurrence.
   - Validated against per-token `gdn::gdn_core` over 200 random tokens: `y_rel = 4.40e-4`, `rec_rel = 3.67e-4`, `conv_rel = 0.00e+00`, 413 µs/layer.
5. **Batched QSA attention (`src/kernels/qsa_pf.h`):**
   - Reuses `qsa::prep`, `qsa::prep_index`, `qsa::index_scores` (skipped when `ng <= 512`), and `qsa::select_topk2` for exact selection parity with decode, followed by a single-launch `qsa_attn_pf` (`dim3(NKV, M)`, no split-K scratch).
6. **Batched hc mixes, norms, PLE (`src/kernels/ops_pf.h`):**
   - `hc_norm_combine_pf`, `hc_lo_inject_pf`, `hc_gate_mix_pf`, `ple_mix_pf` (single launch keeping dilated conv state in registers across the chunk), `router_topk_pf`.

### Progression (2K prompt)

| Milestone | tok/s | ms/chunk |
|---|---:|---:|
| Baseline (`M=8` batched decode) | 472.5 | 16.93 (M=8) |
| First chunked prefill (`PMAX=256`, `BM=16` MoE, `BM=64` dense) | 1,711 | 149.6 (C=256) |
| `PMAX=512`, `BM=32` MoE, packed fp16 dequant, 128-bit LDS | 2,683 | 190.8 (C=512) |
| `BM=128` WMMA dense GEMM + 4-thread PLE | 2,983 | 171.6 (C=512) |
| 256-thread simultaneous gate+up MoE + `BN=128` down | 3,091 | 165.7 (C=512) |
| `BM=64` MoE tiles (hot-expert weight reuse) | 3,246 | 157.7 (C=512) |
| 64-block GDN state + `BM=64` `hc_down` + 8-thread PLE | 3,299 | 155.2 (C=512) |
| Overlapped H2D/CPU staging (`ev_io`) + raw bf16 `emb` upload | 3,442 | 148.8 (C=512) |
| Fused `hc_down`/`hc_up_mix` + fp16/`<28KB` LDS GDN | 3,630 | 141.0 (C=512) |
| Auto `C=1024` chunking (32 avg tokens/expert) | **4,492** (4,586 at 8K) | **228.0 (C=1024)** |

## What Was Tried and Failed (Reverted)

- **INT8 WMMA (`v_wmma_i32_16x16x16_iu8_w32`) on `i8g64`:** On RDNA 3 (gfx1100), `iu8` WMMA runs at the exact same 32-cycle rate (61.4 TOPS) as `f32_16x16x16_f16` (61.4 TFLOPS), while needing extra per-group `i32→f32` scaling and `quant_x_i8g64`, yielding 42.5 TFLOPS vs 40.4 TFLOPS for f16 WMMA at 14× higher relative error (`3.8e-3` vs `2.76e-4`). Kept f16 WMMA.

- **Non-temporal loads (`__builtin_nontemporal_load`) on weights in prefill GEMMs/MoE:** Severe regression (`gemm_i8g64` dropped from 32.6 → 8.6 TFLOPS; overall prefill dropped from 1,711 → 1,398 tok/s). Unlike `M=1` decode, prefill has 4–8 M-blocks (and multiple hot-expert tiles) reading the same weights concurrently; bypassing L2/MALL caused redundant VRAM traffic. Reverted to normal cached loads.
- **`BM=64, BN=128` dense GEMM with 1 thread per `W` row:** Dropped `gemm_i8g64` from 32.6 → 16.8 TFLOPS due to completely uncoalesced `W` loads (2048-byte stride between adjacent lanes) and doubled accumulator VGPR pressure (64 VGPRs). Replaced with `BM=128, BN=64`, 256 threads (4 lanes/row = 64B coalesced), which hit 40.4 TFLOPS.

## Correctness Gates (Section 4)

| Gate | Result | Details |
|---|---|---|
| **Logits vs decode (96-tok)** | **PASS** | `KLD = 0.004673`, `max|dlogit| = 0.9848`, exact top-1 match (`745`: 18.800 vs 18.777), `5/5` top-5 overlap |
| **Determinism (2 runs)** | **PASS** | `cmp -s` byte-identical across repeated 96-token dumps |
| **Greedy generation (1K prompt)** | **PASS** | 39 consecutive generated tokens identical to decode path, reconverging for tokens 48–63 |
| **Decode speed non-regression** | **PASS** | 165.0 tok/s before → 164.1 tok/s after |
| **Server end-to-end (port 8091, 64K ctx + MTP 6)** | **PASS** | 2,240-tok prompt in 708.7 ms (3,161 tok/s), coherent reply, 298.1 tok/s decode |

## Final Profile Breakdown (`SCORIA_PROFILE=1`, `C=1024`, 215.5 ms GPU/chunk)

- `pf moe gateup`: 43.4 ms (20.1%)
- `pf gdn core`: 33.2 ms (15.4%)
- `pf gdn in`: 28.2 ms (13.1%)
- `pf moe down`: 19.7 ms (9.1%)
- `pf hc attn + mlp`: 31.7 ms (14.7%)
- `pf qsa attn`: 15.4 ms (7.2%)
- Everything else (`gdn out`, `qsa in/prep/out/select`, `shexp`, `io/embed`, `route+bucket`, `ple`, `final+head`): 43.9 ms (20.4%)

## Open Issues / Future Speedups

- **Further MoE / dense headroom:** `moe_gateup_pf` and `gemm_i8g64` can still be pushed closer to peak WMMA throughput with deeper K-loop pipelining.
- **K-quant packs (`q4k`/`q5k`/`q6k`):** `dequant32_to_f16` implements all three formats and passes `test_moe_pf` (with `Q5_K` matching `q5g64` microbenchmark speed within 1%); full end-to-end KLD gating on a `q5k-max` pack is tracked separately.

## Follow-up Kernel Optimizations (Dec 12)

A second optimization pass targeted the four largest remaining `C=1024` hotspots on the RX 7900 XTX:

1. **Coalesced `BK=128` + pipelined `moe_gateup_pf` & `moe_down_pf` (`src/kernels/moe_pf.h`):** Switched `moe_gateup_pf` to `BN=32, BM=64, BK=128` (4 adjacent lanes/row = 64B cache-line coalesced weight loads instead of 1024B-strided 32B loads, 16 K-steps instead of 32) and added register weight prefetching overlapped with WMMA in both `moe_gateup_pf` and `moe_down_pf`.
2. **Wave-tail fix + double-buffered `hc_down_pf` & pipelined `gemm_i8g64` (`src/kernels/gemm_pf.h`):** Switched `hc_down_pf` to `BM=32, BN=32` (288 blocks at `M=1024` = exact `3.0 × 96` CUs, eliminating the 50% CU wave tail) with 18.4 KB double-buffered LDS; added 5-VGPR `W`/`S` prefetching to `gemm_i8g64`.
3. **Block-2×2 parallel triangular inverse + padded `sKT` in GDN (`src/kernels/gdn_pf.h`):** Replaced the 64-barrier serial triangular solve in `gdn_chunk_prep_pf` with parallel wave-lockstep 32×32 diagonal solves + 2-step off-diagonal update, transposed `sKT[128][72]` for 128-bit LDS reads, and eliminated the 16-way LDS bank conflict in `gdn_chunk_state_pf`.
4. **4-wave WMMA Flash-QSA (`src/kernels/qsa_pf.h`, `tests/test_qsa_pf.cpp`):** Replaced the 185-VGPR scalar FP32 `qsa_attn_pf` with a `BT=64`, 128-thread, 20.1 KB LDS (3 WGs/CU) WMMA kernel using packed-fp16 INT8 dequant and `log2`-domain `exp2f`. Also fixed a memory-ordering race in `qsa::cache_fetch` / `cache_fetch_pf` (`__threadfence()` before `__syncthreads()` + atomic release store on `C.tag`).

### Measured Microbenchmarks (RX 7900 XTX, `gfx1100`)

| Kernel / Benchmark | Before | After | Speedup | Accuracy Gate |
|---|---:|---:|---:|---|
| `gemm_i8g64` (`M=1024, 12288×2048`) | 727.1 us (70.9 TF) | **714.9 us (72.1 TF)** | 1.02× | `rel_err = 2.76e-4` |
| `hc_down_pf` (`M=1024`, 80×) | 181.7 us (14.53 ms) | **166–176 us (13.3–14.1 ms)** | 1.06× | `lo = 3.01e-4` |
| `moe_pf g4u5d5` (`E=32, M=128`, 32 tok/exp) | 299.3 us (235.7 + 63.6) | **183.2 us (133.2 + 50.0)** | **1.63×** | `rel_err = 5.03e-4` |
| `moe_pf g5u5d5` (`E=32, M=128`, `q5-stream`) | — | **224.8 us (166.9 + 57.9)** | — | `rel_err = 5.01e-4` |
| `moe_pf Q5_K` (`E=32, M=128`, `q5k-max`) | — | **226.1 us (167.6 + 58.6)** | — | `rel_err = 2.27e-4` |
| `gdn_pf` (`M=1024`, 30× layers) | 34.42 ms (`SCORIA_PROFILE`) | **25.57 ms** (852 us/layer) | **1.35×** | `y_rel = 4.71e-4` |
| `qsa_attn_pf` FP16 (`M=1024, sel=2048`, 10×) | 32.10 ms (3,210 us/layer) | **26.05 ms** (2,605 us/layer) | **1.23×** | `rel_err = 2.17e-4` |
| `qsa_attn_pf` INT8 (`M=1024, sel=2048`, 10×) | 40.66 ms (4,066 us/layer) | **20.56 ms** (2,056 us/layer) | **1.98×** | `rel_err = 4.39e-4` |
| `gemv_m_bench` `lm_head` (`M=1` / `M=4`) | — | **0.575 ms (913 GB/s)** / **0.600 ms (875 GB/s)** | 95% peak BW | — |
| `test_kv_stream` (FP16 & INT8, hot + forced evict) | — | **0.000e+00 max diff** | bit-exact | 6/6 PASS (to 1M ctx) |

### End-to-End `scoria-run` Verification (`g4u5d5`, mlocked PLE, `C=1024`)

| Prompt Length | KV Format | Before (Dec 10) | After (Dec 12) | Wall-Clock | Plain Decode (64 tok) |
|---:|---|---:|---:|---:|---:|
| **8,192** | FP16 | 4,586.4 tok/s (1.786 s) | **4,816.7 tok/s** | **1.701 s** (212.6 ms/chunk) | 157.7 tok/s |
| **32,768** | INT8 | 4,495.1 tok/s (7.290 s) | **5,049.7 tok/s** | **6.489 s** (202.8 ms/chunk) | 155.4 tok/s |
