# Prefill Optimization Results

## Summary

Replaced the M=8 batched-decode prefill loop with a dedicated **chunked WMMA prefill path** (`Model::prefill_chunk`, `PMAX = 512`) using `v_wmma_f32_16x16x16_f16_w32` on gfx1100. Prefill speed jumped from **462–473 tok/s** to **2,880–3,456 tok/s** (**6.2–7.4× speedup**), matching and slightly beating `llama.cpp` Vulkan (`UD-Q4_K_XL`) on the RX 7900 XTX at 512 and 8K prompt lengths while running on scoria's higher-precision 5.0 bpw `g4u5d5` + `i8g64` pack. All 5 correctness gates pass.

## Benchmarks: Before → After vs llama.cpp (RX 7900 XTX, VRAM 1350 MHz)

Pack: `qwen4-35b-a3b-g4u5d5-i8g64.scoria` (fp16 KV at 8K–32K ctx).
Reference: `llama.cpp` Vulkan (`build-vk`, `GGML_VK_VISIBLE_DEVICES=1`, `UD-Q4_K_XL`, `-fa 1 -ot "ple_embedding=CPU"`).

| Prompt length | scoria before (`M=8`) | scoria after (`C=512`) | Speedup | llama.cpp Vulkan (XTX) | vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| **512** | 461.6 tok/s (1.109 s) | **2,879.5 tok/s** (0.178 s) | **6.24×** | 2,791.4 tok/s | **+3.2%** |
| **2,048** | 472.5 tok/s (4.335 s) | **3,441.8 tok/s** (0.595 s) | **7.28×** | 3,513.9 tok/s | **98.0%** |
| **8,192** | 464.8 tok/s (17.626 s) | **3,456.3 tok/s** (2.370 s) | **7.44×** | 3,454.7 tok/s | **+0.05%** |
| **32,768** | ~465 tok/s (~70 s) | **3,430.7 tok/s** (9.551 s) | **~7.4×** | — | flat to 32K |

- **End-to-end server (`scoria-serve`, `--ctx 65536 --mtp 6`, int8 KV):** 2,240-token prompt prefilled (including MTP KV cache population) in **814.9 ms** (**2,749 tok/s**, down from ~4.8 s), followed by **296.5 tok/s** speculative decode (8/9 drafts accepted).
- **Decode non-regression (`code1024.ids`, `--ctx 8192`, teacher-forced):** 165.0 tok/s before → **165.0 tok/s** after (0.0% regression).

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
| Overlapped H2D/CPU staging (`ev_io`) + raw bf16 `emb` upload | **3,442** | **148.8 (C=512)** |

## What Was Tried and Failed (Reverted)

- **Non-temporal loads (`__builtin_nontemporal_load`) on weights in prefill GEMMs/MoE:** Severe regression (`gemm_i8g64` dropped from 32.6 → 8.6 TFLOPS; overall prefill dropped from 1,711 → 1,398 tok/s). Unlike `M=1` decode, prefill has 4–8 M-blocks (and multiple hot-expert tiles) reading the same weights concurrently; bypassing L2/MALL caused redundant VRAM traffic. Reverted to normal cached loads.
- **`BM=64, BN=128` dense GEMM with 1 thread per `W` row:** Dropped `gemm_i8g64` from 32.6 → 16.8 TFLOPS due to completely uncoalesced `W` loads (2048-byte stride between adjacent lanes) and doubled accumulator VGPR pressure (64 VGPRs). Replaced with `BM=128, BN=64`, 256 threads (4 lanes/row = 64B coalesced), which hit 40.4 TFLOPS.

## Correctness Gates (Section 4)

| Gate | Result | Details |
|---|---|---|
| **Logits vs decode (96-tok)** | **PASS** | `KLD = 0.001499`, `max|dlogit| = 0.6269`, exact top-1 match (`745`: 18.800 vs 18.764), `5/5` top-5 overlap |
| **Determinism (2 runs)** | **PASS** | `cmp -s` byte-identical across repeated 96-token dumps |
| **Greedy generation (1K prompt)** | **PASS** | 46 consecutive generated tokens identical to decode path (near-tie at token 46) |
| **Decode speed non-regression** | **PASS** | 165.0 tok/s before → 165.0 tok/s after |
| **Server end-to-end (port 8091, 64K ctx + MTP 6)** | **PASS** | 2,240-tok prompt in 814.9 ms, coherent reply, 8/9 MTP drafts accepted (296.5 tok/s decode) |

## Final Profile Breakdown (`SCORIA_PROFILE=1`, `C=512`, 144.7 ms GPU/chunk)

- `pf moe gateup`: 36.9 ms (25.5%)
- `pf gdn core`: 22.9 ms (15.8%)
- `pf gdn in`: 15.4 ms (10.7%)
- `pf moe down`: 13.3 ms (9.2%)
- `pf hc attn + mlp`: 21.8 ms (15.1%)
- `pf qsa attn`: 8.6 ms (5.9%)
- Everything else (`gdn out`, `qsa in/prep/out/select`, `shexp`, `io/embed`, `route+bucket`, `ple`, `final+head`): 25.8 ms (17.8%)

## Open Issues / Future Speedups

- **Further MoE / dense headroom:** `moe_gateup_pf` (36.9 ms) and `gemm_i8g64` (40.4 TFLOPS vs ~122 TFLOPS peak) can be pushed further with double-buffered LDS K-loops or `v_wmma_i32_16x16x16_iu8` (int8 activations).
- **MTP prefill batching:** In `Generator::prefill()`, MTP catch-up still feeds `M=8` chunks (`mtp_prefill_from_pf`), costing ~150 ms on a 2.2K prompt; a dedicated MTP prefill chunk would bring server end-to-end prefill from ~2.75K up to ~3.4K tok/s.
- **K-quant packs (`q4k`/`q5k`/`q6k`):** `dequant32_to_f16` implements all three formats, but only `g4u5d5` (`q4g32`/`q5g64`) was end-to-end gated in this run.
