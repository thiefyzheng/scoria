# Prefill Optimization Results

## Overnight Run Summary

- **Branch:** `prefill` (not merged or pushed to `main`, per Section 5's publishing rule).
- **Timeline note:** The session started at 02:00 CET, created branch `prefill`, and configured/built `build-pf/` by 02:01:43 CET. An external ~6h49m pause/gap occurred during the baseline benchmark command (clock jumped from 02:01:43 CET to 08:50:58 CET), leaving only ~9 minutes before the 09:00 CET hard cutoff to restart the production server.
- **Decision:** Rather than rushing untested kernel rewrites or risking the 09:00 CET production server restart, the remaining window was used to complete clean baseline measurements (`scoria` M=8 prefill, `SCORIA_PROFILE=1` breakdown, `scoria` decode baseline, and `llama.cpp` Vulkan `llama-bench` on the RX 7900 XTX), document the bottleneck profile below, and restore the production server on port 8090.
- **Steps landed:** Baseline measurement and profiling only (Section 3 steps 1–7 remain to be implemented in the next run).
- **Publishing rule:** Nothing pushed to `origin/main` because prefill speed has not yet improved and the Section 4 gates were not run on new kernels.

## Baseline Benchmarks (RX 7900 XTX, VRAM 1350 MHz)

Pack: `qwen4-35b-a3b-g4u5d5-i8g64.scoria` (fp16 KV at `--ctx 8192`, 21.45 GiB VRAM used).
Reference: `llama.cpp` Vulkan (`build-vk`, `GGML_VK_VISIBLE_DEVICES=1`, `UD-Q4_K_XL`, `-fa 1 -ot "ple_embedding=CPU"`).

| Prompt length | scoria before (M=8) | scoria after | llama.cpp Vulkan (XTX) |
|---|---:|---:|---:|
| 512 | 461.6 tok/s (1.109 s, 17.33 ms/step) | — | 2,791.4 tok/s |
| 1,024 (`code1024.ids`) | 469.6 tok/s (2.181 s, 17.04 ms/step) | — | — |
| 2,048 | 472.5 tok/s (4.335 s, 16.93 ms/step) | — | 3,513.9 tok/s |
| 8,192 | 464.8 tok/s (17.626 s, 17.21 ms/step) | — | 3,454.7 tok/s |
| 32,768 | not measured (time cutoff) | — | not measured |

- **Decode baseline (`code1024.ids`, `--ctx 8192`, teacher-forced 1 tok/step):** 165.0 tok/s (6.206 s for 1024 tokens).
- **Target to match llama.cpp:** ~2.8K–3.5K tok/s (~6.0–7.5× over current M=8 baseline).

## Baseline Profile (`SCORIA_PROFILE=1`, M=8, 1024 tokens)

Total profiled kernel time: **19.802 ms/step** (unprofiled wall time: 17.037 ms/step; ~1 µs event overhead per mark).

| Stage | µs/step | Share | Launches/step | µs/launch |
|---|---:|---:|---:|---:|
| `moe gateup` | 4,853.5 | 24.5% | 40 | 121.3 |
| `moe` (down + combine) | 2,516.0 | 12.7% | 40 | 62.9 |
| `hc down` | 2,391.5 | 12.1% | 80 | 29.9 |
| `gdn in` (qkvz + a\|b) | 1,930.5 | 9.7% | 30 | 64.4 |
| `gdn core` | 1,806.2 | 9.1% | 30 | 60.2 |
| `hc mix` (up_mix) | 1,796.9 | 9.1% | 80 | 22.5 |
| `gdn out` | 1,059.3 | 5.3% | 30 | 35.3 |
| `lm_head` | 822.3 | 4.2% | 1 | 822.3 |
| `route` | 707.0 | 3.6% | 40 | 17.7 |
| `qsa in` | 526.5 | 2.7% | 10 | 52.7 |
| `qsa attn` | 374.4 | 1.9% | 10 | 37.4 |
| `qsa out` | 354.1 | 1.8% | 10 | 35.4 |
| `qsa prep` | 176.3 | 0.9% | 10 | 17.6 |
| `ple` | 114.2 | 0.6% | 1 | 114.2 |
| `qsa score` | 102.6 | 0.5% | 10 | 10.3 |
| `qsa topk` | 90.3 | 0.5% | 10 | 9.0 |
| `io/embed` | 74.2 | 0.4% | 1 | 74.2 |
| `argmax/out` | 59.5 | 0.3% | 1 | 59.5 |
| `final hc` | 46.3 | 0.2% | 1 | 46.3 |

### Takeaways for Next Run

1. **MoE routed experts** (`moe gateup` + `moe` down + `route`) account for **40.8%** of M=8 step time. At M=256–512, bucketing `(token, slot)` pairs by expert via GPU counting sort and running a grouped WMMA GEMM amortizes the ~19.5 GB of expert weights across 8–16 tokens/expert on average (bandwidth floor ~23 ms per chunk → 11K–22K tok/s for MoE alone).
2. **Dense GEMMs** (`hc down/up`, `gdn in/out`, `qsa in/out`, `sh_gu/sh_d`, `ple`) account for **~43%** of M=8 step time. Moving these to `v_wmma_f32_16x16x16_f16` (dequantizing `i8g64` tiles to fp16 in LDS) over M=256–512 drops dense weight traffic to ~2 ms per chunk.
3. **GDN recurrence** (`gdn core`, **9.1%**) is currently sequential per token (`gdn_core` loop in `layer_b`); chunked WY/UT form (chunk size 64) will keep it from becoming the bottleneck once dense + MoE speed up by 10×.
4. **`lm_head`** (**4.2%**) is currently computed for all 8 tokens of every chunk; computing it only for the last token of the final chunk eliminates ~100% of `lm_head` cost during prefill.
5. **Multi-GPU note for `llama-bench`:** Without `GGML_VK_VISIBLE_DEVICES=1`, `llama-bench` saw both the RTX 5060M (device 0) and RX 7900 XTX (device 1) and ran slower (2080 / 3409 / 3255 tok/s) with a segfault on teardown. Pinning `GGML_VK_VISIBLE_DEVICES=1` gave clean, repeatable single-XTX numbers (2791 / 3514 / 3455 tok/s).

## Open Issues

- All Section 3 implementation steps (1–7) remain open for the next session.
- `build-pf/` was configured and built cleanly from `main` and left untouched (not committed).
