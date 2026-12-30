# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) — Performance & Novel Offloading Research

**Date:** 2026-12-30  
**Target model:** `NemoChonk-Nano-95B-A7B-Preview` (`UD-Q4_K_XL`, `49.70 GiB` / `53.38 GB`, in [NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL](../../../NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL))  
**Reference implementation:** [src/nano.cpp](../../src/nano.cpp)

---

## 1. Executive Summary

On this system (**RX 7900 XTX 24 GiB over PCIe 4.0 ×4 + RTX 5060M 8 GiB internal + Intel Core Ultra 7 255H + 62 GiB usable DDR5**), **speculative on-demand PCIe DMA prefetching for immediate cache misses does not pay off**: moving one `3.34 MB` MXFP4 expert over PCIe 4.0 ×4 takes `~500 µs`, whereas computing it directly on the CPU in DDR5 takes `~48 µs` — **~10× faster** — while transferring only a `1.5–3 KB` latent vector across PCIe.

The winning architecture for Mistral 5 Nano combines five properties unique to this model and machine:

1. **~16–17 GiB RX 7900 XTX Tier-1 Hot Expert Cache** (`~5,140–5,460` of `14,336` experts = **~36–38%** of the MoE pool).
2. **Shortcut-MoE zero-speculation overlap:** `hc_moe_read` in [src/nano.cpp](../../src/nano.cpp#L226-L232) exposes layer `i`'s exact top-10 experts and 768-dim `latent` vector *before* attention/GDN and the shared expert execute.
3. **Host-DDR5 CPU (or zero-copy Intel Arc 140T iGPU) Tier-3 miss execution** passing only the `768`-dim latent vector (`1.5 KB` FP16 / `3 KB` FP32).
4. **Speculative asynchronous background VRAM warming** over the otherwise-idle PCIe 4.0 ×4 DMA engine (`~2,000` expert promotions/sec, zero critical-path stall).
5. **Optional RTX 5060M (8 GiB Blackwell, native FP4/MXFP4) Tier-2 Warm Expert Vault + DFlash2/MTP host**, lifting total GPU-resident experts past **51%** (`~7,230–7,710` experts in VRAM across both dGPUs).

---

## 2. Exact Hardware Profile (Measured on This Machine)

| Component | Specification | Key Implications for Nano |
|---|---|---|
| **CPU** | `Intel Core Ultra 7 255H` (Arrow Lake-P, 16 cores / 16 threads: 6P + 8E + 2LP-E, up to 5.1 GHz) | **AVX2 + AVX-VNNI + F16C** (no AVX-512); use AVX2 `vpshufb` 16-entry LUT MXFP4 kernels |
| **Host RAM** | `62 GiB` usable (`64 GB` DDR5/LPDDR5X, ~60–100 GB/s) | Comfortably holds the `44.62 GiB` expert pool + `0.80 GiB` `token_embd` (~16 GiB headroom) |
| **Primary GPU (eGPU)** | `AMD Radeon RX 7900 XTX` (`gfx1100`, 24 GiB VRAM, `960 GB/s`, 96 MiB MALL) over **PCIe 4.0 ×4** (`~6.5–7.0 GB/s` unidirectional) | Fast VRAM hits (`~3.5 µs`/expert); **severe PCIe ×4 wall** for cold weight streaming |
| **Secondary dGPU (internal)** | `NVIDIA GeForce RTX 5060 Max-Q / Mobile` (`GB206M`, Blackwell, `8 GiB GDDR7`, `7,756 MiB` free in Switchable Graphics mode per [EXP-5060M-COMBINED.md](../EXP-5060M-COMBINED.md)) | **Native FP4/MXFP4 Tensor Cores** + internal PCIe link; ideal Tier-2 warm expert vault and/or DFlash2/vision host |
| **Integrated GPU** | `Intel Arc Pro 130T/140T` (Arrow Lake-P Xe-LPG+) | **Zero-copy unified host RAM**; candidate Tier-3 miss coprocessor that frees CPU cores for scheduling/DMA |

---

## 3. Exact Model Anatomy & Weight Budget

Verified directly from the downloaded `UD-Q4_K_XL` GGUF shards and [src/nano.cpp](../../src/nano.cpp).

### Architecture Parameters
- **Parameters:** `95.2B` total / `6.7B` active per token
- **Context length:** `1,048,576` native (`indexer.top_k = 2048` on sparse attention layers)
- **Dimensions:** `vocab = 262,144`, `embedding_length = 3072`, `3` Hyper-Connection residual streams (`hc_*`)
- **Routed MoE:** `moe_latent_size = 768`, `512` routed experts (top-`10` + `1` shared expert), sigmoid routing with `router_bias_space = score`, `expert_weights_scale = 3.16`
- **Expert FFN (non-gated):** `16 * tanh(max(0, v) / 16)` squared — only **2 matrices per expert**: `ffn_up_exps [768, 4096]` and `ffn_down_exps [4096, 768]` (`MXFP4`, ggml type `39` = 17 B / 32 elements = `4.25 bpw`)

### Exact 40-Layer Map (`blk.0..39`)

| Layer Group | Indices | Count | Notes |
|---|---|---:|---|
| **GDN + Dense FFN** | `blk.0, 1, 38, 39` | 4 | Always GPU-resident |
| **GDN only (`NONE`, no FFN)** | `blk.2, 6, 11, 16, 21, 26, 31, 35` | 8 | **Every single one immediately precedes an `ATTN+IDX+MOE` layer** |
| **Sparse MQA (`16Q/1KV, d=256`) + Indexer + Shortcut-MoE** | `blk.3, 7, 12, 17, 22, 27, 32, 36` | 8 | Long GPU overlap window (Indexer + Sparse Attention) |
| **GDN + Shortcut-MoE** | `blk.4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37` | 20 | Shorter GPU overlap window (recurrent GDN step) |

Total MoE layers: **28 Shortcut-MoE layers** (`56` MXFP4 expert bank tensors, `28 × 512 = 14,336` routed experts).

### Exact `UD-Q4_K_XL` Weight Breakdown (`49.70 GiB` / `53.38 GB`)

| Component | Size | Residency |
|---|---:|---|
| Dense backbone (GDN, Attn, Indexer, shared experts, 4 dense FFNs, latent projections, routers, norms) | **`3.48 GiB`** | XTX VRAM |
| `output.weight` (`lm_head`, Q8_0) | **`0.80 GiB`** | XTX VRAM |
| `token_embd.weight` (Q8_0) | **`0.80 GiB`** | Host RAM (row lookup only) |
| **Total non-expert GPU weights** | **`4.28 GiB`** | Leaves **`~16–17 GiB`** on 24 GiB XTX |
| Routed experts (`56` MXFP4 tensors; `1.594 GiB`/layer) | **`44.62 GiB`** | Tiered: XTX + optional 5060M + Host RAM |
| **1 routed expert (`up + down`)** | **`3.1875 MiB` (`3.34 MB`)** | Cache slot unit |
| **Active routed experts per token (`28 × 10 = 280`)** | **`892.5 MiB` (`0.936 GB`)** | Per-token MoE footprint |
| **Total active weights per token** | **`~5.15 GiB` (`~5.53 GB`)** | Pure XTX VRAM roofline: `~5.8 ms/tok` (`~173 tok/s` plain @ 960 GB/s) |

At `3.1875 MiB`/expert:
- **`16.0–17.0 GiB` XTX Tier-1 cache** holds **`5,140–5,461` experts (`35.9%–38.1%`)**.
- **`6.5–7.0 GiB` RTX 5060M Tier-2 cache** holds **`2,088–2,249` experts (`14.6%–15.7%`)**.
- **Combined dual-dGPU pool:** **`7,228–7,710` experts (`50.4%–53.8%` of the entire 95B MoE pool in VRAM)**.

---

## 4. Quantization Ladder & Current RX 7900 XTX Benchmarks

### Unsloth Dynamic GGUF Ladder (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`)

| Quant | Size | Avg Top-1 | Avg KLD | Code / Math Top-1 | 32K / 128K Ctx | Fit on 24 GiB + 64 GiB |
|---|---:|---:|---:|---:|---:|---|
| **`UD-IQ2_XXS`** | 26.8 GB | 81.8% | **0.2286** | 89.2% / 91.7% | 82.3% / 91.5% | Heavy quality loss (77.6% multilingual) |
| **`UD-Q2_K_XL`** | 38.3 GB | 91.3% | 0.0512 | 94.6% / 96.5% | 90.9% / 95.3% | 4.5× lower KLD than `IQ2_XXS` |
| **`UD-IQ3_XXS`** | 41.4 GB | 92.2% | 0.0418 | 95.3% / 96.9% | 91.9% / 95.9% | Good RAM headroom (~20 GiB free) |
| **`UD-Q3_K_XL`** | 49.9 GB | **96.3%** | **0.0081** | 98.0% / 98.5% | 95.9% / 98.1% | Long-context RAM fallback (~3.5 GB saved) |
| **`UD-Q4_K_XL`** *(native MXFP4 experts)* | 53.4 GB | **98.3%** | **0.0016** | **99.0% / 99.2%** | **98.0% / 99.0%** | **Default choice** (near-lossless, fastest CPU unpack) |
| **`UD-Q8_K_XL`** | 58.0 GB | Reference (100%) | 0 | — | — | Tight on 64 GiB RAM |

### Community RX 7900 XTX Benchmarks (Q4 / Native MXFP4)

| Engine / Setup | Decode (`tg`) | Prefill (`pp`) | Notes |
|---|---:|---:|---|
| **Stock `llama.cpp` (`-cmoe`, Vulkan/ROCm)** | **~30–45 tok/s** | ~700–1,500 tok/s | All routed experts in RAM; host DDR5 BW bound |
| **`llama.cpp` + `--moe-cache-fit --moe-cache-cpu-share 0.95` (ROCm/HIP)** | **~44–75 tok/s** *(higher w/ MTP)* | ~1,500–3,000+ tok/s | Dynamic VRAM cache; avoids stalling on PCIe misses |
| **`Krater`** *(RDNA 3 custom engine)* | **~160 tok/s** | **~4,209 tok/s** | Custom HIP kernels + hot-expert VRAM cache + MTP |
| **`Pyroclast`** *(Rust/HIP for `gfx1100`)* | **~158–205 tok/s** *(~110–146 @ 128K–256K)* | **~4,800–5,960 tok/s** | Native MXFP4 + hot-expert cache + MTP + streamed KV |

*(The `150–205 tok/s` decode numbers rely on **MTP speculative decoding** plus a warm VRAM hot-expert cache. For comparison, a local uncached diagnostic run in `/tmp/nano-q4-test.log` measured **6.75 tok/s** decode / **4.79 tok/s** prompt eval when `--moe-cache-fit` auto-disabled due to `2.87 GiB` free VRAM < `5.14 GiB` floor, running unpinned CPU experts with `n_threads = 3`.)*

---

## 5. Deep Analysis: Speculative Expert Caching on PCIe 4.0 ×4

### Per-Expert Latency & Bandwidth Hierarchy (`1` expert = `3.34 MB` MXFP4)

| Path | Effective BW / Mechanism | Time per Expert | Extra PCIe Traffic |
|---|---:|---:|---|
| **XTX VRAM Hit (Tier-1)** | `960 GB/s` HBM/GDDR6 | **`~3.5 µs`** | `0` |
| **RTX 5060M VRAM Hit (Tier-2)** | `~256–384 GB/s` GDDR7 (Blackwell FP4) | **`~9–13 µs`** *(+ sync)* | `~1.5 KB` FP16 latent in/out |
| **Host DDR5 CPU Miss (Tier-3)** | `~70 GB/s` DDR5 (AVX2 `vpshufb`) | **`~48 µs`** | `~1.5–3 KB` latent in/out |
| **PCIe 4.0 ×4 H2D DMA Copy** | `~6.7 GB/s` unidirectional ×4 | **`~500 µs`** | **`3.34 MB` (10× slower than CPU compute!)** |

### Evaluating the 3 Flavors of "Speculative Expert Caching"

1. **Speculative on-demand PCIe DMA prefetching (blocking misses) → NO**
   - At a realistic `75%` VRAM hit rate (`70` misses/token across `280` calls = `234 MB/tok`), pulling missed experts over PCIe 4.0 ×4 takes **`~35 ms/token`** of raw bus time — **hard-capping decode at `< 29 tok/s` even with 100% oracle prediction**.
   - Real mispredictions strictly worsen this by burning `~500 µs` of ×4 bandwidth *and* evicting hot experts.

2. **Speculative asynchronous background VRAM warming + CPU miss execution → YES**
   - Never stall decode on PCIe. Execute immediate misses on CPU in DDR5 (or on Tier-2 5060M) by shipping only the `768`-dim latent vector.
   - Dedicate the otherwise-idle PCIe 4.0 ×4 DMA engine purely to **non-blocking background promotion** into the `~16–17 GiB` XTX cache:
     - At `~6.7 GB/s`, background DMA can promote **`~2,000 experts/sec`** (`~10–20` promotions per token at `100–200 tok/s`) with zero critical-path stall.
     - Pair **2-hit / LFU-recency admission**, **MTP/DFlash2 lookahead**, and **prompt-prefill heatmaps** so the cache adapts cleanly to topic shifts without thrashing on one-off cold experts.
     - Each promoted expert pays off after only a handful of future hits (converting `~48 µs` CPU misses into `~3.5 µs` XTX hits).

3. **Zero-speculation Shortcut-MoE architectural lookahead → YES (Free Overlap)**
   - In [src/nano.cpp](../../src/nano.cpp#L226-L232), layer `i`'s router (`ffn_gate_inp`) and `ffn_latent_down` read the **pre-attention** residual (`shortcut`), not the post-attention output.
   - Layer `i`'s exact top-10 experts (100% accuracy, zero speculation) and `768`-dim `latent` vector are known **before** layer `i`'s attention/GDN, shared expert, and VRAM-hit experts execute.
   - Kick off Tier-3 CPU (and Tier-2 5060M) misses immediately so their latency overlaps completely with GPU attention/GDN + shared expert + Tier-1 VRAM hits.

---

## 6. Novel & Cutting-Edge Techniques (2025–2026 Literature + System-Specific Designs)

### Comparison Matrix

| Technique | Lossless? | Expected Gain on This Rig | Complexity | Key Risk |
|---|---:|---|---|---|
| **A1. 3-Tier Expert Hierarchy (XTX + 5060M + DDR5/iGPU)** | Yes | **High** (VRAM coverage `36% → 51–54%`, misses cut 2–3×) | Medium–High | Cross-GPU sync overhead |
| **A2. Layer-Asymmetric VRAM Cache (`GDN-NONE → ATTN+IDX`)** | Yes | **Medium** (better hit rate on short-window layers) | Low | Needs routing trace tuning |
| **A3. DFlash2 / MTP + `MoE-SpeQ` Verification Batching** | Yes | **Very High** (`1.8–3.5×` decode on code/tools/reasoning) | Medium–High | Expert union blowup across `M` tokens |
| **A4. Arrow Lake-P AVX2 `vpshufb` vs. Arc 140T Zero-Copy** | Yes | **Medium–High** (cuts Tier-3 miss latency & CPU load) | Medium | iGPU driver/launch latency |
| **A5. Cross-Layer Shadow Routing + Prefill Heatmap Seeding** | Yes | **Low–Medium** (smoother cold starts & L3 prefetch) | Low | Misprediction noise |
| **A6. 3-Way Prefill Streaming & Popularity Reordering** | Yes | **High** on long prefill (avoids `~6.5 s` PCIe stall) | Medium | Load-balancing across 3 devices |
| **B1. Mixed-Precision Warm VRAM Cache (`HOBBIT` / `DPA-MoE`)** | No (KLD-gated) | **High** (`>52%` experts in XTX alone, `>70%` w/ 5060M) | Medium | Tail-rank quantization error |
| **B2. `CECAR` / `BuddyMoE` / `Spec-K` Adaptive Top-k** | No (KLD-gated) | **Medium–High** (cuts tail-miss stalls) | Medium | Quality drift if too aggressive |

---

### Tier A — Exact / Lossless (`0.000` Extra KLD)

#### A1. 3-Tier Heterogeneous Expert Hierarchy (`RX 7900 XTX` + `RTX 5060M` + `DDR5 CPU/iGPU`)
- **Tier-1 (XTX, `~16–17 GiB`):** `~5,140–5,460` hottest experts (`~36–38%`), `~3.5 µs`/expert.
- **Tier-2 (RTX 5060M, `~6.5–7.0 GiB` of `7,756 MiB` free):** `~2,088–2,249` warm experts (`~14.6–15.7%`), using Blackwell's **native FP4/MXFP4 Tensor Cores** over the **internal PCIe link** (doesn't contend with the XTX's PCIe 4.0 ×4 eGPU cable).
- **Tier-3 (Host DDR5 via CPU / Arc 140T):** remaining `~46–49%` cold experts (`~48 µs`/expert), executed directly from RAM.
- **Why Nano is uniquely friendly to multi-GPU MoE splitting:** The `768`-dim latent bottleneck means crossing between XTX and 5060M only moves **`1.5 KB` FP16 in + `1.5 KB` FP16 out** per token (`~3 KB` total per layer), instead of full `3072`-dim activations.
- **Alternative 5060M layout:** Reserve `~1.0–1.8 GiB` on 5060M for **`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`** (`~560M` params) + vision encoder, and devote the remaining `~5.5–6.0 GiB` (`~1,770–1,920` experts) to Tier-2 warm experts — keeping 100% of XTX VRAM free for the backbone, KV cache, and Tier-1 hot experts.

#### A2. Layer-Asymmetric VRAM Cache Allocation (Inspired by *AdapMoE* & *Fate*)
- Do **not** partition the `16 GiB` XTX cache uniformly (`~183` slots/layer) across all 28 MoE layers.
- Nano's exact cadence creates asymmetric overlap windows:
  - The 8 **`ATTN+IDX+MOE`** layers (`blk.3, 7, 12, 17, 22, 27, 32, 36`) execute Lightning Indexer + Sparse Attention (long GPU overlap window) *and* are immediately preceded by FFN-less **`GDN-NONE`** layers (`blk.2, 6, 11, 16, 21, 26, 31, 35`). They can hide significantly more Tier-2/Tier-3 misses behind GPU work for free.
  - Reallocate cache slots away from those 8 layers (and deep low-entropy layers) toward **shallow layers** (`blk.3–8`, higher routing entropy / worse cross-layer predictability per *Fate*) and **short-window `GDN+MOE` layers** where miss latency is hardest to hide.

#### A3. Speculative Decoding (`DFlash2` / Native `MTP`) + `MoE-SpeQ` Verification Batching
- **Drafting options:**
  - **Native MTP-3 head:** built into official Mistral 5 checkpoints (zero extra VRAM; lossless greedy/sampling verification).
  - **`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`:** external `~560M`-param block-diffusion drafter (`~1.12 GB` BF16, `~0.4–0.6 GB` quantized), proposing a full block in one parallel pass. Reported acceptance lengths: **4.1–4.5 tok/round** (tool calling/JSON), **2.9–4.1** (code), **3.4–3.5** (reasoning/thinking), **2.0–2.4** (general prose).
- **The MoE speculation trap & fix:** Verifying `M = 4..8` draft tokens expands the active expert union from `10` experts/layer to `~25–45`. Naive sequential miss handling explodes DDR5 traffic.
  - **Fix (`MoE-SpeQ` style):** Group all `M` tokens' Tier-3 misses *by expert* so each cold expert is read from DDR5 **once** (turning GEMV into multi-row GEMM across tokens sharing an expert), overlap CPU/5060M execution with the longer multi-token attention/GDN verify pass, and feed draft-predicted experts into the async VRAM promoter to warm the cache ahead of verification.

#### A4. Tier-3 Host-RAM Acceleration on Arrow Lake-P (AVX2 `vpshufb` vs. Intel Arc 140T Zero-Copy)
- **`Intel Core Ultra 7 255H` has no AVX-512**, only **AVX2 + AVX-VNNI + F16C**.
- **CPU fast path:** Write an AVX2 `vpshufb` 16-entry LUT MXFP4 microkernel (mapping each 4-bit E2M1 nibble to its signed codebook value, applying the shared E8M0 block exponent once per 32 weights, accumulating across P+E cores with thread pinning and non-temporal/software-prefetched reads).
- **Arc 140T iGPU experiment:** Because Arrow Lake-P's Arc Pro 130T/140T shares **zero-copy unified host RAM**, benchmark running Tier-3 MXFP4 misses on the iGPU via Level Zero / Vulkan / OpenCL. Even if throughput merely matches CPU DDR5 bandwidth, offloading cold GEMVs to the iGPU frees CPU P-cores for routing orchestration, DMA promotion, and 5060M dispatch.

#### A5. Cross-Layer Shadow Routing (*Pre-gated MoE* / *Fate* / *ProMoE*) + Prefill Heatmap Seeding
- Run layer `i+1`'s tiny router early on layer `i`'s Hyper-Connection stream (typically ~60–80% overlap with exact next-layer routing) and **re-target** that signal away from blocking PCIe DMA:
  1. Issue `_mm_prefetch` hints into the 255H's L3 cache for probable upcoming Tier-3 CPU misses.
  2. Feed a *ProMoE*-style reuse predictor to the background async PCIe ×4 VRAM promoter.
- **Prefill heatmap seeding:** At the end of every prompt prefill, immediately seed the XTX Tier-1 and 5060M Tier-2 caches with the prompt's top routed experts so decode starts warm on the session's actual domain (code, math, prose, tool schemas).

#### A6. Prefill Streaming & 3-Way Expert Split
- During large macro-batch prefills (`M = 4K–8K`), almost all `512` experts/layer fire (`44.62 GiB`). Pulling all cold experts over PCIe 4.0 ×4 once costs `~6.5 s` (`~600–1,200 tok/s` PCIe-bound).
- **Fix:** Split each layer's `512` experts across **XTX** (Tier-1 resident + double-buffered streamed slice), **RTX 5060M** (Tier-2 resident + internal-PCIe FP4 Tensor Core GEMMs), and **CPU / Arc 140T** (cold tail with small token counts). Order XTX execution by **expert popularity** (*Fate*) so resident high-token-count experts overlap with DMA prefetching of cold slices.

---

### Tier B — Controlled Approximation (Opt-In, KLD-Gated)

> **Gate requirement:** Any Tier B method must be opt-in and scored against `UD-Q4_K_XL` (`0.0016` KLD baseline) on [data/proxy_heldout.txt](../../../data/proxy_heldout.txt) before enabling by default.

#### B1. Mixed-Precision Tiered VRAM Cache (*HOBBIT* & *DPA-MoE*, EMNLP 2026)
- ***HOBBIT* (precision-tiered VRAM slots):** Exploit Nano's skewed top-10 sigmoid weights:
  - Keep the hottest `~3,000` experts in XTX VRAM as exact **MXFP4** (`3.19 MiB`/expert = `~9.3 GiB`).
  - Pack `~4,500` warm experts in remaining XTX VRAM at **2-bit** (`~1.6 MiB`/expert = `~7.0 GiB`).
  - Total XTX coverage jumps from `~36%` to **`>52%`** on the XTX alone (**`>70%`** with the RTX 5060M Tier-2 vault), using the 2-bit warm copy *only* for low-weight tail ranks (`#6–10`) while keeping exact MXFP4 for dominant ranks (`#1–5`).
- ***DPA-MoE* (prefix-decodable bit-planes):** Store Tier-3 cold experts as a 2-bit base plane + 2-bit refinement plane so low-weight Tier-3 CPU misses read **half the DDR5 bytes** (`~24 µs` instead of `~48 µs`), while high-weight misses read both planes losslessly.

#### B2. Cache-Aware Routing (*CECAR*, NeurIPS 2026), *BuddyMoE* (2025), and *Spec-K* (SC26)
- ***BuddyMoE* (on-cache substitution):** Precompute an offline cosine-similarity table among the `512` experts per layer. When a low-weight tail expert (`#7–10`) misses to Tier-3, substitute a functionally similar **already-resident** "buddy" expert in VRAM.
- ***Spec-K* (adaptive top-`k`):** Dynamically trim `k` per token (e.g., drop ranks `#9–10` if they are Tier-3 misses contributing `< 3–4%` of sigmoid weight mass), especially on high-confidence tokens during speculative verification.
- ***CECAR* (cache & expert co-aware routing):** Combine an ML/reuse-distance eviction policy (breaking LRU's Belady ceiling) with a mild, tunable logit affinity bias toward resident experts.

---

## 7. Recommended Implementation & Experiment Roadmap (Prioritized by ROI)

1. **Phase 1 — Exact Shortcut-MoE + Tier-1 XTX Cache + Fast CPU Misses**
   - `~16 GiB` XTX Tier-1 cache (`~5,140` MXFP4 experts), pinned host expert pool (`44.62 GiB`), Shortcut-MoE overlap (`hc_moe_read` → immediate CPU miss dispatch in parallel with attention/GDN + shared expert), AVX2 `vpshufb` MXFP4 miss kernel, and prefill heatmap seeding.
2. **Phase 2 — Async PCIe ×4 Promoter + Layer-Asymmetric Budgeting**
   - Background non-blocking H2D promotion stream (2-hit/LFU-recency admission, capped to avoid contention with latent transfers).
   - Measure per-layer overlap slack and shift slots from the 8 `ATTN+IDX+MOE` layers toward shallow and short-window `GDN+MOE` layers.
3. **Phase 3 — Speculative Decoding (`MTP-3` / `DFlash2`) + `MoE-SpeQ` Batching**
   - Batch multi-token Tier-3 misses per expert during verify passes; feed draft-predicted experts into the async VRAM promoter.
4. **Phase 4 — RTX 5060M Tier-2 Warm Expert Vault (+ Optional DFlash2 / Vision Host)**
   - Reuse the existing CUDA interop pattern in [src/cuda_stage.cpp](../../src/cuda_stage.cpp) (or `exp-5060m-combined`) to hold `~2,050–2,200` warm MXFP4 experts on 5060M (`7,756 MiB` free) using Blackwell native FP4 Tensor Cores; benchmark `5060M experts only` vs. `5060M experts + DFlash2`.
5. **Phase 5 — Tier-3 Coprocessor Microbenchmark (Arc 140T vs. 255H AVX2)**
   - Compare single-expert and batched MXFP4 GEMV/GEMM latency on Intel Arc Pro 130T/140T (zero-copy unified memory) vs. Core Ultra 7 255H AVX2 P+E cores.
6. **Phase 6 — Opt-In Tier B KLD Experiments**
   - Benchmark *HOBBIT* 2-bit warm VRAM tier, *BuddyMoE*, *Spec-K* adaptive top-`k`, and *CECAR* cache-affinity bias strictly behind opt-in flags, gating each against `UD-Q4_K_XL` KLD on [data/proxy_heldout.txt](../../../data/proxy_heldout.txt).

---

## 8. Measured Prototype Results — RTX 5060M 4-Layer Offload (`bench/nano_5060m_proto.cpp`)

Tested Option A (**4 complete MXFP4 MoE layers: `blk.3, 4, 5, 7` = `2,048` experts = `6.375 GiB`** pinned statically on the internal RTX 5060M) alongside the RX 7900 XTX (`gfx1100`, HIP) and Intel Core Ultra 7 255H (DDR5 AVX2 `vpshufb`) using the real `UD-Q4_K_XL` GGUF shards.

**Files:** [bench/nano_5060m_proto.cpp](../../bench/nano_5060m_proto.cpp), [bench/nano_5060m_cuda.cpp](../../bench/nano_5060m_cuda.cpp), [bench/nano_mxfp4_cpu.cpp](../../bench/nano_mxfp4_cpu.cpp) (standalone; no existing tracked files modified).

- **v1:** 1-byte unaligned loads in the 17-byte MXFP4 stride, `hipMemcpyAsync`/`cudaMemcpyAsync` staging, default sleep sync, OpenMP static `16T` 1-row AVX2.
- **v2:** Lossless SoA repack at upload (16-byte-aligned `uint4` codes + separate `uint8` E8M0 scales, **0 extra VRAM**), coalesced `uint4` loads + branchless `__byte_perm`/64-bit LUT + SMEM activation reuse across 16 rows, `hipDeviceScheduleSpin` + `cudaDeviceScheduleSpin`, zero-copy mapped host I/O (`HIP mapped=YES | CUDA mapped=YES`), and single-region guided-schedule 2-row unrolled AVX2 with Arrow Lake-P thread sweep.

### Test 1 — Real 4-Layer Upload & Dual-Registered Zero-Copy Buffer
- **Upload to RTX 5060M:** `6.375 GiB` in **`1.62 s` (`3.92 GiB/s`)** in v1 → **`0.74 s` (`8.66 GiB/s`, SoA repack included)** in v2 (**`2.19×` faster**)
- **RTX 5060M VRAM:** `7,645.75 MiB` free before → **`1,115.75 MiB` free after** (`6,530.00 MiB` delta, 0 extra bytes in v2)
- **Dual-registered staging buffer (`1 MiB`, `hipHostRegisterMapped` + `cudaHostRegisterMapped`):** **`HIP mapped=YES | CUDA mapped=YES`**

### Test 2 — Numerical Parity vs. FP32 Scalar Reference (`blk.3`, 10 real MXFP4 experts)

| Implementation | v2 `max_abs` | v2 `rel_l2` | Status |
|---|---:|---:|---|
| XTX HIP v2 (Tier-1) | `1.214e-06` | `2.573e-07` | **PASS** |
| 5060M CUDA v2 direct | `1.431e-06` | `2.660e-07` | **PASS** |
| 5060M round-trip FP32 | `1.431e-06` | `2.660e-07` | **PASS** |
| 5060M round-trip FP16 (IO) | `1.564e-03` | `2.652e-04` | **PASS** |
| CPU AVX2 v2 (`16T`) | `1.550e-06` | `2.773e-07` | **PASS** |

### Test 3 — Decode `M = 1` (`k = 10` experts = `33.42 MB`; 5060M cycles `blk.3, 4, 5, 7`) — v1 → v2

| Path | v1 Median (BW) | v2 Median (BW) | v2 p95 | Speedup |
|---|---:|---:|---:|---:|
| **XTX VRAM resident (HIP)** | `313.3 µs` (`106.7 GB/s`) | **`147.4 µs` (`226.7 GB/s`)** | `248.4 µs` | **`2.13×`** |
| **5060M standalone (stream)** | `567.9 µs` (`58.9 GB/s`) | **`240.3 µs` (`139.1 GB/s`)** | `244.4 µs` | **`2.36×`** |
| **XTX ↔ 5060M RT FP32 (stream)** | `788.1 µs` (`42.4 GB/s`) | **`422.4 µs` (`79.1 GB/s`)** | `670.9 µs` | **`1.87×`** |
| **XTX ↔ 5060M RT FP32 (Graph)** | `798.5 µs` (`41.9 GB/s`) | **`414.2 µs` (`80.7 GB/s`)** | `670.0 µs` | **`1.93×`** |
| **XTX ↔ 5060M RT FP16 (Graph)** | `796.5 µs` (`42.0 GB/s`) | **`328.0 µs` (`101.9 GB/s`)** | **`370.7 µs`** | **`2.43×`** |
| **CPU AVX2 `vpshufb` `k = 10` (`14T` v2 / `16T` v1)** | `1,254.6 µs` (`26.6 GB/s`) | **`681.6 µs` (`49.0 GB/s`)** | `797.4 µs` | **`1.84×`** |
| **CPU AVX2 `vpshufb` `k = 4` (`13.37 MB`)** | `543.8 µs` (`24.6 GB/s`) | **`312.7 µs` (`42.8 GB/s`)** | `368.8 µs` | **`1.74×`** |
| **CPU AVX2 `vpshufb` `k = 3` (`10.03 MB`)** | `420.3 µs` (`23.9 GB/s`) | **`264.6 µs` (`37.9 GB/s`)** | `301.4 µs` | **`1.59×`** |
| **CPU AVX2 `vpshufb` `k = 2` (`6.68 MB`)** | `324.9 µs` (`20.6 GB/s`) | **`205.2 µs` (`32.6 GB/s`)** | `242.2 µs` | **`1.58×`** |
| **PCIe 4.0 ×4 stage + HIP (`33.42 MB`)** | `5,306.2 µs` (`6.3 GB/s`) | **`5,170.4 µs` (`6.5 GB/s`)** | `5,219.8 µs` | `1.03×` |

- **v2 headline ratios:**
  - `XTX ↔ 5060M` **FP16 Graph v2** (`328.0 µs`, `101.9 GB/s`, `p95 = 370.7 µs`) is **`2.08×` faster than `14T` CPU AVX2 (`681.6 µs`)** and **`15.8×` faster than PCIe 4.0 ×4 staging (`5,170.4 µs`)** — and cuts the FP32 `p95` tail nearly in half (`670.0 → 370.7 µs`).
  - `XTX ↔ 5060M` **FP32 Graph v2** (`414.2 µs`, `80.7 GB/s`) is **`1.65×` faster than `14T` CPU AVX2** (`1.70×` vs. sweep run `706.0 µs`) and **`12.5×` faster than PCIe 4.0 ×4 staging**.
- **Arrow Lake-P CPU thread sweep (`k = 10`, `33.42 MB`):**
  - `6T` (6P only): `1,313.7 µs` (`25.4 GB/s`) | `12T`: `772.3 µs` (`43.3 GB/s`) | **`14T` (6P + 8E, skipping 2 LP-E): `706.0 µs` (`47.3 GB/s`)** | `16T` (all): `766.2 µs` (`43.6 GB/s`).
- **Shortcut-MoE Overlap (`XTX` concurrent compute + `5060M` Graph v2 FP32 RT):**
  - `100 µs` target (XTX solo `219.8 µs`): overlapped `398.5 µs` → exposed `+178.6 µs` (**56.9% hidden**)
  - `200 µs` target (XTX solo `382.5 µs`): overlapped `424.6 µs` → exposed **`+42.1 µs` (89.8% hidden)**
  - `400 µs` target (XTX solo `381.2 µs`): overlapped `425.7 µs` → exposed **`+44.4 µs` (89.3% hidden)**
  *(Note: actual solo times reflect `calibrate_xtx_cycles` under spin-wait; at `~382 µs` of concurrent XTX work, ~90% of the 5060M FP32 round-trip is completely hidden.)*

### Test 4 — Multi-Token Speculative Verification (`k = 10` experts/token) — v1 → v2

| Batch | XTX VRAM (HIP) | XTX ↔ 5060M RT FP32 (Graph) | CPU AVX2 `vpshufb` (`14T` v2 / `16T` v1) |
|---|---:|---:|---:|
| **`M = 4` (`133.7 MB`)** v1 | `1,036.1 µs` (`129.0 GB/s`) | `2,710.4 µs` (`49.3 GB/s`) | `4,677.0 µs` (`28.6 GB/s`) |
| **`M = 4` (`133.7 MB`)** v2 | **`446.9 µs` (`299.2 GB/s`)** | **`1,538.4 µs` (`86.9 GB/s`)** | **`4,002.7 µs` (`33.4 GB/s`)** |
| **`M = 8` (`267.4 MB`)** v1 | `1,976.0 µs` (`135.3 GB/s`) | `5,053.1 µs` (`52.9 GB/s`) | `13,131.1 µs` (`20.4 GB/s`) |
| **`M = 8` (`267.4 MB`)** v2 | **`830.6 µs` (`321.9 GB/s`)** | **`2,700.4 µs` (`99.0 GB/s`)** | **`5,751.4 µs` (`46.5 GB/s`)** |

- At `M = 4` and `M = 8`, RTX 5060M Graph v2 is **`2.60×`** and **`2.13×`** faster than `14T` CPU AVX2 v2.

### Test 5 — Sustained Thermal / Stability (1,000 layer calls = 250 tokens × 4 layers)
- **v1:** `829.0 ms` (`301.6 tok/s` eqv for 4 layers) | first-100 `836.8 µs` → last-100 `810.3 µs` (`-3.2%`) | `63.25 °C`, `55.60 W`
- **v2:** **`423.7 ms` (`590.1 tok/s` eqv for 4 layers)** | first-100 **`411.6 µs`** → last-100 **`411.7 µs` (`+0.0%` — flat)** | **`56.31 °C`, `45.04 W`**, `2,790 MHz` graphics / `12,001 MHz` GDDR7.

### Key Prototype Findings & Next Optimization Target
1. **Option A is strongly validated end-to-end on real weights:** 4 complete layers (`6.375 GiB`) fit on the 5060M with **`1.1 GiB` free VRAM**, zero-copy mapped staging works on both HIP and CUDA, parity is `~2.6e-7` `rel_l2`, and **~90%** of the `~414 µs` FP32 round-trip hides behind `~382 µs` of concurrent XTX work (and **FP16 mapped IO cuts RT to `328.0 µs` with `p95 = 370.7 µs`**).
2. **Arrow Lake-P hybrid scheduling matters:** Skipping the 2 LP-E cores (`14T` = 6P + 8E) + guided scheduling + 2-row unrolled AVX2 boosted CPU MXFP4 throughput from **`26.6 → 49.0 GB/s`** (`1.84×`).
3. **Next kernel ceiling (v3):** Even after v2's `2.1–2.4×` speedup, both GPUs are still compute-bound on per-nibble scalar E2M1 decode (`226.7 GB/s` / `960 GB/s` = **23.6%** on XTX at `M = 1`; `139.1 GB/s` / `384 GB/s` = **36.2%** on 5060M). Moving to packed `f16x2` / `int8` dot (`__dp4a` / `v_dot4_i32_i8`) for decode and Blackwell native FP4 Tensor Cores for `M >= 4` verify/prefill is the next big jump.

---

## 9. Intel Arc 140T iGPU Probe & Intel NPU Assessment

### Intel Arc 140T iGPU (`Intel(R) Graphics (ARL)`, Mesa 26.2.8 Vulkan 1.4, `46.66 GiB` unified heap)

Measured via standalone Vulkan probe [bench/nano_igpu_probe.cpp](../../bench/nano_igpu_probe.cpp) using real `blk.3` MXFP4 weights repacked into zero-copy `HOST_VISIBLE | HOST_COHERENT` unified memory (`126 ms` repack; parity `max_abs = 6.199e-06`, `rel_l2 = 1.271e-06` **PASS**). Timings include full `vkQueueSubmit` + `vkWaitForFences` (pre-recorded command buffer, randomized expert IDs).

| Case | Intel Arc 140T (Vulkan, zero-copy) | `14T` CPU AVX2 v2 (DDR5) | iGPU / CPU |
|---|---:|---:|---:|
| **`M = 1, k = 10` (`33.42 MB`)** | `869.9 µs` (`38.4 GB/s`) | `895.6 µs` (`37.3 GB/s`) | `1.03×` |
| **`M = 1, k = 4` (`13.37 MB`)** | `367.1 µs` (`36.4 GB/s`) | `375.4 µs` (`35.6 GB/s`) | `1.02×` |
| **`M = 1, k = 3` (`10.03 MB`)** | `299.6 µs` (`33.5 GB/s`) | **`287.5 µs` (`34.9 GB/s`)** | `0.96×` |
| **`M = 1, k = 2` (`6.68 MB`)** | `241.8 µs` (`27.7 GB/s`) | **`204.4 µs` (`32.7 GB/s`)** | `0.85×` |
| **`M = 4, k = 10` (`133.7 MB`)** | **`2,413.9 µs` (`55.4 GB/s`)** | `3,580.1 µs` (`37.3 GB/s`) | **`1.48×`** |
| **`M = 8, k = 10` (`267.4 MB`)** | **`4,943.1 µs` (`54.1 GB/s`)** | `5,975.9 µs` (`44.7 GB/s`) | **`1.21×`** |

- **Verdict for `M = 1` Tier-3 decode misses (`k = 2..4`):** **Keep on `14T` CPU AVX2.** The iGPU is `0.85×–1.02×` vs. CPU (loses at `k = 2, 3` due to command-submission/fence overhead on the experimental `xe` KMD), and would require either a second SoA-repacked copy of cold experts or extra host-RAM churn.
- **Verdict for `M = 4, 8` speculative verify / prefill:** **Promising future option** (`55.4 GB/s`, **`1.48×`** faster than `14T` CPU AVX2 at `M = 4`) since it saturates the unified DDR5 controller cleanly without OpenMP barrier overhead.

### Intel NPU (`00:0b.0`, `/dev/accel/accel0`, Core Ultra 200H Series NPU)
- **Verdict:** **Not suitable** for Mistral 5 Nano MoE expert misses.
  - Arrow Lake-P's NPU has modest peak compute (`~13 TOPS` INT8), **no native MXFP4 hardware**, and shares the **exact same DDR5 memory controller** as the CPU and Arc 140T iGPU.
  - No Vulkan/OpenCL dynamic-expert-indexing runtime is available (`libze_intel_npu.so` expects statically compiled OpenVINO/Level Zero subgraphs), making per-token dynamic top-10 routing over 512 experts impractical.

---

## 10. Measured End-to-End 40-Layer Engine Benchmarks (`scoria-run` / `scoria-serve`)

Implemented the full GPU-resident 40-layer engine in [src/nano.cpp](../../src/nano.cpp), [src/nano_cpu.cpp](../../src/nano_cpu.cpp), and optional [src/nano_5060m.cpp](../../src/nano_5060m.cpp) (`-DSCORIA_CUDA=ON`), keeping `src/nano.h` unchanged.

- **Exact greedy parity (`pytest tests/py/test_nano.py -v`):** **PASS (2/2)** on `SCORIA_NANO_5060M=0`, `SCORIA_NANO_5060M=4` (FP32), and `SCORIA_NANO_5060M=4` (`SCORIA_NANO_FP16_5060M=1`) — exact match `generated: 1032 1049 1046 1390 18135 55960`.
- **Load time:** `1.41–1.47 s` (`5060M=0`, `5,684` XTX slots = `17.69 GiB`, `203`/L) | `5.13–5.20 s` (`5060M=4L` FP32) | **`2.54–2.84 s`** (`5060M=4L` FP16; `5,664` XTX slots = `17.63 GiB`, `236`/L + `2,048` 5060M slots = **`7,712` total VRAM experts = `53.8%` of the 95B MoE pool**).

### Real 46-Token C++20 Prompt + 128-Token Greedy Generation (`scoria-serve`, non-repeating English)

| Metric | A: XTX-only (`5060M=0`, `203/L`) | B: `5060M=4L` FP32 (`236/L`) | C: `5060M=4L` FP16 (`236/L`) | 5060M Gain (B vs A) |
|---|---:|---:|---:|---:|
| **Cold prompt eval (`46 tok`)** | `7.17 tok/s` (`6.42 s`) | **`15.51 tok/s` (`2.97 s`)** | `15.31 tok/s` (`3.00 s`) | **`2.16×` (+116%)** |
| **Cold decode (`128 tok`)** | `14.84 tok/s` (`8.63 s`) | **`23.10 tok/s` (`5.54 s`)** | `23.01 tok/s` (`5.56 s`) | **`1.56×` (+56%)** |
| **Warm prompt eval (`46 tok`)** | `33.35 tok/s` (`1.38 s`) | `40.03 tok/s` (`1.15 s`) | **`40.20 tok/s` (`1.14 s`)** | **`1.20×` (+20%)** |
| **Warm decode (`128 tok`)** | `33.81 tok/s` (`3.79 s`) | **`44.86 tok/s` (`2.85 s`)** | `44.43 tok/s` (`2.88 s`) | **`1.33×` (+32.7%)** |
| **XTX cache hit rate (cold → cum. warm)** | `70.8% → 78.9%` | **`75.5% → 84.9%`** | **`75.5% → 84.9%`** | **`+6.0 pp`** |
| **Cumulative promotions (cold → warm)** | `6,140 → 8,147` | **`5,226 → 6,240`** | **`5,224 → 6,238`** | **`-23.4%` PCIe ×4** |

### Synthetic 64-Token Prompt + 128-Token Generation (`scoria-serve`, high-locality repeating tokens)

| Metric | A: XTX-only (`5060M=0`) | B: `5060M=4L` FP32 | C: `5060M=4L` FP16 | 5060M Gain (C vs A) |
|---|---:|---:|---:|---:|
| **Cold prompt eval (`64 tok`)** | `8.57 tok/s` | `19.17 tok/s` | **`19.46 tok/s`** | **`2.27×`** |
| **Cold decode (`128 tok`)** | `25.35 tok/s` | **`40.02 tok/s`** | `39.22 tok/s` | **`1.55×`** |
| **Warm2 prompt eval (`64 tok`)** | `48.74 tok/s` | `55.59 tok/s` | **`57.30 tok/s`** | **`+17.6%`** |
| **Warm2 decode (`128 tok`)** | `54.56 tok/s` | `54.32 tok/s` | **`55.62 tok/s`** | **`+1.9%`** |
| **XTX cache hit rate (cum. warm2)** | `93.8%` | **`95.5%`** | **`95.5%`** | **`+1.7 pp`** |

### Why Real-Prompt 5060M Gain (`+32.7%` warm, `+56%` cold) Exceeded Projections
1. **Compound effect:** Pinning the 4 flattest shallow layers (`blk.3, 4, 5, 7`) on the 5060M raises XTX per-layer capacity on the remaining 24 layers from `203 → 236` slots (**`+6.0 pp` hit rate**), which simultaneously cuts **both** Tier-3 CPU misses **and** synchronous PCIe 4.0 ×4 cache promotions (**`-23.4%`**).
2. **Next biggest win inside `src/nano.cpp`:** Dynamic cache promotions currently enqueue on the main stream `hst` right after each layer — `1,014` warm promotions on the real coding prompt still burn `~500 ms` of PCIe ×4 time out of `2,853 ms`. Moving promotions to a dedicated background DMA stream + async repack thread (and adding MTP-3 / DFlash2) is the clearest path from **`44.9–55.6 tok/s`** plain toward **`60+ tok/s` plain / `130–185 tok/s` speculative**.

---

## 11. Mainline XTX-Only v2 Upgrades (`fdot2` + `v_perm_b32` + Async DMA Promoter)

Implemented in [src/nano.cpp](../../src/nano.cpp) on branch `dev` (reusing Codex's verified HIP mixer kernels in [src/kernels/nano.h](../../src/kernels/nano.h)):
1. **`k_q8_gemv`:** packed `h2_t` LDS (`K <= 12288`) + `ld_nt_u4` + `__builtin_amdgcn_fdot2`.
2. **`k_moe_up_cached` / `k_moe_down_cached`:** exact FP16 E2M1 decode via `__builtin_amdgcn_perm` (`v_perm_b32`) + `fdot2` + `ld_nt_u4`, zero-atomic per-hit output buffers, and fused `k_reduce_and_rms_norm_768`.
3. **Async background cache promoter:** dedicated non-blocking `st_dma` stream, 4-slot pinned staging ring, and worker thread (`cap >= 64`; up to 4 promotions/layer while filling, 1 once full; deterministic sync fallback for `cap < 64`).

### Verification
- Builds cleanly with both `-DSCORIA_CUDA=ON` and `-DSCORIA_CUDA=OFF`.
- `build/test_nano`: PASS (`attention <= 1.19e-7`, `state 1.79e-7`, `gate 1.49e-8`).
- `tests/py/test_nano.py`: **3/3 passed** on `SCORIA_NANO_5060M=0` (`13.01 s`) and `SCORIA_NANO_5060M=4` (`20.91 s`) with exact top-5 IDs across all 9 positions (`mae ~ 8.5e-4–1.1e-3`, `max_abs = 0.0079–0.0135` from FP16 `fdot2` activations vs FP32 CPU AVX2).
- `bench/nano_compare.py`: all 48 greedy output IDs matched identically across both passes and modes.

### `bench/nano_compare.py` & `bench/nano_cache.py` (6-tok prompt + 48 greedy tokens)

| Configuration | Pass 1 tok/s | Pass 2 tok/s | Hits (p1 / p2) |
|---|---:|---:|---:|
| **XTX-only (`5060M=0`, `0 MiB` cache, 14T CPU)** | `27.09` | `28.31` | `0% / 0%` |
| **XTX-only (`5060M=0`, `16 GiB`, `nano_cache.py`)** | `34.35` | **`56.11`** | `73.4% / 96.5%` |
| **XTX-only (`5060M=0`, `16 GiB`, `nano_compare.py`)** | **`34.52`** | **`55.49`** | `72.3% / 96.2%` |
| **`5060M=4L` (`16 GiB`, `nano_compare.py`)** | **`38.57`** | **`61.44`** | `82.5% / 98.7%` |

### Real 46-Token C++20 Prompt + 128-Token Greedy Generation (`scoria-serve`, v1 → v2)

| Metric | XTX-only v1 | XTX-only v2 | Speedup | `5060M=4L` v1 | `5060M=4L` v2 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Load time** | `1.41–1.47 s` | **`1.45 s`** | — | `5.13–5.20 s` | **`3.25 s`** | — |
| **Cold prefill (`46 tok`)** | `7.17 tok/s` | **`19.81 tok/s`** | **`2.76×`** | `15.51 tok/s` | **`31.64 tok/s`** | **`2.04×`** |
| **Cold decode (`128 tok`)** | `14.84 tok/s` | **`48.42 tok/s`** | **`3.26×`** | `23.10 tok/s` | **`53.84 tok/s`** | **`2.33×`** |
| **Warm prefill (`46 tok`)** | `33.35 tok/s` | **`61.85 tok/s`** | **`1.85×`** | `40.03 tok/s` | **`65.64 tok/s`** | **`1.64×`** |
| **Warm decode (`128 tok`)** | `33.81 tok/s` | **`51.22 tok/s`** | **`1.51×`** | `44.86 tok/s` | **`64.65 tok/s`** | **`1.44×`** |
| **XTX hit rate (cold → cum. warm)** | `70.8% → 78.9%` | **`91.5% → 94.8%`** | `+15.9 pp` | `75.5% → 84.9%` | **`92.1% → 95.8%`** | `+10.9 pp` |


