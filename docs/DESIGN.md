# scoria — a lean Qwen4-35B-A3B engine for the RX 7900 XTX

One model (`qwen4exp`, Qwen4-35B-A3B), one GPU (gfx1100 / Navi 31, 24 GB, 960 GB/s, 96 MB Infinity Cache),
written in C++/HIP from scratch. Design reference: Basalt (jesdga95/basalt, MIT), not forked. Baselines to beat:
llama.cpp Vulkan (94 tok/s decode, 2.8K tok/s prefill with UD-Q4_K_XL, cannot hold 128K ctx in VRAM).

## Targets

| | Target | Stretch |
|---|---|---|
| Decode, drafting off, 1 request | ≥ 200 tok/s | 260 |
| Decode with MTP (conversation) | ≥ 280 tok/s | 350 |
| Context in VRAM | 131,072 | 262,144 |
| Quality vs BF16 (KLD, chat set) | ≤ 0.03 | ≤ 0.015 |

Basalt's NVFP4 pack is KLD 0.097 on chat / 0.127 multilingual; the XTX has no FP4 units, so we owe nothing to FP4 and
can buy finer scales instead.

## Current architecture (2026-12)

The sections after this one are the design log, in the order the decisions were made. This section is the summary of
what is actually built. Measured numbers come from [PREFILL-RESULTS.md](PREFILL-RESULTS.md),
[EXP-KV-STREAM.md](EXP-KV-STREAM.md) and [EXP-5060M-COMBINED.md](EXP-5060M-COMBINED.md).

| Piece | What runs |
|---|---|
| Decode | Whole step in HIP graphs, MTP drafting. About 174 tok/s plain and 190–290 tok/s with MTP. |
| Prefill | Chunked WMMA path (`Model::prefill_chunk`): macro batches of up to 8,192 tokens (routed experts once per batch, BM = 128 grouped MoE kernels; everything else in 1,024-token sub-chunks). `--profile iq5` (262K ctx, KV streamed): 3,394 / 5,334 / 5,760 / 5,542 / 5,221 / 4,597 / 3,782 tok/s at 512 / 2K / 8K / 32K / 61K / 131K / 250K. With MTP loaded, long prompts borrow the MTP experts' VRAM: 4,255 / 4,215 / 3,758 / 3,126 tok/s at 32K / 64K / 131K / 250K. See [EXP-PREFILL-UB.md](EXP-PREFILL-UB.md). |
| Context | 64K–128K int8 KV in VRAM. Up to 1M with Host-RAM QSA KV streaming plus a GPU hot-group cache. |
| Weights | `i8g64` dense, with `q6g32` `lm_head` and f16 hyper-connection weights as options (`--head-enc`, `--hc-up`, `--hc-down`). Experts are `iq5ks`/`iq5k` (the default `iq5` pack: 5.31 bpw, `q6g32` head, f16 hc up in layers 0–9, `q4k` MTP experts), `g4u5d5`, `g5u5d5` (all-`q5g64`) or K-quant `q4k`/`q5k`/`q6k` from a GGUF or the BF16 checkpoint ([FORMAT.md](FORMAT.md)). |
| Host RAM | PLE n-gram table (Q8_0, mlocked, or `MADV_RANDOM` in `--no-lock` mode), token embedding, the int8/fp16 KV stream, and prefix-cache snapshots. |
| Vision | CPU BF16 ViT by default (zero XTX VRAM). Opt-in RTX 5060M ViT with `-DSCORIA_CUDA=ON --vision-device cuda`. |
| Serving | `scoria-serve` plus `tools/serve.py` (OpenAI API), a 512-token block SSD prefix cache, and `tools/dashboard.py`. |

**Chunked WMMA prefill.** Prompts longer than 16 tokens are prefilled in chunks of C = 1024 tokens, or 512 when free
VRAM is short. One shared ~132 MiB `PrefillBuf` aliases the MoE, GDN and QSA scratch.

- **Dense projections:** `gemm_i8g64` dequantizes int8 to f16 and runs `v_wmma_f32_16x16x16_f16`. On gfx1100, iu8
  WMMA runs at the same rate and has 14× the error, so it was rejected.
- **Routed experts:** a GPU counting sort builds tiles of up to 64 tokens per expert. A fused gate+up WMMA kernel
  covers `q4g32`, `q5g64` and K-quants. The down projection and a fixed-order reduce are deterministic and use no
  float atomics.
- **GDN:** chunk-64 WY/UT GDN with a WMMA state recurrence.
- **QSA:** batched attention reuses decode's `select_topk2`, so the attended set is identical.
- **Staging:** CPU staging (embedding rows, 8-thread PLE gather) overlaps the previous chunk's GPU work.
- **Last token only:** `lm_head` runs on just the last token.
- **Long-context KV staging (b2e5054):** with KV streaming, prefill attention would read every selected token outside
  the GPU hot-group cache from mapped host RAM, once per query token (~130 tok/s at 60K–250K). When that traffic
  exceeds the layer's whole K/V, rows [0, pos) are copied to a VRAM buffer with one SDMA copy and the attention reads
  it there (272 MiB at 262K int8, allocated after the prefill buffers if it fits; `SCORIA_PF_STAGE=0` disables it).
  Logits are bit-identical. With 1024-token chunks: 16K 168 → 3,672 tok/s, 60K 137 → 2,284, 130K 131 → 1,364, 250K
  125 → 1,193.

**1M context: Host-RAM QSA KV streaming.** It is on automatically when `--ctx > 131072`, and you can force it with
`--kv-stream` / `SCORIA_KV_STREAM=1` or a profile.

- **What lives where:** the full QSA K/V (int8 + scales, or fp16) for all 10 QSA layers, plus the MTP layer, sits in
  mapped pinned host RAM (`hipHostMallocMapped`). At 1M tokens that is ~10.6 GiB, or ~11.7 GiB with MTP. Indexer
  keys `Ik` stay in VRAM (640 MiB at 1M), so scoring and top-k never leave the GPU.
- **Top-k selection:** `select_topk2` gained a streaming radix-select for more than 65,536 groups.
- **Hot-group cache:** each QSA layer keeps a direct-mapped cache (`--kv-cache-g` / `SCORIA_KV_CACHE_G`, a power of
  2 ≥ 512, default 8,192 groups = 32K tokens). It uses a `tag[]` claim protocol (`atomicExch(-2)`). `cache_fetch`
  runs right after selection inside the graph and needs no host sync.
- **Misses:** a slot collision reads straight from mapped host memory, so results are bit-exact with VRAM-only KV.
  Decode keeps 97–99% of its speed on real prompts (step-to-step group locality is about 98%), and runs at
  74.8 tok/s at 1M.

**Quality profiles.** `--profile` picks a runtime preset (`serve.py`, `scoria-run` and `scoria-serve` take all five;
`convert.py` takes `iq5`, `q5-stream` and `q5k-max` to build the matching pack). The context defaults to 256K, except
`ram32` (64K). `tools/setup.py` (`serve.py --setup`) recommends a pack and profile from the host's RAM and free VRAM.

| Profile | Experts / dense | KV | Hot-group cache | VRAM |
|---|---|---|---|---|
| `iq5` (default) | `iq5ks`/`iq5k` (5.31 bpw, `--imatrix`) / `i8g64`, `q6g32` head, f16 hc up in layers 0–9 | streamed int8 | 2,048 groups | ~22.6 GiB (setup asks for ≥ 22.8 GiB free) |
| `desktop` (single XTX driving the display) | `g4u5d5` (5.0 bpw) / `i8g64` | streamed fp16 | 2,048 groups | ~21.5 GiB |
| `ram32` (32 GiB host RAM) | `g4u5d5` (5.0 bpw) / `i8g64` | int8 in VRAM, no streaming; PLE table not mlocked | — | — |
| `q5k-max` (max quality) | GGUF `Q5_K` (5.5 bpw, `--experts-gguf`) / `i8g64` | streamed int8 | 4,096 groups | ~23.5 GiB |
| `q5-stream` (deprecated, archival) | `g5u5d5` (all `q5g64`, 5.25 bpw) / `i8g64` | streamed fp16 (int8 above 512K) | 8,192 groups | ~22.9–23.2 GiB |

`desktop` and `ram32` set only runtime options; the experts column is the pack `tools/setup.py` pairs them with.
`q5-stream`'s pack is superseded by `iq5` (lower KLD at the same speed) and kept for comparison.

**Prefix cache (`scoria-serve`).** Requests reuse a prefix in three ways: by continuing the live GPU state, by
rewinding to GPU slot 0, or from an LRU + TTL `PrefixCache` of host snapshots (`--cache-mb`, `--cache-ttl`).

- **SSD mode:** with `--cache-dir`, the cache persists to SSD as content-addressed 512-token KV blocks
  (`blocks/<16 hex>.blk`), each named by a chained FNV-1a hash of every token up to and including that block.
  Prompts that share a prefix share these blocks, and each block is refcounted. Every entry
  also gets a `*.sckv` snapshot (`SCKV0002` header with GDN state + tail).
- **Rebuild and reuse:** on restart the index is rebuilt and expired entries are purged. A pack signature (pack
  path, size, kv8, MTP) keeps a cache from being reused with a different model.
- **Pinning:** entries hit twice or more, and system/tool harness prefixes, are pinned. Pinned entries are exempt
  from TTL and LRU eviction. Small ones also stay warm in RAM.
- **Stats:** the `S` command (HTTP `/cache`) reports entries, MiB, budget, TTL, hits and reused tokens.
  `tools/dashboard.py` adds the request-log hit rate, budget utilization and an on-disk scan of the SSD directory.

**Vision offload.** The CPU path lazy-loads the checkpoint's BF16 ViT in the Python front end and costs no XTX VRAM.
Multi-image requests are encoded one image at a time, which works because ViT attention is per-image. If an image
runs out of memory on the 5060M, that image falls back to the CPU encoder. The embeddings are prefilled on the XTX with 3D mRoPE.

With the CUDA build, the 5060M (via `tools/vision_5060m.py` / `libscoria_vision.so`, `--vision-mode bf16|fp8|nvfp4`)
can also take 10–14 FP8+NVFP4 prefill layers (`SCORIA_5060M_LAYERS`), which is +19–27% text prefill at 8K–32K. Two
modes exist:

- **Path A:** resident ViT, 12 layers on the 5060M. Best for interactive multimodal use.
- **Path B (`--vision-swap K`):** suspends K prefill layers so the ViT can load on demand. It adds ~295 ms per image
  request.

## Model facts that set the budget (exact, from the checkpoint)

- 40 layers: 30 gated-delta-net (linear attention, 16 K heads/32 V heads × 128), 10 QSA sparse attention
  (16 q heads, 2 KV heads × 256, indexer 4 heads × 128, compress 4, top-2048), hidden 2048,
  4 hyper-connection streams (rank 256), 256 routed experts (top-8, ffn 512) + 1 shared expert, 1 MTP layer.
- PLE n-gram table: 20.5 B params (160 M rows × 128). Read 16 rows/token → host RAM or SSD, never VRAM.
- Routed experts: 32.2 B params total, **1.0 B read per token**.
- Dense (attention/GDN/hc/shared expert/router/head): **2.26 B params, all read per token**; the output head is
  509 M of that (int8 + draft-vocab head for drafting).

Bytes per decoded token ≈ dense 2.26 GB (int8) + experts 0.53 GB (≈4.25 bpw) ≈ 2.8 GB
→ roofline ≈ 290 tok/s at 820 GB/s achieved. Dense dominates: its format is the main speed knob, the experts'
format is the main VRAM knob.

## VRAM plan (GiB, of ~23.6 usable)

| | 128K | 256K |
|---|---:|---:|
| Dense int8 (+ scales) | 2.1 | 2.1 |
| MTP layer (low-bit experts) | 0.25 | 0.25 |
| KV int8 (10 attn layers) + indexer keys | 1.5 | 3.0 |
| GDN states, scratch, graphs | 0.6 | 0.6 |
| **Routed experts** | **19.1 (≈5.1 bpw)** | **17.6 (≈4.7 bpw)** |

All experts stay resident: PCIe here is 4.0 ×4 (~7 GB/s), so streaming or swapping experts is a last resort.
The converter takes the VRAM budget and allocates bits per expert matrix from measured sensitivity.

## Formats (int8-dot friendly; gfx1100 has WMMA fp16/bf16/iu8/iu4 and v_dot4_i32_iu8, no FP8/FP4)

- Routed experts: signed int4 codes, group 32 along K, fp16 scale (+ optional int4 group offset) ≈ 4.5–4.6 bpw;
  promote sensitive matrices to 5/6-bit codes (same kernel family, different unpack). Rounded with GPTQ-style error
  feedback against calibration statistics (Basalt measured −0.022 KLD from that alone).
- Dense projections: int8 per-row (per-output-channel) scale; candidate 6-bit for qkv_gate/hc if KLD allows.
- KV cache: int8 for attention K/V (Basalt: +0.002 KLD vs fp16). **Indexer keys stay fp16** (they pick the
  2,048 attended cells at long context; llama.cpp's `-ctk` quantizes them too) until a top-2048 overlap test
  shows int8 is safe; +0.6 GiB at 256K. GDN state fp32.
- Router, GDN alpha/beta, norms, indexer: bf16/fp32 as stored (tiny).
- PLE table: **Q8_0** (21.8 GB) in host RAM, not IQ4_NL: mean-KLD cost of IQ4_NL is small (+0.0013, Basalt) but
  reported long-tail/multi-turn tool-call regressions; RAM is available (62 GB). Gathered on CPU, 16 × 128 values
  uploaded per token (or pinned + GPU gather).
- Decode activations stay 16-bit (Basalt: W4A4 at decode costs +0.036 KLD). Prefill may use int8 activations + WMMA iu8.

## Decode step

One HIP graph per (draft length) shape, captured once, replayed each step; no host round-trip inside a step.
Per layer ≤ ~6 kernels: [hc-read + rmsnorm + qkv/gdn proj] → [GDN step | QSA attention] → [o-proj + hc-write]
→ [hc-read + rmsnorm + router + top-8 + shared expert] → [routed experts gate/up/SiLU/down fused, one launch]
→ [combine + hc-write]. ~250 launches/token, graph overhead well under 1 ms.
GEMV kernels: wave32, dwordx4 loads, v_dot4/packed-fp16 math, split-K where M is small; expert kernel batches all
8 (×draft tokens) experts in one launch. Verify (2–8 tokens) uses the same kernels with N>1 so weights are read once.

## Drafting

MTP layer first (in the checkpoint). Draft head over a reduced draft vocabulary. DFlash 2 drafter later if MTP
acceptance on code/JSON is the limit.

Drafting keeps the main model's own predictions, but it is not bitwise-identical to decoding without drafts: the
multi-token verify step does not round exactly like single-token decode. Measured 2026-12-12 (q5 pack, greedy, two
code/prose prompts): output with `--mtp` differs from `--mtp 0` within about 30 tokens and differs between draft
depths. Each fixed depth (`SCORIA_FIXK=k`) is reproducible run to run. The default picks the depth from measured
timings, so greedy output can differ between runs.

## Milestones

0. Toolchain + kernel microbenchmarks on gfx1100: int8 GEMV, int4-g32 expert GEMV, achieved GB/s vs 960.
1. Converter: BF16 safetensors → `.scoria` pack (mmap-able, aligned sections), plain round-to-nearest first.
2. Reference + correctness harness: per-layer activations vs a reference (llama.cpp eval-callback / torch).
3. Full decode path, single token, HIP graph. Measure tok/s vs roofline.
4. Prefill path (WMMA), KV int8, 256K context.
5. Calibrated rounding (imatrix/GPTQ), bit allocation under the VRAM budget, KLD suite vs BF16.
6. MTP drafting, OpenAI-compatible server.

Status: 0–4 and 6 are done, and context went past 256K to 1M through KV streaming. For 5, the KLD suite and the bit
allocation are done: the result was `q5g64` and GGUF K-quant experts. Imatrix-weighted scale search did not lower
KLD, so bits beat rounding. GPTQ was not pursued (see the expert sweeps below).

## Measured on the XTX (milestone 0, 2026-12-09)

`bench/gemv_bench.hip` (naive kernels, back-to-back launches, no graph):

| Kernel | Time | GB/s |
|---|---:|---:|
| int8 output head 248320×2048 | 595 µs | 856 (89% of peak) |
| int8 attn_q 8192×2048 | 31 µs | 535 |
| int8 attn_qkv_gate 12288×2048 | 54 µs | 470 |
| int8 ssm_out 2048×4096 | 24 µs | 354 |
| int8 shexp 512×2048 | 10.5 µs | 100 |
| int4-g32 experts gate/up, 8 experts | 38 µs | 125 |
| int4-g32 experts down, 8 experts | 41 µs | 115 |

Formats are fine (89% of peak on big matrices); small kernels sit on a ~10 µs floor, so launch count per token is
the first thing to cut (graphs, fusion, persistent kernels). The expert kernel needs a rewrite (x restaged per
block, uncoalesced scales, idle lanes).

`bench/mall_bench.hip`: Infinity Cache (MALL) residency.

- Re-read bandwidth rises to 1,863 GB/s at 96 MB and falls to ~900 GB/s above it.
- A hot set of 32–80 MB read with normal loads **survives a 2.8 GB stream read with non-temporal loads**
  (80 MB re-read: 58.2 µs immediately, 58.2 µs after an NT stream, 114.4 µs after a normal stream).

Rule that follows: every main-model weight stream uses non-temporal loads; the drafter (≤ ~75 MB) and other
deliberately cached data use normal loads and stay in the MALL across verify steps. What to keep there is tuned
by measurement (drafter dense, draft head, MTP KV window, router/norms, hot experts).

Expert kernels v2 (`bench/experts_bench.hip`, timed inside a HIP graph, 8 experts/launch, int4-g32):
gate+up fused with SiLU 12.7 µs (741 GB/s, was ~76 µs as two launches); down 7.5 µs (625 GB/s, was 41 µs).
x slice held in registers, lane-contiguous 32 B loads, one row per wave was best. Not yet checked against a
CPU reference. **Empty kernel inside a graph: 3.6 µs/launch** → launch count per token must drop to ~100
(2–3 fused kernels per layer) or go persistent.

## Decode megakernel (persistent kernel) — design from `bench/persist_bench.hip`

Synthetic GDN layer, 9 dependent int8 GEMV stages at real sizes (60.5 MB, ideal 67 µs at 900 GB/s), 8 layers:

| | µs/layer | GB/s |
|---|---:|---:|
| A graph of per-stage kernels | 116 | 522 |
| B persistent, grid barrier between stages | 110 | 549 |
| C B + register prefetch of next stage's first row | 133 | 456 (register pressure) |

Grid barrier (atomic counter + generation, agent scope): **1.2 µs** vs 3.6 µs per graph node. But sync is not the main
loss; per-stage (graph, each alone): hc_down 260×8192 9.5 µs (ideal 2.4), hc_up 8192×256 9.9 µs (2.3),
gdn_in 12288×2048 33.6 µs (28.0), ssm_out 15.5 (9.3), router+shexp 9.0 (3.5), experts g/u 16.6 (10.5), down 12.8 (6.4).
The four hyper-connection stages cost ~38 µs/layer of which ~28 µs is latency.

Restructuring (exact algebra, no approximation):

- `hc_down` is linear in `xn = γ ⊙ res_s / rms_s`, and `rms_s` is one scalar per stream:
  `lo = Σ_s (1/rms_s) · W_down[:, s] · (γ_s ⊙ res_s)`. The stage that writes residual rows i..j (out-proj or expert
  down + combine) also accumulates their partial products into 4×260 floats and partial Σres² into 4 floats
  (atomics); after the barrier every workgroup finishes `lo` in a few hundred FLOPs. hc_down disappears as a stage.
  Requires W_down stored column-blocked by input row.
- The router is linear in `mixed`: the hc_up+mix stage that produces mixed[k..k'] also accumulates partial router
  logits (256 outputs). Top-8 + softmax is then recomputed redundantly by every workgroup.
- GDN in-proj is partitioned by value head: a workgroup computes its head's q/k/v/z/β/α rows, then the conv1d,
  l2-norms and state update locally; no grid sync between projection and recurrence.

Stages per GDN layer: [hc_up+mix] → [in-proj+conv+GDN] → [ssm_out+combine+hc_down partials] →
[hc_up+mix+router partials] → [top-8+expert g/u+shexp g/u] → [expert down+shexp down+combine+hc_down partials].
6 barriers/layer, ~240/token ≈ 0.3 ms. Projection ≈ 70–75 µs/layer → ~3.6 ms/token with the head → ~275 tok/s
undrafted. Next: small-shape GEMV kernels (split-K for long K, half-wave rows for K=256), then the fused stages
one at a time against a CPU reference.

hc kernels (`bench/hc_bench.hip`, checked against a double-precision CPU reference, max abs err ~1e-7):
hc_up + gated mix 4.2 µs (naive 9.9); hc_down as split-K partials with per-stream sums of squares 7.2 µs standalone
(naive 9.5), and it moves into the epilogue of the stage that writes the residual. Float atomics need
`-munsafe-fp-atomics` (else CAS loops: 20–45 µs); LDS float atomics under 16-way contention cost ~28 µs.

## Vision (original plan; implemented, see "Current architecture")

Vision tower: 27-layer ViT (hidden 1152, ~450 M params), 0.89 GB BF16. It runs outside the XTX as a small
PyTorch worker using the checkpoint's own vision module; image embeddings (≤ 16K tokens × 2048 × fp16 ≈ 64 MB,
~10 ms over the XTX's PCIe 4.0 ×4) reach scoria via shared memory and are prefilled on the XTX. Zero XTX VRAM.

1. **CPU first** (simplest): ~5–6 TFLOP for a ~1 MP image (~4K patches) → very roughly 5–15 s/image on the
   Ultra 7 255H; the 16K-token maximum takes minutes.
2. **Then the RTX 5060M** (Blackwell, bf16/FP8 tensor cores, ~6.5 GB free while driving the panel): same worker,
   `device="cuda"`; well under a second per image, encodes concurrently with XTX decode.

Freeing 0.9 GB of XTX VRAM is worth ~60K tokens of context or ~+0.2 bpw on experts at 256K.

## Host-RAM residency (no per-token cost)

- Token embedding (248320 × 2048, ~0.5 GB int8 / 1 GB BF16): CPU gathers one row per token and uploads it with
  the PLE rows (~4 KB/token; ~64 MB per 16K-token prefill, ~10 ms).
- PLE n-gram table (Q8_0, 21.8 GB), vision tower (above).
- Inactive conversation state (KV + GDN states of other sessions, saved prompt prefixes): kept in RAM, copied back
  on resume.
- Never loaded: anything text decoding does not use (vision merger, video helpers).
- Stays on the GPU despite being small: PLE key/value projections (42 MB; input depends on the just-sampled token,
  a CPU hop would add ~1 ms/step), MTP routed experts (per-draft-step round trip).
- Lever for 512K–1M context: KV in pinned host RAM with a GPU cache of selected QSA blocks; indexer keys must stay
  resident since they are scanned in full. **Built** as Host-RAM QSA KV streaming (see "Current architecture").

## Cross-GPU path on this machine (measured in ~/dlss-offload, 2026-11-28)

- No cross-vendor P2P: CUDA will not export dma-bufs, nvidia-drm maps only system memory, and Linux's
  `pci_p2pdma` whitelist lacks the Core Ultra 200H host bridge (8086:7d06). Path: one pinned host buffer registered
  with CUDA (`cuMemHostRegister`) and HIP (`hipHostRegister`); 5060 DMA in, XTX DMA out, no CPU copy.
- XTX link (OCuLink, PCIe 4.0 ×4): ~7 GB/s one way, ~5.4 GB/s each way bidirectional; 3–4 GB/s under real load.
  Host memory kind (WC/cached/imported) made no difference.
- PCIe traffic slows the XTX's own work even below saturation (~9% for FSR 4). So: per-token link traffic stays at a
  few KB (embedding + PLE rows, sampled tokens); vision embeddings cross once per image (≤ 64 MB, ~15–20 ms);
  KV-in-host-RAM streaming for 512K+ context is riskier than its transfer time alone suggests.

## Quality measured against BF16 (CPU harness `ref/ref_kld.py`, 2026-12-09 night)

`ref_kld.py` runs the transformers `qwen4_moe` modules on the BF16 checkpoint and on a fake-quantized copy, layer by
layer, side by side. Fake-quantization is encode → decode with `convert/scoria_pack.py`, so it is bit-identical to
the pack. The harness then reports KLD(P_bf16 ‖ P_quant) over the second half of each chunk.

All numbers below are wiki text, 2 × 256 tokens (254 scored positions), so they are noisy (±30%).

| weights quantized (rest BF16) | KLD | top-1 |
|---|---:|---:|
| output head only, i8g64 | 0.00007 | 99.2% |
| all dense, i8g32 (= Q8_0) | 0.0136 | 96.1% |
| all dense, i8g64 | 0.0155 | 95.7% |
| all dense, i8g128 | 0.0179 | 96.1% |
| only attention q/k/v/o/indexer, i8g32 | 0.0063 | 97.6% |
| only GDN in/out projections, i8g32 | 0.0079 | 96.9% |
| only shared experts, i8g32 | 0.0094 | 97.2% |
| only hc down/up/inject, i8g32 | 0.0140 | 96.9% |
| only PLE key/value projections (2 matrices, 1 layer), i8g32 | 0.0097 | 98.0% |
| routed experts q4g32 RTN | 0.080 | 90.2% |

Per-row int8 (`i8row`) has 2–4× the weight error of `i8g64`, so the pack uses `i8g64`.

The per-family costs are not additive: each family alone costs about as much as all of them together. The residual
stream amplifies any small weight perturbation to a 7–11% relative difference by layer 39. The fp16-rounding control
run tells whether this is a sensitivity floor or a real int8 cost (results in [notes/MORNING.md](notes/MORNING.md)).

Either way, llama.cpp KLDs measured against a Q8_0 reference understate the distance to BF16 by roughly the dense
int8 term.

**Control (multiplicative Gaussian noise on all dense weights, same 254 positions).** Noise at 0.1% gives KLD
0.0062, 0.3% gives 0.0118, and 0.75% (int8's weight error) gives 0.0127. Int8 dense (0.0136–0.018) therefore sits
at the model's sensitivity floor: any perturbation, however small, pushes this text to ~0.006–0.013 KLD. Dense
int8 is effectively free relative to that floor. The quality budget goes to the routed experts, which are 6× above
the floor at q4 RTN. Compare formats on a larger sample against this floor, not against zero.
(fp16 rounding is not a usable control: BF16 → FP16 is exact for these weights.)

**Routed-expert formats** (dense BF16, same 254 wiki positions; the sensitivity floor is ~0.006–0.013):

| experts | bpw | KLD | top-1 |
|---|---:|---:|---:|
| q4g32 RTN | 4.5 | 0.080 | 90.2% |
| q4g32s (scale search, plain MSE) | 4.5 | 0.081 | 87.4% |
| q4g32a (asymmetric, f16 min) | 5.0 | 0.065 | 89.4% |
| q4g16 | 5.0 | 0.058 | 92.1% |
| gate/up q4g32a + down q5g32 | 5.17 | 0.047 | 91.3% |
| q5g32 | 5.5 | 0.029 | 96.5% |
| q5g32a | 6.0 | 0.029 | 92.5% |

Five bits is the step that matters. The 5.5 bpw of q5g32 does not fit the 128K VRAM budget (~5.1 bpw), so the next
candidates are q5 with larger groups (q5g64 at 5.25 bpw, q5g128 at 5.125) and error-feedback (GPTQ-style) rounding
on q4.

**Second expert sweep** (same setup):

| experts | bpw | KLD | top-1 |
|---|---:|---:|---:|
| q5g64 | 5.25 | 0.035 | 93.7% |
| q5g128 | 5.125 | 0.048 | 91.7% |
| q4g32w (imatrix-weighted scale search) | 4.5 | 0.081 | 88.6% |
| gate/up q4g32w + down q5g64 | 4.92 | 0.061 | 87.4% |

The imatrix-weighted scale search lowers weight error (7.99% vs 8.75%) but does not lower KLD: plain RTN q4 is
already at its limit, so the remaining lever is bits, not rounding. Best bpw/KLD points: q5g64 (5.25 bpw, 0.035)
and q5g32 (5.5, 0.029).

**HIP graphs:** the whole decode step is captured (two graphs, one per GDN conv ping-pong parity; position read from
device memory). 78.3 → 88.8 tok/s on a 128-token greedy run, bit-identical logits on the reference prompt.

### llama.cpp round 2 (GGUF mixes, KLD vs the Q8_0 reference, 2 sets)

| variant (experts; everything else q8_0) | expert bpw | wiki KLD | wiki top-1 | code KLD |
|---|---:|---:|---:|---:|
| q4_K (round 1) | 4.5 | 0.0566 | 90.8% | 0.0196 |
| q5_K (round 1) | 5.5 | 0.0327 | 93.1% | 0.0123 |
| q6_K (round 1) | 6.56 | 0.0259 | 94.1% | 0.0100 |
| gate/up iq4_xs, down q5_K | 4.67 | 0.0480 | 91.7% | 0.0186 |
| gate/up q4_K, down q5_K | 4.83 | 0.0477 | 91.7% | 0.0169 |
| gate q4_K, up/down q5_K | 5.17 | **0.0405** | 92.4% | 0.0148 |
| gate/up q4_K, down q6_K | 5.19 | 0.0462 | 91.8% | 0.0164 |
| layers 0-9 q5_K, rest q4_K | ~4.75 | 0.0509 | 91.4% | 0.0167 |
| layers 10-19 q5_K, rest q4_K | ~4.75 | 0.0517 | 91.3% | 0.0173 |
| layers 20-29 q5_K, rest q4_K | ~4.75 | 0.0490 | 91.7% | 0.0176 |
| layers 30-39 q5_K, rest q4_K | ~4.75 | 0.0526 | 91.4% | 0.0183 |
| q5_K, dense q6_K base | 5.5 | 0.0431 | 92.3% | 0.0197 |
| q5_K, PLE table iq4_nl | 5.5 | 0.0373 | 92.6% | 0.0139 |
| control: q8_0 vs itself, different offload | — | 0.0000 | 100% | 0.0000 |

- **Up is the sensitive half.** At equal bits, up at q5 beats down at q6 (0.0405 vs 0.0462).
- **No hot band of layers.** Each 10-layer band at q5 buys about 0.005–0.007, and the four bands sum to the full
  q5_K result.
- **The PLE table at iq4_nl costs about 0.005.** It lives in host RAM in scoria, so q8_0 there is free.
- **The dense-q6_K-base row is unexplained.** It came out *worse* than all-q5_K. llama-quantize's per-ftype
  overrides (q6_K base changes the attn/ssm picks) are the likely reason, so I take no conclusion from it.
- **The eval is deterministic.** The q8_0 control shows zero KLD, so differences at the 0.003 level are real.

### Expert formats, larger sample (6 x 512 wiki tokens = 1536 scored positions; dense BF16, KLD vs BF16)

| experts | bpw | KLD | top-1 |
|---|---:|---:|---:|
| q4g32 (RTN) | 4.5 | 0.0769 | 90.1% |
| gate/up q4g32, down q5g64 | 4.75 | 0.0688 | 89.4% |
| gate q4g32, up/down q5g64 | 5.0 | 0.0577 | 90.6% |
| q5g64 | 5.25 | 0.0440 | 91.7% |
| q5g32 | 5.5 | 0.0445 | 92.1% |
| head only q5g32 | — | 0.0037 | 95.8% |
| head only q6g32 (2 x 256 sample) | — | 0.00095 | 97.6% |
| head only q4g32 (2 x 256 sample) | — | 0.0162 | 92.1% |

- **Group size:** q5 at group 64 is as good as group 32, so group 64 it is.
- **Gate vs up:** at 4–5 bits the up projection is the more sensitive half, as in llama.cpp. Moving up to 5 bits buys
  0.011; moving down buys 0.008.
- **The head:** q6g32 is nearly free (+0.001) and saves about 110 MB against i8g64. q5 (+0.004) and q4 (+0.016) are
  not free.

**VRAM budget.** Usable VRAM is about 23.4 GiB. Non-expert GPU weights are 2.72 GiB and scratch is about 0.3 GiB.

| context | KV | KV size | expert budget | fits |
|---|---|---:|---:|---|
| 128K | fp16 | 2.56 GiB | ~17.8 GiB, ~4.7 bpw | gate/up q4 + down q5g64 (4.75) only just |
| 128K | int8 | 1.36 GiB | ~19.0 GiB, ~5.0 bpw | gate q4g32 + up/down q5g64 (5.0) |
| 256K | int8 | 2.7 GiB | ~17.7 GiB, ~4.7 bpw | — |

At 128K, int8 KV plus the 5.0-bpw mix (about 0.058 + 0.003) beats fp16 KV plus 4.75 bpw (0.069). A q6 head buys
another ~0.1 GiB.

These are budget estimates; measure them on the real pack before choosing. Next steps for quality are better 4-bit
rounding (asymmetric/K-quant-style or GPTQ) for gate, and the packed q5g64 format plus kernels.

Outcome: the packed `q5g64` format and kernels shipped, along with `g4u5d5` (5.0 bpw, 128K in VRAM). KV streaming
then moved the KV cache out of VRAM, which freed enough room for `g5u5d5` (all `q5g64`, 5.25 bpw, profile
`q5-stream`). The same room also fits GGUF K-quant experts (`q5k-max`, Q5_K 5.5 bpw) with no requantization.
