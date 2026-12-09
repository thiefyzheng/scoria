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
- KV cache: int8 (Basalt: +0.002 KLD vs fp16). GDN state fp32.
- Router, GDN alpha/beta, norms, indexer: bf16/fp32 as stored (tiny).
- PLE table: Q8_0 or IQ4_NL in host RAM; gathered on CPU, 16 × 128 values uploaded per token (or pinned + GPU gather).
- Decode activations stay 16-bit (Basalt: W4A4 at decode costs +0.036 KLD). Prefill may use int8 activations + WMMA iu8.

## Decode step

One HIP graph per (draft length) shape, captured once, replayed each step; no host round-trip inside a step.
Per layer ≤ ~6 kernels: [hc-read + rmsnorm + qkv/gdn proj] → [GDN step | QSA attention] → [o-proj + hc-write]
→ [hc-read + rmsnorm + router + top-8 + shared expert] → [routed experts gate/up/SiLU/down fused, one launch]
→ [combine + hc-write]. ~250 launches/token, graph overhead well under 1 ms.
GEMV kernels: wave32, dwordx4 loads, v_dot4/packed-fp16 math, split-K where M is small; expert kernel batches all
8 (×draft tokens) experts in one launch. Verify (2–8 tokens) uses the same kernels with N>1 so weights are read once.

## Drafting

MTP layer first (in the checkpoint). Draft head over a reduced draft vocabulary. Greedy output identical with
drafting on/off. DFlash 2 drafter later if MTP acceptance on code/JSON is the limit.

## Milestones

0. Toolchain + kernel microbenchmarks on gfx1100: int8 GEMV, int4-g32 expert GEMV, achieved GB/s vs 960.
1. Converter: BF16 safetensors → `.scoria` pack (mmap-able, aligned sections), plain round-to-nearest first.
2. Reference + correctness harness: per-layer activations vs a reference (llama.cpp eval-callback / torch).
3. Full decode path, single token, HIP graph. Measure tok/s vs roofline.
4. Prefill path (WMMA), KV int8, 256K context.
5. Calibrated rounding (imatrix/GPTQ), bit allocation under the VRAM budget, KLD suite vs BF16.
6. MTP drafting, OpenAI-compatible server.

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
