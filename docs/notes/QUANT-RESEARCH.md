# Quantizer research: EXL3, GPTQ, AWQ, MoE-specific methods (2026-12-12)

What the published methods do, and what applies to scoria's experts (q5g64, 5.25 bpw, round-to-nearest today).
Numbers are as reported by the papers, not measured here unless marked.

## Methods

**GPTQ.** Quantizes one input column at a time and pushes each column's rounding error onto the columns not yet
quantized, using the inverse Hessian H = sum of x x^T over calibration inputs. Minimizes the layer's output error
||W X - Q X||^2 instead of the weight error. QuIP's LDLQ is the same algorithm written as an LDL factorization.

**AWQ.** No error feedback. Scales salient input channels up before rounding (scale from activation magnitude, grid
search on an exponent, folded into the previous op) so the important columns lose less to rounding. Cheaper than GPTQ
and reported to be less sensitive to the calibration text.

**EXL3 (exllamav3).** "A streamlined variant of QTIP":
- Random Hadamard transform on both sides (W -> V S W S V^T with random sign vectors; H rotated the same way) so the
  weights become close to i.i.d. Gaussian with no outliers.
- LDLQ (GPTQ-style feedback) with a trellis-coded quantizer: a procedural codebook decoded with ~2-4 instructions per
  weight, no lookup table. Beats scalar grids: 2-bit Gaussian MSE 0.069 vs 0.118 for the best scalar (Lloyd-Max), bound
  0.063 (QTIP Table 1).
- Integer bitrate per tensor, fractional average via an allocator: greedy marginal KLD reduction per stored bit with
  kld(t, K) = S_t * err(K)^2; gate and up tied. Labeled experimental and untested on sparse models.
- MoE options: `-hq` raises attention and shared-expert bits, "a very small increase in size (0.05 - 0.10 bpw) for a
  disproportionately large increase in model fidelity"; `-mae` quantizes each expert against its own Hessian with an
  affinity epsilon (0.01).
- At 4 bits QTIP says "all methods are close to lossless" (Llama 2 7B Wikitext2: FP16 5.12, QTIP 5.17, QuIP# 5.19,
  AQLM 5.21, with fine-tuning). The big wins are at 2-3 bits.

**MoEQuant (arXiv 2505.03804).** GPTQ with the Hessian weighted by the gate coefficient (H = sum c x x^T, linear in c),
plus self-generated calibration text balanced across experts. 4-bit weight-only, Wikitext2 PPL:

| Model | RTN | AWQ | GPTQ | MoEQuant++ |
|---|---:|---:|---:|---:|
| Qwen-MoE-14B | 10.83 | 8.59 | 7.43 | 7.55 |
| DeepSeek-MoE-16B | | 6.80 | 6.66 | 6.78 |
| Mixtral-8x7B | | 5.01 | 4.03 | 4.12 |

GPTQ beats AWQ clearly on MoE; MoEQuant's additions mostly help task accuracy (+0.6 to +2.2 average points) rather than
perplexity.

**EAQuant (arXiv 2506.13329).** Rare ("niche") experts get too few calibration tokens and overfit; fix by oversampling
until every expert has at least 2x its fair share. "Even small logit errors can dramatically alter the result of top-k
expert selection": keeps the router at 8 bits and aligns router logits (MSE + KL over the top-k).

## What applies to scoria

1. **Error-feedback rounding is the main lever.** RTN to GPTQ is the largest step in every MoE table above. Prototype:
   `ref/ref_gptq.py` (q5g64 layout, kernels unchanged).
2. **Gate-weighted Hessians.** ref_gptq.py weights each token by r^2 (the error reaching the residual is r * dW x, so its
   square carries r^2); MoEQuant uses r. Worth testing both.
3. **Rare experts.** ref_gptq.py shrinks each expert's Hessian toward the layer's pooled Hessian (256 pseudo-tokens).
   The papers instead oversample calibration data until every expert has enough tokens. If GPTQ's gains on held-out
   text are small or negative for rare experts, add balanced sampling (generate or select text that routes to them).
4. **Router stays high precision.** Ours is already bf16; the KLD floor we measured (routing flips) matches EAQuant's
   finding. Nothing to change.
5. **Bit allocation like EXL3's.** Our recipe search was manual. A greedy per-tensor allocator over q4g32 / q5g64 /
   q6g32 / K-quants, driven by measured per-layer sensitivity, at a fixed total size.
6. **Hadamard rotation, without the trellis.** Rotation + GPTQ is the cheap half of EXL3: removes outliers so q5g64's
   absmax scales waste less range. Costs a 2048-point (gate/up) and 512-point (down) fast Hadamard transform of the
   activations per expert call. The trellis codebook gains mostly at 2-3 bits, and at 5 bits is not worth a new decoder.
7. **Calibration sensitivity.** GPTQ fits its calibration text more than AWQ does. Keep scoring on held-out wikitext
   and code; widen the calibration mix if wikitext regresses.

## Other quant families and published numbers on this model (2026-12-13)

Published numbers use other rulers (dataset, ctx, reference) and are not comparable to ours in absolute terms: Unsloth
lists UD-Q4_K_XL at KLD 0.0375 where our 24x512 code ruler gives 0.0162. Use them for orderings only.

- **EXL3 vs GGUF (dense, Atomic Chat blog):** EXL3 4.00 bpw KLD 0.0248 at 5.79 GiB vs Q4_K_M 0.0398 at 6.62 GiB;
  EXL3 5.00 bpw 0.00946 vs Q6_K 0.00918. Rotation + trellis + LDLQ at 5 bpw matches Q6_K (6.56 bpw): about a bit
  saved. No MoE table found; one project (lumen LTQ) reports trailing EXL3 on MoE.
- **Newer codebook papers (2026 preprints):** QAM-W (2D codebook + Hadamard + AWQ scaling) trails QTIP at 4 bits;
  BCJR-QAT and Leech-lattice work (LLVQ, Tetra) target 2-2.7 bits. Nothing found that beats QTIP/EXL3 at 4-5 bits.
- **ik_llama.cpp IQK types:** IQ4_KS 4.25 bpw, IQ5_K 5.5 bpw, trellis IQ4_KT 4.0 bpw; the author reports IQ5_K's
  rounding error 40% below Q5_K_S (his own metric, not KLD). Candidate to measure: IQ5_KS/IQ4_KS on our ruler.
- **Unsloth's Qwen4-35B-A3B table (their ruler):** UD-IQ4_XS 0.0532, UD-IQ4_NL 0.0474, UD-Q4_K_M 0.0387, UD-Q4_K_XL
  0.0375, UD-Q5_K_S 0.0319, UD-Q5_K_XL 0.0278, UD-Q6_K 0.0259, UD-Q8_K_XL 0.0171. The flat tail (Q5 -> Q8 only
  0.028 -> 0.017) is the routing-flip floor.
- **dymoo/Qwen4-35B-A3B-Sensitivity (llama.cpp, e2e band swaps Q4_K -> IQ3_S):** middle layers 20-29 are the most
  sensitive band (2.5x layers 0-9); down >> gate > up: all 40 ffn_up_exps Q4_K -> IQ4_XS saved 335 MB for -0.00009
  dKLD (noise), the same cut on gate cost +0.004. hc_* tensors are the most sensitive per byte (keep Q8). Single-layer
  probes mislead (routing flips: perturbing L0 alone gives KL 0.05, L39 0.0008).
  Lead for the allocator: up_proj can drop to ~4.25 bpw nearly free; spend the bits on down and layers 10-29.
- A community GPTQ-based GGUF claims lower KLD than UD-Q4_K_XL at the same size (0.0647 vs 0.0812, self-reported).

Sources: https://atomic.chat/blog/guides/exl3-vs-gguf , https://arxiv.org/abs/2605.26339 ,
https://github.com/ikawrakow/ik_llama.cpp/discussions/8 , https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks ,
https://huggingface.co/dymoo/Qwen4-35B-A3B-Sensitivity , https://huggingface.co/ngquocvinh/Qwen4-35B-A3B-GGUF

## Measurements (2026-12-13, branch exp-quant-quality)

**GPTQ q5g64 on layers 0-7, 24x512 KLD** (paired vs q5g64): code 0.01688 vs 0.01689 (z -0.0), wiki 0.0398 vs
0.0417 (-4.6%, z -1.5). Calibration-set error GPTQ/RTN 0.09-0.31 gate/up, 0.39-0.68 down.

**Held-out proxy** (ref/ref_screen.py): rel = sum_e tr(dW Ht dW^T) / sum_e tr(W Ht W^T) with Ht the r^2-weighted
expert-input Hessian of 100K tokens disjoint from both the calibration text and the KLD chunks
(data/proxy_heldout.txt = code.test.raw[250K:400K] + wiki.test.raw[500K:750K] characters). 64 experts per layer.
Error relative to plain q5g64 rounding:

| variant | bpw | gate/up L0 | L3 | L7 | down L0 | L3 | L7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPTQ q5g64 (prior 256) | 5.25 | 0.30 | 0.54 | 0.72 | 0.91 | 0.93 | 1.06 |
| + Hadamard rotation, scale search, prior 2048, damp 0.1 | 5.25 | 0.20 | 0.385 | 0.51 | 0.50 | 0.68 | 0.80 |
| Q5_K + imatrix (llama.cpp) | 5.5 | 0.41 | 0.48 | 0.475 | 0.47 | 0.51 | 0.54 |
| GPTQ in the Q5_K grid (prior 2048, damp 0.1) | 5.5 | | 0.26 | 0.34 | | 0.46 | 0.53 |

- GPTQ overfits the calibration set (L3 gate/up in-sample 0.26 vs held-out 0.54) but keeps a real held-out gain.
- r vs r^2 token weighting: identical. Shrinkage prior 2048 > 256 > 32; 8192+ no better.
- Rotation helps the absmax q5g64 grid (fewer outliers) but not Q5_K (its 6-bit scale + min per 32 already adapt).
- On down, the grid matters more than the rounding: Q5_K's asymmetric 32-wide sub-blocks halve the weight error.
- GPTQ's gain shrinks with depth on gate/up (layer 0's inputs are highly structured).

**GPTQ in llama.cpp's K-quant grids** (ref_gptq.py --fmt kq): each 256-column super-block's d / dmin / 6-bit
scales come from llama.cpp's own quantizer (imatrix = Hessian diagonal) run on the error-updated weights; GPTQ then
chooses the codes. Byte-exact with llama.cpp when the Hessian is the identity. Runs on the existing Q4_K/Q5_K
kernels, no engine change; convert.py --experts-kq packs it.

Tried and dropped: act-order GPTQ with static K-quant scales (fitted on the original weights): L3 gate/up 0.412 vs
0.408e-3 rel for in-order with dynamic scales, down 1.014 vs 1.026e-3: no gain. IQ4_XS (4.25 bpw) is worse than Q4_K
on every layer tried. Up rows have higher relative error than gate rows under every grid (L3 RTN 1.85e-3 vs 1.30e-3).

**Decode speed, plain Q5_K experts** (scoria-run, 1,024 code tokens, 8K ctx): 156.1 / 158.2 tok/s vs q5g64
160.2 / 160.8 (-1.9%); VRAM 23.19 vs 22.39 GiB at 8K.

**Full-depth GPTQ-K, 24x512 KLD** (code / wiki; dense i8g64, PLE q8_0; experts-bf16 floor 0.0122 / 0.0218):
q5g64 0.0169 / 0.0417; UD-Q4_K_XL experts 0.0162 / 0.0358; Q5_K + codechat imatrix 0.0154 / 0.0321;
GPTQ-Q5_K (codechat calibration) 0.0145 / 0.0329, paired vs plain Q5_K -6.1% (z -1.2) / +2.5% (z +0.6);
gate Q5_K + up Q4_K + down Q5_K (GPTQ, 5.17 bpw) 0.0157 / 0.0399; same + Q6_K down (5.52) 0.0149 / 0.0368.
The proxy's large gains shrink to noise in the KLD: experts are only part of it (code: 0.0033 of 0.0154 above the
floor) and GPTQ fits the code-heavy calibration (code expert error -30%, wiki +8%).

**Band sweep** on GPTQ-Q5_K (each band move changes the average expert size by ~0.083 bpw), code / wiki:

| change | 0-9 | 10-19 | 20-29 | 30-39 |
|---|---|---|---|---|
| up Q5_K -> Q4_K | +0.8% / +4.0% | +1.6% / +3.3% | -0.1% / +6.7% | +2.7% / +2.6% |
| down Q5_K -> Q6_K | -9.2% / -4.5% | -5.6% / -6.8% | -2.9% / -4.9% | -0.0% / -3.4% |

Up on all 40 layers costs +21% on wiki vs a band sum of +16.6%: cuts add up worse than linearly. Q6_K down on
layers 0-19 buys ~2.5x per bit what Q4_K up costs. Early layers matter for down here, unlike the dymoo band study
(a different change, Q4_K -> IQ3_S, on a different ruler).

## Sources

- exllamav3 README and docs: https://github.com/turboderp-org/exllamav3 (doc/convert.md, doc/optimize.md)
- QTIP: https://arxiv.org/abs/2406.11235
- MoEQuant: https://arxiv.org/abs/2505.03804
- EAQuant: https://arxiv.org/abs/2506.13329
- AWQ: https://arxiv.org/abs/2306.00978 (not read in full this pass)

### Mixed calibration (2026-12-13)

calibration_mix_v2 = codechat_v1 + datav3 + 297 C4 docs (448K tokens). imatrix-mix-v2 and GPTQ-K (gptq-kq-mix2) on it.
24x512 KLD, code / wiki (base Q5_Kw = codechat imatrix):

| experts | bpw | code | wiki |
|---|---|---|---|
| Q5_Kw | 5.5 | 0.01543 | 0.03208 |
| Q5_Kw2 (mix imatrix) | 5.5 | 0.01541 (-0.1%) | 0.03214 (+0.2%) |
| Q5_Kg (codechat GPTQ) | 5.5 | 0.01448 (-6.1%) | 0.03289 (+2.5%) |
| Q5_Kg2 (mix GPTQ) | 5.5 | 0.01540 (-0.2%) | 0.03160 (-1.5%, z -0.5) |
| gate_up Q5_Kg2, down Q6_Kw2 | ~5.85 | 0.01287 (-16.6%, z -5) | 0.02791 (-13.0%, z -4.1) |

The imatrix barely cares about calibration. GPTQ does: a code-only calibration buys code KLD with wiki KLD, a mixed one
spreads the (small) gain. GPTQ-K on Q5_K is worth at most a few percent; bits in down are worth far more.

### ik_llama.cpp IQK types (held-out proxy, 64 experts, error relative to Q5_K + imatrix)

ref/ik_q.py wraps a CPU build of ik_llama.cpp's libggml (it needs ggml_init for its tables, its exported
dequantize_row_* for K types are unusable, and it segfaults when loaded next to torch, so it runs in a subprocess).

| type | bpw (K=2048 / 512) | L3 gu | L3 down | L7 gu | L7 down |
|---|---|---|---|---|---|
| IQ5_KS | 5.27 / 5.31 | 1.01 | 0.99 | 1.00 | 0.99 |
| IQ5_K | 5.5 | 0.79 | 0.79 | 0.79 | 0.79 |
| IQ6_K | 6.63 | 0.19 | 0.19 | 0.19 | 0.19 |
| IQ4_K | 4.5 | 2.95 | 3.00 | 2.99 | 3.05 |
| IQ4_KS | 4.27 / 4.31 | 4.11 | 4.07 | 4.09 | 4.10 |

IQ5_KS = Q5_K quality at 0.2 bpw less; IQ5_K = 21% less error at the same size (non-linear 5-bit grid, 32-weight
blocks). KLD queued (run-ik.sh).

### Where the experts-bf16 floor comes from (2026-12-13)

Experts bf16, everything else as shipped (dense i8g64, PLE q8_0), then one class at a time in bf16. 24x512:

| class in bf16 | code | wiki | size at i8g64 |
|---|---|---|---|
| none (floor) | 0.01216 | 0.02180 | |
| hc (input_mix down/up, block_inject) | -22.7% (z -3.2) | -13.9% (z -2.4) | 0.36 GiB |
| attn | -10.1% (z -3.5) | +0.3% | 1.55 GiB |
| shexp | -7.6% (z -1.5) | +0.4% | 0.12 GiB |
| gdn | -2.2% | -1.7% | |
| head | -0.4% | -0.5% | 0.49 GiB |
| PLE (q8_0 -> bf16) | -2.8% | +2.2% | host |

hc is the only dense class whose quantization costs real KLD: ~0.003 on both texts, about 18% / 9% of what Q5_K
experts score in total. ref_kld quantizes hc exactly as the pack stores it (down_inject = input_mix_weight_down +
block_inject rows, i8g64 along K; _t is layout only). Follow-up: which hc tensor, and does i8g32 / i8g16 suffice
(run-hc.sh).

### IQK experts on the KLD ruler (2026-12-13)

ik_llama.cpp's quantizer (ref/ik_q.py) with our imatrix (w = codechat_v1, w2 = calibration_mix_v2), dense i8g64,
PLE q8_0. 24x512, paired; bpw = expert average.

| experts | bpw | code | vs UD | wiki | vs UD |
|---|---|---|---|---|---|
| UD-Q4_K_XL (its GGUF experts) | 5.32 | 0.01619 | | 0.03575 | |
| Q5_Kw | 5.5 | 0.01543 | -4.7% (z -1.1) | 0.03208 | -10.3% (z -3.4) |
| IQ5_KSw | 5.28 | 0.01441 | -11.0% (z -3.2) | 0.03472 | -2.9% (z -0.5) |
| IQ5_KSw2 | 5.28 | 0.01507 | -6.9% (z -1.8) | 0.03386 | -5.3% (z -1.6) |
| IQ5_Kw | 5.5 | 0.01430 | -11.7% (z -4.2) | 0.02963 | -17.1% (z -5.8) |
| gate/up IQ5_KSw, down IQ5_Kw | 5.34 | 0.01424 | -12.0% (z -3.0) | 0.03344 | -6.5% (z -1.0) |

IQ5_K is the best 5.5-bpw grid we have measured (Q5_K's size, -7% KLD on both texts). IQ5_KS (one 8-bit scale per
32 + an f32 row scale) is as good as IQ5_K on code but loses on wiki, and it is more sensitive to the imatrix than the
K-quants (the mixed imatrix trades code for wiki). Engine support: FI5K / FI5S (LDS pair table), see FORMAT.md.

Trellis (QTIP-style) in ik_llama.cpp, proxy L7 gate_up, 16 experts, error relative to Q5_K + imatrix: IQ5_KS 0.99,
IQ4_K (4.5 bpw) 2.97, IQ4_KT (4.0 bpw, trellis) 5.5, IQ3_KT (3.0+) 17.5. IQ4_KT is ~0.25 bit better per bit than
the 4x-per-bit rule, but ik has no 5-bit trellis type; at our ~5.3 bpw target it would only matter for a 4-bit up.

### Which hc tensor (2026-12-13; Q5_Kw experts, 24x512, vs all-hc i8g64)

| hc change | code | wiki |
|---|---|---|
| all hc bf16 | -12.1% (z -3.9) | -3.6% (z -0.9) |
| input_mix_weight_up bf16 | -10.2% (z -3.3) | +1.3% (z +0.4) |
| input_mix_weight_down bf16 | -5.1% (z -2.6) | -3.7% (z -1.3) |
| block_inject bf16 | -1.1% | -1.0% |
| all hc i8g32 | -3.6% | -1.0% |
| all hc i8g16 | -4.7% | -1.4% |

The hc up weights' int8 error is only 8e-5 relative MSE, yet worth 10% of the code KLD; finer groups recover it in
proportion to the MSE (i8g16 halves the MSE, recovers ~40%), so it needs 16 bits: f16 holds the bf16 checkpoint
exactly (convert --hc-up f16, +0.16 GiB, engine: Mat scales == nullptr).

### IQ5 decode speed (gfx1100, VRAM 1250 MHz stock)

scoria-run, code1024.ids, 8K ctx, 4 interleaved rounds: q5g64 ~163, Q5_K ~159.5, IQ5_KS gate/up + IQ5_K down 155
tok/s (-3% vs Q5_K). moe2_cold (cold decode MoE kernels, us/layer): Q5_K gate/up 18.9, down 15.7. IQ5 with the
2048-entry pair table: 20.5 / 17.3; with a 64-entry f16 table (one entry per LDS bank): 18.2 / 18.1. The engine now
picks the table per kernel (gate/up: 64-entry, down: pairs) -> 18.2 / 17.3, +2.5% over Q5_K for the MoE.

### Round 2: size-matched recipes vs UD-Q4_K_XL (2026-12-13; w2 = calibration_mix_v2 imatrix)

24x512, paired vs UD-Q4_K_XL's experts (5.32 bpw); dense i8g64 unless noted.

| experts | bpw | code | vs UD | wiki | vs UD |
|---|---|---|---|---|---|
| UD-Q4_K_XL | 5.32 | 0.01619 | | 0.03575 | |
| gate/up IQ5_KSw2, down IQ5_Kw2 | 5.34 | 0.01460 | -9.8% (z -2.4) | 0.03386 | -5.3% (z -0.9) |
| gate IQ5_Kw2, up IQ5_KSw2, down IQ5_Kw2 | 5.42 | 0.01480 | -8.5% (z -2.0) | 0.03062 | -14.4% (z -5.4) |
| gate/up IQ5_K in layers 10-29, else as row 2 | 5.42 | 0.01449 | -10.5% (z -2.4) | 0.03329 | -6.9% (z -1.1) |
| all IQ5_Kw2 | 5.5 | 0.01431 | -11.6% (z -3.2) | 0.03087 | -13.7% (z -5.4) |
| gate IQ5_Kw, up IQ5_KSw, down IQ5_Kw (codechat imatrix) | 5.42 | 0.01475 | -8.9% (z -2.9) | 0.03121 | -12.7% (z -4.0) |
| row 2 + hc bf16 | 5.34 | 0.01303 | -19.5% (z -4.7) | 0.02930 | -18.0% (z -5.3) |

- IQ5_KS on gate is what costs wiki; on up it is free. gate IQ5_K + up IQ5_KS + down IQ5_K matches all-IQ5_K
  at 0.08 bpw less.
- hc in 16 bits (engine: --hc-up f16 --hc-down f16, +0.33 GiB) is worth more than any expert-bit move: the
  size-matched recipe with it beats UD-Q4_K_XL's experts by 18-20% on both texts. (Dense is ours in every row,
  so the expert comparison is like for like; the hc gain is on top.)
- Next: gate IQ5_K + up IQ5_KS + down IQ5_K + hc f16 (5.42 bpw); engine speed of the hc f16 packs.

### Speed and fit of the IQ / hc-f16 packs (2026-12-13, stock VRAM clock, idle GPU)

| pack | decode tok/s (scoria-run, 3 warm rounds) | production profile (q5-stream, 262K, int8 KV) | VRAM | MTP 3 serve |
|---|---|---|---|---|
| g5u5d5 (q5g64, production) | 156.1 | 153.2 | 22.74 GiB | 209 tok/s mean (code 212 / prose 188 / json 227) |
| kq555w (Q5_K) | 153.7 | | | |
| iqks-ks-k (IQ5_KS/IQ5_K) | 153.8 (-1.5%) | | | OOM on first request (kv-cache-g 4096) |
| + mix-v2 imatrix, hc up f16 | 148.0 (-5.2%) | 145.1 | 23.24 GiB | OOM (kv-cache-g 4096, 3072, 2048) |
| + hc up and down f16 | 147.3 (-5.6%) | 138.2 | 23.54 GiB | OOM |

- The IQ expert formats themselves cost ~1.5% decode. 16-bit hc costs ~4% more: it doubles the bytes of tensors
  read every token, the opposite of the experts' trade.
- MTP at 262K context does not fit any IQ pack in 24 GiB today. They are 0.35-0.8 GiB bigger in VRAM, and MTP allocates
  at the first request. A shipping recipe has to give the VRAM back (e.g. stream more experts or a smaller GPU KV
  cache) or keep hc int8 with a finer group.
- moe2_cold: down<2,8> is no faster for IQ5_K down (17.5 vs 17.4 us/layer). It stays on down<1,..>.

### Recipes that fit 24 GiB with MTP (2026-12-13)

Production (q5g64 experts) leaves 214 MiB of VRAM at 262K / int8 KV / 4096-group cache. IQ5_K down (+246 MiB) and 16-bit hc
down (+163 MiB) don't fit next to it. The fitting recipe is all IQ5_KS (+123 MiB) + hc up f16 (+163) + lm_head q6g32 (-111):
22.68 GiB GPU, +184 MiB.

24x512 KLD (w = mix-v2 shrunk toward the layer mean with k = 1024 tokens; w2 = mix-v2):

| experts / extras | code | vs UD | vs q5g64 | wiki | vs UD | vs q5g64 |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 0.01619 | | | 0.03575 | | |
| q5g64 (production) | 0.01689 | +4.4% | | 0.04173 | +16.7% (z +4.2) | |
| IQ5_KSw2 + hcu f16 + head q6g32 | 0.01463 | -9.6% (z -2.6) | -13.4% (z -4.3) | 0.03345 | -6.4% (z -1.5) | -19.8% (z -5.9) |
| IQ5_KSw2 + head q6g32 | 0.01552 | -4.1% | -8.2% | 0.03473 | -2.9% | -16.8% |
| gate/up IQ5_KSw2, down IQ5_Kw2 + hcu f16 + head q6 | 0.01385 | -14.4% (z -2.9) | -18.0% | 0.03145 | -12.1% (z -2.9) | -24.6% |
| gate IQ5_K, up IQ5_KS, down IQ5_K + hcu f16 + head q6 | 0.01411 | -12.8% | -16.5% | 0.03066 | -14.2% (z -4.7) | -26.5% |
| IQ5_KSw (shrunk imatrix) + hcu f16 + head q6 | 0.01412 | -12.7% (z -3.0) | -16.4% | 0.03423 | -4.3% (z -1.4) | -18.0% |

- The fitting recipe beats UD-Q4_K_XL on both texts at 5.28 vs 5.32 bpw experts, and production by 13-20%.
- Imatrix shrinkage: code -3.5% (z -1.0), wiki +2.3% (z +1.1) vs w2. A wash; not adopted.
- Speed (scoria-run decode): 148.5 vs 153.8 tok/s (-3.5%). Under MTP it only loads with the 2048-group cache (112 MiB
  free) and reaches 129-183 tok/s vs ~207: its adaptive draft depth sticks at 1 (drafted == steps in serve-log) and
  some runs stall. VRAM pressure is not the cause: production with a 196 MiB ballast (SCORIA_VRAM_BALLAST_MB) to the same
  112 MiB free still does 205-208.

### Per-layer hc up f16, and the A / B / C packs (2026-12-13)

hc up f16 by layer range (base A = all IQ5_KSw2 + head q6g32, 24x512 KLD, change vs A):

| hc up f16 in | code | wiki |
|---|---|---|
| all layers | -5.7% (z -2.3) | -3.7% (z -1.2) |
| 0-19 | -6.8% (z -2.3) | -0.6% |
| 20-39 | -0.3% | -2.2% (z -2.0) |
| 0-9 | -5.6% (z -1.7) | +2.0% (z +0.5) |
| 30-39 | -0.5% | -0.3% |

Code's gain sits in the early layers, wiki's in the late ones; every partial range loses one of the two.

Speed at stock clocks (q5-stream, 262K, int8 KV; MTP 3; 3 rounds of specbench, n = 512):

| pack | GPU | decode tok/s | MTP tok/s (mean) |
|---|---|---|---|
| production g5u5d5 (q5g64) | 22.50 GiB | 156 | 207.9 |
| A: IQ5_KSw2 + head q6g32 | 22.52 GiB | 155-158 | 202.5 (-2.6%) |
| C: A + hc up f16 in layers 0-9 | 22.56 GiB | ~156 | 203.1 (-2.3%) |
| B: A + hc up f16 everywhere (2048-group cache) | 22.68 GiB | 149 | 199.6 (-4.0%) |

### Release candidate: pack C, qwen4-35b-a3b-iqks3-m2-hcu10-h6-i8g64 (2026-12-13)

After the gateup_m fixes (1 row and 2 waves per block for IQ5 at M >= 3; single-value table for down):

| pack | MTP tok/s (4 rounds) | decode tok/s | engine NLL (code1024) | KLD / top-1 vs Q5_K pack |
|---|---|---|---|---|
| production g5u5d5 | 207.4 (209.8 without one stalled round) | 153 | 1.0685 | 0.0181 / 94.7% |
| A iqks3-m2-h6 | 205.1 | 150-155 | 1.0643 | 0.0156 / 95.6% |
| C iqks3-m2-hcu10-h6 | 206.5 | 154 | 1.0675 | 0.0171 / 95.3% |

Pack C:
- Routed experts (gate, up, down; 40 layers + MTP): IQ5_KS (ik_llama.cpp quantizer via ref/ik_q.py; imatrix =
  imatrix-mix-v2.pt), 5.266 bpw for gate/up, 5.3125 for down; repacked to iq5ks (codes, hbits, hdr, rd), GPU-resident.
- hc input_mix_weight_up: f16 in layers 0-9 (20 tensors, 80 MiB); i8g64 elsewhere, including the final mixer and MTP.
- lm_head: q6g32 (394 MiB). Other dense: i8g64 (attention, GDN, shared experts, hc down/inject as i8g64_t). PLE: q8_0
  in host RAM (mlocked). GPU 22.56 GiB, host 22.06 GiB; file 44.61 GiB.
- Production profile: q5-stream, 262K ctx, int8 KV stream, 4096-group GPU cache, MTP 3 (fits; ~150 MiB VRAM free).
- Converter: convert/convert.py --experts-kq gate=IQ5_KSw,up=IQ5_KSw,down=IQ5_KSw
  --imatrix refout/imatrix-mix-v2.pt --head-enc q6g32 --hc-up f16@0-9 --threads 8 --out <pack>
- 24x512 KLD: code 0.01464 (UD-Q4_K_XL 0.01619: -9.6%, production q5g64 0.01689: -13%), wiki 0.03542 (UD 0.03575:
  -0.9%, production 0.04173: -15%). Top-1 on the ruler: code 96.2%, wiki 92.9% (UD code 95.8%).

### Where IQ5_K beats IQ5_KS, by layer (2026-12-14)

Base: pack C (all IQ5_KSw2, hc up f16 in layers 0-9, head q6g32). IQ5_K costs +6.0 MiB per layer for down, +7.5 for gate.

| IQ5_Kw2 for | VRAM | code | wiki |
|---|---|---|---|
| down, layers 0-9 | +60 MiB | -4.8% (z -1.5) | -3.6% (z -1.1) |
| down, 10-19 | +60 MiB | -4.2% (z -2.3) | -5.9% (z -2.4) |
| down, 20-29 | +60 MiB | -0.6% | -1.3% |
| down, 30-39 | +60 MiB | -0.6% | -1.5% |
| gate, 0-19 | +150 MiB | -5.5% (z -2.3) | -7.5% (z -2.1) |
| gate, 20-39 | +150 MiB | -0.3% | -4.2% (z -2.2) |

Down in layers 0-19 is the best gain per MiB. Next round (kld-e): down IQ5_K in layers 0-19 instead of hc up f16 (pack E,
+40 MiB over C), with it (+120 MiB), and with gate IQ5_K in layers 0-9 too.

### Round E: down IQ5_K in layers 0-19 (2026-12-14)

24x512 KLD, vs pack C (all IQ5_KSw2 + hc up f16 in layers 0-9 + head q6g32):

| recipe | code | vs UD | vs C | wiki | vs UD | vs C |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL | 0.01619 | | +10.5% | 0.03575 | | +0.9% |
| C | 0.01464 | -9.6% | | 0.03542 | -0.9% | |
| E: down IQ5_K 0-19, hc up all i8g64 | 0.01515 | -6.4% | +3.5% | 0.03544 | -0.9% | +0.1% |
| C + down IQ5_K 0-19 | 0.01408 | -13.0% | -3.9% | 0.03244 | -9.3% | -8.4% (z -2.9) |
| E + gate IQ5_K 0-9 | 0.01563 | -3.5% | +6.8% | 0.03209 | -10.2% | -9.4% |

C + down IQ5_K in layers 0-19 beats UD-Q4_K_XL on both texts by 9-13%. It needs 22.68 GiB GPU, which leaves ~80 MiB at
262K / 4096-group cache (too tight). Next: same recipe with the MTP layer's experts in Q4_K (-75 MiB; drafts only).

Speed, 4 rounds of MTP specbench, 262K / int8 KV (stock clocks):
production 208.5, C 206.7, F (A + down IQ5_K 10-19) 205.2, E (4096-group cache) 205.4, E (2048) 206.3 tok/s. Plain
decode: all 154-157. VRAM free at the first request (4096): production 214 MiB, C 176, F 154.

### Release candidate 2: pack G, qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64 (2026-12-14)

- Routed experts, layers 0-39: gate and up IQ5_KS (5.266 bpw); down IQ5_K (5.5 bpw) in layers 0-19, IQ5_KS (5.3125) in
  20-39. ik_llama.cpp quantizer (ref/ik_q.py) with imatrix-mix-v2.pt; repacked to iq5k / iq5ks; GPU-resident.
- MTP layer experts: Q4_K (llama.cpp, no imatrix; they draft only): 432 MiB instead of 507.
- hc input_mix_weight_up f16 in layers 0-9 (80 MiB), i8g64 elsewhere; lm_head q6g32; other dense i8g64 (hc down/inject
  i8g64_t); PLE q8_0 in host RAM. GPU 22.60 GiB, host 22.06 GiB, file 44.66 GiB.
- Production profile fits: q5-stream, 262K, int8 KV, 4096-group cache, MTP 3; 130 MiB VRAM free at the first request
  (prefill chunk 128 tokens).
- Converter: convert/convert.py --experts-kq "gate=IQ5_KSw+Q4_K@mtp,up=IQ5_KSw+Q4_K@mtp,down=IQ5_Kw@0-19+IQ5_KSw@20-39+Q4_K@mtp"
  --imatrix refout/imatrix-mix-v2.pt --head-enc q6g32 --hc-up f16@0-9 --threads 8 --out <pack>
- 24x512 KLD (main model; the MTP layer doesn't enter it): code 0.01408 (UD-Q4_K_XL 0.01619: -13.0%; production q5g64
  0.01689: -16.6%), wiki 0.03244 (UD 0.03575: -9.3%; production 0.04173: -22.3%).
- Engine check (code1024): NLL 1.0690, KLD vs the Q5_K pack 0.0171, top-1 95.5% (production 1.0685 / 0.0181 / 94.7%).
- Speed: plain decode 152-156 (production 153); MTP specbench 4 rounds 203.0 vs 210.8; 24 prompts (tools/specbench.py
  --prompts tools/specprompts.txt, 2 rounds) 192.5 vs 195.2 (-1.4%). Per-step time equals production's (10.0-10.2
  ms); acceptance on 3 prompts is content noise (0.638 G vs 0.540 production over 24 prompts).

## Goal status (2026-12-14)

- **Quality: met.** Pack G vs UD-Q4_K_XL: code -13.0%, wiki -9.3% (24x512, paired), at 5.28-5.39 bpw experts vs 5.32.
- **Speed: about the same as production.** The ~231 tok/s in the brief came from an earlier measurement under conditions not
  recorded here; today, at the stock 1250 MHz VRAM clock (the user's chosen baseline), production does ~208 tok/s MTP /
  ~155 plain. Where 231 came from: refout/serve-log.jsonl on 2026-12-12 has production MTP at 216-225 tok/s hourly means
  (single requests up to 271) on real requests; MTP speed depends on how predictable the text is, so the figure is
  workload-dependent. On the same benchmark, pack G and production take the same time per step. Pack G: same per-step time; -1.4% on 24 prompts (within run noise).
- **GPTQ prototype (q5g64g, layers 0-7):** done (see Measurements): code -0.0%, wiki -4.6% (z -1.5). Full-depth GPTQ in
  the Q5_K grid: -6.1% code (z -1.2), +2.5% wiki: noise-level; the IQ5 grids beat it. Outputs deleted on 2026-12-13 at
  the user's request (rebuildable from refout/hess-*).
- **Leads:** r vs r^2 weighting: identical. Hadamard rotation: helps the absmax q5g64 grid, not K/IQ grids. Balanced
  calibration: mixed calibration (codechat + datav3 + C4) and per-expert imatrix shrinkage: noise-level. Bit
  allocation: done by measured band/layer sweeps (Q5_K/Q6_K bands, IQ5_K vs IQ5_KS by layer, hc up by layer) rather
  than an automatic allocator; the sweeps show early-layer down and hc are where bits pay.
- **Other families:** IQK (ik_llama.cpp IQ5_KS/IQ5_K) won and is in the engine; IQ4/trellis (IQ4_KT, IQ3_KT), IQ4_XS
  lose on the held-out proxy at these sizes (see the IQK section); published EXL3/QTIP/AQLM numbers are in the
  "Other quant families" section.
- **Open:** switching production to pack G (user's decision; needs the build-exp engine).

### Decode regression found at the merge, and fixed (2026-12-14)

Merging into main showed the research build 5.3% slower in plain decode on the int8 `g5u5d5` pack (scoria-run,
code1024, 8K: 164.5 -> 155.8 tok/s), so every same-build "pack G = production" speed comparison above ran on the
slow build. Bisected to the f16 hc commits (f751b7d -5.4 tok/s, 4dc92ba -1.6): a runtime `St/Su == nullptr` branch
in the hc mix loops. Fixed (6521693) by making the weight layout a template parameter, with host launchers that pick
the instance. Now, interleaved runs: `g5u5d5` 162.9 vs pre-merge main 164.5 (-1%, layout effects of the IQ5 kernels);
pack G plain decode 159.1. MTP (24 prompts, `--profile iq5`): pack G 208.9 tok/s, `g5u5d5` 208.5-209.8, pre-merge
main 206.1-209.9. One pack G round fell into a sustained 16 ms/step state after its first request (143 tok/s) and
recovered in the next round; the same pack-independent slow states were seen on all packs before (system-side).

### Other quant families on the ruler: HQQ, MXFP4, NVFP4 (2026-12-14)

Expert format only (everything else i8g64 / PLE q8_0), 24x512, KLD / top-1 vs BF16. HQQ = asymmetric b-bit per
group with fp16 scale + zero, zero refined by HQQ's half-quadratic solve (ref_kld `hqq<b>g<G>`); MXFP4 = E2M1 with a
power-of-two scale per 32 (OCP spec, RTN); NVFP4 = E2M1, E4M3 scale per 16, fp32 per matrix (RTN).

| experts | bpw | code KLD | code top-1 | wiki KLD | wiki top-1 |
|---|---:|---:|---:|---:|---:|
| IQ5_KS + imatrix (w2) | 5.27 | **0.01507** | 96.05% | **0.03386** | 92.97% |
| UD-Q4_K_XL experts | 5.32 | 0.01619 | 95.83% | 0.03575 | 92.86% |
| HQQ 5-bit g128 | 5.25 | 0.01779 | 95.44% | 0.03881 | 92.35% |
| HQQ 5-bit g64 | 5.5 | 0.01578 | 95.75% | 0.03707 | 92.40% |
| NVFP4 | 4.5 | 0.02986 | 94.41% | 0.07471 | 89.74% |
| MXFP4 | 4.25 | 0.04115 | 93.68% | 0.10365 | 87.70% |
| pack G (full recipe, for reference) | 5.31 | 0.01408 | 96.24% | 0.03244 | 93.07% |

HQQ at the same size is 18% / 15% worse than IQ5_KS and worse than UD-Q4_K_XL; with 0.25 bpw more it still trails
IQ5_KS. The FP4 formats are 2-3x worse on code and 2-3x on wiki (and gfx1100 has no FP4 hardware). Nothing measured
beats the IQ5 grids at this size; EXL3/QTIP-style trellis was only covered by ik's IQ4_KT/IQ3_KT proxy (no 5-bit
trellis exists).

### Production switch, 5060M offload and prefill chunk size (2026-12-14)

Switching production to pack G first crash-looped: the 5060M prefill stage converted only q4g32/q5g64 experts.
It now dequantizes iq5ks/iq5k on the host before the NVFP4 conversion (and converts f16 hc up to FP8). Pack G's
5.6K-token prefill: 2.45 s with the offload vs 2.93 s without, but 1.39 s for g5u5d5: with the 4096-group KV cache
pack G leaves 130 MiB, so prefill chunks shrink to 128 tokens. `--profile iq5` therefore uses a 2048-group (8K-token)
GPU cache: 512-token chunks, 224 MiB free, 1.40 s. Production runs pack G with `--profile iq5` and the offload.

## Agent (Pi) tool-call regression report, 2026-12-14

After production moved to pack G, one Pi session failed badly: a 19K-token think, an invented path
(`/home/singh/...`, first appearing inside the think), then `Bash`/`Write`/`Read` tool names (Pi's are
lowercase) and one `<tool_call>=Bash>` block with `<function` lost. Production was rolled back to g5u5d5.

Checks (harnesses in refout/toolt and refout/pitest; Pi runs in bwrap with only the test dir writable):
- 5060M offload IQ5 -> NVFP4 dequant: bit-exact vs scoria_pack's decoder (not the cause).
- Single-request bench (21K repo context, 4 Pi tools, temp 1.0, 6000-token cap), runaways = hit the cap:
  old 3/36; pack G 8/36; pack G no-MTP 4/12; pack G 16K GPU cache 2/12; pack G + i8g64 head 4/24.
  One-sided Fisher old vs pack G p = 0.09 (0.05 pooling all pack G setups). Valid tool calls equal (25 vs 26/36).
- Pi sessions (6 multi-turn tasks, 2 passes each): bad tool names 0 and leaked markup 0 on every pack;
  thinks > 20K chars: old 2, pack G 3, pack G + i8 head 1. The old pack produced the longest think (40K chars).
- lm_head: q6g32 has 3.7x the row error of i8g64 (median 2.3% vs 0.6%; `</think>` row at the 99th pct),
  but swapping in the i8g64 head did not change the runaway rate and leaves 100 MiB VRAM (128-token prefill chunks).
Conclusion: long drifting thinks are a model trait on both packs; pack G may do it somewhat more on single
requests (not significant), not in multi-turn Pi sessions. Not MTP, not the KV cache size, not the head.
Fix shipped for both packs (844a575): serve.py maps case-variant tool names onto the request's tools and
recovers `<tool_call>=NAME>` markup. Production stays on g5u5d5 until a pack G re-trial.

### Code review fixes (2026-12-14, branch review-fixes-2026-12-14)

Fixes for scoria/code-review-2026-12-14.md. Two of them change reference numbers:
- `ref_kld` `q6g32` (the `lm_head` of `--profile iq5`) went through a research fake-quant (scale m/-32, q in
  [-32, 31]) rather than the packer's format (max|x|/31, [-31, 31]). It now round-trips through the packer. On a test
  matrix: relative MSE was 4.5e-4 with the research path, against 4.8e-4 for the real format. Earlier lm_head-q6g32
  ref KLDs were slightly optimistic; the engine numbers (packs) were always the real format.
- `ref_kld` HQQ: constant or zero groups gave a scale of 0 in fp16, so NaN. Those groups are now stored exactly, and
  the final fp16 zero is scored too. HQQ rows above may move slightly.
Speed check (scoria-run, code1024, 8K, 5 interleaved rounds): pack G 163.8 tok/s (review) vs 162.5 (main),
g5u5d5 level. Logit dumps are bit-identical to main. A strided `iq5_fill` loop cost 1.4% decode on IQ5 packs and
was reverted (gateup_m now needs at least 2 waves per block). Prefill cap is still 1024 at the production profile.
Pre-existing, not fixed: `test_moe` hits a GPU memory access fault on main as well.
