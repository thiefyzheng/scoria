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

## Sources

- exllamav3 README and docs: https://github.com/turboderp-org/exllamav3 (doc/convert.md, doc/optimize.md)
- QTIP: https://arxiv.org/abs/2406.11235
- MoEQuant: https://arxiv.org/abs/2505.03804
- EAQuant: https://arxiv.org/abs/2506.13329
- AWQ: https://arxiv.org/abs/2306.00978 (not read in full this pass)
