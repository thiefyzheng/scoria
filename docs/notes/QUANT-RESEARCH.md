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

## Sources

- exllamav3 README and docs: https://github.com/turboderp-org/exllamav3 (doc/convert.md, doc/optimize.md)
- QTIP: https://arxiv.org/abs/2406.11235
- MoEQuant: https://arxiv.org/abs/2505.03804
- EAQuant: https://arxiv.org/abs/2506.13329
- AWQ: https://arxiv.org/abs/2306.00978 (not read in full this pass)
