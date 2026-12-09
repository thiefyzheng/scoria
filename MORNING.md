# Morning report: overnight 2026-12-09

## Summary

- **Speed.** scoria decodes Qwen4-35B-A3B on the 7900 XTX at **169 tok/s** at short context. At **128K** it runs
  **155 tok/s**, and at **256K** (int8 KV) **149 tok/s**. The llama.cpp Vulkan baseline is 94 tok/s, and it cannot
  hold 128K in VRAM. Last night's first assembly ran at 73 tok/s.
- **Correctness.** Every speed step was checked against the fake-quant reference forward: KLD 0.00000, 100% top-1,
  max |dlogit| ≤ 0.003.
- **Quant quality.** The KLD studies say q5 experts at group 64 are the sweet spot, and the up projection is the
  sensitive half. The VRAM budget per context length is in DESIGN.md.
- **MTP in the MALL works.** The proof of concept is measured and summarized below.

## Speed

All figures are teacher-forced decode over 1024 real tokens (wiki or code), one token per step, which is the same
cost as generation. The GPU is warmed up first: the first run after the GPU idles is 5–25% slow from clock ramp-up,
so compare builds only A/B within one window.

| context | KV cache | tok/s | VRAM used |
|---|---|---:|---:|
| 8K | fp16 | 169 (wiki), 169 (code) | — |
| 128K, at position 126K | fp16 | 155.6 | 22.00 GiB |
| 128K, at position 126K | int8 | 155.4 | 20.83 GiB |
| 256K, at position 255K | int8 | 148.9 | 22.23 GiB |

Long-context positions use `--seek N`, which fills the caches with random values. That is timing only; there is no
prefill yet (see the gaps below).

The night's progression at short context, each step A/B-checked and exact against the reference:

| step | tok/s |
|---|---:|
| unfused first assembly | 73 |
| HIP graph (2 graphs for the GDN conv ping-pong) | 89 |
| i8k GEMV, all loads of a wave in flight | 99 |
| concatenated projections (qkv\|z, q\|k\|v\|idx, shared gate\|up): one launch each | 100 |
| **fused MoE block**, 9 launches → 3 | 135 |
| hc: residual combine folded into the next mix, accumulator memsets removed | 147 |
| GDN: a\|b in the qkvz launch, norm+gate fused into the core kernel | 150 |
| MoE down: LDS bank conflicts removed (cold 21.5 → 13 µs) | 156 |
| MoE gate/up: 1 row per wave, fp16 dot2 unpack (cold 18 → 15.3 µs) | 165 |
| split-K GEMV for K = 4096 (cold 18.9 → 13.5 µs) | 170 |

### What I learned about where the time goes

- **Graph node overhead is about 2–3 µs.** `bench/graph_overhead.hip` measures it, and removing nodes in the
  engine was worth about 2 µs each. The step is now about 450 nodes.
- **Benchmark cold.** Microbenchmarks that rerun one matrix keep it MALL-hot and overstate bandwidth by up to 2×.
  `bench/moe_cold.cpp` and `bench/dense_cold.cpp` walk all layers.
- **Profiling.** `SCORIA_PROFILE=1` gives per-kernel GPU time. It runs without the graph, but each layer is gated
  behind a host-released spin kernel so there are no launch gaps; each row carries about 5 µs of event cost. HIP
  cannot time events captured inside a graph.
- **Distance from the roofline.** A step moves about 2.9 GB, so 900 GB/s would allow about 310 tok/s; 170 tok/s is
  55% of that. The rest is about 1 ms of node overhead plus ramp/tail inefficiency in about 450 small kernels.
  Kernel-by-kernel tuning is showing diminishing returns. The two big levers are the persistent megakernel and
  MTP drafting with a batched verify.

## Quality (KLD vs BF16, our own harness, CPU)

- **Dense int8 (i8g64) is effectively free.** It costs 0.0155 against a sensitivity floor of about 0.006–0.013
  (multiplicative-noise control).
- **Experts, at 1536 positions:**

  | experts | bpw | KLD |
  |---|---:|---:|
  | q4g32 | 4.5 | 0.077 |
  | gate/up q4, down q5g64 | 4.75 | 0.069 |
  | gate q4, up/down q5g64 | 5.0 | 0.058 |
  | q5g64 | 5.25 | 0.044 |
  | q5g32 | 5.5 | 0.045 |

  Up matters more than down, which llama.cpp round 2 confirms independently. Imatrix-weighted scale search did not
  help q4 (bits are the lever, not rounding).
- **Head:** q6g32 costs +0.001, nearly free, and saves about 110 MB against int8. q4 costs +0.016, too much.
- **llama.cpp round 2** (13 GGUF mixes, vs Q8_0) is done; the table is in DESIGN.md. Each 10-layer band contributes
  equally, so there is no hot band of layers.
- **Recipe proposal for 128K:** int8 KV (+~0.003), gate q4g32 + up/down q5g64 (5.0 bpw, measured VRAM headroom 3.1
  GiB at 128K int8 KV), and a q6 head. Estimated KLD is about 0.06 vs BF16 with dense int8 on top. That needs the
  packed q5g64 format and kernels (not built yet).

## Added after 06:00: the q5 expert pack (the 128K quality recipe)

- **New format and pack.** The `q5g64` expert format is implemented end to end: codec bit-exact with the KLD
  harness, converter options `--expert-gate/--expert-up/--expert-down`, and fused kernels. The pack
  `~/qwen4/packs/qwen4-35b-a3b-g4u5d5-i8g64.scoria` (gate q4g32, up/down q5g64, 5.0 bpw experts; 43.6 GiB,
  converted in 319 s) is **exact against its fake-quant reference** (KLD 0.00000).
- **KV precision is chosen by VRAM.** fp16 is used if it fits next to the weights, otherwise int8.

| pack | context | KV | VRAM | tok/s |
|---|---|---|---:|---:|
| q4 (4.5 bpw experts) | 8K | fp16 | — | 168 |
| q5 mix (5.0 bpw) | 8K | fp16 | 21.44 GiB | 162 |
| q5 mix | 128K, at position 126K | int8 (auto) | 22.70 GiB | 149 |
| q5 mix | 256K | — | does not fit (OOM by ~0.1 GiB) | — |
| q4 | 256K, at position 255K | int8 | 22.23 GiB | 149 |

On the 5-token reference prompt, KLD vs BF16 is 0.0143 for the q5 pack against 0.0200 for the q4 pack. The
whole-pack KLD at 6×512 tokens is running (`~/qwen4/refout/kld-packs-6x512-wiki.log`).

## Expert routing locality (measured on 1024 real tokens, wiki and code)

I dumped the routed ids with the q4 pack and `SCORIA_DUMP_IDS`; the files are `~/qwen4/refout/ids-{wiki,code}.bin`, int32 [T][40][8].

| | wiki | code |
|---|---:|---:|
| experts shared with the previous token (per layer) | 46% | 39% |
| distinct experts per layer, 2 tokens (vs 16) | 12.3 | 12.9 |
| distinct experts per layer, 4 tokens (vs 32) | 19.2 | 20.6 |
| distinct experts per layer, 8 tokens (vs 64) | 29.8 | 32.2 |
| routings that go to the 16 hottest experts of a layer | 54% | 50% |

What this means:
- **A batched step (MTP verify) reads much less expert data than M separate steps.** It reads 23% less at M=2 and 40% less at M=4. Experts are about 60% of decode bytes, so an M=2 step should cost about 1.25× a single step, not 2×. This is the strongest argument for building the batched step next.
- **The MALL cannot hold the previous token's experts.** That would be about 540 MB per token at q4 against 96 MB of MALL, so the 46% overlap is not a free cache hit across tokens. It only pays off inside one batched step.
- **Pinning hot experts in the MALL is not worth it.** 96 MB holds about 1.4 experts per layer, and RDNA3 gives no explicit MALL residency control anyway. Using the MALL for the MTP draft set (the PoC below) remains the better use.

## MTP-in-MALL proof of concept (`bench/mtp_mall_bench.hip`)

- **Method.** Model a draft working set (MTP dense + draft head rows) resident in the 96 MB Infinity Cache while
  the verify pass streams the main weights.
- **Streaming loads.** The verify stream with non-temporal loads reaches 966 GB/s, against 909 GB/s with normal
  loads, and NT loads leave the draft set cached.
- **Results.** The draft step after an NT verify pass is about 19% faster than after a normal (cache-flushing)
  verify pass:

  | draft head rows | working set | draft step gain |
  |---:|---:|---:|
  | 0 (no draft head) | 50.8 MB | 19% |
  | 8K | 68 MB | 20% |
  | 16K | 85 MB | 16% |
  | 24K | 103 MB | 12% |
  | 32K | 120 MB | 4% |

  The benefit holds up to about 85 MB and fades past the 96 MB MALL.
- **What it means.** Keep the MTP layer plus a draft head of ≤ 16K rows (a reduced draft vocabulary) cache-resident,
  and stream everything else with NT loads; the engine already uses NT loads for all streamed weights. The draft
  step itself is launch-bound (15 launches), so it should be one fused kernel or graph.

## Known gaps and caveats

- **No prefill.** Prompts are fed one token per step at decode speed, so 128K tokens takes about 14 minutes. A
  batched prefill (GEMM kernels) is the biggest functional gap.
- **No MTP drafting yet.** The MTP tensors are in the pack but not uploaded or used.
- **Determinism (fixed at about 06:10).** The engine is now bit-deterministic. hc projection partials go through
  64-bit fixed-point atomics, sum-of-squares partials get one slot per block with a fixed-order reduction, and QSA
  top-k compaction uses a block scan instead of atomic slots. Greedy generations are byte-identical across runs and
  across graph/non-graph, at a cost of about 0.6% (168 vs 169 tok/s).
  - The reference prompt has a router near-tie at position 4. Arithmetic differences at the 1e-6 level can pick the
    other expert there, which costs 0.012 KLD at that one position. That is a tie-flip, not a bug.
- **int8 KV costs about 0.003 KLD** (with an fp16 scale per 32 dims). Per-token scales were 0.013 because of outlier
  channels. The default is therefore fp16 KV up to 128K and int8 above; `--kv 8|16` forces either.
- **The runner is ids-only.** There is no tokenizer, chat template, sampling or server in C++ yet. Greedy decoding
  loops on short prompts.
- **Formats:** the pack has q4g32 experts only. q5g64 and q6 exist only as fake-quant in the KLD harness so far.
- **Vision** is not wired up. The plan is CPU first, 5060M later.

## Next steps (my order)

1. **Batched multi-token step (M = 2–8):** small-M GEMM variants of the fused kernels. This is the prerequisite for
   both MTP verify and prefill.
2. **MTP drafting** with the MALL-resident draft set from the proof of concept. This is the largest speed multiplier
   left.
3. **Packed q5g64 / q6 formats** in the converter and kernels, then the 128K recipe above.
4. **Prefill path** for long prompts.
5. **Persistent megakernel**, if graph node overhead still matters after MTP.

## Repo pointers

- **Build:** `cmake -S . -B build -G Ninja && ninja -C build`.
- **Run:** `build/scoria-run PACK --ids-file F --quiet [--ctx N] [--kv 8|16] [--seek N] [--gen N] [--dump F]`.
- **Exactness check:** `tools/compare_logits.py dump.bin ~/qwen4/refout/paris-fq.npz`.
- **GPU sharing:** `tools/gpu_window.sh CMD` pauses the (setsid-detached) KLD driver for exclusive GPU use. It no
  longer deadlocks on the driver's zombie child.
- **Debug knobs:** `SCORIA_NO_GRAPH`, `SCORIA_PROFILE`, `SCORIA_SKIP` (subtraction timing; unreliable because garbage
  values change the cost of other kernels), `SCORIA_MOE_OLD`, `SCORIA_DN`, `SCORIA_KV`.
