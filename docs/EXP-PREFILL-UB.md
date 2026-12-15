# Experiment: large prefill batches (`exp-prefill-ub`)

Goal: raise prefill throughput on the RX 7900 XTX (gfx1100, PCIe 4.0 x4) toward Avalon's numbers (llama.cpp fork,
`-ub 32768`, FP16-decode MoE kernels, experts streamed at long context; 6.2K / 6.0K / 5.8K tok/s at 19K / 131K / 250K
on a 7900 XT). All changes are bit-identical to the previous prefill path (same logits, same decoded tokens).

## Results

All numbers measured on this machine at stock clocks (VRAM 1250 MHz), baseline = `dev` (5822e67, same as main's
engine b2e5054) built and run the same way. Code corpus prompts (`refout/calib-code.txt`, tokenized).

### scoria-run, pack G (`iqks3-dk20-hcu10-h6-mq4-i8g64`), `--profile iq5` (262K ctx, int8 KV streamed), no MTP

| Prompt | before tok/s | after tok/s | gain |
|---:|---:|---:|---:|
| 512 | 3,264 | 3,354 | +3% |
| 2,048 | 4,504 | 5,327 | +18% |
| 8,192 | 4,603 | 5,769 | +25% |
| 16,384 | 4,251 | 5,685 | +34% |
| 32,768 | 3,955 | 5,451 | +38% |
| 61,440 | 3,514 | 5,232 | +49% |
| 131,072 | 2,712 | 4,602 | +70% |
| 250,000 | 1,945 | 3,786 | +95% |

Plain decode after a 2K prefill: 153.2 / 153.0 tok/s before, 150.8 tok/s after (one run each; see the decode rows of
the 262K table below, which show no regression beyond run-to-run noise).

### scoria-run, g5u5d5 pack, `--ctx 40000` (fp16 KV in VRAM), no MTP

| Prompt | before | after |
|---:|---:|---:|
| 512 | 2,361 | 2,366 |
| 2,048 | 4,034 | 4,198 |
| 8,192 | 4,820 | 5,123 |
| 32,768 | 4,763 | 5,376 |

### 262K config (production): pack G, `--profile iq5 --ctx 262144`, MTP 3 + qwen4-mtp draft vocab, 5060M offload

scoria-serve driven directly over its line protocol with the unit's flags and env (`SCORIA_5060M_LAYERS=10`,
`SCORIA_5060M_MAX_CTX=32768`; no prefix cache, no vision), greedy, 128 generated tokens per request, one request per
fill level (each prompt starts at a different corpus offset, so nothing is reused). Decode tok/s includes the first
MTP draft after the prefill (and so, after a borrowing prefill, the 66 ms copy-back of the MTP experts).

Prefill tok/s and MTP decode tok/s (128 tokens after the prompt, which includes the one-time copy-back of the MTP
experts, ~60 ms, after a borrowing prefill):

| prompt | prefill before | prefill after | gain | MTP decode before | MTP decode after |
|---:|---:|---:|---:|---:|---:|
| 512 | 2,929 | 2,909 | — | 189.1 | 185.1 |
| 8,192 | 4,242 | 4,245 | — | 233.4 | 240.6 |
| 32,768 | **829** | **4,255** | 5.1x | 195.8 | 172.4 |
| 65,536 | **425** | **4,215** | 9.9x | 184.5 | 168.8 |
| 131,072 | **332** | **3,758** | 11.3x | 166.8 | 153.3 |
| 250,000 | **288** | **3,126** | 10.9x | 159.0 | 141.6 |

A 250K-token prompt: 14.4 min before, 80 s after.

The decode columns over 128 tokens are dominated by the copy-back and by run-to-run noise. Over 512 tokens after the
prompt (same config), MTP decode is the same on both builds: 32K prompt 184.9 before / 183.9 tok/s after (the
difference is the one-time copy-back), 8K 246.1 / 256.9, 512 219.1 / 216.1. Plain decode (no MTP) after a 2K
prefill: 153.1-153.7 tok/s on both builds.

Without the 5060M offload (`SCORIA_5060M_LAYERS` unset), the new XTX-only prefill is faster than the offload path:
8K 4,758 tok/s, 32K 4,479 tok/s (offload: 4,245 / 4,255).

Determinism: every gate (last-token logits at 96 / 5,003 / 8,192 in 1,000-token calls / 20,011 tokens on pack G
`--profile iq5`, 5,003 on g5u5d5, 5,003 and 20,011 with the MTP experts borrowed, 48 decoded tokens after 5K and 20K
prompts) is bit-identical to the baseline, and the decoded tokens after a borrowing prefill match the baseline at
32K-250K. Prompts that take the 5060M two-stage path (cold prompts up to `SCORIA_5060M_MAX_CTX`) are not reproducible
run to run even on the baseline (two runs of the same binary diverge at token 31 / 60 of the 512 / 8K answers): that
path's nondeterminism is pre-existing and not from this change.

## What changed

1. **Macro batches (task A).** `prefill_chunk` now takes up to U tokens per call (auto from free VRAM, S * 2^k up to
   8192; `SCORIA_PF_UB` caps it) and runs layer-major: everything except the routed experts runs on sub-chunks of
   S = 1024 (512 / 256 when VRAM is short) tokens with the old S-sized work buffers, and the routed experts run once
   per layer over all U tokens. Per-token state that lives across a layer's sub-chunks is U-wide: the residual streams
   (32 KB/token f32), blk, inject, the fp16 MoE input, routing, eh, and moe_y in 4 column slices: ~61 KB/token
   (U = 8192: 500 MiB; with the S = 1024 buffers 661 MiB). GDN / QSA / PLE state is carried between sub-chunks
   exactly as between calls, so the result is bit-identical. Where the time goes at U = 8192 (pack G, 8K prompt,
   ms per 1024 tokens): MoE gate/up 18.8 (was 45.3 at C = 1024), MoE down 13.1 (was 22.1), GDN in 29, GDN core
   27, QSA attention 19, hc mixes 30, the rest 30 (GDN core = conv + chunk prep + state).
2. **BM = 128 grouped MoE kernels (task B).** The existing prefill MoE path already decodes the experts to fp16
   (with the scale applied) and runs f16 WMMA with f32 accumulation; there was no int8 path to replace. What the
   larger batch made worthwhile is Avalon-style 128-token tiles: `moe_gateup_pf128` (128 tokens x 64 rows each of gate
   and up, BK = 64, 8 accumulators per wave, `#pragma unroll 1` on the K sub-steps to stay at 256 VGPRs without
   spills) and `moe_down_pf128` (128 x 128, BK = 64). Used from 2048 tokens per call. `test_moe_pf` checks them bit for
   bit against the BM = 64 kernels. E = 256, M = 8192: IQ5_KS/K gate/up 6205 -> 3898 us (44 -> 70 TFLOPS), down
   2791 -> 2162 us (49 -> 64); g5u5d5 gate/up 79 TFLOPS, down 76. At M = 1024 the BM = 128 kernels are not faster
   (28 vs 28 TF gate/up, slower down), hence the threshold.
3. **Streaming KV through VRAM.** With KV streaming (`--profile iq5`), `prep_all` wrote every K/V byte through the
   PCIe mapping (1.15 ms per 1024 tokens per QSA layer). It now writes the sub-chunk's rows into the KV staging buffer
   and one SDMA copy per sub-chunk takes them to the host store (0.10 + 0.18 ms). Rows [0, pos0) are staged once per
   call instead of once per chunk, and on a second stream for the next QSA layer while the three GDN layers in between
   compute. `prep_ik` replaces the serial indexer-key loop (one block over all tokens) with one block per group.
4. **Borrowing the MTP experts' VRAM (task C).** With MTP loaded, the production config leaves 224 MiB free: the
   old code ran 512-token chunks with no KV staging, so long prompts read every selected K/V row over PCIe per query
   (32K: 832 tok/s, 64K: 426 tok/s). The MTP layer's routed experts (432 MiB of q4k, contiguous in the upload arena)
   are never read by the prefill (the MTP prefill only fills its KV cache). Prompts of at least 4096 tokens
   (`SCORIA_PF_BORROW_MIN`) now place a second U-wide set (U = 2048) and the 272 MiB KV staging buffer in that region;
   the experts are copied back from a pinned host copy (made once at startup) before the next MTP draft (only the
   bytes the borrowed set covers, ~60 ms, stream-ordered). The pinned copy costs that much host RAM for the server's
   lifetime. `SCORIA_PF_BORROW=0` disables it.
5. scoria-serve allocates the prefill buffers at startup (not in the first request); calls of the 5060M two-stage
   pipeline (cold prompts up to `SCORIA_5060M_MAX_CTX`) stay at S tokens (`prefill_max(prompt_len, from)`).

## Long context: KV streaming vs expert streaming (task C design)

Avalon keeps the KV cache in VRAM and streams experts through a ring borrowed from its expert cache. For scoria the
numbers point the other way:

- Expert sweep per call: 20.4 GB of routed experts (pack G) / 6.5 GB/s = 3.1 s. Even at U = 32K that is 96 us per
  token, more than half of the whole current per-token cost (~175 us at 250K), and it needs a ring of free VRAM that
  scoria does not have (all experts are resident; that is what makes decode fast).
- KV per call: 10 QSA layers x 1088 B per position: 2.7 GB at 250K (0.42 s), 1.4 GB at 128K, once per call. At
  U = 8192 that is 51 us per token at the very end of a 250K prompt, 26 us on average over it, and the copy now
  overlaps the GDN layers. KV in VRAM (2.7 GB at 256K int8) does not fit next to the experts.

So KV streaming stays; what mattered was (a) staging the K/V once per large call instead of per 1024-token chunk,
(b) not writing K/V byte-wise over the mapping, and (c) making room for the staging buffer in the production config
(borrowing the MTP experts). Expert streaming would only pay with experts not resident anyway (an expert cache).

## What did not work / was not done

- First BM = 128 gate/up kernel (BN = 32 per matrix, BK = 128, 52 KB LDS): 2x slower than BM = 64 (VGPR spills and
  one block per CU). The kept kernel uses BK = 64 / BN = 64 and no unrolled K sub-step loop.
- moe_y column slices (ks = 1 / 2 / 4 / 8) make no measurable difference up to 4; ks = 8 is 3% slower on down.
- U = 16384 does not fit next to the KV staging buffer on pack G; from the microbenchmarks the MoE per-token cost
  drops only ~5% more from 8192 to 16384.
- Not done: the 5060M pipeline still runs S-sized calls (its stage takes at most PMAX tokens per chunk), so cold
  prompts up to 32K in the production config get the KV-via-VRAM and staging wins but not the large MoE batch.

## Next steps

- Production: compare the 5060M offload with XTX-only prefill now that the XTX side is faster (see the table: for
  prompts up to 32K the offload path is used).
- Overlap the MTP-expert copy-back with the first verify step (start it on the copy stream after the last MTP
  prefill chunk) to take the 66 ms off the first decode step after a long prompt.
- The non-MoE half now dominates: GDN in (qkvz GEMM, 53 TFLOPS in place vs 72 in isolation), hc mixes (30 ms per
  1024 tokens), GDN core, QSA attention (36 TFLOPS).
- More borrowable VRAM during prefill: the MTP draft head and shared expert (~100 MiB) would allow U = 4096 in the
  production config.
