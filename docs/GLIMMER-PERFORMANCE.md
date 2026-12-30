# Glimmer 1.5 tuning results

Local gfx1100, 24 GiB, Muse Glimmer 1.5 30B UD-Q4_K_XL with the Q4_K_M
DFlash draft. The baseline was the installed CUDA-enabled scoria-run.
The candidate used a separate HIP-only build. Both ran Glimmer on AMD.
The serving build retains CUDA support for the vision backend.

| Prompt / generation | Metric | Baseline | Candidate |
|---|---|---:|---:|
| 512 / 256 | Prompt tokens/s | 1199.8 | 1215.8 |
| 512 / 256 | Generated tokens/s | 98.7 | 99.8 |
| 512 / 256 | Draft ms/step | 7.29 | 6.73 |
| 512 / 256 | Verify ms/step | 41.64 | 41.63 |
| 8192 / 128 | Prompt tokens/s | 743.3 | 749.2 |
| 8192 / 128 | Generated tokens/s | 62.6 | 63.5 |
| 8192 / 128 | Draft ms/step | 9.16 | 8.58 |
| 8192 / 128 | Verify ms/step | 54.70 | 54.36 |

512-token results are three-pair medians with alternating run order.
Generation ranges were 98.6–98.8 and 99.7–99.9 tokens/s. The long test
used one pair. All generated IDs matched within each pair. Reported VRAM
was 16.44 GiB throughout with a 9216-token context allocation. These
numbers exclude loading and HTTP overhead. The CLI counts the first token
from prefill in DFlash throughput. The operating context limit of 524288
was not benchmarked.

Before adding the draft selector, a 64-token smoke run measured 41.4
tokens/s target-only and 110.1 aggregate across four slots on both builds.
Slot mode does not print output IDs. The main remaining cost is verification.
Profile its matrix multiplications and attention separately before further
changes. Split-K changes reduction order and can change close decisions.

## Repeat the comparison

Use an idle GPU. Set MODEL and DRAFT to the GGUF paths, BASE and CAND to
the two executables, and IDS to a comma-separated prompt token file.
The test used WikiText tokens followed by the chat-templated request
“Write a Python function that merges two sorted lists. Explain its complexity.”
Use the same file for each pair.

```bash
python3 bench/glimmer_ab.py --baseline "$BASE" --candidate "$CAND" \
  --pack "$MODEL" --dflash "$DRAFT" --ids-file "$IDS" --ctx 9216 \
  --prefill 256 --gen 256 --runs 3 --json results.json
```

Omit --dflash for target-only tests. For four slots use --agents 4 with
a short prompt and a smaller context per slot. Each process reloads the
model. Check the parity field as well as throughput. For the attention
microbenchmark, follow the compile command in bench/glimmer_attention.hip.
Its single-row comparison uses unsplit attention as the reference, while
production single-row decode already used split-K before this change.

## Verification kernel follow-up

The gfx1100 small-batch Q4_K kernel now gathers two nibbles per pair with
AMD byte permutation. Final partial tiles supply valid operands for every
WMMA lane and mask only the writes. With the previous code a 139-column
matrix produced a NaN in row 11, column 128 when testing 15 rows.
The GPU regression now compares 2, 7, 15 and 16 rows against the generic
kernel on a strided, partial tile.

Using the same CUDA-enabled build configuration before and after the change,
three alternating CLI pairs with 512 prompt and 256 generated tokens gave
the following medians. All three pairs matched on every output token.

| Metric | Before | After |
|---|---:|---:|
| Verify ms per step | 41.60 | 37.04 |
| Draft ms per step | 6.73 | 6.13 |
| Generated tokens/s | 99.9 | 111.8 |
| Mean committed tokens per step | 4.81 | 4.81 |
| VRAM GiB | 16.44 | 16.44 |

## Server comparison

The server test uses 128 generated tokens, a different timing convention,
and each server's own speculative policy. Read the CLI results above as a
separate test. The two forks are HIP builds of rdna-boosts at 26da749df and
Avalon at 8de3d527f. Both requested full GPU offload, flash attention, one
slot, a 256-token microbatch and up to 15 draft tokens. Scoria used its
256-token prefill default. Fixed 16 means one anchor plus up to 15 drafts.

All engines received identical pre-tokenized integer arrays. Avalon failed
to load Inkling2 natively, so its runs used the runtime override
`tokenizer.ggml.pre=str:gpt-4o`. No GGUF was modified. Do not infer raw
text tokenization compatibility from these measurements.

Each series uses a 9216-token context, greedy sampling, one warmup, and
three uncached requests per prompt size. The harness checks the processed
prompt length and excludes cache hits. Decode speed counts the 127 tokens
after the first token from prefill. Wall time includes local HTTP for the
forks and pipes for Scoria. It excludes loading and the Scoria prefix reset.
Prompts differ in the length of WikiText preceding the same coding request.
This measures one workload. Different output sequences affect speculative
acceptance, and the engines may use different numbers of drafts.

To reproduce from the Scoria root, use a free GPU, set MODEL and DRAFT
as above and point WIKI at wiki.test.raw. Use a Python environment with
the tokenizer dependencies. Use fresh output directories for each experiment.

```bash
python3 bench/glimmer_prompts.py "$MODEL" "$WIKI" /tmp/glimmer-input
python3 bench/glimmer_engines.py --model "$MODEL" --draft "$DRAFT" \
  --ids /tmp/glimmer-input/glim{512,8192}.ids --out /tmp/glimmer-servers \
  --engine rdna=../engines/rdna-boosts/build/bin/llama-server \
  --engine avalon=../engines/avalon/build/bin/llama-server --avalon-pre gpt-4o \
  --engine scoria=build/scoria-serve
SCORIA_GLIMMER_VERIFY=16 python3 bench/glimmer_engines.py \
  --model "$MODEL" --draft "$DRAFT" --ids /tmp/glimmer-input/glim{512,8192}.ids \
  --out /tmp/glimmer-fixed --engine scoria=build/scoria-serve --mode draft
```

### Medians from the [42 measured requests](glimmer-engines.csv)

| Prompt | Engine | Prefill tok/s | Decode tok/s | Wall seconds |
|---:|---|---:|---:|---:|
| 512 | avalon-draft | 860.3 | 81.6 | 2.154 |
| 512 | avalon-plain | 1048.0 | 42.5 | 3.475 |
| 512 | rdna-draft | 1056.5 | 78.2 | 2.111 |
| 512 | rdna-plain | 1063.9 | 46.8 | 3.196 |
| 512 | scoria-draft | 1250.9 | 86.2 | 1.884 |
| 512 | scoria-fixed16 | 1252.8 | 87.3 | 1.864 |
| 512 | scoria-plain | 1251.8 | 41.3 | 3.481 |
| 8192 | avalon-draft | 884.4 | 71.0 | 11.054 |
| 8192 | avalon-plain | 1039.8 | 42.0 | 10.921 |
| 8192 | rdna-draft | 1086.9 | 65.1 | 9.491 |
| 8192 | rdna-plain | 1097.2 | 46.2 | 10.224 |
| 8192 | scoria-draft | 743.9 | 77.3 | 12.657 |
| 8192 | scoria-fixed16 | 744.0 | 68.4 | 12.866 |
| 8192 | scoria-plain | 744.1 | 38.9 | 14.278 |

Scoria's three modes agreed on every generated ID at each length. Other
engines diverged. Avalon's short DFlash runs produced two unique sequences.
The CSV hashes cover decimal output IDs joined by commas without a newline.

Keep adaptive verification for mixed workloads. Fixed 16 was marginally
faster at 512 but slower at 8192. RDNA had the lowest total time at 8192
despite Scoria's faster speculative generation. Long-prompt processing
is the clearest next optimization target for this workload.

## 8K prefill follow-up

Added opt-in HIP event profiling (`SCORIA_GLIMMER_PROFILE=1`), a 16:1 GQA
FP16 WMMA Flash Attention prefill kernel (`gqa_attn_pf_wmma<2, true>`,
dispatching for `M > 16`), and Q4_K prefill GEMM optimizations
(all-256-thread dequantization with `v_perm_b32` and `(M_tile, N_tile)`
grid swizzling for L2/MALL weight reuse). Decode and DFlash verification
paths (`M <= 16`) remain unchanged. The prior baseline binaries are
preserved in `build/pre-8k-prefill-tune/`.

### Profiling breakdown (8192 prompt tokens, GPU ms)

| Stage | Baseline (`C=256`) | + WMMA Attn (`C=256`) | + Q4_K GEMM (`C=256`) | Candidate (`C=512`) |
|---|---:|---:|---:|---:|
| `attn_swa` | 2722.8 | 418.5 | 419.6 | 367.0 |
| `attn_global` | 2051.2 | 303.9 | 305.7 | 269.4 |
| GEMMs (`qkvg`, `o_post`, `ffn_gu`, `ffn_down_post`) | 5983.8 | 5712.8 | 5433.0 | 5232.2 |
| **TOTAL_GPU** | **10960.7** | **6634.5** | **6346.9** | **6060.7** |

### CLI A/B medians (3 alternating pairs, `C=256`, 100% exact parity)

| Suite | Metric | Baseline | Candidate | Ratio |
|---|---|---:|---:|---:|
| 8K + DFlash (`gen=128`) | Prefill tok/s | 750.6 | 1310.4 | 1.7458× |
| 8K + DFlash (`gen=128`) | Decode tok/s (AL) | 69.3 (3.97) | 69.4 (3.97) | 1.0014× |
| 8K plain (`gen=128`) | Prefill tok/s | 749.4 | 1309.7 | 1.7477× |
| 8K plain (`gen=128`) | Decode tok/s | 39.0 | 39.0 | 1.0000× |
| 512 + DFlash (`gen=256`) | Prefill tok/s | 1213.6 | 1350.4 | 1.1127× |
| 512 + DFlash (`gen=256`) | Decode tok/s (AL) | 111.7 (4.81) | 111.8 (4.81) | 1.0009× |

All 9 pairs matched bit-for-bit on generated token IDs. VRAM remained
16.44 GiB (with DFlash) and 14.55 GiB (plain) at `ctx=9216`.

### `--prefill` chunk sweep (8K / 512 with DFlash, `gen=128`)

| Chunk `C` | Baseline 512 tok/s | Candidate 512 tok/s | Baseline 8K tok/s | Candidate 8K tok/s | VRAM GiB |
|---:|---:|---:|---:|---:|---:|
| 128 | 1132.7 | 1235.8 | 721.9 | 1194.6 | 16.38 |
| 256 | 1208.4 | 1350.0 | 750.4 | 1309.1 | 16.44 |
| 512 | 1254.2 | 1399.9 | 767.2 | 1361.8 | 16.55 |

`prefill_chunk=256` remains the default to preserve VRAM headroom at
`ctx=524288`.

### Server comparison medians (`glimmer_engines.py`, `gen=128`, 3 runs)

| Prompt | Engine | Prefill tok/s | Decode tok/s | Wall seconds | Drafts / Acc |
|---:|---|---:|---:|---:|---:|
| 512 | scoria-draft (before) | 1250.9 | 86.2 | 1.884 | 224 / 89 |
| 512 | scoria-draft (after) | 1414.8 | 86.3 | 1.834 | 224 / 89 |
| 512 | scoria-plain (after) | 1418.7 | 41.5 | 3.421 | — |
| 8192 | rdna-draft | 1086.9 | 65.1 | 9.491 | 499 / 91 |
| 8192 | scoria-draft (before) | 743.9 | 77.3 | 12.657 | 231 / 94 |
| 8192 | scoria-draft (after) | 1302.1 | 77.3 | 7.937 | 231 / 94 |
| 8192 | scoria-plain (after) | 1304.5 | 39.0 | 9.535 | — |

All 12 candidate server runs matched the baseline SHA-256 token hashes
(`58405fa3e3bf5005` at 512, `5fe907bd03100d6a` at 8192).

### Regression checks

- `test_glimmer`: Q4_K decode/prefill bit-exact, top-16 exact, and prefill
  WMMA attention matches `gqa_attn_gated` across global causal and SWA
  ring-wrap cases (`max_abs_err=1.104e-4`).
- `test_glimmer_gpu_rewind`: passed on candidate `scoria-serve`.

### Latest `rdna-boosts` comparison (`v20-96585a55b-r689`, commit `236bc7c`)

Built with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release`.
On this host's ROCm 7.2.53211, `-DGGML_HIP_NO_VMM=OFF` aborted with
`HipVMM Failure: invalid argument` (`hipMemSetAccess` in
`ggml_cuda_pool_vmm::alloc`), so the benchmark ran with the legacy workspace
pool (`ggml_cuda_pool_leg`, equivalent to `-DGGML_HIP_NO_VMM=ON`). Same
`glimmer_engines.py` harness, prompts, `ctx=9216`, `gen=128`, `-ub 256`;
`--spec-type draft-dflash` auto-dispatches to `draft-dflash2` in `r689`.

| Prompt | Engine | Runs | Prefill tok/s | Decode tok/s | Wall seconds | Drafts / Acc |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `scoria-draft` | 3 | **1414.8** | 86.3 | 1.834 | 224 / 89 |
| 512 | `scoria-plain` | 3 | **1418.7** | 41.5 | 3.421 | — |
| 512 | `rdna-r689` (draft) | 3 | 840.5 | **112.7** | **1.737** | 138 / 92 |
| 512 | `rdna-r689` (plain) | 3 | 855.6 | **48.5** | 3.221 | — |
| 512 | `rdna-r689` `KQUANT_I8=0` (draft) | 1 | 957.8 | 109.8 | 1.693 | 138 / 92 |
| 512 | `rdna-r689` `KQUANT_I8=0` (plain) | 1 | 987.6 | 48.3 | 3.148 | — |
| 512 | `rdna-r536` (draft) | 3 | 1056.5 | 78.2 | 2.111 | 430 / 96 |
| 8192 | `scoria-draft` | 3 | **1302.1** | 77.3 | **7.937** | 231 / 94 |
| 8192 | `scoria-plain` | 3 | **1304.5** | 39.0 | 9.535 | — |
| 8192 | `rdna-r689` (draft) | 3 | 811.7 | **89.9** | 11.553 | 153 / 85 |
| 8192 | `rdna-r689` (plain) | 3 | 818.9 | **47.7** | 12.671 | — |
| 8192 | `rdna-r689` `KQUANT_I8=0` (draft) | 1 | 986.8 | 88.2 | 9.765 | 153 / 85 |
| 8192 | `rdna-r689` `KQUANT_I8=0` (plain) | 1 | 995.2 | 47.6 | 10.914 | — |
| 8192 | `rdna-r536` (draft) | 3 | 1086.9 | 65.1 | 9.491 | 499 / 91 |

`r689` hashes differed between plain (`8b9fe672e633b0e3` / `0b01b389127f4728`)
and draft (`0a26cf83906c82ae` / `3e37d6f80611ad48`). Disabling
`GGML_CUDA_MMB_KQUANT_I8=0` recovered `r689`'s prefill regression on gfx1100
(+14–22% prefill over default `r689`) while keeping ~88–110 tok/s decode.
Trade-off: Scoria leads prefill by **+32–68%** and 8K wall time by
**1.8–3.6 s** (with 100% deterministic greedy parity across modes), while
`rdna-r689` leads plain decode (~17–22%), DFlash-2 decode (~16–31% via fewer
wasted drafts), and 512-token wall time (~0.10–0.14 s).

## DFlash-2 grouped verification and greedy trees

RX 7900 XTX, UD-Q4_K_XL target, Q4_K_M draft, INT8 global KV and FP16
sliding windows. Each cell below represents one scoria-run invocation with
the same input IDs and 128 greedy output tokens. Context allocation was
16,384 for the first two prompts and 1,048,576 for the last. All 384 final
token IDs matched the original ca94115 binary on these prompts.

| Prompt | Original tok/s | Grouped attention tok/s | Grouped + tree tok/s | Verify ms before → after | Tokens per step before → after |
|---:|---:|---:|---:|---:|---:|
| 512 | 88.1 | 90.7 | 105.4 | 36.57 → 35.61 | 3.74 → 4.38 |
| 8192 | 67.0 | 88.8 | 97.5 | 51.71 → 37.16 | 3.97 → 4.38 |
| 32768 | 36.0 | 70.1 | 83.6 | 85.62 → 39.81 | 3.34 → 3.97 |

Run with the target GGUF in MODEL, the draft GGUF in DRAFT and the prompt
file directory in IDS. The server uses adaptive widths by default, so these
CLI timings may differ from HTTP results.

```sh
for n in 512 8192 32768; do
    ctx=16384
    if [ "$n" = 32768 ]; then ctx=1048576; fi
    build/scoria-run "$MODEL" --ids-file "$IDS/glim$n.ids" --gen 128 \
        --ctx "$ctx" --kv 8 --dflash "$DRAFT"
done
```

With at least 512 keys including the anchor, greedy verification can use
multiple branches. Each row attends to the shared prefix and its own path.
After the target chooses a path, Scoria compacts its KV entries and captured
hidden states before draft injection. Sampling retains linear proposals.
Set SCORIA_GLIMMER_LINEAR=1 to force linear proposals with grouped attention.

SCORIA_GLIMMER_PROFILE=verify reports layer timings on exit. Profiling adds
synchronization and excludes the output head. In an 8K grouped linear run,
FFN gate/up and down together took 62% of measured layer time. Global and
sliding-window attention together took 10%.

## Small-batch Q4_K and draft attention

Same hardware, GGUFs, greedy CLI and context allocations as above. Each
number comes from one 128-token generation. All 384 generated IDs matched
the grouped verification and tree baseline. Different FP32 reduction order
and FP16 attention inputs can affect close decisions on other prompts.

| Prompt | Tree baseline tok/s | Split-K GEMM tok/s | With grouped draft attention tok/s | Final draft ms/step | Final verify ms/step |
|---|---:|---:|---:|---:|---:|
| 512 | 105.4 | 117.6 | 118.5 | 5.57 | 31.62 |
| 8192 | 97.5 | 106.7 | 110.0 | 6.35 | 33.69 |
| 32768 | 83.6 | 90.6 | 93.5 | 6.28 | 36.45 |

The small-batch path packs the input once into 16-column tiles. Eight
waves share each group of 16 output columns and sum partial products in
FP32. The 19,968 × 6,656 FFN down projection benefited most in isolation.
The wide 6,656 × 39,936 gate/up matrix retains its earlier kernel.

The drafter groups four query positions with four heads per KV head. It
keeps a separate sliding-window start for each position and includes all
16 draft keys. Partial results reuse idle FFN scratch. Run build/test_glimmer
to check the split reduction, partial tiles and ring wrap against references.

## Greedy tree width in scoria-serve

The server previously started with eight nodes and expanded to 16 only
after observing several rounds with high acceptance. For greedy requests
with at least 512 keys including the anchor, the server now uses the full
16-node tree when there is room. Both widths use the same matrix tile.
Low acceptance can still trigger direct decode. Sampling, linear proposals
and explicit SCORIA_GLIMMER_VERIFY overrides retain their previous policy.
The greedy scoria-run CLI already used the full tree.

The mixed benchmark uses four prompts each for code, reasoning, prose and
sequence continuation. Eight prompts were used for tuning and eight for
validation. Each server generated 128 tokens per prompt in order, with
INT8 global KV and a 16,384-token context. Prompt lengths ranged from 673
to 1,073 tokens. Throughput divides total tokens by total worker decode
time, excluding prefill. Each configuration ran once. All 2,048 generated
IDs agreed between server builds.

| Prompts | Before tok/s | Full tree tok/s | Rounds before → after | Tokens per round before → after |
|---|---:|---:|---:|---:|
| Tuning | 134.88 | 155.92 | 208 → 174 | 4.88 → 5.84 |
| Held out | 119.47 | 135.95 | 236 → 200 | 4.31 → 5.08 |
| Combined | 126.71 | 145.25 | 444 → 374 | 4.58 → 5.43 |

Replaying draft scores with both logits and selector terms multiplied by
0.6 increased the number of rounds on the tuning set from 174 to 183.
A depth-dependent factor of 1.2 × depth^−0.2 looked promising in replay,
but a full-model check tied the original 200 rounds on the validation set.
The default scoring function is unchanged.

Run from the repository root with the pre-change server binary in OLD_SERVER.
The script writes per-request metrics and token IDs to stdout and grouped
summaries to stderr. Leave SCORIA_GLIMMER_VERIFY and SCORIA_GLIMMER_LINEAR
unset to compare defaults.

```sh
python3 bench/glimmer_tree.py --model "$MODEL" --draft "$DRAFT" \
    --server "$OLD_SERVER" > /tmp/glimmer-before.jsonl
python3 bench/glimmer_tree.py --model "$MODEL" --draft "$DRAFT" \
    --baseline /tmp/glimmer-before.jsonl > /tmp/glimmer-after.jsonl
```

The original three prompt files were also sent in order to each native
worker with 1,048,576 context, INT8 global KV and normal prefix reuse.
The following results are worker decode timings, one run per cell.

| Prompt | Old worker tok/s | New worker tok/s | Rounds before → after |
|---|---:|---:|---:|
| 512 | 108.21 | 118.33 | 33 → 29 |
| 8192 | 95.74 | 109.68 | 35 → 29 |
| 32768 | 91.58 | 95.87 | 35 → 31 |

All 384 output IDs agreed between workers. Compared with the independent
cold CLI runs above, both workers matched 128, 109 and 54 token positions
respectively. The inputs share prefixes and the worker retains state between
requests. The source of the CLI differences was not isolated.

## HIP graphs for DFlash-2

The default captures the grouped draft layers and draft LM head, plus the
target transformer layers for full 16-row verification with hidden-state
capture. CPU token selection, embeddings, target head and KV compaction
remain outside the graphs. A device buffer supplies the current position
and branch paths on each replay. Verification recaptures when the attention
split count, capture layers or output buffer changes. Partial verification
windows and verification profiling use direct launches.

Set SCORIA_GLIMMER_GRAPH before starting the process. Use `off` for direct
launches, `draft` or `verify` to capture one stage, and `both` for the
default. For example, compare the same server prompts with both settings.

```sh
SCORIA_GLIMMER_GRAPH=off python3 bench/glimmer_tree.py \
    --model "$MODEL" --draft "$DRAFT" > /tmp/direct.jsonl
SCORIA_GLIMMER_GRAPH=both python3 bench/glimmer_tree.py \
    --model "$MODEL" --draft "$DRAFT" --baseline /tmp/direct.jsonl > /tmp/graphs.jsonl
```

On the RX 7900 XTX, a local timing harness alternated the four modes in one
loaded model. It restarted generation at the same prompt boundary with the
same first token for every trial. Each cell is median decode tok/s over three
128-token runs with INT8 global KV and 1,048,576 context allocated. These
are warm decode measurements. They exclude loading and prompt processing.
All 36 outputs matched the corresponding pre-graph CLI token sequences.

| Prompt | Direct | Draft only | Verify only | Both | Gain over direct |
|---|---:|---:|---:|---:|---:|
| 512 | 118.96 | 119.31 | 121.00 | 121.42 | 2.1% |
| 8192 | 112.21 | 112.61 | 114.65 | 114.91 | 2.4% |
| 32768 | 94.81 | 95.30 | 96.79 | 97.09 | 2.4% |

The production worker completed the 16-prompt mixed suite at 147.10 tok/s
versus the previous build's 145.25 tok/s. Both took 374 rounds and emitted
the same 2,048 tokens. This is a single pass per build, including graph
creation and changes in split count during generation.
