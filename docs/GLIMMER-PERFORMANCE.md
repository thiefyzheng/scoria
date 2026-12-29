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
