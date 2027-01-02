# NemoChonk Nano 95B on the RX 7900 XTX

## Local comparison

Linux, ROCm 7.2, Radeon RX 7900 XTX (24 GiB), Core Ultra 7 255H, 64 GiB
system RAM. The same two UD-Q4_K_XL GGUF shards supply Q8_0 dense matrices
and MXFP4 experts. The context limit was 2,048. The input was BOS followed
by "The capital of France is" (IDs 1, 2599, 9056, 1398, 10188, 1460).
Each run generated 48 greedy tokens without a drafter. Decode throughput
counts 47 steps after the first token. Pass two repeats the input without
prefix reuse in the same process, allowing expert reuse.

| Engine and settings | First pass tok/s | Repeat tok/s |
| --- | ---: | ---: |
| Scoria 06b9aeb, 16 GiB LRU | 6.61 | 8.13 |
| Scoria HIP mixers, grouped experts, transfer overlap, 16 GiB LRU | 13.47 | 21.94 |
| Scoria hybrid v1 (global SoA LRU 16 GiB, 14T AVX2 CPU, 5060M=0) | 16.49 | 32.27 |
| Scoria hybrid v1 (global SoA LRU 16 GiB, 14T AVX2 CPU, 5060M=4L) | 18.32 | 41.48 |
| Scoria hybrid v2 (`fdot2` + `v_perm_b32` + async DMA, 5060M=0) | 34.52 | 55.49 |
| Scoria hybrid v2 (`fdot2` + `v_perm_b32` + async DMA, 5060M=4L) | 38.57 | 61.44 |
| RDNA llama.cpp 236bc7c, HIP default fit | 8.93 | 9.15 |
| RDNA llama.cpp 236bc7c, HIP --moe-cache-fit | 13.85 | 48.96 |
| RDNA llama.cpp 236bc7c, Vulkan RADV | 17.90 | 21.96 |
| Pyroclast 0.7.1 (26b56d0), AVX2, guess 0, draft off | 60.60 | 55.50 |

These are single short runs. Scoria's GPU cache starts empty and has room
for 5,140 pairs. The first pass hit 82.4% of decode lookups and transferred
156.7 MiB per decode step. The repeat hit 100%. The OS file cache matters
too. With model pages displaced after another engine ran, the grouped
implementation measured only 5.46 tok/s on its first pass. Do not use the
repeat to predict throughput on unrelated prompts. Startup, prompt processing
and first-token latency are excluded. The six-token input is too short to
measure sustained prefill.

Both HIP llama.cpp runs, Pyroclast and Scoria produced identical token IDs. Vulkan
diverged at generated token 11, so later expert selections can differ.
The llama.cpp measurements used the local rdna-boosts-latest checkout,
one slot, a 1,536 MiB fit margin and no prompt cache. Its HIP build has a
local VMM override. The Vulkan device index depends on the system.

Pyroclast started with 4,887 resident experts, a 4 GiB VRAM reserve and
44.6 GiB of pinned expert RAM. It took 71.5 seconds to become ready on
this run. Its first pass reported 79.5 nonresident experts and 7.29 ms
of CPU work per token. On the repeat these fell to 50.8 and 5.61 ms.
The process caused substantial memory pressure during loading. These
measurements compare whole engines and do not isolate any one optimization.

Three later Scoria runs with warm model files, a fresh expert cache and
four 5060M layers measured 37.01–38.59 tok/s on pass one and 60.98–61.78
on pass two. The first run after switching workloads measured 19.51 and
63.21 tok/s. Competitor results above are historical.

## Reproduce

From the Scoria root, set `model` to the first shard and use paths to local
executables. The llama-server tests use a temporary loopback HTTP server
on port 18096. Set `--port` to change it. Extra server flags must come last.

```bash
python3 bench/nano_compare.py "$model" --scoria build/scoria-serve --llama "$hip_server"
python3 bench/nano_compare.py "$model" --pyroclast "$pyroclast"
python3 bench/nano_compare.py "$model" --llama "$hip_server" --extra --moe-cache-fit
python3 bench/nano_compare.py "$model" --llama "$vk_server" --extra --device Vulkan2
```

## Where the remaining transfer cost comes from

Scoria uses an LRU over whole up/down pairs. It batches adjacent resident
experts and queues the next miss on a separate stream. Each miss still
costs 3.1875 MiB. The ten selected outputs return together to the CPU.
The one-slot and ten-slot tests cover both synchronous eviction and the
smallest cache that permits overlap.

[Krater's expert tier](https://github.com/syntstar/krater/blob/105803397292b65faa9b7009f50f4d400f2e7598/src/models/mistral5/experts.hpp)
runs missing experts in a CPU pool, signals through mapped memory and
schedules placement changes behind compute. Its
[published benchmark](https://github.com/syntstar/krater/blob/105803397292b65faa9b7009f50f4d400f2e7598/docs/krater/benchmarks.md)
uses Windows, a different model pack and speculative decoding. It was
excluded from the local GGUF table.

[Pyroclast's engine](https://github.com/AlienTekOrigin/Pyroclast/blob/26b56d09318ab3937dcf25f951b3503c19a00c16/src/engine.rs)
routes on the GPU and sends only missing work to a CPU service thread
during decode. It tracks expert demand and limits swaps. Its prefill
scheduler can divide misses between CPU computation and transfers.
A useful next experiment for Scoria is to time the CPU cost of one
nonresident pair against its transfer cost on this machine, including the
effect of multiple concurrent misses.

## Hybrid CPU-miss + RTX 5060M vault integration

The merged hybrid engine keeps Codex's HIP mixer kernels (`src/kernels/nano.h`:
`conv`, `delta`, `gate_norm`, `attention`) and `test_nano` / `nano_cache.py` /
`nano_compare.py` interfaces, and adds:

- Full GPU-resident dense backbone (`SoA Q8_0` + `F32`) and GPU argmax.
- Global shared Tier-1 SoA `uint4` MXFP4 LRU cache (`5,140` slots at `16 GiB`,
  up to 2 promotions/layer while filling and 1 once full with a 2-miss admission
  filter for caches >= 64 slots).
- Shortcut-MoE overlap dispatching router and latent projections before
  attention/GDN and shared FFN.
- Arrow Lake-P AVX2 `vpshufb` Tier-3 CPU miss execution (`src/nano_cpu.cpp`,
  14 threads default) running concurrently with GPU cache hits.
- Optional 4-layer static MXFP4 vault on RTX 5060M (`src/nano_5060m.cpp`,
  `SCORIA_NANO_5060M=0..4`, CUDA Graph + dual-registered zero-copy staging).

All 48 greedy output IDs in `bench/nano_compare.py` matched across both passes
for v1 and v2 on both `5060M=0` and `5060M=4`.

### Hybrid v2 mainline XTX-only upgrades

Three GPU + PCIe upgrades in `src/nano.cpp` lifted XTX-only performance
substantially while keeping `1.45 s` startup and exact 48-token greedy parity:

- Packed `h2_t` LDS + `ld_nt_u4` + `__builtin_amdgcn_fdot2` in `k_q8_gemv`.
- Exact FP16 E2M1 decode via `__builtin_amdgcn_perm` (`v_perm_b32`) + `fdot2`
  in `k_moe_up_cached` / `k_moe_down_cached`, with zero-atomic per-hit output
  and fused `k_reduce_and_rms_norm_768`.
- Dedicated background DMA stream (`st_dma`) with a 4-slot pinned staging ring
  and worker thread for asynchronous cache promotions (`cap >= 64`; up to 4
  promotions/layer while filling, 1 once full; deterministic sync fallback for
  small caches `< 64` slots).

In `bench/nano_cache.py` (`5060M=0`), v2 measured `27.09` / `28.31 tok/s` at
`0 MiB` cache and **`34.35` / `56.11 tok/s`** at `16384 MiB` (`73.4%` / `96.5%`
hits, `146.7` / `31.2 MiB/step`). In `bench/nano_compare.py`, v2 measured
**`34.52` / `55.49 tok/s`** (`5060M=0`, `72.3%` / `96.2%` hits) and
**`38.57` / `61.44 tok/s`** (`5060M=4`, `82.5%` / `98.7%` hits). For the
46-token C++20 coding prompt and research notes, see
[NANO-PERFORMANCE-RESEARCH.md](notes/NANO-PERFORMANCE-RESEARCH.md).

## Chat continuation and sampled decoding

The server keeps the state for the tokens consumed in the previous request.
The last emitted token is still part of the next prefill. When a client omits
reasoning or edits an assistant response, Nano can also resume at the previous
prompt boundary. The checkpoint copies convolution and recurrent state on
the GPU. Attention keys and values before that boundary stay in place.
A mismatching prompt prefix, cancellation or error forces a fresh prefill.
When the checkpoint covers the whole prompt, the server also saves the raw
output logits (1 MiB of VRAM). An identical retry restores state and samples
from those logits with the new request's settings. It reports zero prefilled
tokens. A checkpoint at a shared interior boundary only supports continuation.
The server retains one conversation per process. Set `SCORIA_NANO_REUSE=0`
before launch to disable reuse.

Run the following from the repository root, with `model` set to the first
UD-Q4_K_XL GGUF shard. The comparison checks generated IDs and the engine's
reported reuse counts for continuations, edits, shorter prompts and exact
retries with greedy, top-k and unrestricted sampling.

```bash
SCORIA_NANO_5060M=0 python3 bench/nano_reuse.py "$model"
SCORIA_NANO_5060M=4 python3 bench/nano_reuse.py "$model"
```

For positive temperatures and top-k from 1 through 64, the engine copies
64 sorted logit and token-ID pairs (512 bytes) from the GPU. Larger and
unrestricted selections still use all 262,144 logits (1 MiB). Ties in the
GPU selection favor lower token IDs. Greedy generation keeps the existing
GPU argmax. The preview chat template accepts low, high and max effort.
Requests for off or none use low and may still produce reasoning.

Local single-run prefill times on the 7900 XTX with a 16 GiB expert cache
and UD-Q4_K_XL weights, measured by `bench/nano_reuse.py`:

| Request | XTX replay | XTX reuse | XTX + 4 RTX layers replay | XTX + 4 RTX layers reuse |
| --- | ---: | ---: | ---: | ---: |
| 56 tokens, 53 consumed previously | 1,023 ms | 81 ms | 934 ms | 73 ms |
| 58 tokens, 56 restored from checkpoint | 905 ms | 42 ms | 920 ms | 40 ms |

All 88 generated IDs matched replay for each configuration. This measures
time to process the prompt. Decode speed still depends on expert locality
and host file-cache residency.

### Concurrent chat requests

When a Nano request reaches the front of the queue, the HTTP server waits up
to 5 ms to group up to eight requests. If all prompts have at least 16
shared initial tokens, Nano saves recurrent state at their common boundary.
At least one token remains for each request to compute its own logits.
The worker checks the exact token sequence before every restore. Replies
are decoded in arrival order with independent sampling settings and streams.
This shares prefill work only. It does not interleave decoding.

Run `python3 bench/nano_batch.py "$model"` with the server dependencies
installed. The benchmark starts a private API and compares four sequential
requests with four concurrent requests. It checks generated answers and
reports the sum of prefill times, excluding queueing and decode.

## Long context and speculation

Nano uses its learned four-head indexer past 2,048 tokens. For each of
eight attention layers, the engine normalizes and stores 128-dimensional
index keys alongside the 256-dimensional K and V vectors. The GPU ranks all
past positions and the current position by a weighted sum of rectified dot
products. It chooses the top 2,048, breaking ties by lower position, and
computes attention on those positions in chronological order.

The server accepts `--ctx 262144` (256K) or `--ctx 524288` (512K).
The limit includes output tokens. FP32 KV and index keys reserve 5 or
10 GiB respectively before the expert cache is sized. On a 24 GiB XTX the
test runs left about 12.7 and 7.7 GiB for experts. Larger contexts can reduce
expert hit rates. Prefill processes up to 64 tokens per tile. Processing a full 512K prompt can still take hours.
Use the smallest capacity that fits the conversation.

Both sizes were allocated with the UD-Q4_K_XL weights. A 2,052-token
prompt exercised the sparse transition. The full-length synthetic GPU tests
check selection against CPU sorting and gather the final 2,048 positions at
both capacities. End-to-end prompt quality at 256K and 512K is unverified.

### Decode performance

Select **Prompt lookup** in the Nano model dialog or add `--nano-lookup`
to `scoria serve` for repeated text and code. Plain decode remains the
default. It groups the six GDN input projections and three attention
projections into one GPU dispatch per layer. Q8 and MXFP4 kernels use
byte permutations and padded shared memory for the decode dot products.

The table reports generated tokens per second, excluding the token from
prompt processing. Each mode starts a new process and runs the same four
cases in order with prefix reuse disabled. The France prompt runs twice
with 48 outputs, followed by a repeated phrase with 96 outputs and a
128-token Python review prompt with 128 outputs. Hardware was a 7900 XTX,
four RTX 5060M layers and 14 CPU threads, 4096 context, UD-Q4_K_XL. These
are single runs. Rates vary with cache residency and system load.

| Mode | France first | France repeat | Repeated phrase | Code |
| --- | ---: | ---: | ---: | ---: |
| Previous plain | 37.00 | 54.10 | 53.05 | 50.13 |
| Plain | 41.37 | 63.21 | 58.99 | 55.47 |
| Previous lookup | 37.08 | 51.78 | 64.19 | 50.27 |
| Lookup | 42.00 | 61.33 | 177.14 | 56.89 |
| Previous DFlash2 | 29.81 | 48.81 | 48.18 | 37.25 |
| DFlash2 with lookup | 32.15 | 61.94 | 180.81 | 53.66 |

Both new speculative modes accepted 86/86 guesses on the repeated phrase.
Those guesses came from lookup. The short France prompt had no lookup
matches. On the code case lookup accepted 5/7 guesses and the hybrid
accepted 6/19. The earlier DFlash2 code continuation differed, so its
timing compares different token streams. CPU and cached GPU experts use
different precision and close token decisions can change across runs.
In a second run both speculative modes first diverged from plain decoding
at code token 124. With XTX expert caching disabled all three modes matched
on all 128 code tokens. The separate 32-token greedy and seeded tests matched
all 320 IDs per speculative mode, including partial rejections.

```bash
python3 bench/nano_decode.py "$model" --dflash /path/to/Nano-DFlash2
SCORIA_NANO_CACHE_MIB=0 python3 bench/nano_decode.py "$model" --code-only --dflash /path/to/Nano-DFlash2
python3 bench/nano_lookup.py "$model" --tokens 32
python3 bench/nano_lookup.py "$model" --tokens 32 --dflash /path/to/Nano-DFlash2
build/test_nano
```

Lookup searches the last 8192 tokens for a suffix up to 64 tokens long.
Matches of at least 8, 12, 16 or 24 tokens permit 1, 3, 7 or 15 guesses
respectively. The target evaluates the current token and guesses together,
sampling in order through the first mismatch or the bonus distribution.
The engine retains the corresponding convolution and GDN state and overwrites
rejected KV and index rows on subsequent steps. A failed lookup pauses
proposals for eight decode steps. Greedy and top-k 1–64 sampling are
supported. Other sampling settings use standard decoding.

`SCORIA_NANO_VERIFY_ROWS` caps the block at 2, 4, 8 or 16 rows, including
the current token. The default is 16. Wider blocks reserve one recurrent
snapshot per speculative token (about 30 MiB per snapshot on this model).
The engine reduces the width when memory is tight. Cache tracing, small
synchronous caches, unmapped host memory and FP16 RTX staging use pairs.

### Preloading frequently used experts

By default the expert cache starts empty. If a server can start before
the first request arrives, calibrate on representative public text. The
example uses one source file for calibration and another for measurement.

```bash
SCORIA_NANO_PROFILE=1 python3 bench/nano_code.py "$model" --layers 4 --length 256 --tokens 32 \
  --source src/nano_cpu.cpp 2>build/nano-routes.log
python3 bench/nano_profile.py build/nano-routes.log --limit 2500 >build/nano-hot2500.txt
SCORIA_NANO_PRELOAD=build/nano-hot2500.txt python3 bench/nano_code.py "$model" --layers 4
SCORIA_NANO_PRELOAD=build/nano-hot2500.txt bin/scoria serve "$model" --ctx 8192
```

With profiling enabled, the engine emits aggregate route counts to stderr
on clean shutdown. The ranking tool accepts multiple logs. Use the same
model and RTX layout for calibration and serving. The profile contains a
`nano-v1` header and ranked integer keys (layer × 512 + expert). The engine
reads weights from the current GGUF, skips RTX layers, and fills at most
half the asynchronous cache before reporting ready by default. Omit the environment
variable to disable preload. Cache tracing in `bench/nano_compare.py`
disables prompt reuse and measures a separate serial prefill path.

On the 7900 XTX plus four RTX layers, 8192 context, 16 GiB cache and a
512-token Python prompt, the following first-pass results include 64
greedy outputs. The XTX hit fraction covers prefill and decode together.
Decode timing excludes the first token. These are individual runs.

| Preloaded pairs | Added startup | Hit rate | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 ms | 72.3% | 143.48 | 50.52 |
| 1024 | 547 ms | 77.0% | 154.61 | 50.25 |
| 2500 | 1357 ms | 80.6% | 177.00 | 53.57 |

Preloading 2500 pairs saved 676 ms of prompt processing. Starting the
process on demand still took longer overall. The 0 and 2500 runs matched
all 64 generated IDs. The 1024 run diverged. Residency changes can alter
rounding because CPU misses and XTX hits use different arithmetic.

### Experimental residency, decode and prefill controls

All switches below are opt-in. The profile is read at startup; its cost is
not included in prompt throughput. Generate a ranking on a separate input:

```bash
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 SCORIA_NANO_THREADS=14
SCORIA_NANO_PROFILE=1 python bench/nano_code.py "$model" --layers 4 \
  --source src/nano_cpu.cpp 2>build/nano-calibration.log
python bench/nano_profile.py build/nano-calibration.log --limit 5140 >build/nano-ranked.txt
python bench/nano_code.py "$model" --layers 4 --trials 3
SCORIA_NANO_PRELOAD=build/nano-ranked.txt SCORIA_NANO_PRELOAD_PCT=80 \
SCORIA_NANO_CACHE_HOT_PCT=45 SCORIA_NANO_PREFILL_ROWS=256 SCORIA_NANO_PF_GROUP4=1 \
  python bench/nano_code.py "$model" --layers 4 --trials 3
```

Each trial starts a fresh process, runs two passes with prefix reuse off and
reports mismatches against the first generation. Cumulative wall time starts
at process launch and includes earlier passes. The OS page cache is not flushed.

Local medians of three trials on the XTX, four 5060M layers, 16 GiB cache,
14 threads, UD-Q4_K_XL. Compared with `9bc6d85`; training input for the
ranking was `src/nano_cpu.cpp` at that revision. Code: 512 prompt tokens,
64 greedy outputs, 8192 context. Short: the six-token France prompt above,
48 outputs, 4096 context. Rates are tok/s excluding the first generated token
from decode. Neither configuration uses speculation.

| Configuration | Short first / repeat decode | Code first / repeat prefill | Code first / repeat decode |
| --- | ---: | ---: | ---: |
| Baseline | 41.78 / 61.21 | 140.97 / 212.28 | 54.47 / 57.76 |
| 80% preload, 45% hot, 256 rows, grouped by four | 45.78 / 55.89 | 192.20 / 209.61 | 50.63 / 55.83 |

Preloading 4,112 pairs took about 2.2 seconds. It saved about 1 second on
the first code prefill, **not** enough to recover startup on demand. Short
outputs matched. Some code repeats diverged at token 29 in both configurations.
Do not treat this as a general decode improvement.

- `SCORIA_NANO_PRELOAD_PCT=1..100` sets the cache fraction to fill. An explicit
  `SCORIA_NANO_PRELOAD_LIMIT` overrides it (expert pairs; 0 means capacity).
  `SCORIA_NANO_CACHE_HOT_PCT=1..100` protects recently reused experts in a
  separate LRU with room reserved for new admissions. `SCORIA_NANO_CACHE_ADAPT=1`
  compares aged demand to the eviction candidate and adapts the admission
  threshold. `SCORIA_NANO_CACHE_ADMIT_MIN`, `SCORIA_NANO_CACHE_ADMIT_MAX` and
  `SCORIA_NANO_CACHE_DECAY` default to 2, 6 and 4096 lookups respectively.
- `SCORIA_NANO_DECODE_PROFILE=1` reports host milliseconds per scalar call
  after prefill. `step` includes submission, waits and expert execution;
  `head` is separate. These are not GPU kernel timings. Wide speculation
  is not covered. `SCORIA_NANO_SPLIT_ROUTER=1` lets cache lookup start before
  the latent vector is ready; `SCORIA_NANO_PREFETCH=1` adds CPU prefetch in
  this mode. `SCORIA_NANO_DEFER_PROMO=1` delays asynchronous admissions until
  subsequent work is submitted. `SCORIA_NANO_CPU_POOL=1` replaces scalar
  OpenMP work with persistent workers (`SCORIA_NANO_CPU_SPIN_US=0..5000`).
  Neither the split schedule nor the pool reliably improved throughput here.
- `SCORIA_NANO_PREFILL_ROWS=128`, `256`, `512` or `1024` enables larger tiles
  when staging memory permits. The XTX schedules across the full tile but
  reuses 10 MiB of expert intermediate storage in waves of at most 640 routes.
  Other scratch still grows with tile size and can reduce cache capacity.
  RTX work is still chunked at 64. `SCORIA_NANO_PF_GROUP4=1`
  groups up to four resident routes per weight load. `SCORIA_NANO_PF_STREAM=1`
  uses a separate bounded XTX workspace for high-reuse misses. It compares
  estimated CPU work with transfer, repacking and GPU work, not measured
  device timings. The default ring has four slots, a 64 MiB VRAM budget and
  assumes 7 GB/s (`SCORIA_NANO_PF_STREAM_SLOTS`, `SCORIA_NANO_PF_STREAM_MIB`,
  `SCORIA_NANO_PF_STREAM_PCIE_GBS`). Check `SCORIA_NANO_STATS=1` for cumulative
  streamed expert counts. Streaming can change arithmetic and is not required
  for the table above.
- `SCORIA_NANO_PF_BALANCE=1` is an alternative to `SCORIA_NANO_PF_STREAM=1`,
  not an additional switch. It uses the async expert cache's existing pinned
  staging ring and DMA stream. Without an async cache, misses stay on the host.
  On each layer it reserves cache slots for the most reused missing experts,
  protecting all resident hits and in-flight slots. The worker repacks and
  transfers these experts directly into the cache while the CPU processes
  the rest and the XTX runs resident hits. After the worker drains, the XTX
  evaluates the promoted routes. Each transfer also warms the cache, but
  replacing too many entries can hurt later requests. This policy replaces
  normal admission during batched prefill only; scalar decode is unchanged.
- The balance point uses measured preload time per pair (at least 64 pairs)
  or `SCORIA_NANO_PF_STREAM_PCIE_GBS` as a fallback. The host estimate starts
  at max(60 µs per expert, 26 µs per route) and is corrected using observed
  layer timings. `SCORIA_NANO_PF_STREAM_MIN_REUSE` defaults to 3. With
  `SCORIA_NANO_STATS=1`, `pf_balance` shows calibration and `pf_stream` counts
  promoted experts, their routes and remaining host routes cumulatively.
  `SCORIA_NANO_PF_PROFILE=1` separately reports CPU group sizes, exact zero
  counts and UP/DOWN wall times per layer. Its activation scan adds overhead;
  leave it off for throughput measurements.
- `SCORIA_NANO_PF_FAST=1` enables opt-in AVX2 prefill UP/DOWN kernels using
  128-bit `vpshufb` lookups, a precomputed `0.5 * e8m0` scale table,
  register blocking (`M=1` with 4 rows, `M=2..4` with 2 rows), deferred
  `act_sq_tanh_relu` after the strip loop, and exact-zero 32-element block
  compaction on singleton DOWN. It preserves FP32 activations, E8M0 scales
  and FP32 accumulators (pre-scaled `M=3,4` weights are mantissa-exact for
  `e <= 252`), changing only reduction order.

### XTX-only coding preset and engine comparison

These runs explicitly disable the unavailable 5060M. They are **not** an
A/B against the dual-GPU numbers above. The preset is opt-in. It trades
startup time, VRAM and CPU power for throughput on a running server.

```bash
export OPENBLAS_NUM_THREADS=1 SCORIA_NANO_5060M=0 SCORIA_NANO_THREADS=14
export OMP_WAIT_POLICY=PASSIVE SCORIA_NANO_CACHE_MIB=17920
export SCORIA_NANO_PREFILL_ROWS=256 SCORIA_NANO_PF_GROUP4=1 SCORIA_NANO_PF_WMMA=1
# Use representative sources, not the benchmark input (tools/serve.py).
python bench/nano_calibrate.py "$model" tools/gguf_tokenizer.py tests/py/test_nano.py \
  src/nano_cpu.cpp >build/nano-code-ranked.txt
export SCORIA_NANO_PRELOAD=build/nano-code-ranked.txt SCORIA_NANO_PRELOAD_LIMIT=5400
export SCORIA_NANO_THREADS=12 OMP_WAIT_POLICY=ACTIVE SCORIA_NANO_CACHE_ADAPT=1
export SCORIA_NANO_SPLIT_ATTN=1 SCORIA_NANO_WAVE_GEMV=1
# Recommended for GNU OpenMP; omit this line to reproduce the original table.
export OMP_NUM_THREADS=12 GOMP_SPINCOUNT=30000
python bench/nano_code.py "$model" --ctx 2048 --layers 0 --trials 3
python bench/nano_code.py "$model" --ctx 2048 --layers 0 --short --tokens 48 --trials 3
# Optional sequential comparison, with the Caldera libraries on the loader path:
python bench/nano_code.py "$model" --ctx 2048 --layers 0 --pyroclast "$pyro" \
  --caldera "$basalt" --caldera-model "$pack"
```

- `SCORIA_NANO_PF_WMMA=1` uses wave32 matrix instructions for eligible batched
  Q8 projections of 16 or more rows. `SCORIA_NANO_WAVE_GEMV=1` holds the
  single-vector input in registers and splits the dot product across waves,
  inspired by [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast)'s
  register tiling ([MIT notice](../third_party/pyroclast/LICENSE)). Both
  paths are gated on gfx1100. They preserve the Q8
  weights, FP16 inputs and FP32 accumulation but change reduction order.
- `SCORIA_NANO_SPLIT_ATTN=1` parallelizes single-query attention from 96
  positions, including sparse gathers. It matched the original GPU output
  exactly in native tests through 2048 attended positions.
- Calibration uses up to 1536 prompt and 40 generated tokens per file.
  The ranking depends on the files, model and expert arithmetic. Reserve
  room for KV and scratch; 17.5 GiB is for this short context on an otherwise
  free 24 GiB XTX. Active OpenMP waiting may waste CPU power when idle.

Local fresh-process medians, Core Ultra 7 255H + RX 7900 XTX, context 2048,
512-token code review prompt including BOS, 64 greedy outputs. The two
passes use the same prompt, **no prompt reuse or speculation**. First means
fresh expert state *after* preload; repeat retains experts but recomputes
prefill. Filesystem caches were not flushed. Ready includes weight setup
and preload, not calibration. Rates are tok/s.

| Engine / configuration | Trials | Ready s | Prefill first / repeat | Decode first / repeat |
| --- | ---: | ---: | ---: | ---: |
| Scoria control, same ranking and tiles | 3 | 5.95 | 211 / 237 | 56.1 / 59.9 |
| + WMMA and split attention | 3 | 5.01 | 310 / 560 | 56.0 / 63.4 |
| + adaptive admission and wave GEMV | 3 | 5.71 | 319 / 543 | 86.2 / 92.0 |
| Pyroclast 0.7.6 `8ffb066` | 4 | 19.95 | 790 / 1131 | 65.2 / 60.9 |
| Caldera `6950a9d` | 3 | 13.79 | 162 / 227 | 42.2 / 56.2 |

Scoria preloaded 5400 of 5621 slots. Median launch-to-first-token was
7.33 s and launch-to-first-completion 8.04 s with the full preset. Without
preload, one 16 GiB run was ready in 1.52 s but first prefill fell to 139
and first decode to 61.6. On the six-token France prompt (48 outputs),
the coding preset gave **38.3 / 89.8** decode versus Pyroclast **55.6 / 66.3**
(three trials each). The code profile does not fix short cold requests.

Scoria and Pyroclast use the same UD-Q4_K_XL GGUF and report 63
post-first-token decode steps. Pyroclast reports its own bench rates,
counting 511 non-BOS prompt tokens. Only normal 4887-resident-expert runs are
included, not a 550-expert run under VRAM pressure. Caldera used the separate
MXFP4-expert/MXFP8-dense Basalt pack, 171 resident experts per MoE layer,
`--spec 0 --prompt-cache 0`; native decode includes all 64 outputs. Avalon
`8de3d527f` rejected `nemochonk` at load, so there is no Avalon rate.

First decode varied from 68.5 to 89.0 on the full Scoria preset and 52.8
to 86.8 on Pyroclast. All six full-preset generations matched a saved
Scoria control generation. Other control and Pyroclast runs diverged at
token 29; Caldera first diverged at 62. The short generations matched.
A separate end-to-end harness check with a freshly calibrated profile
measured Scoria 282 / 525 prefill and 53.2 / 89.6 decode; its repeat also
diverged at 29. Neither first-pass speed nor greedy parity is guaranteed.
On `--source src/nano.cpp --length 1024 --tokens 256` with that profile,
two fresh trials gave 395 / 595 prefill and 79.1 / 90.8 decode, with all
four generations identical. Pyroclast remains faster at prefill.

**OpenMP sensitivity:** after switching model packs and returning to the
GGUF, a later interleaved sweep showed substantial first-decode stalls.
With decode profiling enabled, three-trial medians were 34.2 / 70.7 with
default active waiting, 38.6 / 80.1 with `OMP_NUM_THREADS=12` alone,
and 77.8 / 86.9 with both `OMP_NUM_THREADS=12 GOMP_SPINCOUNT=30000`.
The latter limits idle spinning with GNU OpenMP; the median CPU miss
time per scalar call fell from 20.0 to 4.9 ms on first decode. The timing
is sensitive to host load, not just model and GPU. Try the bounded setting
before relying on the higher active-wait numbers.

With the bounded setting, a fresh ranking and no decode profiler, three
more trials gave **322 / 508 prefill, 81.7 / 88.2 decode**, 4.39 s ready,
6.75 s to first completion and 8.49 s through both requests. First decode
ranged from 73.9 to 87.0. Four of six generations matched the first; two
repeats diverged at token 29. With the same settings, the short prompt
measured 36.0 / 87.0 decode, with all six generations identical.

**Balanced prefill and fast AVX2 follow-up:** keeping the same XTX-only
preset, ranking, 12 CPU threads and bounded spinning (`GOMP_SPINCOUNT=30000`),
three interleaved fresh processes per setting compared the 256-row baseline
against `SCORIA_NANO_PF_BALANCE=1` at 512 rows, with and without
`SCORIA_NANO_PF_FAST=1`, plus one trial adding `SCORIA_NANO_MISSES=hybrid`:

| Configuration | Trials | Ready s | Prefill first / repeat tok/s | Decode first / repeat tok/s | Host miss first / repeat ms | TTFT first / repeat s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (256 rows) | 3 | 4.38 | 377.56 / 605.23 | 77.65 / 86.22 | 1139.3 / 680.8 | 1.36 / 0.85 |
| `PF_BALANCE=1`, 512 rows | 3 | 4.37 | 575.82 / 785.14 | 79.58 / 88.20 | 648.5 / 430.9 | 0.89 / 0.65 |
| + `PF_FAST=1` | 3 | 4.40 | **619.41 / 862.25** | 79.52 / 87.06 | 587.6 / 383.7 | 0.83 / 0.59 |
| + `PF_FAST=1` + `hybrid` (5%) | 1 | 4.53 | 615.19 / 831.34 | 81.53 / 86.56 | 585.6 / 389.6 | 0.83 / 0.62 |

- `PF_BALANCE=1` with 512 rows plus `PF_FAST=1` improved median coding
  prefill by **64.1% first / 42.5% repeat** over baseline (+7.6% / +9.8%
  over `PF_BALANCE=1` alone), with zero trial overlap (`ffast` 609.2–621.5
  / 819.4–865.6 vs `fbal` 575.3–577.2 / 765.8–786.4). First/repeat decode
  remained roughly unchanged and faster than Pyroclast's earlier coding
  medians (65.2 / 60.9).
- Adding `SCORIA_NANO_MISSES=hybrid` on top of `PF_BALANCE=1` did not
  improve prefill because balanced promotion already moves high-reuse
  misses to the XTX, leaving lower-reuse routes on CPU where the iGPU
  contends for system RAM bandwidth.
- Token differences match the baseline pattern: some trials diverged at
  token 29 or 55 relative to the first baseline run (including baseline
  repeats themselves).
- Single-trial 1024-token prompt check with `PF_BALANCE=1` and
  `SCORIA_NANO_PREFILL_ROWS=1024` (before `PF_FAST=1`) reached
  729.08 / 783.58 tok/s prefill and 80.56 / 81.90 tok/s decode (cache
  dropped from 5621 to 5586 slots, identical outputs across both passes).
- Pyroclast (`8ffb066`) still leads prefill at ~790 / 1131 tok/s from the
  earlier table; Scoria closed more than half of the first-prefill gap
  while keeping CPU misses as the default and all new flags opt-in.

**Direct-DMA pinning, progressive promotion overlap, and batched sparse
attention (Phases A–E):**

Opt-in controls added for high-throughput prefill:
- `SCORIA_NANO_PF_THREADS=1..256` (defaults to `SCORIA_NANO_THREADS`):
  separate OpenMP thread count for batched prefill (`14` = 6P+8E on Core
  Ultra 7 255H while scalar decode stays at `12`).
- `SCORIA_NANO_PIN_EXPERTS=0|1` (default `0`): registers mmap'd GGUF shards
  via `hipHostRegister(..., hipHostRegisterReadOnly)` for zero-copy direct
  PCIe DMA straight into the GPU repack ring (~1.7–2.0 s one-time setup),
  eliminating worker `memcpy` contention with CPU OpenMP threads. When `0`,
  the worker uses non-temporal AVX2 streaming copies (`_mm256_stream_si256`)
  into the pinned staging ring to avoid cache pollution.
- `SCORIA_NANO_PROMO_CHUNK=1..16` (default `4`): experts per GPU repack
  chunk before launching promoted compute on `st_promo` concurrently with
  resident hits on `st` and CPU misses.
- `SCORIA_NANO_PF_WAVE=0..N` (default `0`, flat 2-barrier compact scratch):
  optional route cap per UP+DOWN wave in `nano_cpu_prefill`.

Additional unconditional fast paths (exact FP32 math):
- F16C binary16 high-byte LUT MXFP4 decode (`#else` int8 fallback) and
  single-pass `M = 5..8` (`R = 1`) grouped CPU kernels under
  `SCORIA_NANO_PF_FAST=1`, with flat compact `scratch` indexing and
  stack-buffered `REDUCE`.
- O(N) counting sort, O(1) protected-slot epoch marks, zero-alloc
  promotion packing, separate `d_promo_moe_h`, and `ev_res_done` recorded
  before resident hits (`host` time down to ~3.5 ms across 28 layers,
  `promo` submit wait `0.2–0.6 ms`).
- Tiled FP32 `k_f32_gemv_tiled<8/4>` for batched router/indexer projections.
- Batched sparse indexer and gathered attention past 2,048 positions
  (bit-identical `max error 0` vs single-row reference at 2048+16 and
  4096+16).
- Eliminated the 4-token scalar prefill tail when drafting is disabled by
  running `lm_head` directly on the last prefill row.

Matched **XTX-only (`--layers 0`)** post-reboot medians (Core Ultra 7 255H +
RX 7900 XTX, `SCORIA_NANO_CPU_POOL=1 SCORIA_NANO_CPU_SPIN_US=1500
SCORIA_NANO_THREADS=12 SCORIA_NANO_PF_THREADS=14 SCORIA_NANO_CACHE_MIB=20480
SCORIA_NANO_PF_FAST=1 SCORIA_NANO_PF_BALANCE=1 SCORIA_NANO_PF_GROUP4=1
SCORIA_NANO_PREFILL_ROWS=512 SCORIA_NANO_PF_WMMA=1 SCORIA_NANO_WAVE_GEMV=1
SCORIA_NANO_CACHE_ADAPT=1 SCORIA_NANO_PRELOAD=/tmp/p7/ranked.txt
SCORIA_NANO_PRELOAD_LIMIT=5400`, 512-tok code prompt, 64 greedy outputs):

| Configuration (XTX-only) | Trials | Ready s | Prefill first / repeat tok/s | Decode first / repeat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Pre-Phase-A baseline (`/tmp/p7/base_serve`) | 3 | 4.45 | 644.1 / 844.9 | 83.5 / 87.2 |
| Pyroclast 0.7.6 `8ffb066` (reference) | 4 | 19.95 | 790 / 1,131 | 65.2 / 60.9 |
| Scoria `PIN_EXPERTS=0` (NT-memcpy) | 3 | 4.45 | 824.4 / 1,020.7 | 57.4 / 62.3 |
| Scoria `PIN_EXPERTS=1` (direct DMA) | 3 | 6.16 | **885.6 / 1,038.8** | **76.9 / 75.5** |

- With `PIN_EXPERTS=1`, Pass 1 coding prefill is **+12.1% faster than
  Pyroclast** (`578.1 ms` vs `647 ms`), Pass 2 is within **8.2%** (`492.9 ms`
  vs `452 ms`), decode is **+18% / +24% faster**, and startup is **3.2×
  faster** (`6.16 s` vs `19.95 s`).
- On the **4,096-token sparse coding prompt** (`--ctx 8192`, `src/nano.cpp`,
  2 trials, `PIN_EXPERTS=1`), prefill jumped from **598.4 / 611.6 tok/s**
  (`6.85 / 6.70 s`) to **978.9 / 965.7 tok/s** (`4.18 / 4.24 s`, **+63.6% /
  +57.9%**, decode `57.4 / 57.3 tok/s`, all 4 outputs identical).
- On the **6-token short France prompt** (3 trials, `PIN_EXPERTS=1`),
  prefill was `110.5 / 63.6 ms` and decode `60.1 / 81.5 tok/s` (all 6
  outputs identical).

Separate **XTX + RTX 5060M (`--layers 4`)** medians (fresh 4-layer held-out
calibration `/tmp/p7/ranked_rtx.txt`, same Scoria flags; **not** apples-to-apples
with XTX-only above):

| Workload (`--layers 4`) | Trials | Ready s | Prefill first / repeat tok/s | Decode first / repeat tok/s | RTX 5060M ms (P1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512-tok coding, `PIN_EXPERTS=0` | 3 | 5.64 | 561.9 / 578.0 | 77.4 / 79.1 | 458.5 |
| 512-tok coding, `PIN_EXPERTS=1` | 3 | 7.23 | 563.2 / 574.6 | **79.3 / 79.1** | 458.7 |
| 4,096-tok sparse coding, `PIN_EXPERTS=1` | 1 | 7.27 | 553.0 / 552.1 | 56.6 / 56.4 | 3,669.4 |

With `--layers 4`, RTX 5060M improves XTX cache hit rate (84.3% / 87.9%) and
512-tok decode (`79.3 / 79.1 tok/s`), but synchronous 64-row batch execution
on the 5060M (`458.7 ms` for 512 tok, `3,669 ms` for 4,096 tok) limits
prefill throughput compared to `--layers 0` (`885.6 / 1,038.8 tok/s` on
512-tok and `978.9 / 965.7 tok/s` on 4,096-tok).

### Integrated GPU expert misses

CPU execution remains the default. To free CPU cores during text generation,
build the Vulkan backend and select the iGPU for both prefill and decode.
The main HIP device and optional RTX layers still handle their usual work.

```bash
cmake -S . -B build -DSCORIA_VULKAN_VISION=ON
cmake --build build --target scoria-serve test_nano_igpu -j4
build/test_nano_igpu
bin/scoria serve "$model" --nano-misses igpu
```

To execute misses concurrently during batched prefill, use **hybrid**:

```bash
SCORIA_NANO_IGPU_PCT=5 bin/scoria serve "$model" --nano-misses hybrid
```

For native binaries and benchmarks set `SCORIA_NANO_MISSES=hybrid`, `igpu`
or `cpu`. An explicit server flag takes precedence. Selection fails if the
build or device lacks support. `SCORIA_IGPU_NAME` filters Vulkan devices.
`SCORIA_IGPU_PORTABLE=1` forces the portable shader on Intel. The NPU
vision backend does not execute text experts.

Hybrid keeps scalar decode on CPU. For each batched layer it sends at most
`SCORIA_NANO_IGPU_PCT` percent (1–99, default 5) of the remaining host miss
routes to Vulkan, preferring complete groups with the most expert reuse.
Singletons and groups that do not fit stay on CPU. The CPU runs the other
routes concurrently, then adds the iGPU partial sums before returning the
result to HIP. With `SCORIA_NANO_STATS=1` the server prints cumulative CPU
and iGPU route counts. This is a route budget, not a time or core share.
Both devices use system RAM, so concurrency can increase total latency.

The CPU stages raw MXFP4 blocks in a 102 MiB buffer and combines weighted
results. Up to 32 routes share a dispatch, with one copy per adjacent group
of identical experts. The shader reuses decoded weights for up to four
routes. On Intel, one SIMD8 subgroup computes each UP row and four subgroups
share a DOWN row. The portable shader uses workgroup reduction. Both paths
produced relative RMS error below 0.000002 against AVX2 in the scalar and
multi-dispatch tests. Different reduction orders can change generated IDs.

On the XTX-only coding preset above (Intel 255H, 12 CPU threads, 512 prompt
and 64 generated tokens), three interleaved fresh processes per setting gave
these medians with full prefill on both requests:

| Host miss policy | Prefill first / repeat tok/s | Decode first / repeat tok/s |
| --- | ---: | ---: |
| CPU | 355 / 533 | 71.3 / 78.4 |
| Hybrid, 2% | 357 / 534 | 74.8 / 75.1 |
| Hybrid, 5% | 357 / 556 | 71.8 / 80.2 |

First prefill was essentially unchanged. The modest repeat gain at 5% is
workload-specific; decode still uses CPU and varied between trials. Both
CPU and hybrid runs sometimes diverged at generated token 29. The CPU
remains the recommended default.

For historical context, before grouped shader reuse and hybrid execution,
a single 64-token code prompt with 16 greedy outputs, 8192 context, 16 GiB
XTX cache and four RTX layers gave the following results on the 255H.
CPU time sums user and system time across threads for the entire process,
including startup. Decode excludes the first token.

| Miss device | CPU seconds | Wall seconds | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| AVX2, 14 threads | 18.52 | 4.36 | 74.06 | 34.69 |
| Intel Graphics ARL | 12.13 | 9.09 | 12.48 | 19.21 |

All 16 IDs matched. CPU time fell, but the job ran longer. Energy consumption
and interactive latency under load were not measured.

### Batched prefill and grouped experts

The default HIP server processes up to 64 prompt rows per layer. During
expert cache warm-up it limits tiles to 16 rows until half the cache is
occupied. XTX kernels share MXFP4 weights across same-expert pairs. AVX2
workers group misses by expert and reuse decoded weights across up to four
rows. GDN updates stay ordered. The final prompt token uses the scalar
head, and tiles stop at recurrent checkpoints. Above position 2047, sparse
selection still runs separately per row.

Set `SCORIA_NANO_PREFILL_ROWS=0` for the older paired path, or use multiples
of four through 1024 to select tile size (64 by default). DFlash2 uses complete 16-row tiles
for target readout and KV injection, then pairs or single rows for the tail.
Limits below 16 disable batched adapter prefill. Unavailable mapped
host memory, tiny synchronous expert caches and optional FP16 RTX staging
use the paired path. Per-step cache tracing forces serial execution.
`SCORIA_NANO_STATS=1` reports host wait and expert timings.

On the 7900 XTX alone with the Core Ultra 7 255H, UD-Q4_K_XL, 524288 context
capacity and a 512-token code prompt, full prefill measured as follows.
Each run generated 64 greedy tokens. Repeats disabled prefix reuse.

| Path | CPU threads | First tok/s | Repeat tok/s |
| --- | ---: | ---: | ---: |
| Paired | 8 | 40.9 | 42.1 |
| Batched | 8 | 108.6 | 124.8 |
| Batched | 14 | 130.4 | 155.4 |

These are single runs at a large allocation limit. The benchmark does
not measure speed at 512K occupied positions. Changing cache residency
can change output IDs because XTX hits and CPU misses use different
activation precision. For strict replay tests fix placement with
`SCORIA_NANO_CACHE_MIB=0 SCORIA_NANO_5060M=0`.

```bash
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
SCORIA_NANO_PREFILL_ROWS=0 python bench/nano_code.py "$model" --ctx 524288
python bench/nano_code.py "$model" --ctx 524288
SCORIA_NANO_THREADS=14 python bench/nano_code.py "$model" --ctx 524288
```

### Paired prefill and verification

The server projects pairs of recurrent inputs and attention Q/K/V inputs together and advances the state in
order. It splits pairs at checkpoint boundaries and handles the final token
separately. Set `SCORIA_NANO_PAIR_PREFILL=0` for serial prefill. Per-step
cache tracing also selects serial prefill. On the XTX alone, warm median
prefill for 128, 129 and 128 tokens fell from 1829 ms to 1543 ms. All 64
output IDs matched across four requests in `bench/nano_prefill.py`.

On the XTX alone, adding paired attention projections changed the warm median
from 1533 to 1526 ms in one comparison. All 64 output IDs matched. The
difference is too small to establish a consistent throughput gain.

For an isolated 126-token repeat, prefill took 0.17–1.01 ms versus
1499–1511 ms for full replay. All IDs matched. In a separate test starting
the same 126-token input from a saved six-token prefix, seeded sampling
diverged from full replay before the first exact retry. Greedy IDs matched.
Use `SCORIA_NANO_REUSE=0` for full-replay comparisons.

In an earlier paired test with 64 outputs on ten repetitive prompts, lookup reduced
total decode time from 10.98 s to 8.33 s. All 640 generated IDs matched.
This workload favors lookup and excludes prefill.

### Experimental Nano DFlash2

Use a local [TensorFold adapter](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)
directory containing config.json and model.safetensors. Check the adapter
license before use. The weights are separate from Scoria.

```bash
scoria serve "$model" --ctx 4096 --dflash /path/to/Nano-DFlash2
python3 bench/nano_lookup.py "$model" --tokens 16 --dflash /path/to/Nano-DFlash2
```

The adapter uses the output head's stream weights for all five target
readouts. It scores up to three consecutive masks in one vocabulary pass.
Each selector uses the previous candidate. The target verifies all guesses.
Two consecutive incomplete neural blocks pause neural proposals for 16
steps. Another failure extends the pause to 64 steps. A fully accepted
neural block resets the counter.

When wide verification is available, the adapter tries prompt lookup
first, including during neural pauses. Pass only `--dflash` to enable this
hybrid mode. With `SCORIA_NANO_VERIFY_ROWS=2` the adapter uses a single
guess and can reuse mask three after an accepted pair. The draft's KV
storage reduces space for experts. The target readout interpretation
still needs validation against an independent adapter implementation.

In an earlier single-candidate test on a 128-token code prompt with 16 outputs, four RTX layers and an 8192
context, adapter prefill rose from 38.67 to 71.64 tok/s and decode from
18.20 to 24.56 tok/s. All IDs matched. The revised path accepted zero of
four guesses on that run. Reduced drafting work accounted for the decode
gain. This compares two adapter versions. Keep DFlash2 opt-in.

```bash
python3 bench/nano_code.py "$model" --layers 4 --length 128 --tokens 16
python3 bench/nano_code.py "$model" --layers 4 --length 128 --tokens 16 --dflash /path/to/Nano-DFlash2
```

In an earlier single-mask experiment on the six-token France prompt above,
XTX only with a 4096-token context,
the neural drafter accepted 18 of 28 proposals per run. All 48 output IDs
matched. First and repeat decode times increased from 1398/831 ms to
1758/1020 ms.

## Coding agents

Use Chat Completions with model `nemochonk-nano-95b-a7b` and OpenAI
function tools. Use automatic tool selection or `tool_choice: "none"`.
Forced selection and argument schema validation are not enforced. The
client should validate arguments and approve operations before executing
them. Send the assistant message back with its tool calls, followed by
one tool message per result with the matching `tool_call_id`.

Streaming emits each complete call at the next call marker or generation
end. Unknown names and incomplete JSON remain text. To test the protocol
on CPU with the embedded template and simulated output, run
`NANO_TOKENIZER_GGUF="$model" pytest -q tests/py/test_nano.py -k tool_roundtrip`
with the first shard. This checks formatting and replay only.

## Vision (CPU, Vulkan and RTX 5060M CUDA)

Scoria includes three standalone Pixtral vision libraries for NemoChonk Nano
sharing `src/nano_vision_preproc.h` (zero `llama.cpp` / `libmtmd.so` runtime
dependencies):

- `libscoria_nano_vision_cpu.so` (`src/nano_vision_cpu.cpp`): pure-CPU
  AVX2+FMA+OpenMP encoder with zero-copy mmap for `BF16` and `F32` tensors.
- `libscoria_nano_vision_igpu.so` runs [Vulkan projections and attention](IGPU.md).
- `libscoria_nano_vision_5060m.so` (`src/nano_vision_5060m.cpp`, built with
  `-DSCORIA_CUDA=ON`): standalone NVRTC + cuBLASLt CUDA encoder for RTX 5060M.

`tools/serve.py` auto-discovers a single `mmproj*.gguf` in the model shard
directory or its parent directory (or pass `--mmproj /path/to/mmproj-BF16.gguf`):

```bash
# CPU offloaded vision (default)
scoria serve "$model" --ctx 4096 --vision-device cpu

# RTX 5060M CUDA offloaded vision (fp8 default; set SCORIA_NANO_VISION_MODE=bf16 for reference precision)
scoria serve "$model" --ctx 4096 --vision-device 5060m
```

- `--vision-device 5060m` (or `cuda`) uses `libscoria_nano_vision_5060m.so`.
  `xtx` is not supported for Nano vision.
- `SCORIA_NANO_VISION_MODE`: `fp8` (default, ~1.7 GiB weights; coexists with
  `SCORIA_NANO_5060M=4` on an 8 GiB RTX 5060M) or `bf16` (~3.3 GiB weights).
- `SCORIA_NANO_VISION_THREADS`: overrides CPU encoder thread count.
- Image placeholders `[IMG]` expand to negative embedding row IDs followed by
  `[IMG_END]` (with `[IMG_BREAK]` inserted between merged rows). Multi-turn
  prefix reuse validates per-image SHA-256 spans, and `lookup_draft` skips
  negative row IDs.

### Verified results (`mmproj-BF16.gguf`, Linux)

- **CPU parity vs `libmtmd.so` CPU (`FA_OFF`)**:
  - `140x112` (23 rows): `cos = 0.999974` (`0.999982` vs `FA_ON`)
  - `256x192` (76 rows): `cos = 0.999927`, `mean_diff = 4.5e-4`
  - `333x217` (103 rows): `cos = 0.998311`, median row `cos = 0.999984` (101/103 rows ≥ `0.999`)
- **RTX 5060M parity vs CPU (`mmproj-BF16.gguf`) and latency**:
  - `bf16`: `140x112` `73.7 ms` (`cos = 0.999968`), `256x192` `177.8 ms` (`cos = 0.999855`), `333x217` `218.7 ms` (`cos = 0.998474`); `1024x768` `5.01 s`, `1540x1540` `38.51 s` (all finite).
  - `fp8`: `140x112` `11.7 ms` (`cos = 0.994111`), `256x192` `40.9 ms` (`cos = 0.980213`), `333x217` `56.5 ms` (`cos = 0.979532`); `1024x768` `3.90 s`, `1540x1540` `36.46 s` (all finite).
- **End-to-end `serve.py` + `scoria-serve`** (224×224 red circle on blue, follow-up, and 224×224 green square on yellow):
  - CPU (`SCORIA_NANO_5060M=0`), 5060M `fp8` (`SCORIA_NANO_5060M=0`), and 5060M `fp8` (`SCORIA_NANO_5060M=4`) all returned exact visual answers, reused all 102 tokens on the multi-turn follow-up (`reused=102`), and invalidated on same-size image replacement (`reused=0`).
