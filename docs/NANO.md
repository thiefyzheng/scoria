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

Enable **Prompt lookup** in the Nano model dialog or add `--nano-lookup`
to `scoria serve`. The engine looks for a repeated suffix of 8 to 64 tokens
in the last 8,192 positions and proposes one continuation token. It computes
the target distribution and a bonus distribution in one output projection.
The second row writes to separate recurrent buffers. Acceptance swaps
those buffers into the live state. Rejection discards the bonus and pauses
lookup proposals for eight tokens. Attention rows beyond the restored
position are overwritten on the next step. Greedy and top-k 1–64 sampling
are supported. Other sampling settings use standard decoding. This mode
does not load a separate neural draft model. It is most useful on repetitive
inputs and can slow down generation when predictions miss.

Run `build/test_nano` for kernel checks and
`python3 bench/nano_lookup.py "$model"` for the seeded token comparison.

### Batched prefill and grouped experts

The default HIP server processes up to 64 prompt rows per layer. During
expert cache warm-up it limits tiles to 16 rows until half the cache is
occupied. XTX kernels share MXFP4 weights across same-expert pairs. AVX2
workers group misses by expert and reuse decoded weights across up to four
rows. GDN updates stay ordered. The final prompt token uses the scalar
head, and tiles stop at recurrent checkpoints. Above position 2047, sparse
selection still runs separately per row.

Set `SCORIA_NANO_PREFILL_ROWS=0` for the older paired path, or use multiples
of four through 64 to limit tile size. Draft adapters, unavailable mapped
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

With 64 outputs each on ten deliberately repetitive prompts, lookup reduced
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

This opt-in path uses the output head's stream weights for all five target
readouts. It runs the 16-slot draft block and verifies just the first
candidate. The draft has its own KV storage and reduces space for experts.
Do not enable prompt lookup simultaneously. The test above matched all
160 IDs including greedy and seeded sampling on repetitive prompts. The
readout interpretation still needs validation against a reference implementation.

On the six-token France prompt above, XTX only with a 4096-token context,
the neural drafter accepted 18 of 28 proposals per run. All 48 output IDs
matched. First and repeat decode times increased from 1398/831 ms to
1758/1020 ms. Keep neural drafting off for speed until verification can
amortize the draft across more than one candidate.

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
