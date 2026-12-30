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
