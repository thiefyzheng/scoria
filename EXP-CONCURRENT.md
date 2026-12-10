# 4-Slot Concurrent 128K Sessions (`exp-concurrent`)

Prototype continuous batching (`--slots N`) built on top of `exp-kv-stream` (Host-RAM QSA KV streaming + Host-RAM LRU/TTL prefix cache) for Qwen4-35B-A3B on a single **RX 7900 XTX (24 GiB)**.

## Architecture

- **`Model::SlotState` ([src/model.h](src/model.h), [src/model.cpp](src/model.cpp))**:
  - Allocates `N` independent decode slots (`--slots N`, auto-enabling Host-RAM KV streaming when `N > 1` and scaling the per-slot direct-mapped GPU KV hot cache to `p2(8192 / N)` groups).
  - Each slot owns its own 30× GDN recurrent/conv state, PLE state, and 10× QSA `Ik` index + GPU hot cache + mapped Host-RAM KV store.
  - `Model::select_slot(s)` swaps per-slot GPU pointers in O(1) (~100 ns) for prefill, prefix-cache save/restore, and reset.
  - `Model::step_concurrent(slot_ids, tokens, B, out_argmax)` executes all `B` active slots in **one batched forward pass** through `layer_b`: weight-streaming GEMMs (`hc_mix_b`, `qkvz`, `gdn_out`, `qkvi`, `qsa_o`, `moe2::*`, `lm_head`) run once for all `B` tokens, while PLE, GDN recurrence, and QSA attention index each slot's own state.
- **Continuous batching loop ([src/scoria_serve.cpp](src/scoria_serve.cpp))**:
  - When `--slots > 1`, a background stdin reader queues `N <req_id> ...` requests (plus `P` prefix hints and `S` stats queries) while the main GPU thread admits queued requests into free slots (with full Host-RAM prefix cache reuse), steps all active slots together, samples independently per slot, and streams tagged `NR` / `NT` / `ND` / `NE <req_id>` lines.
- **Concurrent HTTP server ([tools/serve.py](tools/serve.py))**:
  - `--slots N` enables a background stdout demultiplexer routing `NR`/`NT`/`ND`/`NE` events into per-request `queue.Queue()`s so `ThreadingHTTPServer` serves `N` HTTP clients simultaneously without holding a global generation lock.

## Correctness Verification

4 distinct prompts run simultaneously (`--slots 4 --ctx 131072 --kv 8`, greedy `temp=0`, 64 tokens each) compared against sequential single-slot (`--slots 1`) runs:

| Slot | Exact Token Match | First Diff |
|---|---:|---:|
| Slot 0 | **64 / 64** | None |
| Slot 1 | **64 / 64** | None |
| Slot 2 | **64 / 64** | None |
| Slot 3 | **64 / 64** | None |

**Result:** **100% bit-exact** across all 4 concurrent slots.

## Benchmarks (RX 7900 XTX, `--slots 4 --ctx 131072 --kv 8`, `g4u5d5-i8g64`)

### VRAM Footprint (4 × 128K Concurrent Slots Allocated)

| Pack | Startup VRAM | Peak (4 × 32K Active) | Free Headroom |
|---|---:|---:|---:|
| `g4u5d5-i8g64` | **22.32 / 23.98 GiB** | **22.59 / 23.98 GiB** | 1.39 GiB |
| `g5u5d5-i8g64` | **23.26 / 23.98 GiB** | — | 0.72 GiB |

### Concurrent Throughput Scaling (Live HTTP via `tools/serve.py --slots 4`)

| Workload | Concurrent Clients (`N`) | Reused / Prefilled Tokens | Pure Concurrent Decode (Aggregate) | Per-Session Decode | Scaling vs `N=1` |
|---|---:|---:|---:|---:|---:|
| Short prompt (~38 tok, 128 gen) | 1 | 0 / 38 | **140.6 tok/s** | 140.6 tok/s | 1.00× |
| Short prompt (~36 tok, 128 gen) | 2 | 0 / 71 | **226.3 tok/s** | 113.2 tok/s | 1.61× |
| Short prompt (~36 tok, 128 gen) | 4 | 0 / 145 | **290.1 tok/s** | 72.5 tok/s | **2.06×** |
| **4K shared harness** (4.9K prompt, 128 gen) | 4 | **19,507 / 113 (99.4% hit)** | **269.0 tok/s** (196.4 e2e) | 67.2 tok/s | 2.61 s wall for 4 × 128 tok |
| **32K × 4 active** (134.6K total KV, 64 gen) | 4 | 0 / 134,584 | **216.0 tok/s** | 54.0 tok/s | 1.54× |

### Notes & Next Optimization Opportunity

- **Why `N=4` scales ~2.06× instead of 4×:** Qwen4-35B-A3B routes 8 of 256 MoE experts per token. Four independent sessions activate ~30 unique experts per layer (~3.7× more MoE weight bytes per step than `N=1`), making `B=4` decode MoE-bandwidth-bound at ~72.5 tok/s/session (290 tok/s aggregate).
- **Prefill above 8K in multi-slot streaming:** With 4 slots, each slot gets a 2,048-group (8,192-token) GPU hot KV cache. Prompts ≤8K prefill at full speed (~3,650 tok/s), while cold prefills >8K (such as the 33.6K × 4 test) thrash the 2,048-group direct-mapped cache during `qsa::cache_fetch_pf` (~530 tok/s). A shared 32K GPU prefill scratch cache (since prefill runs on one slot at a time) would restore full ~4,000 tok/s cold prefill at 32K–128K.

## Concurrent MTP Sweep Experiment (Why `mtp=0` Wins at 4 Slots)

We prototyped batched speculative verify (`MMAX=16`, per-slot MTP KV caches) and swept `mtp = 0..4` across 2 and 4 concurrent 128K sessions (`g4u5d5-i8g64`, 128 tokens/slot):

| Config | Verify Batch (`B`) | VRAM (128K ctx) | Acceptance | Tok / Round | Aggregate | Per-Slot | vs `mtp=0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`slots=4, mtp=0`** | 4 | **22.33 GiB** | — | 1.00 | **279.7 tok/s** | **69.9 tok/s** | 1.00× |
| `slots=4, mtp=1` | 8 | 23.68 GiB | 81.8% | 1.83 | 284.2 tok/s | 71.0 tok/s | +1.6% (+1.35 GiB) |
| `slots=4, mtp=2` | 12 | 23.74 GiB | 66.9% | 2.34 | 260.8 tok/s | 65.2 tok/s | **-6.8%** |
| `slots=2, mtp=0` | 2 | 22.01 GiB | — | 1.00 | 221.3 tok/s | 110.7 tok/s | 1.00× |
| **`slots=2, mtp=1`** | 4 | **23.09 GiB** | **91.0%** | **1.92** | **264.5 tok/s** | **132.2 tok/s** | **+19.5%** |
| `slots=2, mtp=2` | 6 | 23.21 GiB | 75.5% | 2.51 | 260.0 tok/s | 130.0 tok/s | +17.5% |
| `slots=2, mtp=3` | 8 | 23.34 GiB | 68.7% | 3.05 | 259.9 tok/s | 130.0 tok/s | +17.4% |
| `slots=2, mtp=4` | 10 | 23.46 GiB | 56.7% | 3.28 | 256.9 tok/s | 128.4 tok/s | +16.1% |

**Takeaway:** Across every regime (`1 slot + MTP-6`, `2 slots + MTP-1`, `4 slots + MTP-0`), Qwen4-35B-A3B hits the same **~280–295 tok/s aggregate MoE-bandwidth ceiling** on the RX 7900 XTX. At 4 slots, `mtp=0` already saturates that ceiling with 1.35 GiB less VRAM and 100% bit-exactness, so `exp-concurrent` keeps `--mtp` disabled for `--slots > 1`.

## Usage

```bash
python tools/serve.py /path/to/qwen4-35b-a3b-g4u5d5-i8g64.scoria \
  --engine-bin build-pf/scoria-serve \
  --slots 4 --ctx 131072 --kv 8 --port 8090
```
