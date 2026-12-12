# Prototype: Host-RAM QSA KV Streaming up to 1M Context (`exp-kv-stream`)

## Architecture
Exploits Qwen4-35B-A3B's QSA (Indexed Sparse Attention, 10 QSA layers + optional 1 MTP layer, top-512 groups = 2,048 tokens attended per step):

- **Mapped Pinned Host RAM (`hipHostMallocMapped`):** Stores the full INT8 KV cache (`H_K8`, `H_V8`, `H_Ks`, `H_Vs`) for up to **1,048,576 (1M) tokens** (~10.6 GiB for 10 QSA layers, ~11.7 GiB with MTP).
- **XTX VRAM:**
  - `Ik` indexer keys stay 100% resident in VRAM (`640 MiB` at 1M ctx across 10 QSA layers) so `index_scores` and `select_topk2` stay fully on-GPU.
  - A **direct-mapped GPU hot-group cache** (`SCORIA_KV_CACHE_G`, default `8,192` groups = `32,768` tokens/layer, ~350 MiB total across 10 QSA layers) with a race-free `tag[cache_g]` array (`atomicExch(-2)` claim protocol).
  - `qsa::cache_fetch` / `qsa::cache_fetch_pf` runs right after `select_topk2` (100% HIP-graph compatible, zero CPU-GPU sync). Any slot collision seamlessly falls back to mapped host RAM in `attn_partial` / `qsa_attn_pf` — **bit-for-bit exact**.
- **1M `select_topk2`:** Added a streaming radix-select path inside `qsa::select_topk2` for `ng > 65,536` groups (> 256K tokens), removing the 256K context cap.
- **Activation:** Automatic for `--ctx > 131072`, opt-in via `--kv-stream` or `SCORIA_KV_STREAM=1`, or via named quality/VRAM profiles (`--profile q5-stream` / `--profile q5k-max`).

## Quality Profiles (using freed VRAM headroom)
| Profile | Pack (`convert.py --profile`) | Runtime (`serve.py` / `scoria-run` / `scoria-serve`) | Target VRAM |
|---|---|---|---|
| **`q5-stream`** *(all-rounder)* | `g5u5d5-i8g64` (all-`q5g64` experts, 5.25 bpw) | `--kv-stream`, FP16 KV (INT8 if `--ctx > 524288`), `kv_cache_g=8192`, default 256K ctx | ~22.9–23.2 GiB |
| **`q5k-max`** *(max quality)* | `Q5_K` experts (`--experts-gguf`, 5.50 bpw) + `i8g64` dense | `--kv-stream`, INT8 KV, `kv_cache_g=4096` (16K-tok cache), default 256K ctx | ~23.5 GiB |

## Measured Results (`qwen4-35b-a3b-g4u5d5-i8g64.scoria`, RX 7900 XTX 24 GiB)

### 1. Real 8K Prompt (`--ctx 16384 --prefill --gen 64`)
| Mode | XTX VRAM | Prefill (8K) | Decode (64 tok) | Logits Max Diff | 64-Tok Match |
|---|---:|---:|---:|---:|---|
| VRAM-only INT8 KV | 21.46 GiB | 4,549.4 tok/s | 156.1 tok/s | — | — |
| **Host-RAM Stream INT8 KV** | 21.63 GiB | **4,185.3 tok/s (92.0%)** | **153.5 tok/s (98.3%)** | **`0.000000e+00`** | **64 / 64 exact** |
| VRAM-only FP16 KV | 21.61 GiB | 4,659.8 tok/s | 157.3 tok/s | — | — |
| **Host-RAM Stream FP16 KV** | 21.92 GiB | **4,569.8 tok/s (98.1%)** | **155.4 tok/s (98.8%)** | **`0.000000e+00`** | **64 / 64 exact** |

### 2. Context Scaling up to 1,048,576 (1M) Tokens (`--seek`, 64 single-token decode steps, no MTP)
*(Note: `--seek` fills `Ik` with pseudo-random noise, causing worst-case random top-512 group churn every step; real text has ~98% step-to-step group locality.)*

| Context (`--ctx`) | Position (`--seek`) | Mode | XTX VRAM Used | Decode (single-tok, no MTP) |
|---:|---:|---|---:|---:|
| 65,536 | 65,000 | VRAM-only INT8 | 22.01 / 23.98 GiB | 137.5 tok/s |
| 65,536 | 65,000 | **Host-RAM Stream INT8** | **21.68 / 23.98 GiB** | 116.8 tok/s |
| 262,144 (256K) | 260,000 | **Host-RAM Stream FP16** | **22.09 / 23.98 GiB** | **118.0 tok/s** |
| 262,144 (256K) | 260,000 | **Host-RAM Stream INT8** | **21.80 / 23.98 GiB** | 103.2 tok/s |
| 524,288 (512K) | 520,000 | **Host-RAM Stream INT8** | **21.96 / 23.98 GiB** | 86.8 tok/s |
| **1,048,576 (1M)** | **1,000,000** | **Host-RAM Stream INT8** | **22.28 / 23.98 GiB** | **74.8 tok/s** |
