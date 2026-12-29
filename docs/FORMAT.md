# The `.scoria` pack (version 1)

One file per model. Little-endian. Everything a decode step reads is laid out for the gfx1100 kernels, so loading
is mmap + upload, no repacking at start. Writer: `convert/convert.py`; reader/encoders: `convert/scoria_pack.py`.

## Layout

```
offset 0      8 bytes   magic  "SCORIA\0\1"
offset 8      u64       header length H (bytes of JSON)
offset 16     u64       data start D (multiple of 4096)
offset 24     H bytes   UTF-8 JSON header (zero padding up to D)
offset D      data; every part's offset is relative to D and a multiple of 256
```

## Header

```json
{
  "version": 1,
  "config": { ...the checkpoint's config.json... },
  "converter": {"source": "...", "experts": "q5g64", "expert_gate": "q5g64", "expert_up": "q5g64",
                "expert_down": "q5g64", "dense": "i8g64", "experts_gguf": null, "ple": "q8_0", "rounding": "rtn",
                "layers": null},
  "tensors": [
    {"name": "layers.3.self_attn.q_proj.weight", "enc": "i8g64", "shape": [8192, 2048], "res": "gpu",
     "parts": {"codes": [offset, nbytes], "scales": [offset, nbytes]}, "rel_err": 0.0075}
  ]
}
```

`res` is `gpu` (uploaded to the XTX) or `host` (stays in RAM: token embedding, PLE n-gram table, vision, tokenizer).
Names are the checkpoint's names without the `model.language_model.` prefix, plus the merged tensors below.
`rel_err` = RMS(w − dequant(w)) / RMS(w), for diagnostics.

## Encodings

| enc | logical shape | parts | meaning |
|---|---|---|---|
| `bf16`, `f32`, `i64`, `bytes` | any | `data` | raw, row-major |
| `f16` | `[N, K]` | `data` f16 `[N][K]` | raw, row-major. hc `input_mix_weight_up` with `--hc-up f16[@A-B]` (`res` gpu); `down_inject` with `--hc-down f16` (`res` host, `[260, 8192]` not transposed: the engine transposes it to `[8192][272]` at load) |
| `i8g{G}` (G = 32/64/128) | `[N, K]` | `codes` int8 `[N][K]`, `scales` f16 `[N][K/G]` | `w[n,k] = codes[n,k] · scales[n, k/G]`, scale = amax(group)/127 |
| `i8g{G}_t` | `[N, K]` | `codes` int8 `[K][Np]`, `scales` f16 `[K/G][Np]` | transposed; N padded to `Np` (multiple of 16) with zeros. For the split-K hc_down partials |
| `i8row` | `[N, K]` | `codes` int8 `[N][K]`, `scales` f32 `[N]` | one scale per row (kept for experiments; 2–4× the error of `i8g64`) |
| `q4g32` | `[..., N, K]` | `codes` u8 `[..., N, K/2]`, `scales` f16 `[..., N, K/32]` | int4 per group of 32 along K. Byte j of a row holds elements 2j (low nibble) and 2j+1 (high nibble) as u = q + 8; `w = (u − 8) · scale`. Scale = m/−8, m = the group's signed value of largest magnitude (the GGUF Q4_0 rule; only the nibble order differs) |
| `q5g64` | `[..., N, K]` | `codes` u8 `[..., N, K/2]`, `hbits` u8 `[..., N, K/8]`, `scales` f16 `[..., N, K/64]` | int5 per group of 64 along K, stored u = q + 16 (0–31): low nibbles exactly as `q4g32` `codes`, high bits as a bit plane (bit j of byte b = element 8b + j). `w = (u − 16) · scale`; scale = m/−16 (f16), q = round(x/scale) clamped to [−16, 15]. 5.25 bpw |
| `q6g32` | `[N, K]` | `codes` u8 `[N, K/2]`, `hbits` u8 `[N, K/4]`, `scales` f16 `[N, K/32]` | symmetric int6 per group of 32 along K, stored u = q + 32 (1–63): low 4 bits in `q4g32` nibble order, top 2 bits packed 4 per byte (bits 2(j&3)..2(j&3)+1 of byte j/4). `w = (u − 32) · scale`; scale = max\|x\|/31 (f16), q = round(x/scale) clamped to [−31, 31]. 6.5 bpw. `lm_head` with `--head-enc q6g32` (`--profile iq5`) |
| `q8_0` | `[R, K]` | `data`: per row K/32 blocks of {f16 d, int8 q[32]} (34 B, GGUF Q8_0) | `w = q · d` |
| `q4k`, `q5k`, `q6k` | `[..., N, K]`, K % 256 = 0 | `codes` u8 `[..., N, K/2]`, `hdr` u8 `[..., N, K/256, 16]`; `q5k` + `hbits` u8 `[..., N, K/8]`; `q6k` + `hbits` u8 `[..., N, K/4]`, `d` f16 `[..., N, K/256]` | llama.cpp Q4_K / Q5_K / Q6_K superblocks (256 values), repacked by `kq_repack` with the values unchanged. Per 32-element chunk g: q4k/q5k `w = d·sc[g%8]·u − dmin·m[g%8]` (u in [0,16) / [0,32)); q6k `w = d·sc[2j + (e≥16)]·(u − 32)`. `codes` = low 4 bits of u in `q4g32` nibble order; `hdr` = the GGUF block's first 16 bytes (q4k/q5k: f16 d, f16 dmin, 12 B packed 6-bit sc/m; q6k: its 16 int8 scales); `hbits` = bit 4 (q5k), or bits 4 and 5 as two u32 planes per chunk (q6k). 4.5 / 5.5 / 6.5625 bpw |
| `iq5k`, `iq5ks` | `[..., N, K]`, K % 256 = 0 | `codes` u8 `[..., N, K/2]`, `hbits` u8 `[..., N, K/8]`; `iq5k` + `hdr` u8 `[..., N, K/256, 16]`; `iq5ks` + `hdr` u8 `[..., N, K/32]`, `rd` f32 `[..., N]` | ik_llama.cpp IQ5_K / IQ5_KS, repacked by `iq_repack` with the values unchanged. A 5-bit index u per weight into the non-linear int8 grid `IQ5NL` (32 values, +2 when the sub-block's extra bit is set). iq5k, per 16-weight sub-block s: `w = d·(sc6[s] − 32)·IQ5NL[u + 32·e[s]]`, `hdr` = the block's first 16 bytes (f16 d, u16 extra, scales_h[4], scales_l[8]); iq5ks, per 32-weight chunk c: `w = rd·((b[c] & 254) − 127)·IQ5NL[u + 32·(b[c] & 1)]`, `hdr` = the scale byte b per chunk. `codes` / `hbits` as `q5k`. 5.5 / 5.25 + 32/K bpw |

## Expert mixes and profiles

Pack names spell the routed-expert mix as `g{gate}u{up}d{down}`: 4 means `q4g32` and 5 means `q5g64`. The dense
format follows, for example `qwen4-35b-a3b-g5u5d5-i8g64.scoria`.

| mix | `convert.py` flags | expert tensors | bpw |
|---|---|---|---:|
| `g4u4d4` | `--experts q4g32` (default) | merged `experts.gate_up_proj` + `experts.down_proj` | 4.5 |
| `g4u5d5` | `--expert-gate q4g32 --expert-up q5g64 --expert-down q5g64` | split `experts.gate_proj` / `experts.up_proj` + `experts.down_proj` | 5.0 |
| `g5u5d5` | `--experts q5g64` or `--profile q5-stream` | **merged** `experts.gate_up_proj` (one `q5g64` tensor, rows 0–511 gate and 512–1023 up) + `experts.down_proj` | 5.25 |
| K-quant | `--experts-gguf FILE-00001-of-N.gguf` (`--profile q5k-max` requires a Q5_K GGUF) | always split `gate_proj` / `up_proj` / `down_proj`, each `q4k`/`q5k`/`q6k` as stored in the GGUF's `blk.N.ffn_{gate,up,down}_exps` | 4.5–6.56 |
| K-quant / IQ5 from the BF16 checkpoint | `--experts-kq gate=T,up=T,down=T` with T in `Q4_K`, `Q5_K`, `Q6_K`, `IQ5_K`, `IQ5_KS` (+`w`: with `--imatrix`; +`g`: GPTQ blocks from `--gptq-dir`). Per layer: `A@0-19+B@20-39`, single layers `A@5`, one entry without a range for every layer no range names, and `T@mtp` (no `w`/`g`: the MTP layer sees no calibration tokens) for the MTP layer. Every decoder layer must be covered exactly once; `convert.py` checks the recipe, the gate/up pair, `--imatrix` and `--gptq-dir` before it writes anything | split `gate_proj` / `up_proj` / `down_proj`; Q*_K via llama.cpp's quantizer (`ref/ggml_q.py`), IQ5_* via ik_llama.cpp's (`ref/ik_q.py`, `SCORIA_IK_LIB`) | 4.5–6.56 |
| `iq5` (default pack) | `--profile iq5 --imatrix imatrix-mix-v2.pt`: `--experts-kq gate=IQ5_KSw+Q4_K@mtp,up=IQ5_KSw+Q4_K@mtp,down=IQ5_Kw@0-19+IQ5_KSw@20-39+Q4_K@mtp --head-enc q6g32 --hc-up f16@0-9` (each overridable). Needs ik_llama.cpp (`SCORIA_IK_LIB`) and llama.cpp (`SCORIA_GGML_LIB`) built as shared libraries | split `gate_proj` / `up_proj` / `down_proj`, `iq5ks` / `iq5k` (MTP layer `q4k`) | 5.31 |

Other converter flags: `--head-enc i8g64|q6g32` (`lm_head`, default `--dense`), `--hc-up dense|f16|f16@A-B` (hc
`input_mix_weight_up` in f16 for every layer or for layers A..B; the final mixer and MTP count as the last layer),
`--hc-down dense|f16` (`down_inject` in f16), `--dense` (default `i8g64`). `--experts-gguf` cannot be combined with
`--experts-kq` or `--profile iq5`.

Gate and up are merged whenever they share an encoding, and that includes `g5u5d5`. The MTP layer's experts come
from GGUF block `blk.<n_layers>`. The profiles use the dense format `i8g64` unless `--dense` says otherwise. The engine detects the expert
format per tensor from `enc`, so runtime flags (`--profile`, `--kv-stream`, `--kv-cache-g`) do not change the pack.

## Default assignment (convert.py)

| tensors | enc | res |
|---|---|---|
| routed experts `experts.gate_up_proj` `[256, 1024, 2048]` (rows 0–511 gate, 512–1023 up), `experts.down_proj` `[256, 2048, 512]` | `q4g32` (`q5g64` with `--profile q5-stream`) | gpu |
| routed experts, mixed formats (`convert.py --expert-gate/--expert-up/--expert-down`): when gate and up differ, `experts.gate_proj` `[256, 512, 2048]` and `experts.up_proj` `[256, 512, 2048]` replace `gate_up_proj` | e.g. gate `q4g32`, up/down `q5g64` | gpu |
| routed experts from `--experts-gguf`: `experts.gate_proj`, `experts.up_proj`, `experts.down_proj` | `q4k` / `q5k` / `q6k` | gpu |
| routed experts from `--experts-kq` / `--profile iq5`: `experts.gate_proj`, `experts.up_proj`, `experts.down_proj` | `iq5ks` / `iq5k` / `q4k` / `q5k` / `q6k` per layer | gpu |
| attention / GDN / shared-expert / PLE key+value / hc up / MTP fc / `lm_head` matrices | `i8g64` (`lm_head` `q6g32` and hc up of layers 0–9 `f16` with `--profile iq5`) | gpu |
| `*.down_inject` (merged, below), `hyper_connection_mixer.input_mix_weight_down` | `i8g64_t` (`down_inject` `f16`, host, with `--hc-down f16`) | gpu |
| router `mlp.gate`, `shared_expert_gate`, GDN `in_proj_a/b` | `bf16` | gpu |
| norms, `A_log`, `dt_bias`, conv1d weights | `f32` | gpu |
| `embed_tokens`, vision tower | `bf16` | host |
| `layers.1.ple.ple_embedding.table` | `q8_0` | host |
| PLE hash constants (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) | `i64` | host |
| `tokenizer.json` | `bytes` | host |

## Merged tensors

- `layers.N.{attn,mlp}_hyper_connection.down_inject`: logical `[260, 8192]`, Np = 272.
  Rows 0–255 are `input_mix_weight_down` and rows 256–259 are `block_inject_weight`. The model divides both by
  `hc` after the product, and the kernel applies that division.
- `layers.1.ple.ple_embedding.table` (`[160003584, 128]`): the 128 `ngram_embedding.shard_*` tensors, concatenated
  in shard order. That order matches the row ids `ngram_heads_offsets` produces.
- `experts.gate_up_proj` (`q4g32` or `q5g64`, when gate and up share an encoding): the checkpoint's fused tensor
  as-is. Gate is rows 0–511 and up is rows 512–1023 of each expert, so one fused gate+up kernel reads both halves.

## Direct GGUF loading (streaming in-memory repack)

In addition to `.scoria` packs, `Pack` (`src/pack.cpp` + `src/gguf_loader.cpp`) detects the `GGUF` magic bytes and loads single- or multi-shard (`-00001-of-NNNNN.gguf`) `qwen4exp` GGUF v2/v3 files directly with **zero intermediate files on disk**:

- **Routed experts:** `Q4_K`/`Q5_K`/`Q6_K` are losslessly repacked (`kq_repack`) into `q4k`/`q5k`/`q6k` on the fly during GPU upload; `IQ4_XS`/`IQ4_NL`/`Q4_0`/`Q4_1` are re-encoded to `q4g32`, and other types to `q5g64`.
- **Dense matrices & head:** Dequantized and quantized to `i8g64` (with `down_inject` transposed to `i8g64_t` and GDN V-heads unpermuted from GGUF's `[2, 16]` order back to `[16, 2]`). `output.weight` uses `q6g32` for ≤ 6-bit GGUFs and `i8g64` for `Q8_0`/float.
- **Norms & GDN vectors:** `+1`-baked GGUF norms (`hc_*_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `ple_norm_*`, `nextn.{e,h,hc_head}_norm`, `output_hc_norm`) are un-shifted by `-1.0`; `ssm_a` is inverted via `log(-x)` and V-head unpermuted.
- **Host tensors:** `per_layer_token_embd.weight` is `mmap`ed zero-copy directly from the GGUF shard (`q8_0`, `iq4_nl`, `q5_1`, `f16`, or `bf16`); `token_embd.weight` is decoded once to `bf16` in host RAM (or zero-copy if already `bf16`).
- **Memory & load time:** GPU tensors stream through a 128 MiB pinned staging ring buffer (~15 s for ~22 GiB on 16 CPU threads), with non-PLE GGUF shard pages advised `MADV_PAGEOUT` after upload.

## Related on-disk format: SSD prefix cache (`scoria-serve --cache-dir DIR`)

This is not part of the pack. It is documented here because it is a second persistent binary format.

```
DIR/<16 hex>_<pos>.sckv    one snapshot per cached prompt prefix (FNV-1a of its tokens seeded with pack_sig)
DIR/blocks/<16 hex>.blk    512-token KV block, shared by every snapshot whose prefix contains it
```

- **Snapshot (`.sckv`).** A snapshot starts with `DiskHeaderV2`: magic `SCKV0002`, then `pack_sig`, `pos`,
  `rope_delta`, `kv8`, `has_mtp`, `n_qsa`, `blk_tok` (= 512), `n_blk`, `pinned` and three payload sizes. After the
  header come the token ids (int32), the block hashes (u64), the recurrent state (f32), the last residual (f32) and
  the KV tail blob (the last `pos mod 512` tokens).
- **Block names.** A block is named by a chained FNV-1a hash of every token up to and including it.
- **Pack signature.** `pack_sig` is FNV-1a over the pack path, the pack size and the kv8/MTP flags. A snapshot
  whose signature does not match the current pack is ignored.
- **Startup.** The engine deletes `*.tmp` files left by interrupted atomic writes, along with snapshots older than
  the TTL, and reclaims orphan blocks.
