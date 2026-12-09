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
  "converter": {"source": "...", "experts": "q4g32", "dense": "i8g64", "ple": "q8_0", "rounding": "rtn", "layers": null},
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
| `i8g{G}` (G = 32/64/128) | `[N, K]` | `codes` int8 `[N][K]`, `scales` f16 `[N][K/G]` | `w[n,k] = codes[n,k] · scales[n, k/G]`, scale = amax(group)/127 |
| `i8g{G}_t` | `[N, K]` | `codes` int8 `[K][Np]`, `scales` f16 `[K/G][Np]` | transposed; N padded to `Np` (multiple of 16) with zeros. For the split-K hc_down partials |
| `i8row` | `[N, K]` | `codes` int8 `[N][K]`, `scales` f32 `[N]` | one scale per row (kept for experiments; 2–4× the error of `i8g64`) |
| `q4g32` | `[..., N, K]` | `codes` u8 `[..., N, K/2]`, `scales` f16 `[..., N, K/32]` | int4 per group of 32 along K. Byte j of a row holds elements 2j (low nibble) and 2j+1 (high nibble) as u = q + 8; `w = (u − 8) · scale`. Scale = m/−8, m = the group's signed value of largest magnitude (the GGUF Q4_0 rule; only the nibble order differs) |
| `q5g64` | `[..., N, K]` | `codes` u8 `[..., N, K/2]`, `hbits` u8 `[..., N, K/8]`, `scales` f16 `[..., N, K/64]` | int5 per group of 64 along K, stored u = q + 16 (0–31): low nibbles exactly as `q4g32` `codes`, high bits as a bit plane (bit j of byte b = element 8b + j). `w = (u − 16) · scale`; scale = m/−16 (f16), q = round(x/scale) clamped to [−16, 15]. 5.25 bpw |
| `q8_0` | `[R, K]` | `data`: per row K/32 blocks of {f16 d, int8 q[32]} (34 B, GGUF Q8_0) | `w = q · d` |

## Default assignment (convert.py)

| tensors | enc | res |
|---|---|---|
| routed experts `experts.gate_up_proj` `[256, 1024, 2048]` (rows 0–511 gate, 512–1023 up), `experts.down_proj` `[256, 2048, 512]` | `q4g32` | gpu |
| routed experts, mixed formats (`convert.py --expert-gate/--expert-up/--expert-down`): when gate and up differ, `experts.gate_proj` `[256, 512, 2048]` and `experts.up_proj` `[256, 512, 2048]` replace `gate_up_proj` | e.g. gate `q4g32`, up/down `q5g64` | gpu |
| attention / GDN / shared-expert / PLE key+value / hc up / MTP fc / `lm_head` matrices | `i8g64` | gpu |
| `*.down_inject` (merged, below), `hyper_connection_mixer.input_mix_weight_down` | `i8g64_t` | gpu |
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
