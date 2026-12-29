# Adding a model to Scoria

Start in the Scoria repository root. Read [DESIGN.md](DESIGN.md) and check
`git status --short`, including untracked files. Preserve work in progress.
Use a separate build directory when a server is live. Check GPU use and
free memory before loading weights. Leave the live process and its binaries
alone unless the operator authorizes downtime.

## 1. Identify the smallest change

Read GGUF metadata and tensor descriptors before allocating device memory.
Record the source revision, quantization, tokenizer, chat template and reference
implementation. Inspect the target, draft and projector separately. File names
are unreliable architecture identifiers.

- If the architecture and tensor layout already work, test the new checkpoint
  first. A tokenizer or template difference can often stay in Python.
- If only a quantization is new, extend the loader and kernel dispatch. Compare
  dequantized rows against a trusted implementation before testing generation.
- For a new forward pass, trace an existing model end to end. For example,
  `rg -n 'muse-glimmer|GlimmerModel|GlimmerStream' src tools tests`.
  Check the actual reference graph for every operation. Glimmer's embedding
  normalization, gated attention and post norms are model-specific.

Save a small reference fixture with exact input IDs, first generated IDs and
top logits at selected positions. Use the same weights and deterministic
settings. Include a multi-turn prompt. Keep weights and private prompts out
of version control.

## 2. Load and validate weights

1. In `src/gguf_loader.cpp`, trace metadata selection, architecture dispatch,
   tensor mapping, conversion and upload. Add fields to the metadata reader
   before consuming them. Check `src/gguf_loader.h` and `peek_arch`.
2. Make a mapping table for each tensor family with GGUF name, dimensions,
   quant type, internal name, layout and host/device ownership. Check tied
   embeddings, mixed formats, fused projection order and missing biases.
   For native packs also consult [FORMAT.md](FORMAT.md).
3. Reject unsupported head dimensions, quant block alignment, incompatible
   drafts and missing tensors with actionable errors before launching kernels.
   Test a malformed fixture. Check size calculations with 64-bit arithmetic.
4. Budget weights, scratch, logits, draft and KV separately. For equal K/V
   dimensions, KV bytes per layer equal slots × stored positions × KV heads
   × head dimension × 2 × bytes per element. Include ring guards, chunk
   overlap and any cache reservations. Measure peak usage during loading too.

## 3. Establish target-only correctness

Implement the simplest correct one-token path first. See
`src/glimmer_model.{h,cpp}`, `src/kernels/glimmer.h` and `src/scoria_run.cpp`.
Register sources and HIP language properties in `CMakeLists.txt`. Keep optional
CUDA and vision dependencies out of the base build.

Compare embeddings, layer zero, an intermediate residual, final norm and logits.
At the first divergence check tensor orientation, norm epsilon, residual order,
RoPE pairing and scaling, KV head mapping, masks, output scaling and softcap.
Report maximum absolute error and top-ID agreement. Inspect near ties before
setting a tolerance. Plausible prose alone cannot establish parity.

Add chunked prefill and compare with repeated single steps. Test lengths 1,
15/16/17, chunk size ±1, two chunks plus a tail, window wrap and the context
limit. Verify future tokens cannot affect earlier rows. Keep pinned buffers
alive until their copies complete. Test independent slots with different
positions and compare each with a fresh session.

## 4. Connect serving and optional features

- In `src/scoria_serve.cpp` trace model selection, request protocol, sampling,
  cache reuse, cancellation and reset. Reject unsupported flags explicitly.
  Compare a reused prefix, a changed suffix and a rewind against cold runs.
- In `tools/serve.py` check model ID, tokenizer selection, prompt rendering,
  stops, streaming and non-streaming output. See `tools/gguf_tokenizer.py`.
  Compare rendered IDs with the reference, including BOS/EOS and special
  tokens. Split reasoning delimiters, Unicode and tool calls across chunks.
  Verify JSON types, finish reasons and no duplicate output on flush.
- Add speculative decoding after target parity. Trace `src/glimmer_dflash2.cpp`
  for capture, injection and verification. Test immediate rejection, full
  acceptance, partial final blocks and rewind after ring wrap. Only committed
  positions may affect the next step. Compare greedy IDs with target-only.
- For vision follow [GLIMMER-VISION.md](GLIMMER-VISION.md). Check placeholder
  count, embedding width, image order, projector mismatch and text-only use.

## 5. Build and verify

Example for gfx1100 with the existing Glimmer regression tests. Substitute
the architecture and add equivalent tests for the new model.

```bash
cmake -S . -B build-model -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSCORIA_CUDA=OFF
cmake --build build-model -j 4 --target scoria-run scoria-serve test_glimmer
python3 -m pytest -q tests/py
build-model/test_glimmer
```

On an available GPU, set MODEL to the local target GGUF and IDS to a file
of valid comma-separated token IDs. These commands exercise Glimmer's two
prompt paths. Check the new architecture implements the same CLI semantics.

```bash
build-model/scoria-run "$MODEL" --ids-file "$IDS" --ctx 8192 --gen 64
build-model/scoria-run "$MODEL" --ids-file "$IDS" --ctx 8192 --prefill 256 --gen 64
```

Use a prompt that leaves room for generation. Run the server smoke tests
against the new build and check which binary each integration test launches.
Report skips separately. Recheck an existing architecture and any supported
optional build.

## 6. Measure and hand off

Keep a baseline binary. Alternate baseline and candidate with identical IDs,
context, cache state, sampling, output length and GPU settings. Warm up first
and report medians and ranges over at least three measured runs.

| Workload | Record |
| --- | --- |
| Cold load and warm restart | Load time, peak host RAM and VRAM |
| Short and long prefill | Prompt tokens/s, time to first token, chunk size |
| Target decode and speculative decode | Generated tokens/s, accepted length, draft/verify/inject time |
| Long context and concurrent slots | Per-request latency, aggregate throughput, memory |
| Prefix reuse and vision if supported | Cache hit length, image encode time, end-to-end latency |

Record exact commands, hardware, compiler, revision, fixture identity, numerical
differences, unsupported options and rollback instructions. Separate kernel
timings from model throughput. Update README support claims only for verified
combinations.
