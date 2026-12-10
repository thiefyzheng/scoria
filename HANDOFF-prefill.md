# Handoff: prefill optimization (overnight run)

You are picking up **scoria**, a standalone C++/HIP inference engine for **Qwen4-35B-A3B** on one **RX 7900 XTX**
(gfx1100, RDNA3, 24 GB, ~960 GB/s; Linux, ROCm). Decode is mature (~174 tok/s plain, 220–290 tok/s with MTP
speculative decoding). **Prefill is the weak spot. Make it fast.**

## 0. Before you touch anything

1. Everything from the previous session is committed and pushed on `main` (hc/route fusion, KV budget, K-quant
   experts, chat UI). Start your own branch: `git checkout -b prefill`. Commit there. Do not commit to `main`
   directly, and push only under the rule in section 5.
2. **The GitHub repo is public.** Everything you commit may end up visible to anyone, so:
   - Never commit secrets, tokens, personal data, local logs or large binaries (packs, dumps, `.bin`, `.npz`).
   - Never hard-code home-directory paths (`/home/<user>/...`) in code or scripts. Python code resolves the workspace
     (models, llama.cpp, data: the directory above the repo) as
     `WS = os.environ.get("SCORIA_WORKSPACE", <repo parent>)`, as in `convert/convert.py`. Shell scripts use
     `S=$(cd "$(dirname "$0")/.." && pwd); WS=${SCORIA_WORKSPACE:-$(dirname "$S")}`. Follow the same pattern.
   - Only push when section 5's publishing rule allows it. Until then your commits stay local on `prefill`.
3. Ignore `build/` (the production binary). Build into `build-pf/`:
   `cmake -S . -B build-pf -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build-pf -j 12`
4. The GPU is shared with a production server (`tools/serve.py` on port 8090, which runs `build/scoria-serve`). It
   holds about 21 GB of VRAM, so you **must stop it** to test:
   `for p in $(pgrep -x python); do tr '\0' ' ' < /proc/$p/cmdline | grep -q tools/serve.py && kill $p; done`
   Do **not** use `pkill -f` or `pgrep -f` with that pattern: it matches your own shell and kills it. At the end of
   the night, **restart it** exactly like this:
   ```
   cd ~/qwen4/scoria && setsid nohup ~/qwen4/venv-conv/bin/python tools/serve.py \
     ~/qwen4/packs/qwen4-35b-a3b-g4u5d5-i8g64.scoria --port 8090 --ctx 65536 \
     "--engine-args=--mtp 6 --draft-vocab $HOME/qwen4/ref/basalt/data/draft-vocab/qwen4-mtp.txt" \
     > /tmp/scoria-serve.log 2>&1 < /dev/null & disown
   ```
   It keeps using `build/`; do not rebuild `build/` unless you are certain your change is correct.
5. **Hardware: do not change clocks, voltages or power limits.** The VRAM clock is deliberately at 1350 MHz; leave
   it alone.
6. Read `DESIGN.md`, `FORMAT.md` and `MORNING.md` for the architecture. The model code is `src/model.cpp`. The
   kernels are in `src/kernels/`.

## 1. Where prefill stands

- `src/spec.h`, `Generator::prefill()`, feeds the prompt in chunks of **M = 8** through `Model::step_batch()`. That
  is the batched *decode* path used for MTP verification (`enqueue_batch` / `layer_b` in `model.cpp`, `MMAX = 8`).
  It is a set of GEMV-like kernels that stream every weight once per 8 tokens.
- **Measured baseline:** 1024 code tokens in 2.39 s = **429 tok/s** (18.65 ms per 8-token step). Command:
  `build-pf/scoria-run ~/qwen4/packs/qwen4-35b-a3b-g4u5d5-i8g64.scoria --ids-file ~/qwen4/refout/code1024.ids --quiet --ctx 8192 --batch 8`
- **Reference:** llama.cpp Vulkan does about **2.8K tok/s** prefill on this card with UD-Q4_K_XL. If a llama.cpp
  build is available in the workspace (`llama-bench`), measure it yourself at the same prompt lengths while the
  production server is stopped, and record the numbers.
- **Target:** first **match llama.cpp's prefill** at 1–8K-token prompts; **beating it is welcome**. Anything in
  between is still worth landing. Report where you ended up relative to llama.cpp.
- Why M = 8 is slow: the step is weight-bandwidth bound (about 3 GB of weights per step, and MoE touches up to 64
  distinct experts per 8 tokens), so tokens per weight byte is far too low. Prefill needs **large M (64–512 tokens
  per chunk) and compute-bound GEMMs on WMMA**.

## 2. Model facts you need

- 40 layers: 30 GDN (gated delta-net, linear attention) and 10 QSA (sparse attention with an indexer, top-k
  budget). There is an MTP head after the trunk.
- Hyper-connections: 4 residual streams, rank-256 mixes (`hc.h`). hidden H = 2048; the hc-wide residual is 8192.
- MoE: 256 experts, top-8, expert FFN F = 512, plus a shared expert and a sigmoid shared gate. The router is BF16.
- PLE n-gram hash embeddings on layer 1. The table (20 GB, q8_0) lives in **host RAM** and rows are gathered per
  token on the CPU (`ple_embed_to`).
- Pack formats (`FORMAT.md`, `convert/scoria_pack.py`):
  - dense matrices: `i8g64`, int8 with an f16 scale per 64
  - experts: `q4g32` gate, `q5g64` up/down; the new K-quants `q4k`/`q5k`/`q6k` are not in production yet
  - lm_head: int8
- Determinism matters. The engine is bit-deterministic run to run (fixed-point atomics, fixed reduction orders).
  Prefill output does **not** have to be bit-identical to decode, but it must be deterministic and match quality.

## 3. Suggested plan (ordered by payoff)

1. **Chunked prefill driver.** Add `Model::prefill_chunk(tokens, n, pos0)` for n up to ~256–512, with its own
   activation buffers. Allocate them only while prefilling, and watch VRAM: decode at 64K ctx is tight, and
   `model.cpp` has a KV auto-budget. Keep `step_batch` for MTP verification. Switch `Generator::prefill` to the new
   path for prompts > 16 tokens. The last row's logits and the MTP draft inputs must still be produced exactly as
   now (see `prefill()` in `spec.h`: it calls `mtp_draft` per chunk).
2. **Dense GEMMs on WMMA** (QKV/Z/out projections, shared expert, hc down/up, PLE projections). gfx1100 has
   `v_wmma_f32_16x16x16_f16` and `v_wmma_i32_16x16x16_iu8`. The simplest correct route is to dequantize i8g64 tiles
   to fp16 in LDS and use f16 WMMA with f32 accumulation. The iu8 route (activations quantized per row to int8) is
   faster, but check its quality. lm_head only needs the **last** token of the chunk, so skip the other rows.
3. **MoE as a grouped GEMM.** Route all n tokens, bucket the (token, slot) pairs by expert (a counting sort on the
   GPU), then per expert run gate/up and down GEMMs over its token list. Dequantize expert tiles to fp16 in LDS
   (q4g32/q5g64; also support the new `Ck<FMT>` K-quant formats in `moe2.h` if you can). Weight each output by the
   router weight and scatter-add in a **deterministic order**: write per-(token, slot) outputs, then reduce over
   slots in a fixed order. No float atomics.
4. **GDN: chunked delta rule.** Decode updates the 128×128 state per token. For prefill, use the chunked WY /
   UT-transform form of the gated delta rule (as in flash-linear-attention's `chunk_gated_delta_rule`), with chunks
   of 64. The conv1d (kernel 4) and gating are straightforward. Validate against the per-token path on random
   inputs (`tests/test_gdn.cpp` has a reference); a relative error of ~1e-3 is fine.
5. **QSA attention over the chunk.** Flash-attention-style causal attention for the chunk's queries against the KV
   cache plus the chunk itself, with the indexer top-k selection done per query. Look at how decode does
   it (`qsa.h`) and match its selection semantics exactly. The selection is discrete, so differences show up as KLD.
6. **hc mixes, norms, PLE**: batch them over the chunk. Gather the PLE rows for the whole chunk in one CPU pass,
   then do one upload.
7. Launch overhead matters less at large M, so skip HIP graphs for prefill at first.

Profile before and after each step. `SCORIA_PROFILE=1` inflates per-launch time by about 5.5 µs, and
`bench/*.hip` has microbenchmark templates.

## 4. Correctness gates (run all of them before calling a step done)

- **Logits vs the decode path:** for a 96-token prompt, compare the prefill path's last-row logits, and the
  subsequent greedy continuation, with the current engine. Tools: `--dump FILE` on `scoria-run`,
  `tools/compare_logits.py`, and the ids at `~/qwen4/refout/code1024.ids`. Expected: max |Δlogit| small (fp16/WMMA
  noise) and the same argmax on nearly all positions.
- **Greedy generation** after a 1K-token prompt should match the old path's text for at least the first ~50
  tokens (an occasional near-tie divergence is acceptable; explain it if it happens).
- **Determinism:** two runs give byte-identical dumps.
- **Server end-to-end:** restart the server on your build in a *scratch* port (e.g. `--port 8091`) and run a chat
  request with a long prompt. Check that `prompt_ms` in the response timings dropped and the reply is sane.
- Decode speed must not regress. Check: `scoria-run PACK --ids-file ~/qwen4/refout/code1024.ids --quiet --ctx 8192`
  should give ~170+ tok/s.

## 5. Deliverables for the morning

- Commits on branch `prefill`, each building and passing the gates, with clear messages.
- **Publishing rule.** When prefill is *clearly* faster than the 429 tok/s baseline, every gate in section 4 passes
  on the final state (including no decode regression and a working server), and section 0's public-repo rules are
  met:
  1. Update the prefill line in `README.md` with the measured numbers. Say how it compares to llama.cpp; if prefill
     is still well short of llama.cpp, keep the "work in progress" wording.
  2. Commit, fast-forward `main` to `prefill` (`git checkout main && git merge --ff-only prefill`), and
     `git push origin main`.
  3. Never force-push and never rewrite published history. If the gates don't all pass, push nothing and explain
     why in `PREFILL-RESULTS.md`.
- A short `PREFILL-RESULTS.md`: tok/s at prompt lengths 512 / 2K / 8K / 32K before → after, which steps landed,
  what was tried and failed (with numbers), and open issues.
- The production server **running again** on port 8090 (command in section 0), still on `build/`.

## 6. Things that went wrong before (don't repeat them)

- Spin-wait chaining between *separate* kernel launches can hang the GPU. Cross-block waits inside one kernel are
  safe only when the waiters are higher-id blocks than the producers (AMD dispatches blocks in order).
- Register caps (`waves_per_eu`) on big kernels caused spills and were slower.
- At 64K ctx with MTP, the server once segfaulted from running out of VRAM. Any new prefill buffers must be counted
  in the KV auto-budget in `model.cpp` (search `kv8_ =`), or sized to fit the free memory left after load.

## 7. Side context: K-quant experts (in progress, not your task)

- `--experts-gguf PATH` in `convert/convert.py` builds a pack whose routed experts are Unsloth UD-Q4_K_XL's own
  Q4_K/Q5_K/Q6_K blocks, repacked. The result is `~/qwen4/packs/qwen4-35b-a3b-udq4kxl-i8g64.scoria`.
- The kernels decode these formats via `Ck<FMT>` in `moe2.h`. Single-token and batched outputs are bit-identical.
- Decode is 155 tok/s vs 174 for the q5 pack, so it still needs kernel tuning. Expected quality: KLD ~0.042 vs 0.061
  (see `~/qwen4/refout/kld-compare-6x512-wiki.log` and `kld-experts-src-6x512-wiki.log`).
- If your prefill MoE GEMM supports these formats too, great. If not, make sure the q4g32/q5g64 path works and
  leave a clear error for K-quant packs.
