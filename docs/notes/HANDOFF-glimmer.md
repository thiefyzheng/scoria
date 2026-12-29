# Glimmer 1.5 handoff for agy

Continue in `/home/weizhenghuang/qwen4/scoria` on this machine. The tuning
commit is `24ef14d` on local main. Start with `git status --short`. The
Glimmer port was already in progress when tuning began. The commit tracks
the previously untracked implementation files that were edited. The rest
of the port remains in this working tree, including model headers, CMake,
GGUF loader, sampling, runner, server, tokenizer, vision and Python tests.
Preserve those files. A clean checkout of the tuning commit alone cannot
build Glimmer. Review the remaining integration with the owner before
publishing or moving to a fresh checkout. Nothing was pushed.

## Next experiment

Improve **8K prefill** on the 24 GiB gfx1100. With DFlash and 128 generated
tokens, Scoria took 12.66 s vs RDNA's 9.49 s. Scoria generated faster
(77.3 vs 65.2 tokens/s) but processed the prompt at 744 vs 1087 tokens/s.
At 512 tokens Scoria finished first. Keep adaptive verification enabled.
Fixed 16 lost about 9 tokens/s at 8K.

1. Preserve the current tuned binary as your baseline. The directories
   build/pre-verify-tune and build/pre-glimmer-tune-20261229 are older.
   Build candidates separately with the existing CUDA option for vision.
2. Instrument `GlimmerModel::Impl::forward_layers` in src/glimmer_model.cpp
   with HIP events on its stream. Aggregate after synchronization. Separate
   global and sliding-window attention, projection GEMMs, FFN, and capture.
   Compare early vs late chunks. The attention gap is a hypothesis.
3. Sweep --prefill 128, 256 and 512 on scoria-run at both prompt lengths.
   Check memory and token parity. Inspect gqa_attn_gated and attention_wave
   in src/kernels/glimmer.h if attention dominates. Multi-row split-K is
   limited to 16 contiguous rows and 32 partials per head. Large prefill
   chunks use a different path. Preserve causal masking and ring wrap.
4. Recheck target-only and draft performance, GPU rewind and the 512-token
   workload. Report numerical changes, acceptance and wall time. The old
   Qwen prefill handoff targets a different architecture.

## Local commands

Run from the Scoria root. The current service owns most GPU memory.
Coordinate downtime before GPU model tests. Use the HTTP unload/load
endpoints to keep the transient systemd unit and vision settings intact.
Stopping the unit removes its definition. A live request can reload weights.

```bash
MODEL=$(realpath ../Muse*/Muse*gguf)
DRAFT=$(realpath ../Muse*/dflash*gguf)
work=$(mktemp -d)
cp build/scoria-run "$work/baseline"
cmake -S . -B "$work/build" -G Ninja -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSCORIA_CUDA=ON
cmake --build "$work/build" -j 4 --target scoria-run scoria-serve test_glimmer
../venv-conv/bin/python bench/glimmer_prompts.py "$MODEL" ../data/wiki.test.raw "$work"
python3 -m pytest -q tests/py/test_glimmer_ab.py tests/py/test_glimmer.py
curl -fsS http://127.0.0.1:8090/health
```

During a benchmark window with the server idle, run in the same shell.

```bash
(
  set -e
  trap 'curl -fsS -X POST http://127.0.0.1:8090/load' EXIT
  curl -fsS -X POST http://127.0.0.1:8090/unload
  "$work/build/test_glimmer"
  python3 bench/glimmer_ab.py --baseline "$work/baseline" \
    --candidate "$work/build/scoria-run" --pack "$MODEL" --dflash "$DRAFT" \
    --ids-file "$work/glim8192.ids" --ctx 9216 --prefill 256 --gen 128 \
    --runs 3 --json "$work/ab.json"
)
curl -fsS http://127.0.0.1:8090/health
```

The opt-in test_glimmer_gpu_rewind uses GLIMMER_MODEL and GLIMMER_DRAFT
and hardcodes build/scoria-serve. Point a test copy at your candidate
before interpreting results. The live server last answered OK with
ctx 524288, DFlash, and vision on the 5060m. If the transient unit is
lost, the prior command from this directory was:

```bash
systemd-run --user --unit=scoria-glimmer --working-directory="$PWD" \
  "$(realpath ../venv-conv)/bin/python" -u tools/serve.py "$MODEL" \
  --ctx 524288 --model-id muse-glimmer-1.5-30b --vision --vision-device 5060m \
  --mmproj "$(realpath ../Muse*/mmproj*gguf)" --dflash "$DRAFT"
```

## Evidence

[Results and reproduction](../GLIMMER-PERFORMANCE.md) and
[42 measurements](../glimmer-engines.csv) cover the two HIP forks and
Scoria. Avalon required a pre-tokenizer override for raw ID inputs.
Sequences differed across engines. Compare each candidate to its own
baseline. Scoria's three server modes matched on both prompts. The
verification change took 41.60 to 37.04 ms per step and 99.9 to 111.8
tokens/s in a separate 256-token CLI test. GPU tests now include partial
WMMA tiles and exact top-16 selection. Keep the two benchmarks distinct.
