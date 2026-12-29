# Muse Glimmer 1.5 on ROCm

Build Scoria with HIP for gfx1100 and install the Python requirements. The
server reads the tokenizer and chat template from the target GGUF. The
following command uses the two files tested on a 24 GiB RX 7900 XTX.

```bash
python tools/serve.py /models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --dflash /models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --ctx 524288 --model-id muse-glimmer-1.5-30b --no-vision
```

Connect an OpenAI chat completions client such as Pi to
`http://127.0.0.1:8090/v1`. The Glimmer path supports text and ATEM tools.
Omit `--dflash` to run target-only decoding. The 512K allocation leaves
little room for other GPU workloads. Reduce `--ctx` if allocation fails.

DFlash generates a 16-token block. The server starts verification at eight
positions and adapts to recent acceptance and time per token. For profiling,
set `SCORIA_GLIMMER_VERIFY` to a fixed width from 1 through 16. Width 1 skips
drafting while keeping the drafter cache current. Sampling with top-k up to
64 transfers only candidate values and IDs during verification.

The worker retains one live token sequence. Reuse requires a matching
token prefix and valid sliding-window history in both the target and drafter.
It replays at least one token to recover logits. Long rewinds, changes near
the start of the prompt, and switching sessions may require a full prefill.
The Qwen disk cache and thought-budget control do not apply to Glimmer.

To run the optional GPU test, set `GLIMMER_MODEL` and `GLIMMER_DRAFT`
to the absolute GGUF paths and run `pytest -q tests/py/test_glimmer.py`
with the GPU free. The test uses the worker in `build/`.
