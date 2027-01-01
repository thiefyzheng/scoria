# Nano coding-agent latency investigation

## Session

Scoria 98872cf, UD-Q4_K_XL, 524288 context, automatic KV, high effort,
7900 XTX with four expert layers on the RTX 5060 Laptop GPU. Four completed
requests after the health check. An in-flight request at shutdown has no
complete timing record. Request logs contain counts, so the exact agent
inputs were unavailable for replay.

| Prompt | Reused | New | Prefill s | Generated | Decode s | Wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1347 | 0 | 1347 | 33.42 | 68 | 1.73 | 35.15 |
| 1439 | 1414 | 25 | 0.73 | 271 | 6.88 | 7.62 |
| 1727 | 1439 | 288 | 6.48 | 928 | 24.86 | 31.35 |
| 2759 | 1727 | 1032 | 23.72 | 139 | 3.88 | 27.60 |

Prefill took 64.35 of 101.72 seconds. Two requests reused the previous
prompt length exactly. Check for differences between emitted IDs and the
serialized assistant turn on the next request, including tool call formatting
and reasoning retention. The counts alone cannot identify the mismatch.
Only reuse verified identical tokens and image spans. A second checkpoint
at the end of the assistant turn cannot recover a mismatch earlier in that turn.

## Baseline before batched prefill

Run from the Scoria checkout in its ML environment. The default prompt
takes BOS and 511 tokens of a review request and tools/serve.py at 98872cf.
The benchmark uses two full prefills in one process with prefix reuse off,
64 greedy outputs and 63 timed decode steps. The expert cache survives into
the second pass. Per-step cache tracing would disable paired prefill.

```bash
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
export SCORIA_NANO_PREFILL_ROWS=0
python bench/nano_code.py "$model" --ctx 524288 --layers 4
python bench/nano_code.py "$model" --ctx 524288 --layers 0
python bench/nano_code.py "$model" --ctx 8192 --layers 4 --llama "$hip_server" --extra -t 8 -tb 8
```

| Context limit | 5060M layers | XTX expert slots | First prefill tok/s | Second prefill tok/s | First decode tok/s | Second decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 524288 | 4 | 2476 | 43.8 | 47.6 | 41.3 | 40.2 |
| 524288 | 0 | 2476 | 39.9 | 41.9 | 34.8 | 36.3 |
| 8192 | 4 | 5140 | 53.6 | 61.8 | 52.0 | 50.8 |

These are short prompts at different allocation limits. They do not measure
throughput after filling 512K. First-pass XTX expert hit rate across prefill
and decode rose from 78.1% to 89.0% at the smaller limit with four RTX layers.
The 512K runs produced differing greedy output hashes between passes.
Measure prefill on fixed input IDs separately from decode and investigate
CPU/GPU expert numerical differences before treating a faster path as equivalent.

## Original optimization order

The first two steps are implemented for tiles up to 64 rows. See [XTX results](../NANO.md#batched-prefill-and-grouped-experts).

1. Build a layer-by-layer prompt path. In src/nano.cpp the prefill loop calls
   step_no_head for at most two rows. The MoE loop waits on ev_latent for
   each row, and the four RTX layers also call cu->sync per row. With 28 MoE
   layers, a 512-token prefill reaches 14,336 host waits and 2,048 RTX
   synchronizations. These are counts of calls, not measured stall time.
   Time routing, host waits, transfers, recurrent updates and matrix products
   before attributing elapsed time to any one component.
2. Start with 32/128/512 rows. Batch the independent projections and shared
   FFN. Keep recurrent updates ordered and mask future positions. Group
   routed rows by expert, reuse each weight tile for multiple rows and
   dispatch CPU misses and RTX work in batches. Split at checkpoint and
   cancellation boundaries. Compare logits, greedy IDs and tool parsing
   with the existing path on odd lengths and across the 2048 transition.
3. Grow KV and index storage in pages on demand. Retain the requested 512K
   limit and return expert slots as the conversation grows. Test FP16 KV
   separately since reduced precision could change sparse selection.
4. Measure first token and complete turn latency for tool results and retries.
   Only then evaluate speculative decode against matched sampling settings.
   Doubling decode alone saves about 19 seconds on this trace. Quadrupling
   prefill alone saves about 48 seconds, holding the generated tokens fixed.

## Local RDNA llama.cpp baseline

HIP build 236bc7c, default fit, 8192 context, eight CPU threads and eight
batch threads. The same saved prompt IDs were replayed separately after
the expert-cache configuration timed out loading at 150 seconds. First
pass took 97.20 s for prefill and ran at 6.74 tok/s decode, with heavy
disk reads. Second pass took 3.234 s for prefill (158.3 tok/s) and ran at
9.18 tok/s decode. Both greedy output hashes matched the second 512K
Scoria pass. Treat the second pass as a warm baseline only. Scoria had
the additional 5060M. These are whole-system results.
