# Benchmark: Combined RTX 5060M Vision + Prefill Offload (`exp-5060m-combined`)

**Setup:** BIOS in `Switchable Graphics` (Intel Arc iGPU drives display; **7,756 MiB free** on RTX 5060M, **23.96 GiB free** on RX 7900 XTX).
End-to-end HTTP benchmarks via `tools/serve.py` (`--ctx 32768 --mtp 6 --vision-mode bf16 --cache-mb 0`, cold requests).

## Path A (Resident) vs Path B (Dynamic Swap)

| Workload | Baseline (XTX-only + Resident Vision) | Path A: 12L 5060M + Resident Vision (`swap=0`) | Path B: 14L 5060M + Dynamic Swap (`swap=3`) |
|---|---:|---:|---:|
| **5060M Idle VRAM (used / free)** | 1,058 / 6,710 MiB | **7,394 / 375 MiB** | 7,376 / 392 MiB |
| **Vision Short #1 (cold, 297 tok)** | 255.6 + 145.5 = **401.1 ms** | 242.2 + 182.9 = **425.1 ms** | 1,210.1 + 178.8 = **1,388.9 ms** *(1st D2H backup)* |
| **Vision Short #2 (steady, 291 tok)** | 240.9 + 137.8 = **378.7 ms** | 237.5 + 158.1 = **395.6 ms** | 532.7 + 159.6 = **692.3 ms** *(+295 ms swap)* |
| **Vision + 8K (9,089 tok) TTFT** | 241.5 + 2,735.8 = **2,977.3 ms** | 236.6 + 2,336.0 = **2,572.6 ms** (**-13.6%**) | 544.2 + 2,269.9 = **2,814.1 ms** (-5.5%) |
| **Text 8K (8,827 tok)** | 2,616.4 ms (**3,374 tok/s**) | 2,190.8 ms (**4,029 tok/s**, **+19.4%**) | 2,129.3 ms (**4,146 tok/s**, **+22.9%**) |
| **Text 32K (32,587 tok)** | 10,046.2 ms (**3,244 tok/s**) | 8,178.7 ms (**3,984 tok/s**, **+22.8%**) | 7,897.2 ms (**4,126 tok/s**, **+27.2%**) |

*(Note: `scoria-serve --mtp 6` prefills the MTP draft layer alongside the main model, so absolute tok/s includes MTP prefill overhead; without MTP, 10–14 layers on 5060M run at ~5,550–6,000+ tok/s.)*

## Takeaways
- **Path A (12L + Resident Vision)** wins on interactive multimodal workloads (`Vis-Short`: 396 ms vs 692 ms; `Vis+8K`: 2,573 ms vs 2,814 ms) with zero swap latency and **+22.8%** faster 32K text prefill.
- **Path B (14L + Dynamic Swap `k=3`)** adds another **+3.6%** on pure text prefill (**+27.2%** over baseline at 32K) at a steady-state cost of **+295 ms** per image request (~235 ms BF16 reload + ~60 ms PCIe 5.0 layer resume).
- All three configurations produced exact shape recognition and OCR (`SCORIA 42`) on the 512×512 test image.
