# Step 2 end-to-end baselines: Qwen3-30B-A3B on M5 (32 GB)

2026-11-28. MLX 0.32.5 / mlx-lm 0.32.2, 4-bit g64, bf16 KV, `generate_step` as shipped (prefill step 2048). llama.cpp `918fe46`, Q4_K_M, f16 KV, `-fa 1`, ubatch 512.

The roofline uses the step-1 measurements: **128 GB/s** and **15.5 TFLOPS**. Bytes come from checkpoint headers (`bench/model_bytes.py`):
- MLX reads **1.71 GB/token** of weights; the GGUF reads **1.92 GB**.
- KV is 98.3 KB/token.

MBU and MFU are computed against each format's own byte count.

Caveats:
- MLX prompts are real code (llama.cpp sources). llama-bench uses random tokens.
- MLX TTFT includes the first decode step (~16 ms). llama-bench prefill doesn't.

Raw data: `results/e2e_mlx.json` and `results/e2e_llamacpp.json`.

## Cold prefill

| S | MLX tok/s | MLX MFU | llama.cpp tok/s | llama.cpp MFU |
|---|---|---|---|---|
| 512 | 1227 | 50% | 1035 | 42% |
| 2048 | **1597** | **71%** | 944 | 42% |
| 8192 | 1240 | 74% | 640 | 38% |
| 16384 | 930 | 75% | 474 | 38% |
| 32000 | 565 | 68% | 305 | 37% |

MLX is **1.5–1.9× faster at prefill**. MLX's MFU dips at 32k, so attention efficiency is falling at long context.

## Decode at depth (ms/token; MBU vs. that format's floor)

| depth | MLX ITL | MLX floor | MLX MBU | llama.cpp ITL | llama.cpp MBU |
|---|---|---|---|---|---|
| ~0.5k | 16.5 | 13.8 | 83.5% | 17.0–17.6 | 88% |
| 2k | 18.9 | 15.0 | 79% | 19.3 | 86% |
| 8k | 22.7 | 19.7 | 87% | 26.1 | 82% |
| 16k | 28.9 | 26.0 | 90% | 37.9 | 73% |
| 32k | 40.8 | 38.0 | **93%** | 55.2 | 72% |

- At short context llama.cpp gets slightly more out of the bandwidth (88% vs 83.5%). It still lands at about the same ITL, despite reading 12% more bytes.
- At long context, llama.cpp's attention falls behind, and MLX is 1.35× faster at 32k.
- **KV-cache reads exceed the weights above ~17k context.** At 32k, KV is 3.2 GB versus 1.7 GB of weights.

**8k prompt / 1k output (MLX):**
- TTFT 6.6 s.
- Decode 43.5 tok/s, with ITL rising from 22.6 to 23.3 ms over the 1k tokens.
- 30.2 s total, 78% of it decode.

## Midfill (P cached + S new), TTFT in ms

| P \ S | 64 (MLX / llama) | 256 | 1024 | 4096 |
|---|---|---|---|---|
| 0 | **303 / 147** | 267 / 288 | 734 / 1037 | 2844 / 5022 |
| 8k | 360 / 220 | 416 / 587 | 1313 / 2240 | 5006 / 9948 |
| 24k | 461 / 410 | 699 / 1235 | 2415 / 4791 | 9077 / 20017 |

- **Short midfills are limited by reading the experts, not by compute.** 64 tokens × 8 routed experts touch ~126 of 128 experts per layer, so a short prefill streams ~16.7 GB of weights. That is a **~131 ms floor**.
- llama.cpp gets within 12% of that floor (147 ms). **MLX is 2.3× off it (303 ms)**, and its 64-token prefill is slower than its 256-token one. That's a kernel or dispatch pathology in MLX's small-M MoE path. Step 3 should explain it.
- From S ≥ 256, MLX wins by 1.1–2.2×, and the margin grows with P.
- Long cached prefixes make every midfill slower through attention: at P=24k, S=64 takes 461 ms.

**Idle gap:** TTFT for P=8k, S=256 is ~400 ms back-to-back and ~445 ms after a 2 s idle, **+10%**. The GPU clocks down while a tool runs.

## Synthetic agent session (MLX)

Opencode-like shape:
- 6k-token system prompt plus tool schemas.
- Lognormal tool outputs, median ~490 tokens with a heavy tail.
- Lognormal replies, median ~270 tokens.
- 0.3–2 s tool gaps.
- A 10% chance per turn that earlier context gets rewritten, which invalidates the cache from that point.
- Runs until ~30k context.

These are assumptions, not a trace.

| | |
|---|---|
| turns / final context | 14 / 28.8k |
| token-level cache hit rate | 84.9% (most turns 90–99.8%) |
| prefill time | 53.5 s (**24%** of model time) |
| decode time | 165.6 s (**76%**); ITL grew 21 → 40 ms with context |
| largest prefill costs | one context edit (9.2k recompute, 13.3 s), one 6k tool output (16.7 s) |
| small turns (S ≤ 350) | TTFT 330–670 ms; floor ≈ 130 ms + attention |

## What this says about megakernels

1. **Decode is already at 83–93% MBU in MLX.** Removing launch gaps can win **at most ~10–17%** at short context, and less at long context. That only holds if what's left over is the overhead between kernels, which step 3 has to show.
2. **For agentic use, decode at long context dominates, and it's KV-bound.** The bigger lever there is the format, not fusion. 8-bit KV would cut the 32k floor from 38.5 ms to ~26 ms. So would attention kernels that read KV faster, which is where llama.cpp falls behind.
3. **The clearest kernel opportunity is short midfills and small-M MoE in MLX.** They run 2.3× off a floor that llama.cpp nearly reaches. Every agent turn with a small tool output pays this, and it's exactly the case for an expert-centric fused MoE kernel (stream each expert once, serve all its tokens).
4. **Prefill MFU is 70–75% at mid lengths**, falling at 32k and below 1k. The MoE `gather_qmm` microbenchmark only reaches 62% of dense-qmm peak, so there's headroom in MoE prefill too.

## Next: step 3, per-token breakdown

Run a Metal System Trace on three workloads:
- (a) one decode token at 0.5k and 16k context;
- (b) an S=64 midfill in MLX vs llama.cpp;
- (c) an S=4096 prefill chunk.

For each, get kernel counts, the idle-GPU fraction, per-kernel bandwidth, and CPU encode time.
