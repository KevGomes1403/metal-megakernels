# Inkling-2-Mini kernels on base M5: where prefill and decode stand vs the floor

Measured 2026-11-30 on a base M5 (32 GB, about 128 GB/s for the GPU alone) with MLX 0.32.5 and mlx-lm PR #2086. Weights are the HF checkpoint as is: NVFP4 experts (mxfp8 in layers 20–23) and bf16 attention.

- **Code:** `kernels/inkling_*.py`, installed with `kernels.inkling_prefill.patch(model)`.
- **Gate and timing:** `bench/inkling_prefill_check.py`.
- **Profiling history:** `inkling_prefill_trace.md`.

## Results

All timings are untraced and round-robin against stock; the table shows the best run of each.

| | Stock | Fused | Floor | Fused × floor |
|---|---|---|---|---|
| Prefill, 2048-token chunk, empty cache | 3562 ms (575 tok/s) | **1994 ms (1027 tok/s)** | ~1510 ms | 1.32 |
| Prefill, 2048-token chunk, 8K cached | 4215 ms | **~2230 ms** | ~1650 ms | 1.35 |
| Decode, 512 context | 51.5 ms/token | **47.4–48.2** | 43.8 | 1.08–1.10 |
| Decode, 32K context | 63.3 ms/token | **57.4** | 53.4 | 1.075 |
| Time to first token, 5K-token prompt (`generate_step`) | 9.55 s | 5.87 s (before the later fixes) | | |

How the floors are built:
- **Prefill:** experts at 15.5 TFLOP/s (808 ms); dense GEMMs at 15.5 TFLOP/s (342 ms); attention FLOPs (63 ms); fp32 glue traffic from the roofline tables (300 ms).
- **Decode:** weight bytes per token (5.6 GB, 43.7 ms) plus KV bytes, at 128 GB/s.

## DSpark speculative decoding (small-L verify path)

**Verify forward at 512 context.** `target_forward` with a conv recorder and a rollback after each rep; median of 9.

| L (tokens verified) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Stock (ms) | 55.7 | 73.8 | 102.6 | 147.5 | 246.6 |
| Fused (ms) | 50.1 | 64.5 | 81.1 | **113.1** | 180.6 |

- That is 9.0 ms per extra token at L=8, against 13.2 for stock.
- On real text, the 64 (token, slot) pairs of an L=8 verify route to about 24 experts per layer. The floor for those experts is about 37 ms.
- **MoE for L > 1:**
  - gate_up and down are both expert-grouped: compacted expert runs, and each weight chunk is dequantized once and applied to the run's slots.
  - A per-channel kernel then does the weighted combine, the post-MLP conv over the tokens, the residual and the next conv state.
  - Tuned on captured real routing (32 run lanes, 2 simdgroups × 4 rows, 4 slots per chunk).
  - At L=8 this runs at about 1.44× the expert floor (53 ms against 37 ms), against 2.25× for stock.

**End to end** (`bench/inkling_dspark_mlx.py --fused`, 12 prompts: GSM8K + HumanEval, greedy, 384 tokens):

| | tok/s | Accepted per round | ms/round |
|---|---|---|---|
| Plain greedy, fused | 20.0 | | |
| **DSpark K=3, fused** | **27.7** (1.39× plain) | 2.89 | 101 |
| DSpark K=7, fused (before grouped down) | 24.6 | 3.53 | 143 |

- Stock MLX earlier, on 34 prompts:

  | | tok/s |
  |---|---|
  | Plain | 16.3 |
  | DSpark K=7 | 15.8 |

- Outputs differ from plain greedy only at bf16 near-ties, as before.

## Correctness

The gate is the `--truth` mode. It runs the model with every float parameter in fp32 (the quantized experts stay as they are) on 2,048 tokens of real text, then compares both stock bf16 and the fused path against that reference.

| | KL vs fp32 | Top-1 vs fp32 |
|---|---|---|
| Stock prefill | 0.00228 | 99.41% |
| Fused prefill | **0.00181** | **99.61%** |
| Stock decode (384 tokens, stock context) | 0.00241 | 98.96% |
| Fused decode | 0.0026–0.0032 | 99.2–99.5% |

- **Decode KL is noisy run to run** (0.0026–0.0056 across near-identical variants). So each new decode kernel was also checked on its own against an fp32 computation of the same math:
  - MoE outputs exact vs fp32 truth: 99.3–99.6% for fused, 99.4–99.6% for stock
  - decode attention: 99.9% for both
- **Prefill gate_up + SwiGLU is bit-exact** with stock.

## What the fused path does

### Prefill (L ≥ 256)

- **Row kernels** cover all glue between GEMMs, keeping the reference's fp32 intermediates and bf16 rounding points:
  - depth attention, norms
  - message gates
  - short convolutions, L2 clips, RMS
  - residuals
  - MoE combine
- **Shared GEMMs:** projections that share an input go through one GEMM.
- **NAX relative attention:** a port of MLX's `attention_nax` with:
  - the relative bias computed from r in the kernel (no 100 MB table)
  - per-row sinks, window and key_start masking
  - P in fp16 for P·V
- **MoE gate_up:** MLX's `gather_qmm_rhs` NAX kernel with the row gather in the A loader and SwiGLU in the epilogue. A tile sweep confirmed MLX's 64/64/2/2 tiling is best.

### Decode (L = 1) and small L (≤ 8–16)

- **NVFP4 MoE:** gate_up GEMV + SwiGLU; down GEMV + combine + post-MLP conv + residual (+ the next conv state).
- **Decode attention:** one pass for S ≤ 1024 (bias in the kernel, sink, sigmoid gate); split-K beyond that.
- **Message path:** depth attention and the fp32 rank-64 gate up-projection fused with the gate.
- **Row kernels:** 1024 threads.
- **No Gather copies:** MLX lowers integer indexing to a Gather copy, so the path uses view slices instead.

## Measured facts that shaped the work

- **Integer indexing `a[i]` in MLX is a Gather copy kernel.** That was ~460 copies per decode step, plus fp32 block-state copies in prefill.
- **`mx.fast.metal_kernel` builds with fast math.** Fused kernels need `metal::precise::` to match MLX ops; with fast-math transcendentals, MoE outputs were exact on only 97–98% of elements.
- **An fp32 P operand in a NAX P·V product loses precision.** fp16 P × bf16 V matches the old fp16 kernel at full speed; fp16 V costs 35%.
- **Decode chains:**
  - A dependent tiny kernel costs ~2.3–3 µs.
  - 48 chained 40 MB GEMVs run at the byte floor.
  - Prefetching the next weights into the SLC during small-kernel gaps makes things slower.

## Remaining gaps

**Prefill (~0.45 s):**

| Part | Measured | Floor | Notes |
|---|---|---|---|
| Experts | ~1.07 s | 0.81 s at 15.5 TFLOP/s | 0.93 s at the 13.5 TFLOP/s MPP rate; already ~85% of MPP |
| Dense GEMMs | 398 ms | 342 ms | MLX steel |
| Attention | 108 ms | 63 ms | |
| Glue | ~330 ms | ~300 ms | Memory floor of the reference's fp32 traffic |

Further gains need a faster NVFP4 grouped GEMM than MLX's, or less fp32 traffic. Reducing fp32 traffic changes numerics, which is tier 2+.

**Decode (~3.5 ms):**
- Latency-bound single-threadgroup kernels: about 12 per layer pass, ~550 per token.
- The projection GEMVs run about 1 ms over their floor in context.

Closing this needs a persistent decode megakernel, or fusing across the GEMVs.
