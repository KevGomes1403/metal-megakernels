# Step 3b: kernel-level traces (Metal System Trace)

2026-11-28. Qwen3-30B-A3B, MLX v0.32.5. Workloads come from `bench/trace_target.py`, reports from `bench/trace_report.py`.

## Method, and what didn't work

**Stock MLX traces drop GPU intervals.** In the stock trace, about half the submitted command buffers have no `metal-gpu-intervals` row. As a result, GPU span came out ~45–65 ms short of wall time on every region (e.g. fwd64: 62 ms traced vs. ~106 ms real). **Don't trust busy/idle numbers from stock-MLX traces.**

**What works:** debug MLX with `MLX_MAX_OPS_PER_BUFFER=1`.
- Every op gets its own command buffer, so the trace records every interval. GPU busy then matches wall time: fwd64 busy 124 ms vs. ~106–125 ms wall.
- `patches/mlx-v0.32.5-debug-kernel-labels.patch` labels each encoder with the kernel names it ran.
- Caveat: one op per buffer adds commit overhead between kernels. **Use these traces for per-kernel durations, not for gaps.** Decode looks 31% idle in this mode, which is an artifact.

Regions are aligned to Python's `perf_counter` through an isolated marker kernel, because splitting on idle gaps broke on internal gaps longer than 300 ms during the 16k prefill.

## Short midfill (P=0)

| | GPU busy | expert matmuls | everything else |
|---|---|---|---|
| fwd64: `gather_qmm_rhs_nax` (bm32, bn64) | 124 ms | **114 ms (93%)**: 3 × 48 launches, 41 / 41 / 31 ms | ~10 ms (attention 1.4, dense qmm 13 incl. split-K accum, norms/rope/sort/glue ~5) |
| fwd63: falls back to `gather_qmv` / `gather_qmv_fast` | 296 ms | **273 ms (92%)** | ~23 ms |
| fwd16: `gather_qmv_fast` / `gather_qmv` | 100 ms | ~86 ms (86%) | ~14 ms |

With real routing (58 experts per layer), the floor for one projection is ~19 ms over 48 layers. **`gather_qmm_rhs` runs at ~50% of bandwidth** with ~9 rows per active expert and a 32-row tile.

**Midfill is one kernel's problem.** Attention, norms and glue together are under 10% at P=0.

## Decode, one token

Per-kernel busy time in ops mode is ~8% inflated versus the stock wall time (16.5 ms at 512).

| | 512 context | 16k context |
|---|---|---|
| command buffers per token (≈ kernels) | ~725 | ~725 |
| expert `gather_qmv(_fast)` | ~8.9 ms | ~8.9 ms |
| dense qmv (attention projections, router, lm_head) + rope/norm | ~7 ms | ~6 ms |
| attention: `sdpa_vector` (512) / `sdpa_vector_2pass` (16k) | <1 ms | **13.9 ms (45%)** |

- At 16k, attention reads 1.6 GB of KV in ~13.9 ms, about **90% of bandwidth**. It's already efficient; the lever there is the KV format (8-bit KV), not the kernel.
- **Megakernel bound for decode:** ~725 kernels per token, and the stock run is 2.7 ms over the floor at 512 context. That's ~3.7 µs of overhead per kernel at most, and it includes each kernel's ramp-up/tail inefficiency, not just gaps. **Upside ≤ 16% at short context, ~7% at 16k.**

## Prefill, 4096 tokens (P=0): 2.83 s

| kernel group | ms | share |
|---|---|---|
| expert `gather_qmm_rhs_nax` (bm64) | 1156 | 41% |
| dense `affine_qmm_t_nax` (q/k/v/o projections) | ~650 | 23% |
| `steel_attention` (+ rope) | 480 | 17% |
| **glue:** `gather_front` (sort/unsort of rows), divide/multiply, reductions, swiglu, adds | **~470** | **~17%** |

**Prefill has a fusion target: ~17% of the time is glue around the MoE layer.** That's the row gather/scatter for sorting, the score combine and reductions, and SwiGLU. A fused MoE layer (gather → gate/up → SwiGLU → down → weighted scatter) removes it. Expert matmul efficiency is the other ~41%.

## Conclusions

1. **Midfill:** the target is the small-M sorted MoE kernel. Kernel choice fixes the 2.7× cliff, and kernel quality is the next ~2× (114 → ~60 ms at S=64). A fused gate+up+down kernel that streams each active expert once addresses both.
2. **Decode:** already 83–93% of bandwidth, with ≤16% left for megakernel-style fusion. Long context is attention-bound and that attention is efficient, so use KV quantization.
3. **Prefill:** the MoE glue (~17%) is the clearest fusion win. Gather-qmm efficiency is the bigger lever (41%).
4. **Tooling:** use debug MLX with one op per buffer and kernel labels for durations. Use wall-clock timing, not stock traces, for end-to-end and gap measurements.
