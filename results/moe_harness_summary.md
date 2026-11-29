# Step 4a: MoE midfill across S, with fixtures and a kernel harness

2026-11-29. Qwen3-30B-A3B, MLX v0.32.5.

Scripts:
- `bench/moe_fixtures.py`: captures real-routing fixtures and fp32 references
- `bench/moe_kernel_bench.py`: harness and score
- `bench/trace_target.py midsweep`: traces S=8/32/128/256

Raw data: `results/moe_kernel_baselines.json`.

## 1. MoE is the bottleneck at every midfill length

Expert-matmul share of GPU busy time, from debug-MLX traces with one op per buffer, P=0:

| S | 8 | 16 | 32 | 63 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| expert kernel share | 78% | 86% | 88% | 92% | 93% | 79% | 72% |
| kernel | qmv(_fast) | qmv(_fast) | qmv(_fast) | qmv(_fast) | rhs_nax bm32 | rhs_nax bm32 | rhs_nax bm32 |

S=16, 63 and 64 come from step 3b. S=8, 32, 128 and 256 are new.

At S=8, about 20% of the span is idle (commit overhead in ops mode). At S=128 and 256, the dense attention projections take most of the rest.

## 2. Fixtures

Each fixture holds, per layer, the MoE input, routing and normalized scores from a real forward over real code text, plus an fp32 CPU reference of SwitchGLU + combine built from the dequantized weights. They're stored as `fixtures/moe/P{P}_S{S}.safetensors` (git-ignored; regenerate with `bench.moe_fixtures`, ~9 min).

Sweep: S ∈ {8, 16, 24, 32, 48, 64, 96, 128, 192, 256} × P ∈ {0, 8192}.

| S | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|
| rows per active expert, P=0 | 2.4 | 3.4 | 4.5 | 5.7 | 7.7 | 8.8 | 10.5 | 12.9 | 17.3 | 22.4 |
| rows per active expert, P=8k | 2.0 | 2.9 | 3.8 | 4.8 | 6.4 | 8.1 | 11.4 | 14.2 | 19.1 | 24.6 |

Routing spreads out a little after a long prefix. At small S, it touches 15–20% more experts.

## 3. Harness: `bench/moe_kernel_bench.py`

- **Interface:** `impl(sw, x, inds, scores) -> y`, i.e. the routed-expert part of one layer, without the router.
- **Timing:** all 48 layers in one eval, chained with `mx.depends` so they serialize like in the model. Median of 7 runs.
- **Floor:** bytes of the distinct experts each layer touches, at 128 GB/s.
- **Score:** geometric mean of time / floor over the S sweep, per P.
- **Correctness gate:** the max layer error must be ≤ max(1.5 × stock, 1e-2).

## 4. Baselines (48 layers, ms; × floor)

| S | floor P=0 | stock | rhs_pad | best × floor | floor P=8k | stock | rhs_pad | best × floor |
|---|---|---|---|---|---|---|---|---|
| 8 | 27.0 | **42.7** | 63.6 | 1.58 | 31.9 | **46.9** | 72.1 | 1.47 |
| 16 | 37.0 | 76.9 | **73.0** | 1.97 | 43.9 | **81.1** | 83.4 | 1.85 |
| 24 | 42.3 | 109.2 | **78.5** | 1.86 | 49.8 | 111.7 | **88.1** | 1.77 |
| 32 | 44.8 | 140.9 | **80.3** | 1.79 | 53.5 | 145.0 | **90.6** | 1.69 |
| 48 | 49.7 | 204.3 | **89.6** | 1.80 | 60.0 | 209.4 | **94.8** | 1.58 |
| 64 | 57.9 | 91.9 | 90.3 | 1.56 | 62.7 | 94.3 | 95.6 | 1.50 |
| 96 | 72.6 | 116.2 | 115.0 | 1.58 | 67.2 | 113.4 | 110.9 | 1.65 |
| 128 | 79.3 | 133.9 | 133.0 | 1.68 | 71.9 | 127.5 | 127.5 | 1.77 |
| 192 | 88.2 | 167.1 | 166.1 | 1.88 | 80.2 | 161.0 | 162.5 | 2.01 |
| 256 | 90.8 | 192.4 | 194.2 | 2.12 | 83.0 | 190.0 | 203.7 | 2.29 |

Scores (geometric mean of × floor):

| | P=0 | P=8k |
|---|---|---|
| stock | 2.13× | 2.03× |
| rhs_pad | 1.85× | 1.84× |

- **Even the best existing path is 1.5–2.3× off the floor at every S.** The gap is largest at the ends of the range: S ≤ 16 is qmv re-reading experts, and S ≥ 192 is the 32-row rhs tile at ~20 rows per expert.
- **S=256 is still memory-bound in principle.** The expert FLOPs are ~0.93 TFLOP over 48 layers, ~62 ms at 15 TFLOPS, against a 91 ms memory floor. So 2.1× there is a kernel-quality problem, not a compute limit.
- **What the kernel could save:** at ~1.15× floor, the S=32 MoE drops from 80 to ~52 ms, S=128 from 133 to ~91 ms, and S=256 from 192 to ~104 ms.

## 5. Correctness notes

- **P=0 errors (0.022–0.038) are dominated by token 0.** The first token of a fresh context has ~4× the norm of the others and ~0.04 relative error in bf16. The other tokens sit at ~0.008, the same as at P=8k.
  - The gate is relative to stock, so this doesn't penalize candidates.
  - But a candidate that loses precision on outlier-norm rows will show up here first.
- **Per layer, rhs_pad's error equals stock's.** So the higher end-to-end logit error step 3a saw for padding at S=48–63 doesn't come from per-layer MoE arithmetic. It still needs an explanation (accumulation across layers? the sort path?) before trusting end-to-end error as a gate.
