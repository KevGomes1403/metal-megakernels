# Step 4b: expert-grouped midfill MoE kernel (v1)

2026-11-29. Qwen3-30B-A3B 4-bit, MLX v0.32.5, Apple M5.

- Kernel: `kernels/moe_midfill.py` (`moe(sw, x, inds, scores)`), with tuned knobs in `kernels/moe_midfill_tuned.json`.
- Raw data:
  - `results/moe_kernel_v1.json` (harness)
  - `results/moe_tune_P8192.json` (knob sweep)
  - `results/moe_e2e.json` (model forward)

## Design

Each simdgroup owns a slice of one active expert. It streams that slice's 4-bit weights from DRAM once, straight into registers as 16-byte loads, and applies them to every row routed to that expert. The matmul runs on the M5 matrix units through MPP `matmul2d`, with fp32 accumulation.

There are three custom launches per layer: gate+up+SwiGLU, then down with the router-score scaling and unsort folded into its epilogue, then an 8-way combine. Details are in the module docstring.

Correctness: per-layer error against the fp32 reference is ~20% lower than stock, because SwiGLU and accumulation run in fp32 and the weights dequantize to half.

## Results: routed-expert MoE, 48 layers, real routing

Time is shown as a multiple of the DRAM floor, which counts only the bytes of the distinct experts each layer touches, at 128 GB/s. All implementations were timed round-robin.

| S | floor P=0 (ms) | stock | best existing | **custom** | floor P=8k (ms) | stock | best existing | **custom** |
|---|---|---|---|---|---|---|---|---|
| 8 | 27.0 | 1.82 | 1.82 | **1.30** | 31.9 | 1.59 | 1.59 | **1.22** |
| 16 | 37.0 | 2.34 | 2.22 | **1.22** | 43.9 | 2.07 | 2.07 | **1.21** |
| 24 | 42.3 | 2.94 | 2.06 | **1.19** | 49.8 | 2.59 | 2.05 | **1.19** |
| 32 | 44.8 | 3.61 | 2.00 | **1.20** | 53.5 | 3.14 | 1.96 | **1.19** |
| 48 | 49.7 | 4.76 | 1.93 | **1.22** | 60.0 | 4.24 | 1.91 | **1.26** |
| 64 | 57.9 | 1.83 | 1.83 | **1.44** | 62.7 | 1.81 | 1.81 | **1.43** |
| 96 | 72.6 | 1.92 | 1.92 | **1.33** | 67.2 | 2.00 | 2.00 | **1.38** |
| 128 | 79.3 | 2.01 | 2.01 | **1.56** | 71.9 | 2.15 | 2.15 | **1.65** |
| 192 | 88.2 | 2.27 | 2.27 | **1.59** | 80.2 | 2.44 | 2.44 | **1.70** |
| 256 | 90.8 | 2.57 | 2.57 | **1.85** | 83.0 | 2.79 | 2.79 | **1.97** |
| **geomean** | | 2.48 | 2.14 | **1.38** | | 2.39 | 2.18 | **1.40** |

"Best existing" is the better of stock and padding to force `gather_qmm_rhs`.

**The absolute numbers in this run are 10–20% slower than earlier in the session, for every implementation, stock included.** For example, stock at S=64, P=8k measured 94 ms earlier and 113 ms here. Something else was competing for the machine. Ratios between implementations are fair because timing is round-robin. In the quieter tuning run, the custom kernel measured 1.16–1.24× floor for S ≤ 64, 1.32–1.41× at S=96–128, and 1.67–1.98× at S=192–256.

## End to end: model forward over S new tokens

Only the routed experts are swapped in; the router, attention and everything else are stock.

| | S=8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| P=0, stock (ms) | 53.6 | 89.0 | 164.0 | 114.6 | 177.1 | 274.2 |
| P=0, custom (ms) | 42.4 | 53.9 | 68.3 | 95.0 | 146.1 | 220.4 |
| speedup | 1.26× | 1.65× | **2.40×** | 1.21× | 1.21× | 1.24× |
| P=8k, stock (ms) | 66.0 | 146.5 | 223.1 | 174.9 | 271.6 | 431.1 |
| P=8k, custom (ms) | 55.3 | 111.5 | 125.5 | 151.5 | 236.0 | 375.4 |
| speedup | 1.19× | 1.31× | **1.78×** | 1.15× | 1.15× | 1.15× |

- **The cliff is gone.** MLX's per-row fallback below 64 tokens no longer applies.
- **Logit error matches stock.** Against a model whose MoE runs in fp32 from dequantized weights, both paths give logit relative RMS of 0.01–0.12 and the same top-1 (within one token).
- **Errors compound chaotically.** Over 48 layers, the e2e error order flips between stock and custom from one (P, S) to the next. Per-layer error is the cleaner comparison.
- **This doesn't yet fix TTFT.** That also needs the `generate_step` S−1+1 split removed (step 3a).

## Where the remaining time goes

Per-kernel breakdown (`bench/moe_kernel_parts.py`): sort, offsets and combine stay under ~2 ms per 48 layers. Everything else is gate_up and down.

**S ≤ 48: bound by the memory access pattern, at 1.16–1.2×.**
- A pure-streaming probe with the same grid and per-lane access (`bench/stream_probe.py`, no math) reaches 1.08–1.1×.
- The rest is in-flight depth. Batching two K-steps of loads, with no software prefetch, was the best of the variants tried.

**S ≥ 64: bound by compute.** Two causes:
- **Padding.** The MMA's token dimension is at least 16 (narrower shapes don't compile). With real routing, 16-row blocks inflate the MMA work by 2.4× at S=64 and 1.4× at S=256. 32-row blocks cost 4.2× and 1.9×.
- **Issue overhead per MMA.** On a compute-bound probe, the kernel sustains 9.2–9.8 TFLOPS against 13.5 for bare MPP. Removing the dequant, the x loads, or the x-slot shuffles each brings it to 11.5–14.8. The x pre-permutation removed the shuffles.

## Hardware facts measured on M5 (reusable)

**Throughput peaks:**

| path | TFLOPS |
|---|---|
| scalar fp32 FMA | 3.7 |
| scalar fp16 FMA | 5.1 |
| `simdgroup_matrix` 8x8 | 3.9 |
| MPP `matmul2d` 16x32x16 (bf16/half → f32) | 13.5 |
| MPP 16x32x32 | 15.9 |

- **The microbench needs a runtime trip count.** With a constant one, fast-math folds the loop, and an earlier version reported 30 TFLOPS.
- **MPP shapes per simdgroup:** 16x32x{16,32}, 32x16x{16,32} and 32x32x16 compile, but 32x32x16 runs at only 3.3 TFLOPS. Every shape with a dimension under 16 fails to compile, as does 16x16x16.
- **Cooperative tensor layouts** come from `get_multidimensional_index`. They match MLX `BaseNAXFrag`, and 16x32x32 is two stacked 16x32x16 K-halves.
- **MPP takes `uint4b_format` right operands only as tensors**, not as cooperative elements. The tensor is built over `device uchar*`. Its nibble order matches MLX packing.
- **There's no useful GPU counter set** from `xctrace --instrument 'Metal GPU Counters'` with the default template: it records only "RT Unit Active".

## Next levers, in order

1. **S ≥ 64, padding.** Stage the dequantized B tile in threadgroup memory, shared by several simdgroups that each take one 16-row chunk. That gives one weight read and 16-row padding without register blowup. Or use a scalar-ALU path for experts with fewer than ~6 rows.
2. **S ≥ 64, issue overhead.** Repack expert weights at load time so the fragment slot order needs no shifts. This has to be weighed against breaking stock MLX decode on the same buffers.
3. **S ≤ 48.** Deepen loads in flight, or change the per-lane access pattern to longer contiguous runs per row (the probe suggests ~8% is available).
4. **Autonomous loop.** `bench/moe_tune.py` is a grid search over codegen knobs, scored by the harness. The next step is a search that also proposes source edits.

---

# Step 4c: S ≥ 64 (v2 scheduling)

2026-11-29. Raw data: `results/moe_kernel_v2.json`, `results/moe_tune_P8192.json`, `results/moe_e2e.json` (rerun).

## What changed

Same math as v1, with new scheduling. The outputs are bit-identical to v1.

1. **Exact work list (`sched="items"`).**
   - The offsets prepass becomes one 128-thread threadgroup. It computes per-expert offsets and a block count per expert, runs a SIMD-prefix scan, and writes an item table of (expert, row block).
   - Each threadgroup handles exactly one item × n-tile.
   - Hot experts (up to 252 rows at S=256) no longer serialize several blocks in one threadgroup, and no threadgroups are empty.
2. **Chunk ladder (`dual=1`).** A block of up to 32 rows takes the 2-chunk body only if it has more than 16 real rows, else the 1-chunk body. The branch is at threadgroup level, around whole K loops. This gets the dequant sharing of MC=2 without 32-row padding.
3. **Row groups (`rg=2`, `wn=2`).** Two row groups of simdgroups in one threadgroup stream the same weight slice on the same core. This is worth only 1–2%, because L2 was already merging those reads.
4. **Item scheduling with MC=1 also wins at S ≤ 48.** The tuner now picks it there too.

## Results (× DRAM floor, same harness, stock timed in the same run)

| S | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 | 256 | geomean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock, P=0 | 1.67 | 2.21 | 2.81 | 3.52 | 4.59 | 1.71 | 1.77 | 1.91 | 2.18 | 2.48 | 2.35 |
| v1, P=0 | 1.30 | 1.22 | 1.19 | 1.20 | 1.22 | 1.44 | 1.33 | 1.56 | 1.59 | 1.85 | 1.38 |
| **v2, P=0** | **1.18** | **1.16** | **1.16** | **1.17** | **1.19** | **1.17** | **1.20** | **1.26** | **1.39** | **1.56** | **1.24** |
| stock, P=8k | 1.52 | 1.98 | 2.50 | 3.06 | 4.01 | 1.73 | 1.90 | 2.05 | 2.34 | 2.66 | 2.29 |
| v1, P=8k | 1.22 | 1.21 | 1.19 | 1.19 | 1.26 | 1.43 | 1.38 | 1.65 | 1.70 | 1.97 | 1.40 |
| **v2, P=8k** | **1.18** | **1.15** | **1.15** | **1.20** | **1.20** | **1.17** | **1.23** | **1.31** | **1.47** | **1.66** | **1.26** |

The v1 rows come from the noisier earlier run, so they're about 5–10% pessimistic. The S ≥ 64 gains hold in head-to-head round-robin runs:

| | S=64 | S=128 | S=192 | S=256 |
|---|---|---|---|---|
| tuned v1 | 1.23 | 1.42 | 1.59 | 1.86 |
| v2 | 1.17 | 1.29 | 1.41 | 1.59 |

End-to-end model forward, stock vs custom:

| | S=8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| P=0 | 1.31× | 1.77× | 2.57× | 1.35× | 1.37× | 1.40× |
| P=8k | 1.21× | 1.36× | 1.87× | 1.26× | 1.25× | 1.22× |

Logit error against the fp32-MoE reference is unchanged from v1, i.e. on par with stock.

## Where S ≥ 128 stands

Measured at S=256 with synthetic routings (`balance.py`-style experiment, P=8k fixture activations):

| routing | 16-row padding | v2 time | × floor |
|---|---|---|---|
| real | 1.40 | 130.6 ms | 1.57× |
| balanced, 84 experts × 24.4 rows | 1.31 | 108.7 ms | 1.30× |
| balanced, 64 experts × 32 rows | 1.00 | 87.6 ms | 1.38× (its floor is 64 ms) |

The no-padding case runs at 10.6 TFLOPS useful while streaming weights.

Bound check: real useful FLOPs × 1.40 padding at 10.6 TFLOPS comes to ~123 ms, against 131 ms measured. **v2 is within ~6% of the limit set by padding × MMA rate,** so further gains have to move one of those two.

## Tried and rejected for S ≥ 64

- **Shared dequantized B tile in threadgroup memory** (`kernels/moe_staged.py`): 5–10% slower on real routing and ~30% slower compute-bound.
- **MC=3, or MC=4 with single-step loads:** no gain or spills. kb=2 matters more.
- **Scalar-ALU path for chunks with ≤4 rows:** would cut padded MMA work by 11% (S=256) to 18% (S=128), but the kernel is ALU-issue-bound, which is exactly what that path consumes. Not built.
- **int8 B operand:** bf16 × int8 → f32 MMA runs at the same rate as half and is exact. It would replace ~2.5 ALU ops per weight with ~0.25, plus a per-64-k-group accumulator rescale. It needs a different K layout, because today one MMA mixes the two groups of a 128-k step. This is the most promising next lever: a deeper rewrite with an estimated 10–20% at S ≥ 128.

---

# Step 4d: AgentX replay, before/after (small sample)

2026-11-29. `bench/agentx_replay.py --sessions 2 --turns 12`. Raw data: `results/agentx_replay.json`.

**Setup.**
- InferenceX AgentX v1.0 traces (`semianalysisai/cc-traces-weka-062126`), main-agent stream only, single user, think time not replayed.
- Only 11 of 393 sessions stay within 64k context, which is what fits on a 32 GB M5. These two are the longest of them.
- Reply decode is timed for 32 tokens; turn latency extrapolates decode to the full `out`.
- before = stock MLX MoE, after = custom kernel for every prefill chunk. Decode uses the stock path in both.

| 24 turns, contexts 0.1k–47k | before p50 | before p90 | after p50 | after p90 |
|---|---|---|---|---|
| TTFT (ms) | 710 | 7207 | 654 | 7743 |
| inter-token latency (ms) | 53.5 | 111 | 54.5 | 90 |
| interactivity (tok/s/user, 1/ITL) | 18.7 | 9.0 | 18.4 | 11.2 |
| turn latency (s) | 9.9 | 55.6 | 9.9 | 57.8 |

Paired per turn (after / before TTFT, median):

| new tokens in the turn | turns | after / before |
|---|---|---|
| 1–64 | 9 | 1.04 |
| 65–512 | 7 | 0.91 |
| 513–4096 | 6 | 0.91 |
| >4096 (the 36–40k first prefills) | 2 | 1.02 |

- **Midfill turns are ~9% faster to first token.** That's smaller than the 1.2–1.4× forward speedup at 8k context. At 37–47k context, attention takes a much larger share of a midfill, so a faster MoE moves TTFT less.
- **Turns with 1 new token are unchanged.** They take the decode path, as expected.
- **Measurement noise is about ±5%.** In session `c4b21b8d9ec3`, "after" was 4–5% slower even on code paths that are identical in both variants (1-token turns, decode). That drift also covers that session's +7–10% on its 1.4k and 1.9k-token turns. Session `979ae6377c88`, which ran "after" first, is 8–12% faster on every midfill turn.
- **Interactivity is unchanged:** about 18.5 tok/s per user at p50, and turn latency p50 is 9.9 s for both. Turns are dominated by decoding ~600 tokens at 50–55 ms/token, at 40k+ context.
- **ITL p90 is set by outliers.** Some first decodes right after a 36–40k-token cold prefill take 1.5–2.1 s per token.
- **The next interactivity lever is decode at long context**, i.e. attention reading the KV cache and the KV format (8-bit KV), not midfill MoE.

The sample is small: 2 sessions and 24 turns, from sessions chosen because they fit in memory, so treat these as directional.
