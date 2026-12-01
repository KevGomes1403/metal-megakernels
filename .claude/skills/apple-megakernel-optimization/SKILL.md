---
name: apple-megakernel-optimization
description: Method for finding and fixing where time goes in a persistent Metal megakernel or any instruction-stream GPU program on Apple silicon - per-op rooflines, knockout profiling, in-op ablations (no loads / no activation loads / no decode / no FMAs / no epilogue), isolating whole-kernel effects (register allocation, runtime config, threadgroup priority, occupancy), microbenchmark harnesses on real weights, benchmarking hygiene, and a symptom-to-cause table with measured M5 numbers. Use this whenever a megakernel or fused Metal kernel is slower than expected, slower than MLX or a standalone kernel, below its bandwidth floor, or when the user asks to profile, root-cause, speed up, or "find where the time goes" in Apple GPU kernels - before trying micro-optimizations.
---

# Optimizing megakernels on Apple silicon

The working rule: **root-cause before you change code.** Every large win in this project came
from an experiment that separated two explanations, and most "obvious" micro-optimizations
(more rows per step, deeper prefetch, spreading work across cores, redistributing tail
lanes) measured flat or negative. Measure, form one hypothesis, design the experiment that
kills it, then change code.

Companion skill: `apple-megakernel-authoring` (structure and op-writing rules).
Measured M5 numbers with provenance: `references/m5-measurements.md`.
Scripts: `scripts/knockout.py`, `scripts/tg_placement_probe.py`, `scripts/gpu_health.py`.

## Step 0: hygiene, or every number below is noise

- Run `scripts/gpu_health.py` first. An orphaned persistent kernel from an earlier crash makes
  everything ~30x slower and looks like a regression.
- One heavy GPU job at a time. Session-to-session noise on M5 is 10-20%; within a session
  take the min of several reps and interleave A/B variants rather than running A then B.
  Treat < ~3% differences from single runs as noise unless repeated.
- Benchmark chains, not isolated kernels: when comparing against separate framework kernels,
  feed each kernel the previous one's output. MLX overlaps independent kernels, which hides
  tails and launch gaps and flatters the baseline.
- Use real weights and real routing/token data. Synthetic MoE routing matched real unique-
  expert counts here but not the per-expert token-count distribution; verify any synthetic
  workload against recorded real routing once (record indices from a real run, replay them).
- When sweeping variants from a shell, check each variant actually applied. The Bash tool runs
  zsh: `for v in "4 noloop"; do run $v; done` passes ONE argument; use `${=v}` or arrays.
  Make variant scripts print which patches reached the compiled source. A dozen "no change"
  results in this project were the baseline running every time.

## Step 1: per-op roofline from exact bytes

For each op class compute bytes actually read per round (weights by format incl. scales,
KV, activations if large) and time / bytes = achieved GB/s. Compare against a *measured*
ceiling, not a spec number: plain streaming GEMVs reached 130-135 GB/s on a base M5 where a
copy benchmark said 127.5. Note data-dependent byte counts (MoE bytes depend on unique
experts per layer); get them from the real plan, not from a buffer left by a different run.

Rank ops by (time - bytes / ceiling). That gap list is the work queue. Sum of op times plus
barriers should account for the round; if it doesn't, look for interactions (Step 4).

## Step 2: knockout profiling (where time goes across ops)

In an instruction-stream program you can profile without tools: copy the program, rewrite
every instruction of one op class to an unused opcode (a no-op that still runs its barrier),
launch N rounds, and take `full - knocked_out` as that class's cost. Also time:
- **all no-ops** (barrier + loop overhead floor), and
- **"alone"**: everything knocked out except one class, minus the all-no-op time.

`scripts/knockout.py` implements this generically (program array, classifier, launcher).
Caveats that bit us:
- Knocking out an op that feeds data-dependent work changes downstream work. Removing an
  MoE op changed later routing, so its "saved" time was 25 ms against a real ~22 ms.
- "Alone" mode leaves state buffers stale: every MoE op ran on the last plan in memory.
  For data-dependent ops, measure in a microbenchmark replaying real data instead.
- Knocked-out outputs must leave buffers with valid contents (indices in range), and
  control flow (loop exits, early-return positions) must not depend on them.
- Tiny ops read as noise and can come out negative; don't chase them.

## Step 3: in-op ablations (where time goes inside one op)

Once one op is the gap, split its time. Patch its source (timing only) into variants:

| Variant | Replace with | What it tells you |
|---|---|---|
| no weight loads | synthetic words from index math, same arithmetic | compute-only time |
| no activation loads | synthetic x | cost of L1/L2 activation traffic + its latency |
| no decode | 1 op per value instead of the dequant | dequant share of ALU |
| no FMAs | one add per row instead of the dot | FMA share |
| no epilogue | skip reductions / transcendentals / stores | per-item tail cost |
| combinations | e.g. no loads + no x + no epilogue | pure inner-loop ALU |

Then classify with memory floor M = bytes / ceiling and compute-only time C:
- **C > M: ALU-bound.** Cut instructions per byte: decode once per load instead of per token,
  remove serialized lane-0 work, drop runtime config from the loop. More rows/simdgroups
  only reshuffle the same work.
- **C < M but actual >> max(C, M): overlap/latency problem.** The loads and math serialize.
  Look for data-dependent branches that force token-by-token execution, missing one-step
  prefetch, or a dependent chain at each work item's start. Watch registers (Step 4).
- **Actual ~ M: done.** Spend effort elsewhere.

Worked example (4-token NVFP4 expert up-projection): full 29.8 ms, compute-only 22.8,
no-decode 28.5 (decode only ~1.3 ms), memory floor 20.7. Compute ~ memory but no overlap ->
found a `break` on token count inside the token loop -> branch-free per-count dispatch: 22.7 ms.

## Step 4: isolate whole-kernel effects

When an op is slower in the megakernel than standalone, test each explanation directly:

1. **Same instructions, small kernel vs full kernel.** Run identical instruction words and
   buffers under a kernel containing only that op and under the full program's kernel (remap
   op ids; the pointer table is just data). Measured: GEMV +4%, MoE +0%. If large, suspect
   register allocation / spills from other ops.
2. **Runtime config vs compile-time.** Compare the op called with literal constants against the
   exact production case string reading words from the instruction. Measured 12% on a GEMV.
3. **Launch shape / occupancy.** Run the op body as a normal kernel in three shapes: one work
   item per simdgroup with many small threadgroups (hardware scheduling, high occupancy),
   persistent-like 1 x 1024 per core looping, and many 1024-thread threadgroups. Up-projection
   compute-only: 20.5 ms (many TGs) vs 23.5 (persistent shape) -> the op lacked ILP for 32
   simdgroups/core; the fix was removing serialization in the loop, not changing the grid.
   Down-projection: identical across shapes -> occupancy was not its problem.
4. **Threadgroup placement.** `scripts/tg_placement_probe.py --G 20 --TPG 512`: unequal
   per-threadgroup counts mean the scheduler starves some threadgroups; use 1 TG/core.
5. **Process state.** If a harness and the real program disagree on the same op, bisect the
   setup (model load, prefill, other allocations, prior runs) with the same micro program at
   each stage. (Here it ruled out process state and pointed back at the op's code.)
6. **Register side effects.** After changing op A, re-time op B. Shared allocation means a
   fatter A can slow B; several prefetch/row-count "improvements" were net losses this way.

## Step 5: microbenchmark harness design

Build a harness per op family that runs the op chained over all real layers inside a
megakernel-shaped launch (same G/TPG, barrier after each op), with:
- every variant compiled as a separate case of **one** kernel (one compile, then each timed
  program just picks an op id): fast sweeps, no compile noise;
- the production op's exact case string as one of the variants (it caught the 12% config cost);
- real weights, real or recorded routing, CPU-precomputed plans optional;
- GB/s against exact bytes printed per variant.
Repo examples: `bench/mk_gemv_micro.py`, `bench/mk_moe_micro.py`.

## Step 6: confirm in the real program, then gate

A micro win must show up in the full round (knockout table and end-to-end), and pass the
correctness gates from the authoring skill. For changes claimed bit-exact, the per-stage diff
numbers must be identical before and after. Keep a checkpoint copy of the kernel source before
each risky step so reverts are trivial.

## Symptom -> likely cause -> fix (measured on M5)

| Symptom | Likely cause | Fix |
|---|---|---|
| Same op 10-25% slower in megakernel | runtime flags/strides inside the inner loop | template/specialize; separate op ids |
| Multi-token op far above memory floor, compute ~ memory | data-dependent `break` on token count serializes loads and FMA chains | dispatch on count to branch-free templated bodies |
| Op with transcendental epilogue ALU-heavy | lane-0-only epilogue | one result per lane after `simd_sum` |
| Touched op A, untouched op B slowed | shared register allocation | revert, find a lower-register formulation |
| Half the grid seems idle on mixed compute/memory ops | >1 threadgroup per core, scheduler priority | 1 x 1024 per core |
| Dense GEMV at 105-115 GB/s | multi-row steps on all simdgroups | 1 row per step, half the simdgroups |
| Small (<= 256-row) GEMV at ~20% of bandwidth | sequential dependent load steps per row | issue a lane's loads in batches before the FMAs |
| Small op takes 20 us | single-thread serial code with big local arrays | one simdgroup with shuffles/prefix sums |
| Weights re-read per token | token loop outside the weight read | load once, loop tokens from registers |
| Short MoE items lose ~2 ms to overlap | item-start latency (plan lookup -> weight load) | accept or redesign items; cross-item prefetch cost registers here |

## Experiments that did not pay (don't repeat without a new reason)

- Interleaving work items across cores (per-core balance): flat. Imbalance per simdgroup,
  not per core, was the issue, and the real fix was row granularity.
- Prefetch 2-3 steps ahead, cross-item prefetch, prefetching activations: slower (registers).
- More rows per step (8) or fewer (2) in MoE ops; half-simdgroup MoE: slower.
- Redistributing the uneven tail of a k-split across idle lanes: flat.
- Threadgroup-memory and per-lane constant LUTs for FP4 decode: at most ~9%, not worth it
  after the bit-trick decode.
- SLC "touch" prefetch of the next op's weights during small ops: slower (in an earlier MLX
  chain study).

## Tooling reality on macOS (as of Xcode 27)

- `.gputrace` captures work (`MTL_CAPTURE_ENABLED=1`, `MTLCaptureManager`), but a long
  megakernel launch produces ~18 GB traces and Xcode's per-line shader cost view was of
  little use for a persistent kernel. Capture a trimmed program (few layers) if you need it;
  bind table-referenced buffers as dummy inputs or the capture won't contain them, and Metal
  allows ~31 bound buffers.
- `MTLReplayer` from the CLI was killed (memory); `xctrace` GPU counter tables came back empty;
  `metal-gpu-intervals` / performance-state intervals do work (confirmed full clocks, no
  throttling). Shader-timeline intervals under-count; use encoder-level GPU time.
- `maxTotalThreadsPerThreadgroup` reported 1024 for every variant: it does not reveal register
  pressure on M5. Register effects must be measured (Step 4.1, 4.6).
- Conclusion: the knockout + ablation method above was more informative than the tools.

## Reporting

Report per op: time, bytes, GB/s, floor, gap; what experiment established the cause; before
and after numbers; and correctness-gate results. Say which numbers are single runs. Keep the
user's numerics constraint explicit: changes that only reorder fp32 accumulation still change
output bits, so ask before making them when bit-identity was requested.
