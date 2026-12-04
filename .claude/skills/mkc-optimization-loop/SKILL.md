---
name: mkc-optimization-loop
description: The outer loop that makes mkc megakernels faster than stock MLX on this M5 and keeps them correct - onboard a model, run the scorecard, let `improve` tune and verify, diagnose what tuning cannot fix with roofline / anatomy / knockout, change one thing, pass the gates, keep or revert, record. Use when asked to optimize, tune, regress-check or extend mkc (any model, plain or speculative decode), to add a new model or architecture, or to continue autonomous performance work in this repo.
---

# The mkc optimization loop

Goal: every (model, workload) case faster than stock MLX, with correct tokens. The harness does the mechanical part (gate, tune,
verify, revert, remember); the agent does what needs design. An opinion, a microbenchmark or a speedup without a passed gate is not
a result.

## Commands

    uv run python -m mkc models                       # every directory under models/mlx: under test, ready, or exactly why not
    uv run python -m mkc onboard models/mlx/X [--draft models/mlx/Y]   # register -> correctness gate -> tune -> score -> diagnose
    uv run python -m mkc improve [--models a,b] [--minutes 35]         # unattended: tune the worst case, verify or revert, report
    uv run python -m mkc scorecard [--models] [--kinds] [--quick] [--fresh] --note "what changed"
    uv run python -m mkc tune <key> [--spec --ctx 700]               # spec: judged at k = 1, 2, 3 together
    uv run python -m mkc verify [--models] [--kinds]                  # correctness gates only: after any compiler / op / gate change
    uv run python -m mkc roofline <key> [--ctx 2000]
    uv run python -m mkc applicability <keys>          # can speculation pay off at all (byte count on real expert routing)
    uv run python -m tests.test_mkc_harness           # the judge and the improve policy themselves

## The judge

- Correct: decode tokens equal stock greedy, or, from the first difference on, stock fed OUR tokens rates EVERY one within 0.25
  logits of its best (a position stock itself does not determine - another valid feeding order of the same tokens ranks ours within
  the margin - is accepted, listed as "unstable", at most 2 per stream; GLM-4.7-Flash has one); spec tokens identical to our
  plain decode and identical on replay (tokens and acceptance). A wrong case fails the run: fix or revert before anything else.
- Faster: interleaved rounds in alternating order; speedup = median of the paired per-round ratio stock ms / ours ms. `win` needs a
  median >= 1.01 AND the whole interquartile range above 1; `LOSS` is the mirror; else `tie`. (Minimum-of-rounds verdicts flipped
  with session drift: do not go back to them.)
- Speculative cases compare our best option (plain or fused spec at its best k) with the best stock option (mlx_lm plain or
  speculative, same draft, best k). Never quote a spec speedup against stock plain as a win over stock.
- Speculative time is per EMITTED token (the last round may pass the requested count; those tokens are real output).
- Ledger: results/scorecard/ledger.jsonl. It is the history; do not edit it by hand.

## Evaluation is cheap on purpose; keep it that way

- A row carries a fingerprint (compiled source + instruction words + launch code + library versions + inputs). An unchanged
  fingerprint is not re-measured: after a change, a full scorecard only pays for the programs the change reached. `--fresh` overrides.
- Rounds stop once a verdict is clear; the tuner drops candidates that can no longer reach the gain, and never measures a candidate
  that compiles to the incumbent's program (a knob that does not reach the model).
- Benchmark inputs are frozen (mkc/harness/prompts.json, third_party corpus). Do not build prompts from files that get edited.
- Do not run the full scorecard as a ritual. Run the models a change can reach; run `--quick` while iterating.

## One iteration

1. `mkc improve` first: it works the queue by itself and reverts what the scorecard does not confirm. Read results/improve/report.md.
2. For what it leaves, pick the worst case and diagnose before changing code:
   - decode: the roofline in the report (per op class, GB/s against the weight floor, gap in ms).
   - spec: `bench/mkc_spec_anatomy.py --k K` splits a round into draft half, verify half and fusion cost against stock's parts. Check
     acceptance (tokens per round) of both sides first: with equal round time, a spec "loss" can be draft luck.
   - then the apple-megakernel-optimization skill: ablate, microbenchmark the real shape, confirm in situ.
3. Form ONE hypothesis, design the measurement that would kill it, then change an op or the compiler. Prefer a knob (default off)
   so the tuner decides per model; a new knob goes in the adapter's KNOBS and, if it needs a joint axis, in tune.axes / spec_axes.
4. Gates, in order: tests for the touched ops (test_mkc_mt, test_mkc_spec, test_mkc_core, test_mkc_<arch>), then the scorecard.
5. Keep only if the target improved and nothing else regressed beyond 2%. Record what was learned, including negative results.

## Rules

- One GPU job at a time. Do not edit mkc/ while a scorecard, tune or improve runs (each job imports the code fresh).
- GPU health check brackets every measurement; a degraded run is not evidence. Session-to-session noise is a few percent: only
  interleaved comparisons inside one process count.
- <= 1024 threads per GPU core; never remove barrier time-outs.
- A program that reads buffers through the pointer table needs them resident: the runtime sets the wired limit; do not bypass it.
- Results that look too good are bugs until proven otherwise (a 4x "speedup" here was a kernel reading non-resident memory).
- Do not commit or push unless the user asks.

## What has paid so far (check these first on a new model)

| symptom | cause | fix |
|---|---|---|
| GEMVs at 100-118 GB/s inside the megakernel, 130 as ordinary kernels | statically strided rows: workers drift apart, uneven last round | ticketed rows (`dyn`), 16-24 loading simdgroups, 32 lanes x 1 row |
| multi-row GEMV collapses from 4 rows on long inputs | activations [T, K] in fp32 overflow L1 | bf16 activations + precomputed input sums (chunk_sums) |
| multi-row GEMV ALU-bound | bias term re-adds x for every weight row | chunk_sums |
| draft half slower than its parts | a step run every round for a case that rarely happens | fold it into a 2-row first step (weights read once) |
| width not divisible into 32-lane steps (K = 2560) | lanes with unequal work | `bal` (fewer lanes per row) |
| long context attention slow | thousands of tiny chunk partials written and merged | `nsl`: chunk length grows with position |
| few KV heads with many q heads each (Qwen2.5: 2 x 6) | one item per KV head and chunk leaves simdgroups idle | `qs` query split |
| speculation correct but acceptance low | draft state bug: the target hides it | test draft == target accepts everything (after syncing position S - 1, which stock prefilled for the target and the draft recomputes); replay gives the same histogram |
| MoE diverges from stock more often than stock from itself | router weights / expert sum rounded differently | MLX sums bf16 one term at a time, rounding each step, in argpartition order: test the router on logits with forced ties against stock code |
| gate fails by whole logits on one token | check stock first: its own greedy tokens must score 0 on the checker's path, and does its answer change with the prompt split? | the checker feeds stock exactly as stock_decode does; a different split is enough to move GLM logits by 6+ |
| speculation slower after a decode retune | the spec target inherits the decode knobs | rescore the pairs too (improve does, including pairs that draft with the tuned model), then `tune --spec` |
| right first speculation round, wrong later ones | ticketed op whose item count varies per run | tickets number from loop_i only for fixed counts; otherwise an earlier instruction zeroes the counter (ops_moe.moe_plan) |

Did not pay: fusing barriers (they cost ~nothing), batching attention-merge loads (slower), level scheduling on dense models (their
programs are strictly serial: it changes nothing).

Open: tensor-unit (Metal 4 matmul2d) verify GEMV for >= 4 rows (gives up bit-identity with single steps); in-kernel adaptive draft
length; recurrent-state rollback for hybrid targets; speculation for the gpt-oss / Nemotron / GLM / Qwen3.5 adapters (their expert
blocks are not on ops_moe, and none of them has a same-vocabulary draft locally); MLP biases; tied unquantized embeddings;
non-4-bit-group-64 quantization in the dense adapter.

Before building speculation for a target, run `mkc applicability <key>`: the weight bytes of a T-row pass on the model's real
routing give the tokens per round needed to break even and the ceiling with a perfect drafter.

## Adding a model

1. `mkc models` says whether an existing adapter takes it. If yes: `mkc onboard <dir>` (add `--draft` for a speculative pair with the
   same vocabulary). Done unless the report lists open cases.
2. If it says unsupported, the reason names the missing feature. Add it to the adapter / ops, teach onboard.inspect, onboard.
   (head_dim 64 and unquantized embeddings were added this way, found by onboarding TinyLlama.)
3. A dense model with another MLP block: subclass Qwen3Net and override check_mlp / bind_mlp / mlp_step / mlp_verify
   (mkc/models/qwen3moe.py is the whole adapter for Qwen3-MoE, speculation included).
4. New architecture: write the adapter in mkc/models/ (op graph; reuse ops_q4 / ops_attn; add ops only for what is new), a per-layer
   diff test against stock (tests/test_mkc_glm.py is the template), a KNOBS dict (the tuner derives its search space from it), add
   it to mkc/archs.py and onboard.ADAPTERS. For speculation the adapter needs `verify(T, st, dt)` whose rows are bit-identical to
   single steps (tests/test_mkc_mt.py).
