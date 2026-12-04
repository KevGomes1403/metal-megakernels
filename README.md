# metal-megakernels

Persistent ("mega") kernels for LLM inference on Apple-silicon GPUs, written in Metal through
MLX. One dispatch runs a whole decode step, or a whole speculative-decoding round, with no
CPU in the loop. Measured so far on a base M5 (10-core GPU, 32 GB).

## Headline: fused speculative decoding beats MLX

Inkling-2-Mini (looped MoE, 48 layer visits per token) with its DSpark drafter, K = 3 drafts
per round. The whole round runs in one megakernel launch: draft -> verify -> accept ->
commit -> inject. Tokens are identical to the MLX DSpark reference.

| Prompt | Megakernel | MLX DSpark |
|---|---|---|
| gsm8k | **88.6 ms/round, 31.9 tok/s** | 95.0 ms/round, 30.4 tok/s |
| humaneval | **87.9 ms/round, 34.1 tok/s** | 95.2 ms/round, 30.1 tok/s |

Plain greedy decode in the megakernel: 49.3-49.7 ms/token. A round streams ~10.3 GB of
weights, so its bandwidth floor is ~79 ms; the round runs at ~90% of it.

The gain did not come from removing launch overhead (worth ~1.4 ms per token). It came
from making every op stream at bandwidth *inside* one shared kernel, after finding why the
same op ran 12-25% slower there than standalone:

- **Threadgroup priority:** with two threadgroups per core the M5 issues mostly from one
  (relative speeds 1.0 / 0.12). The fix is one 1024-thread threadgroup per core: 113.9 ->
  104.3 ms per round.
- **Runtime configuration in inner loops:** dtype and stride words read from the
  instruction stream cost ~12% bandwidth on GEMVs. Specializing at compile time took the
  LM heads from 116 to 135 GB/s.
- **Data-dependent exits:** a per-token `break` in the multi-token MoE loop serialized
  loads and FMA chains. Dispatching on the token count to branch-free bodies took MoE
  up-projection from 27.7 to 22.7 ms per round.
- **Lane-0 epilogues and a register budget shared by every op:** see the skills below.

Each fix kept the arithmetic identical: the verify check's per-stage diffs are unchanged
before and after.

`docs/inkling_megakernel.html` explains the design: the grid, interpreter, barrier,
pointer table and loop.

## mkc: a megakernel compiler for decode and speculative decode

`mkc/` turns "one persistent kernel per decode loop" into a reusable runtime: an op graph with byte-interval barrier derivation,
an arena planner, a software grid barrier, dynamic work tickets, an on-GPU token loop, and profiling hooks (knockout,
duplication, tap). Models are adapters on top of it, a harness judges and tunes them, and an agent works on what tuning cannot
fix. Design, plan and measurements: `docs/megakernel_compiler_plan.md`.

### Results against stock MLX (base M5, batch 1, greedy)

Speedup = stock ms/token divided by mkc ms/token, so 1.10x means 10% faster than stock (higher is better). Rounds are
interleaved and the figure is the median paired ratio; a case counts as faster only if it is at least 1.01x with its whole
interquartile range above 1. Over 56 cases: **52 faster than stock, 4 ties, none slower.** These are the latest
undisturbed results of each case on 2026-12-03, assembled from several runs, not one sweep (`results/scorecard/ledger.jsonl`;
the Llama rows are from an interrupted run that did not reach the ledger).

| Decode | ctx 64 | ctx 512 | ctx 2000 |
|---|---|---|---|
| Qwen3-30B-A3B 4bit (128-expert MoE) | 1.041x | 1.048x | 1.050x |
| gpt-oss-20b MXFP4 | 1.112x | 1.111x | 1.109x |
| Nemotron-3-Nano-30B-A3B 4bit (Mamba2 hybrid MoE) | 1.116x | 1.112x | 1.105x |
| Qwen3.5-35B-A3B 4bit (gated DeltaNet hybrid MoE) | 1.086x | 1.083x | 1.064x |
| GLM-4.7-Flash 4bit (MLA + MoE) | 1.075x | 1.064x | 1.039x |
| Llama-3.2-3B 4bit | 1.088x | 1.053x | 1.049x |
| Qwen2.5-1.5B 4bit | 1.100x | 1.058x | 1.022x |
| Qwen2.5-7B 4bit | 1.030x | 1.029x | 1.020x |
| TinyLlama-1.1B 4bit (onboarded with `mkc onboard`) | 1.018x | 1.040x | 1.036x |
| Qwen3-0.6B 4bit | 1.081x | 1.068x | 1.010x |
| Qwen3-4B 4bit | 1.003x tie | 1.007x tie | 1.016x |
| Qwen3-8B 4bit | 1.015x | 1.021x | 1.027x |

Dense models decode close to memory bandwidth in stock MLX already, so their margins are small. Decode tokens match stock's
greedy tokens, or differ only where stock itself rates the two choices within 0.25 logits (fp32 summation order). One
GLM-4.7-Flash position is excused and listed: stock rates our token 6.4 logits behind when fed the way it decodes, and level with
its own when fed the same tokens another way.

### Speculative decoding fused into one megakernel (dense and Qwen3-MoE targets)

`mkc/spec.py` puts the draft and the verification of a speculation round in **one** persistent kernel: a 2-row first draft step,
`k - 1` further draft steps, one T = k + 1 row verify pass over the target (every weight read once, `mkc/ops_mt.py`) and a
control op that accepts the longest matching prefix and restarts the draft, all inside the GPU-side loop. Verify rows use the
summation order of single-token steps, so the output is identical to mkc's plain greedy decode of the target.

Compared with the best of `mlx_lm` plain and `mlx_lm` speculative with the same draft, each side at its best k in 1..3 for that
prompt. ms per emitted token (the plain column is from a short screening pass, so where plain is best it can differ from the
best column by about 1%):

| Target + draft | Prompt | `mlx_lm` plain | `mlx_lm` best | mkc best | Speedup over `mlx_lm` best |
|---|---|---|---|---|---|
| Qwen3-4B + 0.6B | corpus text, ctx 700 | 20.1 | 12.1 | 11.9 | 1.021x |
| | rewrite code | 20.2 | 15.1 | 14.7 | 1.031x |
| | table of primes | 19.1 | 8.8 | 8.2 | 1.075x |
| | summarize a README | 19.7 | 16.3 | 16.0 | 1.016x |
| | free explanation | 19.0 | 15.0 | 14.2 | 1.058x |
| Qwen3-8B + 0.6B | corpus text, ctx 700 | 35.9 | 20.3 | 19.1 | 1.065x |
| | rewrite code | 35.7 | 20.6 | 20.8 | 0.995x tie |
| | table of primes | 34.0 | 13.7 | 13.4 | 1.024x |
| | summarize a README | 35.1 | 24.4 | 24.3 | 1.006x tie |
| | free explanation | 34.1 | 23.2 | 22.3 | 1.044x |
| Qwen2.5-7B + 1.5B | corpus text, ctx 700 | 34.8 | 19.0 | 17.2 | 1.109x |
| | rewrite code | 33.8 | 23.0 | 21.7 | 1.069x |
| | table of primes | 35.9 | 17.9 | 16.4 | 1.098x |
| | summarize a README | 36.9 | 27.0 | 26.0 | 1.037x |
| | free explanation | 34.1 | 24.2 | 22.6 | 1.070x |
| Qwen3-30B-A3B (MoE) + 0.6B | corpus text, ctx 700 | 17.4 | 16.7 | 15.0 | 1.112x |
| | rewrite code | 17.0 | 17.1 | 16.2 | 1.056x |
| | table of primes | 16.0 | 13.7 | 11.2 | 1.220x |
| | summarize a README | 16.7 | 16.9 | 16.0 | 1.057x (plain: drafting does not pay) |
| | free explanation | 16.1 | 16.2 | 15.3 | 1.054x (plain: drafting does not pay) |

**Mixture-of-experts targets.** A verify pass over several tokens reads every expert any of them routes to, so speculation pays
less than on dense models. `mkc applicability` measures this on a model's real routing: with 3 verified tokens, gpt-oss-20b,
Qwen3.5-35B, Nemotron-30B and GLM-4.7-Flash need 1.4 to 1.6 tokens per round to break even on weight bytes, and could reach at
most 1.8x to 2.1x with a free, perfect drafter. Qwen3-30B-A3B is the one wired up, because the Qwen3-0.6B draft shares its
vocabulary: `mkc/ops_moe.py` reads each expert once however many of the verified rows chose it, and the output is identical to
plain decode (`tests/test_mkc_spec.py --target models/mlx/Qwen3-30B-A3B-4bit`). On the two prose prompts acceptance is too low,
and the best option there is plain decode.

Most of the gain over plain decoding comes from speculation itself, which `mlx_lm` also has; the last column is what the fused
megakernel adds. What made it competitive: ticketed GEMV rows, bf16 verify activations with precomputed input sums, folding the
first two draft steps into one 2-row step, and per-shape attention knobs. Fusion by itself was not the win.

### The harness

    uv run python -m mkc models                       # local models: under test, ready to onboard, or what is missing
    uv run python -m mkc onboard models/mlx/X [--draft models/mlx/Y]   # register -> correctness gate -> tune -> score -> diagnose
    uv run python -m mkc scorecard [--models a,b] [--kinds decode,spec] [--quick]
    uv run python -m mkc tune <key> [--spec --ctx 700]                 # in-situ knob search -> profiles/<model>.json
    uv run python -m mkc verify [--models a,b]                         # correctness gates only, no timing
    uv run python -m mkc roofline <key>               # per op class: GB/s against the weight floor
    uv run python -m mkc improve [--minutes 35]       # unattended: tune the worst case, keep only what the scorecard confirms
    uv run python -m mkc applicability <keys>         # can speculation pay off for a target at all (bytes on real routing)

- **Correctness first.** Decode is gated on stock's greedy tokens over several prompts, every position checked; speculation on
  identity with plain decode and on identical replay of tokens and acceptance.
- **Cheap re-evaluation.** A case whose compiled program and inputs are unchanged is not measured again; rounds stop once a
  verdict is clear; the tuner skips candidates that compile to the same program.
- **A shared laptop.** Rounds hit by a burst are dropped for both sides. If stock itself runs more than 6% slower than its
  history on a case, the case is retried, then marked "not judged", and never cached or used to keep a tuning change.
- **Limits of `improve`.** It only searches knobs that already exist. It does not choose the draft length `k`.

### Scope and limits

- Batch-1 greedy decode only; prefill is stock MLX.
- Dense adapter (and its Qwen3-MoE subclass): Qwen3, Qwen2 / 2.5, Llama (Mistral untested); 4-bit group-64 affine weights, head dim 64 or 128, no MLP
  biases, no tied unquantized embeddings. The other MoE and hybrid models are individual adapters.
- Speculation: dense and Qwen3-MoE targets with a dense draft of the same vocabulary. Not for the gpt-oss, Qwen3.5, Nemotron or
  GLM adapters (their expert blocks are separate, hybrids would need state rollback, and no matching draft is available
  locally); verify is capped at 5 rows.
- Tuned and measured on a base M5; other chips need a new grid and new profiles.

    uv run python -m mkc qwen35 "Explain unified memory." --max-tokens 200   # chat: stock prefill, megakernel decode
    uv run python -m mkc qwen3 "Explain a hash map." --model models/mlx/Qwen3-8B-4bit --draft models/mlx/Qwen3-0.6B-4bit --k 2
    uv run python -m tests.test_mkc_harness                                  # the judge and the improve policy
    uv run python -m tests.test_mkc_mt && uv run python -m tests.test_mkc_spec   # bit-identity gates
    uv run python -m tests.test_mkc_glm --layers 0,1,2                       # per-layer diff vs stock

## Layout

| Path | Contents |
|---|---|
| `mkc/` | the compiler: `core` (graph, planner, barriers), `passes`, `generate` (prompt-to-text CLI/API), `spec` (fused draft + verify), `ops_*` (op libraries; `ops_mt` the T-row ops), `models/` (dense family, Qwen3.5, gpt-oss, Nemotron-H, GLM-4.7-Flash), `harness/` (cases, gates, scorecard, tuner, roofline, onboard, improve) |
| `profiles/` | per-model tuning profiles written by the tuner, and the registry of onboarded models |
| `tests/` | `test_mkc_*`: per-layer exactness vs stock mlx_lm, core/op checks |
| `kernels/megakernel/` | Inkling persistent megakernel: `mk` (grid barrier with abort word, interpreter, pointer table, launcher), `model` (ops, program builder), `spec` (fused DSpark rounds) |
| `kernels/inkling/` | fused MLX-path Inkling kernels: `prefill`, `decode_attn`, `decode_moe`, `attention`, `gemv`, `kvq` (int8 KV cache), `moe_prefill`, `offload` (SSD experts) |
| `kernels/moe/` | MoE midfill kernels on the M5 matrix units: `midfill` (+ `midfill_tuned.json`), `staged` |
| `kernels/mlx_headers.py` | pulls MLX's Metal headers for inlining into custom kernels |
| `bench/mkc_*.py` | mkc benches: `mkc_vs_stock`, `mkc_tune_arch`, `mkc_profile_arch`, `mkc_first_token`, microbenches, barrier oracle |
| `bench/mk_*.py` | Inkling megakernel correctness gates, knockout profiles, microbenches; `mk_m0a` asks which models benefit from a megakernel |
| `bench/inkling_*.py` | Inkling baselines, offload, 128K context, serving |
| `bench/moe_*.py` and the rest | step 1-4 characterization and MoE midfill harness |
| `docs/` | `inkling_megakernel.html` (design explainer), `megakernel_compiler_plan.md` (mkc plan and results) |
| `results/` | JSON / markdown outputs of the benches |
| `.claude/skills/` | agent skills: writing and optimizing Apple-silicon megakernels |

## Running the Inkling benches

They need a version of mlx-lm with Inkling-2-Mini support, which is not in upstream mlx-lm.
It lives in a separate fork, checked out at `third_party/mlx-lm-inkling` (git-ignored), with
the model under `data/inkling/hf`.

    PY=third_party/mlx-lm-inkling/.venv/bin/python
    PYTHONPATH=. $PY -m bench.gpu_health          # no orphaned GPU work, sane bandwidth
    PYTHONPATH=. $PY -m bench.mk_verify_check     # verify forward vs MLX
    PYTHONPATH=. $PY -m bench.mk_decode_check     # greedy decode vs MLX
    PYTHONPATH=. $PY -m bench.mk_spec_check       # fused DSpark vs MLX DSpark: tokens, ms/round
    PYTHONPATH=. $PY -m bench.mk_spec_profile --only   # where a round's time goes

Hardware note: the code currently assumes the M5's 10 GPU cores (grid 10 x 1024, at most
1024 threads per core). On other chips, derive the grid from the core count, check
placement with `bench/tg_placement_probe.py`, and re-measure before reusing the tuned
shapes. A persistent grid that is not fully co-resident deadlocks and can keep the GPU busy
after the process dies. The barrier's abort word exists for that reason; keep it.

## Agent skills

`.claude/skills/mkc-optimization-loop` is the outer loop over the harness above. `.claude/skills/apple-megakernel-authoring` and
`.claude/skills/apple-megakernel-optimization` hold the process and lessons from this work, written for coding agents (and
people): grid and barrier design, rules for writing ops inside one shared kernel, knockout profiling, in-op ablations, a
symptom -> cause table, measured M5 numbers, and helper scripts.

## Earlier work: Qwen3-30B-A3B characterization and MoE midfill kernel

Characterizing LLM inference on the M5 to decide where fused / persistent kernels pay off,
starting with Qwen3-30B-A3B.

- `bench/`: microbenchmarks (step 1) and end-to-end baselines (step 2)
- `results/`: JSON outputs + `microbench_summary.md`, `e2e_summary.md`

Setup: `uv sync`; llama.cpp is built in `third_party/llama.cpp` (git-ignored);
models in `models/` (git-ignored).

    uv run python -m bench.run_all          # step 1 microbenchmarks
    uv run python -m bench.e2e_mlx          # step 2, MLX
    uv run python -m bench.e2e_llamacpp     # step 2, llama.cpp

### Kernel-level traces (step 3)

Debug MLX (kernel-name encoder labels) lives in `.venv-dbg`, built from
`third_party/mlx` (v0.32.5) + `patches/mlx-v0.32.5-debug-kernel-labels.patch`:

    git -C third_party/mlx apply ../../patches/mlx-v0.32.5-debug-kernel-labels.patch
    CMAKE_ARGS="-DMLX_METAL_DEBUG=ON" uv pip install --python .venv-dbg/bin/python ./third_party/mlx

    xcrun xctrace record --template 'Metal System Trace' --output traces/ops.trace \
        --env MLX_MAX_OPS_PER_BUFFER=1 --launch -- $PWD/.venv-dbg/bin/python -m bench.trace_target traces/ops midfill
    python3 -m bench.trace_report traces/ops --labels

### MoE midfill kernel harness (step 4)

    uv run python -m bench.moe_fixtures                          # real-routing fixtures -> fixtures/moe/ (~9 min)
    uv run python -m bench.moe_kernel_bench                      # stock + rhs_pad baselines
    uv run python -m bench.moe_kernel_bench --impl pkg.mod:fn    # score a candidate (see module docstring)

Results: `results/moe_harness_summary.md`.

### Midfill MoE kernel (step 4b)

`kernels/moe/midfill.py`: expert-grouped gate+up+SwiGLU / down / combine on the M5 matrix
units (MPP `matmul2d`), knobs tuned per S in `kernels/moe/midfill_tuned.json`.

    uv run python -m bench.moe_kernel_bench --impl kernels.moe.midfill:moe   # score vs floor
    uv run python -m bench.moe_tune                                          # re-tune knobs per S
    uv run python -m bench.moe_kernel_parts --S 16,64,256                    # per-launch breakdown
    uv run python -m bench.moe_e2e                                           # inside the model forward
    uv run python -m bench.stream_probe / bench.alu_peak                     # hardware bounds

Results: `results/moe_kernel_summary.md`.
