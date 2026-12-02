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

## mkc: a megakernel compiler for decode

`mkc/` turns "one persistent kernel per decode loop" into a reusable runtime: an op graph with
byte-interval barrier derivation, an arena planner, a software grid barrier, dynamic work
tickets, an on-GPU token loop, and profiling hooks (knockout, duplication, tap). Models are
ports built on it; plan, design and measurements are in `docs/megakernel_compiler_plan.md`.

Batch-1 greedy decode on a base M5, interleaved A/B against stock `mlx_lm` with the same greedy
tokens. Speedup = stock ms/token divided by mkc ms/token, so 1.10x means 10% faster than stock:

| Model | ctx 64 | ctx 512 | ctx 2000 | Byte floor (ms/token) |
|---|---|---|---|---|
| Qwen3.5-35B-A3B 4bit (gated DeltaNet hybrid MoE) | 1.09x | 1.09x | 1.07x | 14.0 |
| gpt-oss-20b MXFP4 (sliding/full attention, sinks) | 1.11x | 1.11x | 1.10x | 15.35 |
| Nemotron-3-Nano-30B-A3B (Mamba2 hybrid MoE) | 1.10x | 1.10x | 1.10x | 15.09 |
| GLM-4.7-Flash 4bit (MLA + MoE) | 1.05x | 1.06x | 1.04x | 15.86 |
| Qwen3-0.6B 4bit | 0.96x | 0.99x | | not a target (tiny model, slightly slower than stock) |

The byte floor is bytes read per token divided by the measured 127.5 GB/s GPU peak. Stock
streams at 85-90% of that, mkc at ~95-98% on three of the four. Scope: batch-1 decode only,
no prefill or speculation yet, and each model is a hand-written port (new ops where needed).

    uv run python -m bench.mkc_vs_stock glm --ctx 64,512,2000     # interleaved A/B vs stock
    uv run python -m bench.mkc_tune_arch qwen35 --sweep act1=16,24 # end-to-end knob sweep
    uv run python -m bench.mkc_profile_arch nemotron --ko moe_gu   # knockout profile
    uv run python -m bench.mkc_first_token gptoss --n 24           # next-token agreement
    uv run python -m tests.test_mkc_glm --layers 0,1,2             # per-layer diff vs stock

`<arch>` is one of `qwen3 qwen35 gptoss nemotron glm` (`bench/mkc_archs.py`).

## Layout

| Path | Contents |
|---|---|
| `mkc/` | the compiler: `core` (graph, planner, barriers), `passes`, `ops_*` (op libraries), `models/` (Qwen3, Qwen3.5, gpt-oss, Nemotron-H, GLM-4.7-Flash) |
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

`.claude/skills/apple-megakernel-authoring` and `.claude/skills/apple-megakernel-optimization`
hold the process and lessons from this work, written for coding agents (and people): grid
and barrier design, rules for writing ops inside one shared kernel, knockout profiling,
in-op ablations, a symptom -> cause table, measured M5 numbers, and helper scripts.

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
