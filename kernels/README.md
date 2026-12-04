# Hand-written kernels

Earlier work that came before the `mkc` compiler. All numbers are from a base M5 (10-core GPU, 32 GB).

| Path | Contents |
|---|---|
| `megakernel/` | Inkling persistent megakernel: `mk` (grid barrier with abort word, interpreter, pointer table, launcher), `model` (ops, program builder), `spec` (fused DSpark rounds) |
| `inkling/` | fused MLX-path Inkling kernels: `prefill`, `decode_attn`, `decode_moe`, `attention`, `gemv`, `kvq` (int8 KV cache), `moe_prefill`, `offload` (SSD experts) |
| `moe/` | Qwen3-30B-A3B MoE midfill kernels on the M5 matrix units: `midfill` (+ `midfill_tuned.json`), `staged` |
| `mlx_headers.py` | pulls MLX's Metal headers for inlining into custom kernels |

## Inkling: fused speculative decoding

Inkling-2-Mini (looped MoE, 48 layer visits per token) with its DSpark drafter, 3 drafts per round. The whole round runs in
one megakernel launch: draft, verify, accept, commit, inject. Tokens are identical to the MLX DSpark reference.

| Prompt | Megakernel | MLX DSpark | Speedup per round |
|---|---|---|---|
| gsm8k | 88.6 ms/round, 31.9 tok/s | 95.0 ms/round, 30.4 tok/s | 1.07x |
| humaneval | 87.9 ms/round, 34.1 tok/s | 95.2 ms/round, 30.1 tok/s | 1.08x |

Plain greedy decode in the megakernel: 49.3-49.7 ms/token. A round streams about 10.3 GB of weights, so its bandwidth floor is
about 79 ms and the round runs at about 90% of it.

The gain did not come from removing launch overhead (worth about 1.4 ms per token). It came from making every op stream at
bandwidth *inside* one shared kernel, after finding why the same op ran 12-25% slower there than on its own:

- **Threadgroup priority:** with two threadgroups per core the M5 issues mostly from one (relative speeds 1.0 / 0.12). One
  1024-thread threadgroup per core: 113.9 to 104.3 ms per round.
- **Runtime configuration in inner loops:** dtype and stride words read from the instruction stream cost about 12% bandwidth on
  matvecs. Specializing at compile time took the LM heads from 116 to 135 GB/s.
- **Data-dependent exits:** a per-token `break` in the multi-token MoE loop serialized loads and arithmetic. Dispatching on the
  token count to branch-free bodies took MoE up-projection from 27.7 to 22.7 ms per round.
- **Single-lane epilogues and a register budget shared by every op:** see the skills in `.claude/skills/`.

Each fix kept the arithmetic identical. [`docs/inkling_megakernel.html`](../docs/inkling_megakernel.html) explains the design:
grid, interpreter, barrier, pointer table and loop.

### Running it

These benches need a version of mlx-lm with Inkling-2-Mini support, which is not in upstream mlx-lm. It lives in a separate
fork, checked out at `third_party/mlx-lm-inkling` (git-ignored), with the model under `data/inkling/hf`.

    PY=third_party/mlx-lm-inkling/.venv/bin/python
    PYTHONPATH=. $PY -m bench.gpu_health          # no leftover GPU work, normal bandwidth
    PYTHONPATH=. $PY -m bench.mk_verify_check     # verify forward vs MLX
    PYTHONPATH=. $PY -m bench.mk_decode_check     # greedy decode vs MLX
    PYTHONPATH=. $PY -m bench.mk_spec_check       # fused DSpark vs MLX DSpark: tokens, ms/round
    PYTHONPATH=. $PY -m bench.mk_spec_profile --only   # where a round's time goes

The persistent-grid warnings in the [top-level README](../README.md#safety-read-before-running-on-another-chip) apply here too.

## Qwen3-30B-A3B: characterization

Where do fused or persistent kernels pay off for LLM inference on the M5? Outputs are in `results/`
(`microbench_summary.md`, `e2e_summary.md`). Setup: `uv sync`, llama.cpp built in `third_party/llama.cpp`, models in `models/`.

    uv run python -m bench.run_all          # microbenchmarks
    uv run python -m bench.e2e_mlx          # end to end, MLX
    uv run python -m bench.e2e_llamacpp     # end to end, llama.cpp

### Kernel-level traces

A debug build of MLX with kernel-name labels lives in `.venv-dbg`, built from `third_party/mlx` (v0.32.5) plus
`patches/mlx-v0.32.5-debug-kernel-labels.patch`:

    git -C third_party/mlx apply ../../patches/mlx-v0.32.5-debug-kernel-labels.patch
    CMAKE_ARGS="-DMLX_METAL_DEBUG=ON" uv pip install --python .venv-dbg/bin/python ./third_party/mlx

    xcrun xctrace record --template 'Metal System Trace' --output traces/ops.trace \
        --env MLX_MAX_OPS_PER_BUFFER=1 --launch -- $PWD/.venv-dbg/bin/python -m bench.trace_target traces/ops midfill
    python3 -m bench.trace_report traces/ops --labels

## MoE midfill kernel

`moe/midfill.py`: expert-grouped gate+up+SwiGLU, down and combine on the M5 matrix units (MPP `matmul2d`), with knobs tuned per
sequence length in `moe/midfill_tuned.json`. Results: `results/moe_harness_summary.md`, `results/moe_kernel_summary.md`.

    uv run python -m bench.moe_fixtures                                      # real-routing fixtures, about 9 min
    uv run python -m bench.moe_kernel_bench                                  # stock baselines
    uv run python -m bench.moe_kernel_bench --impl kernels.moe.midfill:moe   # score against the floor
    uv run python -m bench.moe_tune                                          # re-tune the knobs
    uv run python -m bench.moe_kernel_parts --S 16,64,256                    # per-launch breakdown
    uv run python -m bench.moe_e2e                                           # inside the model forward
    uv run python -m bench.stream_probe                                      # hardware bounds (also bench.alu_peak)
