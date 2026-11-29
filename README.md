# m5-megakernels

Characterizing LLM inference on an Apple M5 (10-core GPU, 32 GB) to decide where
fused / persistent ("mega") kernels pay off, starting with Qwen3-30B-A3B.

- `bench/` — microbenchmarks (step 1) and end-to-end baselines (step 2)
- `results/` — JSON outputs + `microbench_summary.md`, `e2e_summary.md`

Setup: `uv sync`; llama.cpp is built in `third_party/llama.cpp` (git-ignored);
models in `models/` (git-ignored).

    uv run python -m bench.run_all          # step 1 microbenchmarks
    uv run python -m bench.e2e_mlx          # step 2, MLX
    uv run python -m bench.e2e_llamacpp     # step 2, llama.cpp

## Kernel-level traces (step 3)

Debug MLX (kernel-name encoder labels) lives in `.venv-dbg`, built from
`third_party/mlx` (v0.32.5) + `patches/mlx-v0.32.5-debug-kernel-labels.patch`:

    git -C third_party/mlx apply ../../patches/mlx-v0.32.5-debug-kernel-labels.patch
    CMAKE_ARGS="-DMLX_METAL_DEBUG=ON" uv pip install --python .venv-dbg/bin/python ./third_party/mlx

    xcrun xctrace record --template 'Metal System Trace' --output traces/ops.trace \
        --env MLX_MAX_OPS_PER_BUFFER=1 --launch -- $PWD/.venv-dbg/bin/python -m bench.trace_target traces/ops midfill
    python3 -m bench.trace_report traces/ops --labels
