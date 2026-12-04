# metal-megakernels

**mkc** is a small compiler and runtime for *megakernels* on Apple-silicon GPUs. It runs a model's whole decode loop, or a whole
speculative-decoding round, inside one persistent Metal kernel with no CPU in the loop. It is written in Python and Metal on top
of [MLX](https://github.com/ml-explore/mlx) and decodes MLX checkpoints.

It is a research project, developed and measured on one base M5 (10-core GPU, 32 GB). It does batch-1 greedy decoding and is not
a general inference library.

## How it works

You describe a program as a graph of ops, each a Metal body with typed buffers marked read or write. mkc plans the memory, works
out where GPU threads must synchronize, and generates one kernel that interprets the program.

![Programming model: a graph of typed ops is compiled into an instruction stream that one persistent kernel runs](docs/img/programming_model.svg)

## Quickstart

You need an Apple-silicon Mac with a **10-core GPU** (see [Safety](#safety-read-before-running-on-another-chip)), Python 3.12+
and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/KevGomes1403/metal-megakernels
cd metal-megakernels
uv sync
uv run hf download mlx-community/Qwen3-0.6B-4bit --local-dir models/mlx/Qwen3-0.6B-4bit

uv run python -m bench.gpu_health      # no leftover GPU work, normal bandwidth
uv run python -m mkc qwen3 "Explain unified memory in one sentence." --max-tokens 100
```

Speculative decoding adds a small draft model with the same tokenizer:

```sh
uv run hf download mlx-community/Qwen3-8B-4bit --local-dir models/mlx/Qwen3-8B-4bit
uv run python -m mkc qwen3 "Write a function that reverses a list." \
    --model models/mlx/Qwen3-8B-4bit --draft models/mlx/Qwen3-0.6B-4bit --k 2
```

From Python (run from the repository root):

```python
from mkc.generate import Engine

engine = Engine("qwen3", "models/mlx/Qwen3-0.6B-4bit")
for piece in engine.generate("Name three planets.", max_tokens=100):
    print(piece, end="", flush=True)
```

Prefill runs in stock MLX; mkc takes over for decoding.

## Writing your own ops

```python
import mlx.core as mx
from mkc.core import Graph, OpDef

SCALE = OpDef("scale", bufs=[("x", "f32", "r"), ("y", "f32", "w")], scalars=[("n", "u"), ("a", "f")], body="""
    for (uint i = gsg * 32 + lane; i < n; i += nsg * 32) y[i] = a * x[i];""")   # Metal, run by every thread

n = 1 << 16
g = Graph("hello")
x = g.external("x", mx.arange(n, dtype=mx.float32))   # an existing MLX array
y = g.tensor("y", n, "f32", kind="state")             # a buffer the host can read
g.emit(SCALE, x=x, y=y, n=n, a=2.0)
prog = g.compile()                                    # memory plan, barriers, code generation
prog.run()
```

[`examples/hello_op.py`](examples/hello_op.py) is a complete two-op version (`PYTHONPATH=. uv run python examples/hello_op.py`).
The rules for op bodies are in `OpDef` in [`mkc/core.py`](mkc/core.py). Any op class can also be emptied, run twice or tapped,
to see where time goes.

## What gets fused

Each decode step is a flat instruction stream. Normalization, residual adds and activation functions are folded into the
matrix-vector instructions next to them.

![One decode step as mkc instructions, and how a mixture-of-experts layer differs](docs/img/decode_fusion.svg)

## Speculative decoding in one kernel

A small model proposes `k` tokens (at most 4) and the large model checks them in one pass. mkc puts both models, the accept logic
and the loop in a single kernel.

![A speculative decoding round: draft steps, one multi-row verify pass and accept, all in one dispatch](docs/img/speculation_round.svg)

Targets can be dense or Qwen3-MoE, with a dense draft model, or `--ngram` for an in-kernel prompt-lookup drafter. Speculation
pays less on mixture-of-experts targets, because checking several tokens reads every expert any of them routes to.

## Performance

Speedup is stock `mlx_lm` time per token divided by mkc's, so **1.10x means 10% faster**. Of 53 cases, 49 are faster, 4 tie and
none are slower. A case counts as faster only if the median of alternated, paired runs is at least 1.01x with its whole
interquartile range above 1.

**Decode** (4-bit checkpoints, range over contexts of 64, 512 and 2000 tokens):

| Model | `arch` | Type | Speedup |
|---|---|---|---|
| Nemotron-3-Nano-30B-A3B | `nemotron` | Mamba2 hybrid, MoE | 1.105x to 1.116x |
| gpt-oss-20b | `gptoss` | MoE, FP4 weights | 1.109x to 1.112x |
| Qwen3.5-35B-A3B | `qwen35` | gated DeltaNet hybrid, MoE | 1.064x to 1.086x |
| GLM-4.7-Flash | `glm` | latent attention, MoE | 1.039x to 1.075x |
| Qwen3-30B-A3B | `qwen3moe` | MoE | 1.041x to 1.050x |
| Qwen2.5 1.5B / 7B | `qwen2` | dense | 1.020x to 1.100x |
| Qwen3 0.6B / 4B / 8B | `qwen3` | dense | 1.003x to 1.081x (two ties) |
| TinyLlama 1.1B | `llama` | dense | 1.018x to 1.040x |

Llama 3.2 3B also runs but has no result in the committed ledger. The dense adapter expects group-64 4-bit weights, head size 64
or 128, no MLP biases and no tied unquantized embeddings; Mistral should fit but is untested.

**Speculative decoding**, against the faster of `mlx_lm` plain and `mlx_lm` speculative with the same draft, each side at its
best `k` from 1 to 3:

| Target + draft | Continue source code | Rewrite code | Table of primes | Summarize | Explain |
|---|---|---|---|---|---|
| Qwen3-4B + 0.6B | 1.021x | 1.031x | 1.075x | 1.016x | 1.058x |
| Qwen3-8B + 0.6B | 1.065x | 0.995x (tie) | 1.024x | 1.006x (tie) | 1.044x |
| Qwen2.5-7B + 1.5B | 1.109x | 1.069x | 1.098x | 1.037x | 1.070x |
| Qwen3-30B-A3B + 0.6B | 1.112x | 1.056x | 1.220x | 1.057x † | 1.054x † |

† Drafting does not pay here, so both sides decode plainly.

Read these with care:

- Margins are small because decoding is limited by memory bandwidth, and stock MLX is already close to it.
- Most of speculation's gain over plain decoding is available in `mlx_lm` too. On the table of primes, Qwen3-8B takes 34.0 ms
  per token plain, 13.7 with `mlx_lm` speculative and 13.4 with mkc.
- Tuning profiles were fitted on inputs like those scored: decode on the same text and context lengths, speculation on the
  source-code prompt only. Expect less elsewhere.
- Tokens match stock's greedy output, or differ only where stock rates the two choices within 0.25 logits (floating-point
  summation order). One GLM-4.7-Flash position is excused and listed. Speculative output is identical to mkc's own plain decode.
- Results are the latest undisturbed run of each case (2026-12-03), not one sweep. `uv run python -m mkc results` rebuilds them
  from [`results/scorecard/ledger.jsonl`](results/scorecard/ledger.jsonl).

## Harness: test, tune and add models

The harness checks correctness first, then times mkc against stock and tunes per-model knobs. Its text benchmark is built from
llama.cpp's sources:

```sh
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout f6d944f      # the revision used for the results above
```

| `uv run python -m mkc ...` | What it does |
|---|---|
| `models` | list local models and what each still needs |
| `onboard models/mlx/X` | add a model of a supported type: check, tune, score, diagnose |
| `scorecard [--quick]` | correctness and speed of every case against stock |
| `tune <key>` | search the knobs, write `profiles/<model>.json` |
| `improve` | unattended: tune the worst case, keep only confirmed gains |
| `roofline <key>` | per op class, achieved bandwidth against the weight-read floor |
| `applicability <keys>` | whether speculation can pay off for a target |

A new architecture needs an adapter in [`mkc/models/`](mkc/models) and an entry in [`mkc/archs.py`](mkc/archs.py). `verify` and
`results` are also available; tests are in `tests/` (start with `uv run python -m tests.test_mkc_harness`).

## Safety: read before running on another chip

- The grid assumes **10 GPU cores**, and all 10 threadgroups must run at once for its barrier to complete. On a GPU with fewer
  cores, do not run it unchanged. Metal does not formally guarantee this even on 10.
- A stuck barrier aborts itself, but a hung persistent kernel can keep the GPU busy after its process exits. Run one heavy GPU
  job at a time, and check with `bench.gpu_health` if things turn slow.

## Repository layout

| Path | Contents |
|---|---|
| `mkc/` | compiler (`core`, `passes`), op libraries (`ops_*`), model adapters (`models/`), `generate`, `spec`, `harness/` |
| `profiles/`, `results/` | tuning profiles and measurements |
| `examples/`, `tests/`, `bench/` | the example, tests and benchmarks |
| `kernels/` | the earlier hand-written megakernels mkc grew out of ([details](kernels/README.md)) |
| `.claude/skills/` | guides to writing and optimizing megakernels, for coding agents and people |
