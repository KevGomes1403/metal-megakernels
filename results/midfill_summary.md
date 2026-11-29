# Step 3a: short-midfill breakdown (MLX vs llama.cpp, real text)

2026-11-28. Qwen3-30B-A3B. Prompt text is real code (llama.cpp sources). Both frameworks get the same token IDs.

Scripts:
- `bench/midfill_probe.py`: per-component breakdown
- `bench/rhs_pad_probe.py`: kernel-selection hypothesis test
- `bench/llamacpp_midfill_real.py`: llama-server prompt-cache timings

## 1. Real routing is far more concentrated than random

Distinct experts per layer when S new tokens are routed:

| S | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| real code tokens | 27 | 37 | 45 | 58 | 80 | 91 |
| uniform (random tokens) | 52 | 82 | 112 | 126 | 128 | 128 |

The memory floor at S=64 is **63 ms with real text**, not 131 ms. llama-bench's random tokens overstate MoE midfill cost. **Never benchmark MoE midfill on random tokens.**

## 2. MLX's cliff below 64 tokens comes from a kernel-selection heuristic

MLX v0.32.5, `GatherQMM::eval_gpu` (quantized.cpp:2426):

```cpp
// TODO: Tune 16 and 4 here a bit better.
if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4) { gather_qmm_rhs(...) }
```

- B is the number of (token, expert) rows, i.e. S × 8.
- E is the **total** number of experts (128).
- Below S=64, B/E < 4, so MLX falls back to a per-row qmv. That kernel re-reads an expert's weights for every token routed to it.
- The rule assumes uniform routing. With real routing, S=32 has ~5.7 rows per *active* expert, but B/E = 2.

Measured single forward pass, P=0:

| S | 8 | 16 | 32 | 48 | 56 | 63 | **64** | 128 |
|---|---|---|---|---|---|---|---|---|
| MLX stock (ms) | 53 | 86 | 154 | 219 | 253 | 282 | **106** | 162 |
| MLX, batched kernel forced (pad to 4E rows) | 74 | 83 | 92 | 99 | 102 | 106 | 107 | 162 |
| speedup | 0.71× | 1.04× | 1.66× | 2.23× | 2.48× | **2.66×** | — | — |

- Forcing the batched kernel wins from ~16 tokens up.
- At S=8 the padding (448 dummy rows) costs more than it saves. A real fix should pick the kernel by rows per *active* expert, or pad per expert group. It shouldn't pad to a fixed 4E.
- Accuracy vs. an fp32-activation reference:
  - Top-1 agreement is the same for both paths (92–97%).
  - Relative logit RMS error, padded vs. stock: 0.026 vs 0.037 at S=24, 0.088 vs 0.046 at S=48, 0.080 vs 0.043 at S=63.
  - The higher error at 48–63 needs a look before shipping.

## 3. `generate_step` makes it worse

mlx-lm prefills S−1 tokens, then runs one more forward for the last token. A 64-token tool output therefore runs as **63 + 1**:
- The 63 lands on the slow path.
- The +1 is an extra full weight-streaming forward, ~16–20 ms.

Result: **TTFT is 311 ms, versus 106 ms for a single 64-token forward.** Every S from 9 to 64 hits the slow path.

## 4. MLX vs. llama.cpp, real text

Times in ms. MLX "fwd" is a single forward; TTFT goes through `generate_step`.

| S | floor (mem) | MLX TTFT (stock) | MLX fwd (stock) | MLX fwd (forced rhs) | llama.cpp prompt_ms |
|---|---|---|---|---|---|
| 8 | 32 | 93 | 53 | 74 | 63 |
| 16 | 42 | 111 | 86 | 83 | 115 |
| 32 | 50 | 179 | 154 | 92 | 117 |
| 64 | 63 | **311** | 106 | 107 | **128** |
| 128 | 85 | 190 | 162 | 162 | 180 |
| 256 | 96 (compute ~100) | 267 | 251 | 251 | 282 |

At P=8192:

| | S=8 | S=16 | S=32 | S=64 | S=128 | S=256 |
|---|---|---|---|---|---|---|
| llama.cpp | 107 | 203 | 200 | 227 | 354 | 647 |
| MLX fwd | — | 131 | — | 168 | — | 406 |

- llama.cpp has its own cliff between 8 and 16 tokens (63 → 115 ms).
- With the heuristic fixed and the S−1+1 split removed, MLX would beat llama.cpp at every S ≥ 16.

## 5. What's left after the fix (S=64, P=0: 107 ms vs. 63 ms floor)

Per-component time summed over 48 layers:

| component | time |
|---|---|
| expert MLP (`SwitchGLU`) | 90 ms vs. 58 ms expert floor (~64% of bandwidth) |
| attention | 12 ms |
| router + top-k | noisy, 6–58 ms; needs the GPU trace |

**Attention over a cached prefix:** at P=8192, S=64 adds +58 ms over P=0. Attention FLOPs alone imply ≥27 ms, and the KV read once is 6 ms. At S=256 it adds +156 ms vs. a 106 ms FLOP floor.

## Midfill optimization targets, in order of payoff

1. **Kernel choice for the expert matmuls.** Choose by rows per active expert, not B/E. Up to 2.7× on S ∈ [16, 64).
2. **Remove the S−1+1 split.** Run one forward over all S new tokens and sample from the last logits. Saves ~16–20 ms per turn, more at depth.
3. **A short-midfill MoE kernel that streams each expert once.** It's at 64% of bandwidth today. Better still, one fused gate+up+down pass per expert, which is where a megakernel-style design helps. Target: 107 → ~70 ms at S=64.
4. **Midfill attention over a long prefix** (S queries × P keys, GQA 8:1). Currently ~2× its FLOP floor at S=64.
5. **Router/top-k overhead at small S:** pin it down with the Metal trace.
