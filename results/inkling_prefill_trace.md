# Inkling-2-Mini prefill on MLX: kernel-level profile vs floor

Run 2026-11-30 on a base M5 (32 GB) with MLX 0.32.5 and mlx-lm PR #2086. The input is one 2048-token chunk of real text (llama.cpp sources), hidden states only.

## Method

- **Workload:** `bench/inkling_trace_target.py`, run under `xctrace` (Metal System Trace) with the debug MLX build (kernel-name labels) and `MLX_MAX_OPS_PER_BUFFER=0`.
  - MLX commits a buffer when ops > limit. Use 0, not 1: 1 gives two ops per buffer.
- **Analysis:** `bench/inkling_trace_ops.py` cuts each of the 48 layer visits at anchor kernels.
- **Overlap rule:** independent command buffers overlap on the GPU. A heavy kernel (attention, expert matmul, GEMM) owns any instant it runs in; otherwise the latest-started kernel owns it.
  - This counts small ops that overlap a heavy kernel as hidden, so the glue numbers are lower bounds.
- **Floors:** 15.5 TFLOP/s and 128 GB/s, as in `inkling_roofline_tables.md`.
- **Wall time:** the traced span is 3.69 s at d=0. The untraced run in `inkling_baselines.md` took 3.89 s (527 tok/s).

## Where the time goes

| Part | d=0 measured | d=0 floor | × | d=8192 measured | d=8192 floor | × |
|---|---|---|---|---|---|---|
| Expert matmuls (`gather_qmm_rhs_nax`) | 1071 ms | 808 | 1.33 | 1074 ms | 808 | 1.33 |
| Dense GEMMs (attention projections, o_proj, message gates, router, bias table) | 540 ms | ~380 | 1.4 | 541 ms | ~380 | 1.4 |
| Attention core (`relative_attention`) | 369 ms | 63 | **5.9** | 1028 ms | 186 | **5.5** |
| **Glue:** casts, elementwise, norms, convolutions, depth attention, MoE sort and combine | **≥1555 ms** | ~300 | **~5** | ≥1588 ms | ~300 | ~5 |
| GPU idle (inflated by one op per buffer) | 155 ms | 0 | | 501 ms | 0 | |
| **Total** | **3690 ms** | **~1550** | **2.4** | **4732 ms** | **~1670** | **2.8** |

The gap to the floor at d=0 is about 2.1 s. Glue accounts for 1.25 s of it (58%), attention for 0.31 s, experts for 0.26 s, GEMMs for 0.16 s and idle time for 0.15 s.

At d=8192 the attention gap grows to 0.84 s and becomes about as large as the glue gap.

## Why

### 1. Glue: too many full passes over the activations, most of them in fp32

- One chunk launches **6,432 kernels**, about 134 per layer visit:
  - 2,434 casts/copies, about 50 per visit, costing ≥535 ms
  - 1,304 unfused elementwise ops, ≥527 ms
  - 373 RMS norms
  - 208 reductions
- Each kernel runs at roughly memory speed. A bf16→fp32 cast of a 2048×2304 activation moves 28 MB, about 0.22 ms. The cost comes from the number of passes, not from slow kernels.
- The reference code upcasts to fp32 at every module boundary.

Examples from one visit:

| Module | What happens |
|---|---|
| `ShortConvolution` (4 per visit) | 8 kernels: concat, conv, 4 casts, add, divide |
| `MessageGate` (4 per looped visit, passes 2–3) | 2 norms, concat, casts, 3 GEMMs (2 in fp32 weights), 2 tanh, 4 elementwise |
| MoE combine | 4 kernels: unsort gather, cast to fp32, multiply by routing weights, sum over top-8. Each is a pass over a 2048×8×2304 tensor (151 MB in fp32). **333 ms per chunk (6.9 ms per visit)** for what fits in the down-projection epilogue. |

### 2. Attention: the custom kernel doesn't use the M5 neural accelerators

- `kernels.py:relative_attention` uses 8×8 `simdgroup_matrix` tiles, 16 keys per iteration and fp16 conversion.
- It runs at **2.6–2.9 TFLOP/s** on every shape. MLX's own `mx.fast.scaled_dot_product_attention` (NAX) reaches 12–14 TFLOP/s on the same shapes:

| Shape | relative_attention | mx.fast SDPA, causal (does more work) |
|---|---|---|
| L=2048, SWA 1024 | 7.38 ms | 2.12 ms |
| L=2048, S=2048 | 9.55 ms | 2.11 ms |
| L=2048, S=10240 | 79.8 ms | 16.4 ms |

- The relative bias is also built as a dense [L, 24, 1024] bf16 table (100 MB per visit) by a GEMM, then read back by attention. With d_rel=16 it can be computed in the kernel from the r states.

### 3. Experts (1.33×) and dense GEMMs (1.4×)

These are near their floors. They are second-order until the first two are fixed.

## Fixes, ranked by gain per effort

| # | Fix | Saves (d=0 / d=8K) | Effort |
|---|---|---|---|
| 1 | Fuse the glue: `mx.compile` the convolutions, message gates and residual+norm blocks so fp32 intermediates stay in registers (same math) | ~0.6–0.9 s / same | Low |
| 2 | Fused MoE combine (gather + weighted sum over top-8), or the combine from our midfill kernel | ~0.3 s / same | Low |
| 3 | NAX relative attention with the bias computed in the kernel, sinks and window (port of steel_attention_nax) | ~0.3 s / ~0.85 s | Medium |
| 4 | Expert matmul and GEMM efficiency (midfill kernel work) | ~0.4 s / same | Medium |

Fixes 1–3 should take d=0 from about 3.7 s to about 2.2–2.4 s (850–930 tok/s), and d=8K from 4.7 s to about 2.6 s.

## After fixes 1–3 (2026-11-30)

**Code:**
- `kernels/inkling_prefill.py`: fused prefill path for one decoder visit, installed with `patch(model)`. It is used for chunks of L ≥ 32; decode and the L=8 DSpark verify still go through the stock code.
- `kernels/inkling_attention.py`: NAX relative attention.
- `bench/inkling_prefill_check.py`: correctness gate and timing.

### Changes

**Glue fusion.** One visit now takes about 40 kernels instead of 134:
- **Row kernels:**
  - `attn_in`: rms, depth attention, input norms or message-gate inputs
  - `gate_out`: message-gate output and norm
  - `qkv_post`: k/v short convolutions, q/k/r L2 clips, v RMS, tau
  - `post_attn`: convolution, residual, rms, depth attention, post-attention norm
  - `combine`: weighted sum over the top-8 experts
  - `layer_out`: post-MLP convolution and residual
- **GEMMs:** projections that share an input go through one GEMM:
  - q, r, gate and sink always share one GEMM.
  - k and v join that GEMM when their input is shared (SWA without messages).
  - Global layers add the dynamic-convolution weight projections to the k and v GEMMs.
- **Message gates:** the 3 gates run as one batched down GEMM and one batched up GEMM.
- **MoE permutation:** a permutation-inverse kernel replaces the second argsort.
- **Numerics:** the same fp32 intermediates and bf16 rounding points as the reference.

**Attention.** The new kernel is MLX's `attention_nax` (BQ=64, BK=32) with these changes:
- per-row sinks
- causal, window and key_start masking
- the relative bias computed in the kernel: a 16×64 NAX product of r and proj per key block, staged in threadgroup memory and rounded to bf16 as in the reference. The 100 MB bias table and its GEMM are gone.

Speed on its own, against the stock kernel plus its bias table:

| Shape | Stock + table | NAX |
|---|---|---|
| SWA, L=2048 | 8.1 ms | 2.6 ms (3.2×) |
| L=2048, S=10240 | 78.9 ms | 18.0 ms (4.4×) |
| L=2048, S=4096, key_start=500 | 23.4 ms | 5.6 ms (4.2×) |

- With G rounded to bf16, it matches the stock kernel to one bf16 ulp, including ragged L and S.
- At L < 256 the stock kernel is faster, so the fused path falls back to it there.

### Result

All timings are untraced, round-robin, best of 3.

| | Stock | Fused | Speedup |
|---|---|---|---|
| 2048-token chunk, d=0 | 3525 ms (581 tok/s) | **2073 ms (988 tok/s)** | 1.70× |
| 2048-token chunk, d=8192 | 4148 ms (494 tok/s) | **2242 ms (914 tok/s)** | 1.85× |
| `generate_step`, 5,028-token prompt: TTFT | 9.55 s | **5.87 s** | 1.63× |
| Decode ITL after that prompt | 54.1 ms | 53.8 ms | (unchanged; decode is stock) |

**Gate (4,096 tokens, every 4th position):**

| Comparison | Top-1 agreement | Mean KL |
|---|---|---|
| Fused vs stock | 99.22% | 0.00204 |
| Noise floor: stock at 1024-token chunks vs stock at 2048 | 99.22% | 0.00184 |

In generation, the first 33 tokens are identical. The two outputs then split on a near-tie and both stay coherent.

**Where it stands:** about 1.34× the floor at d=0 (about 1.55 s), down from 2.3×.

**What is left at d=0** (trace `traces/ink_fused2`):

| Part | Measured | Floor |
|---|---|---|
| Expert `gather_qmm` | ~1.09 s | 0.81 |
| Dense NAX GEMMs | ~0.45 s | ~0.40 |
| Attention | ~0.12 s | 0.06 |
| Row kernels and MoE permutation/SwiGLU | ~0.40 s | |

The row kernels now each run at about memory speed. Beyond this point, the gains come from GEMM epilogues and prologues:
- SwiGLU in the gate_up epilogue
- combine in the down-projection epilogue
- the x permutation folded into the gate_up loads
- an expert kernel above MLX's ~11.5 TFLOP/s
