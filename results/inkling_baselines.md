# Inkling-2-Mini on base M5 (32 GB): engine baselines and prefill profile

Machine: base M5, 10-core GPU, 32 GB, about 128 GB/s measured. Run 2026-11-29.

## Engines and checkpoint

The weights are thinkingmachines/Inkling-2-Mini (NVFP4) for both engines:

- **llama.cpp b12851** (Metal, M5 matrix units on) reads ggml-org's `Inkling-2-Mini-NVFP4.gguf`.
  - The NVFP4 experts are kept as they are.
  - Attention and the 4 FP8 expert layers become Q8_0.
- **mlx-lm PR #2086** (jundot/mlx-lm@e2b5bbd, MLX 0.32.5) loads the HF checkpoint as it is.
  - NVFP4 experts are decoded in the kernel.
  - Attention stays bf16.

Greedy output is the same on all 3 check prompts.

## Workloads

- Workload driver: `bench/inkling_bench.py` (OpenAI streaming client, real text).
- Settings: temperature 0, speculative decoding off, single user.

## Results

| | llama.cpp | MLX |
|---|---|---|
| 512 prompt: TTFT / ITL | 2.0 s / 42.2 ms (23.7 tok/s) | 1.09 s / 57.2 ms (17.5 tok/s) |
| 16K prompt: TTFT (prefill) | 104.6 s (157 tok/s) | 34.6 s (473 tok/s) |
| ITL at 16K | 50.2 ms | 63.2 ms |
| Midfill, 8K cached + 512 new: TTFT | 3.6 s | 1.46 s |
| AgentX 1cdb6c60ce49 (8 turns, ctx 1.7K..25K): TTFT p50 / max | 7.2 s / 134.6 s | 45.6 s / 60.1 s * |
| AgentX: ITL p50 | 51.9 ms | 64.7 ms |
| Peak footprint | 4.8 GB + 17.6 GB mmapped weights | 24 GB |

\* `mlx_lm.server` never reused the prefix cache across turns (`cached_tokens` = 0 on every turn), so each turn re-prefills the full context.
llama.cpp reuses about 19–21K cached tokens per turn.

## Decode floor (weights read per token)

The loop runs layers 6..17 three times, so there are 48 layer passes per token.

| Engine | Bytes per token | Floor | Measured | × floor |
|---|---|---|---|---|
| llama.cpp | 4.12 GB | 32 ms | 42 ms | 1.3× |
| MLX | about 5.5 GB (bf16 attention) | 43 ms | 57 ms | 1.33× |

## Prefill floor

- Compute is about 10 GFLOP per token:
  - experts: 6.1 GFLOP
  - attention projections: 2.6 GFLOP
  - attention: 0.5–1 GFLOP
- At 13.5 TFLOP/s that is about 1,470 tok/s for S=2048 at d=0, and 1,340 tok/s at d=8K.

## Prefill profile: MLX

- Source: `bench/inkling_prefill_profile.py`.
- Real text, one 2048-token chunk, exclusive per-component times with eval barriers, rescaled to the true time.

| S=2048, d=0: 3.89 s (527 tok/s), 2.8× off floor | Time | Floor | × |
|---|---|---|---|
| Experts (NVFP4 gather_qmm) | 1.42 s | 0.93 s | 1.53 |
| Attention projections (bf16) | 0.69 s | 0.39 s | 1.75 |
| Attention kernel (relative_attention); at d=8K: 1.09 s | 0.38 s | 0.07 s | 5.2 |
| Norms, residual and glue | 0.50 s | – | |
| Loop message gates | 0.41 s | – | |
| Short convolutions | 0.34 s | – | |
| Depth attention | 0.11 s | – | |
| Router | 0.04 s | – | |

The small memory-bound ops (glue, gates, convolutions, depth attention, router) add up to 1.4 s, which is 36% of the time.

## Prefill profile: llama.cpp

- Method: ablation with `llama-bench` (random tokens), 2048-token chunks, ub 512.
- The cost of each component is the time it removes when it is switched off.

| Component | d=0 | d=8K |
|---|---|---|
| Total | 9.73 s (210 tok/s) | 14.09 s (145 tok/s) |
| Dense position-bias table | **4.02 s (41%)** | **7.91 s (56%)** |
| MoE (random routing) | 3.14 s (32%) | 3.26 s (23%) |
| Everything else (FA, projections, glue) | 2.73 s | 3.21 s |

The two costs add: bias + MoE removed together gives 7.0 s, against 4.02 + 3.14 = 7.16 s separately.

## Why MLX prefills 2–3× faster than llama.cpp

1. **The bias table.**
   - Metal does not implement flash attention's indexed bias (`ggml_flash_attn_ext_add_indexed_bias`), so `llama-graph.cpp` falls back to `dense_bias_mask()` on all 48 layer passes.
   - The fallback gathers heads × n_kv × n_tokens in f32, permutes it into a contiguous copy, adds the mask and casts to f16.
   - The cost grows with depth and with ub. ub 2048 is slower than 512: 172 vs 225 tok/s.
   - MLX applies the bias inside its fused `relative_attention` kernel.
2. **The MoE.**
   - llama.cpp's NVFP4 expert matmul takes 3.1 s, against 1.42 s for MLX.
   - Random routing in llama-bench inflates llama.cpp's number. Check it again with real routing.
3. **The rest** is close: about 2.7 s against about 2.5 s for MLX's non-expert time.

## Where to go (prefill)

- For an MLX base: the gap to the floor is
  - small ops: about 1.3 s
  - experts: +0.5 s
  - attention kernel: +0.3 s at d=0, +0.9 s at d=8K
  - attention projections: +0.3 s
- First step: fuse the glue, gates and convolutions. Next: our NVFP4 midfill MoE kernel, and a better relative_attention kernel.
