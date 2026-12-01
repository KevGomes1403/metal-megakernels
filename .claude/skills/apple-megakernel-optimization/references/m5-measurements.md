# Measured numbers: base M5 (10 GPU cores, 32 GB, macOS 26, MLX 0.3x), Nov-Dec 2026

All from this repo's benches. They are hardware facts for one chip; re-measure on other Apple
GPUs (core count, scheduler and cache behavior differ) before relying on them. Session noise
was 10-20%; figures below are min-of-reps within a session.

## Memory system

| Quantity | Value | Source |
|---|---|---|
| GPU read bandwidth, copy benchmark | ~127.5-135 GB/s | bench/gpu_health.py |
| Dense bf16 GEMV streaming, best shape | 130-135 GB/s | bench/mk_gemv_micro.py (LM head 201024x2304, L=4) |
| CPU+GPU concurrent DRAM total | ~145-147 GB/s (GPU drops to 69-83) | memory note m5-concurrent-bandwidth |
| Extra 8 GB resident allocations | -2% on GEMV streaming | bench/mk_gemv_micro.py --ballast |
| SLC prefetch by an independent touch kernel | made chains slower | earlier MLX chain study |

## Launch, barrier, grid

| Quantity | Value |
|---|---|
| Tiny dependent MLX kernel in a chain | ~2.3-3 us |
| Grid barrier (1024 threads/core) | ~1-1.2 us (855 barriers = 1.03 ms) |
| Co-residency | <= 1024 threads/core safe; 2048 resident but slow; beyond deadlocks |
| 2 TGs/core, both busy (20x512) | per-TG relative speed 1.0 / 0.12 |
| 4 TGs/core (40x256) | 1.0 / 0.89 / 0.16 / 0.04 |
| 1 TG/core (10x1024) | all ~equal; total ALU ~350 G dependent FMA/s either way |
| Grid change 20x512 -> 10x1024 | spec round 113.9 -> 104.3 ms; decode 53.1 -> 52.1 ms/token |

## Op-level findings (same math unless noted)

| Change | Before -> after |
|---|---|
| Big GEMV: runtime dtype/stride words in loop vs compile-time | 125 -> 111 us per 2304x3072 (L=4) |
| Big GEMV shape: 4 rows/step all simdgroups -> 1 row/step half simdgroups | qkv 308 -> 298 us; LM head 7.96 -> 6.86 ms |
| Small GEMV (192/64 rows): batched up-front loads | 0.93 -> 0.73 ms per round (48 ops) |
| 4-token NVFP4 MoE up: per-token `break` -> per-count branch-free | 27.7 -> 22.7 ms (44 layers) |
| MoE up: lane-0 SwiGLU epilogue -> one result per lane | 22.6 -> 21.5 ms |
| MXFP8 experts: decode once per load, branch-free tokens | ~90 -> 124 GB/s |
| MoE down: decode once per row-step (rows outer) | 14.3 -> 13.75 ms |
| Gate up-projection: weights read once for all tokens + lane-parallel tanh | 2.3 -> 1.0 ms |
| Expert plan: one thread -> one simdgroup | ~0.8 -> 0.02 ms per round |
| Cross-item prefetch in MoE down | down 13.7 -> 15.1, untouched MoE up 22.9 -> 24.3 (registers) |
| Same MoE instructions, small kernel vs full spec kernel | 22.46 vs 22.49 ms (no effect) |
| Same GEMV instructions, small kernel vs full spec kernel | 126 vs 132 us (+4%) |

## End to end (Inkling-2-Mini, DSpark K=3, gsm8k/humaneval prompts)

| | Megakernel | MLX reference |
|---|---|---|
| Spec round, start of tuning | 149 ms | ~96-101 ms |
| After 1 TG/core | 104.3 ms | |
| After all op fixes above | 87.9-88.6 ms (31.9-34.1 tok/s) | 95.0-95.2 ms (30.1-30.4 tok/s) |
| Plain decode | 52.1 -> 49.3 ms/token | ~47-50 ms/token |
| Estimated byte floor of a round (~10.3 GB) | ~79 ms | |

## Where a 4-token MoE op's time went (ablations, 44 layers)

| Variant | Up (NVFP4 2304x2304) | Down (2304x1152) |
|---|---|---|
| Full (before fixes) | 29.8 ms | 14.4 ms |
| No weight loads (compute only) | 22.8 | 12.5 |
| No decode | 28.5 | - |
| No FMAs | 22.3 | 11.4 |
| No loads, no activation loads, no epilogue | - | 8.9 (after decode-once) |
| Memory floor at 127.5 GB/s | 20.7 | 10.1 |
| MLX's own grouped kernel (chained) | 22.3 | 13.1 |
| Final megakernel | 21.5 | 13.75 |
