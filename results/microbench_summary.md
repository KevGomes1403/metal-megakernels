# Step 1 microbenchmarks — Apple M5 (Mac17,2), 10-core GPU, 32 GB

2026-11-28 · macOS 26.6.2 · MLX 0.32.5 · AC power. Raw data: `results/*.json`.
Wall-clock timing around `mx.eval`; batched so sync cost is amortized unless noted.

## Denominators for MBU / MFU

| | measured | notes |
|---|---|---|
| DRAM read BW (peak) | **~127–130 GB/s** | custom uint4 read kernel ≥512 MB, `mx.sum` 2 GB = 130. ~85% of Apple's 153 GB/s spec. Use **128 GB/s**. |
| Copy (read+write) | ~123 GB/s | |
| bf16 / fp16 dense matmul | **~15.5 TFLOPS** | sustained 60 s at 14.8–15.1 (−2% drift, no thermal warnings) |
| int4 quantized matmul (prefill-shaped, M≥128) | 13.6–15.5 TFLOPS | q/o/kv proj, lm_head |
| MoE `gather_qmm` block, M=4096 | 9.5 TFLOPS | ~62% of dense qmm. Prefill MoE has headroom. |

## Bandwidth vs. transfer size (cold, dependent launches, 128 MB buffers)

| size | 64 KB | 256 KB | 512 KB | 1 MB | 2 MB | **2.5 MB (1 expert)** | ≥8 MB |
|---|---|---|---|---|---|---|---|
| GB/s | 23 | 66 | 89 | 106 | 118 | **120** | 122–129 |
| µs/launch | 2.9 | 4.0 | 5.9 | 9.9 | 17.7 | 22.1 | — |

- Fixed per-launch floor of **~2.5–3 µs**. A kernel needs **≥1–2 MB** of traffic to reach ~90% of peak.
- Hot (cache-resident) ≈ cold at every size: no measurable cache benefit from re-reading.
- **8 experts:** one scattered kernel 163 µs, one contiguous read 171 µs, 8 dependent kernels 166 µs. At expert granularity, scattered reads and separate launches both cost ≈ nothing.

## Decode-shaped ops (M=1)

| op | weight | µs | GB/s |
|---|---|---|---|
| q_proj 4096×2048 | 4.5 MB | 39 (41.7 dependent) | 121 (113) |
| o_proj 2048×4096 | 4.5 MB | 39 | 120 |
| kv_proj 512×2048 | 576 KB | 5.7 | 103 |
| lm_head 151936×2048 | 167 MB | 1372 | 128 |
| MoE block (8 experts, swiglu, combine) | 21.2 MB | 182 | 116 |

Matmuls stay memory-bound up to M≈8–16. Compute-bound from M≈64–128.

## Overhead (what a megakernel removes)

| | µs |
|---|---|
| tiny op in dependent chain (built-in / custom `metal_kernel`) | 2.3 / 2.0 per op |
| tiny ops, independent | 2.5 per op |
| Python graph build (built-in / custom) | 0.25 / 0.38 per op |
| `mx.eval` round trip (commit + wait) | **~205 per eval** |
| software grid barrier (atomics + spin), ≤20 TGs / 80 TGs | **0.3 / 1.0 per barrier** |

- Persistent grids are resident up to **~20 480 threads** (80×256 or 20×1024 ≈ 2048 threads/core). Larger grids fail; the bounded spin caught them, so nothing hung. The real limit will be lower for register-heavy kernels.
- 64 chained elementwise ops on 4 MB: 3.77 ms uncompiled → 0.98 ms under `mx.compile`.

## Gotchas found (these affect later steps)

1. **Binding a buffer ≥256 MB adds ~15 µs to every dispatch** (128 MB: 2.7 µs; 256 MB+: 16.9 µs). Check the real model's tensor sizes; `lm_head` packed weight is ~155 MB.
2. **Independent big matmuls in one eval run concurrently and contend:** 10 vs 15.5 TFLOPS. MoE `gate_proj` / `up_proj` are independent, so this may matter for prefill.
3. **MLX "fp32" matmul is reduced precision on M5:** rel. err 7.7e-4 vs fp64, ~11 TFLOPS. Don't use it as an fp32 baseline.
4. n=8192 dense matmul drops to ~9.4 TFLOPS (6144 and 4096 are fine). This is a size-specific falloff, not thermal.
5. GPU clock ramps down when idle; the first kernel after an idle period runs ~3× slower. Always warm up.

## Rough decode budget — superseded

My first estimate here used the smoke test's ~23 ms/token, and that number was wrong. The controlled runs in step 2 (`e2e_summary.md`) measure 16.5 ms/token at 512 context against a 13.8 ms floor, i.e. 83.5% MBU. The unexplained gap is ~3 ms, not ~8–9 ms.
