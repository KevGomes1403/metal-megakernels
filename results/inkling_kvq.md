# Inkling-2-Mini: int8 KV cache, quality cost and 128K context on a 32 GB M5

Measured 2026-11-30 on a base M5 (32 GB) with MLX 0.32.5, the fused kernels (`kernels/inkling_*.py`) and the HF checkpoint.

## Format and scope

- **What is quantized:** only the 8 global-attention layer passes. Their cache grows with context, at 32 KiB/token in bf16.
- **What stays bf16:** the 40 sliding-window passes. Their cache is a fixed 1024-token window, about 168 MB.
- **Format:** symmetric int8, one fp32 scale per 128-dim head vector: 8.25 bits per value, 16.5 KiB/token (`kernels/inkling/kvq.py`).
- **Decode kernels:** dequantize on load.
- **NAX prefill attention:** feeds int8 K and V straight into the MMA.
  - Each score column is scaled by its key's K scale.
  - P is scaled by vs/vmax per key tile, so the fp16 P operand underflows no more than unscaled P does.

## Quality

`bench/inkling_kvquant_quality.py` prefills 16K tokens of real text in 2048-token chunks, with K/V quantized as they enter the cache. It compares every 2nd next-token prediction, from depth 2K on, against the same run with a bf16 cache.

- **Metrics:** ΔNLL of the true token (log perplexity ratio), KL, and top-1 agreement.
- **Noise floor:** stock MLX vs the fused path, both with bf16 caches.

### 8–16K depth

| Cache | Code: ΔNLL / KL / top-1 | Docs: ΔNLL / KL / top-1 |
|---|---|---|
| Noise (stock vs fused, bf16) | +0.0010 / 0.0019 / 98.6% | −0.0007 / 0.0031 / 98.1% |
| **int8, real implementation, global layers** | −0.0004 / 0.0019 / 98.6% | −0.0016 / 0.0029 / 98.3% |
| int8 per head vector (simulated), global | +0.0011 / 0.0019 / 98.5% | −0.0011 / 0.0029 / 98.3% |
| affine8 g64, global | −0.0000 / 0.0018 / 98.6% | −0.0012 / 0.0029 / 98.3% |
| mxfp8, global | +0.0008 / 0.0024 / 98.3% | −0.0008 / 0.0038 / 98.0% |
| nvfp4, global | +0.0015 / 0.0047 / 97.8% | +0.0032 / 0.0067 / 97.4% |
| int4 g32 (symmetric), global | +0.0038 / 0.0049 / 97.6% | +0.0036 / 0.0069 / 97.3% |
| affine4 g64, global | +0.0075 / 0.0052 / 97.7% | +0.0048 / 0.0077 / 97.3% |
| mxfp4, global | +0.0064 / 0.0060 / 97.4% | +0.0053 / 0.0090 / 97.2% |
| affine4 g64, all layers | +0.0061 / 0.0089 / 96.8% | +0.0049 / 0.0134 / 96.2% |

Depths 2–4K and 4–8K, in `results/inkling_kvquant_quality*.json`, show the same picture.

- **8-bit is free:** every 8-bit format on the global layers stays within the noise.
- **4-bit is not:** 4-bit formats cost about 2× the noise in KL, up to +1% perplexity on docs.
- **Sliding-window layers aren't worth quantizing:** doing so adds loss in every format and saves almost no memory.

## Speed and memory

From `bench/inkling_kvq_check.py`, plus interleaved decode rounds.

| Context | | bf16 cache | int8 cache |
|---|---|---|---|
| 8K | Decode | 52.5 ms/token | 51.5 |
| 32K | Cache (all layers) | 1.24 GB | **0.73 GB** |
| 32K | Decode | 57.9 ms/token | **54.5** |
| 32K | Prefill chunk (2048 tokens) | 2.73 s | 2.84 s |

- **Why decode gains are small at short context:** decode reads 5.6 GB of weights per token. Halving the global KV saves 0.52 GB at 32K, about 4.1 ms at 128 GB/s; 3.5 ms was measured.
- **The saving grows linearly with context.**
- **Prefill is compute-bound:** the int8 MMA and its scale math cost about 11% inside attention, about +4% per chunk at 32K.

## 128K context

`bench/inkling_128k.py` uses 131,072 tokens of llama.cpp source.

- A passkey sentence sits about 2K tokens in.
- The text ends with a recall prompt: about 129K tokens between the passkey and the question.
- One full pass per cache type.

| | bf16 cache | int8 cache |
|---|---|---|
| Prefill, 128K tokens | 276 s (474 tok/s) | 233 s (562 tok/s) |
| KV cache | 4.40 GB | **2.35 GB** |
| Peak GPU memory | 26.4 GB | **24.0 GB** |
| Decode at 128K | 87.1 ms/token | **71.0 ms/token** (−18%) |
| Passkey recalled (greedy) | yes: "58217." | yes: "58217." |

**Quality, last 8K positions (120–128K), int8 vs bf16:**

| ΔNLL | KL | Top-1 |
|---|---|---|
| −0.0002 | 0.0014 | 99.5% |

That is at the noise floor.

- **Decode saving matches the prediction:** 16.1 ms measured against about 16 ms predicted (2.05 GB less KV read per token).
- **Memory headroom:** with int8 the KV for 128K is 2.35 GB. On 32 GB, that leaves room for roughly 2× the context of bf16.
- **Prefill at 128K came out faster with int8** (−16%). A plausible reason is that at that depth the attention K/V loads stop being cache-resident, so halving the bytes helps. This rests on one run per cache, and bf16 ran first.
