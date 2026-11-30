All times in ms. compute = FLOPs / 15.5 TFLOP/s, memory = bytes / 128 GB/s, floor = max of the two; each row is treated as one kernel.

### Prefill: 2048 new tokens, 0 cached

| Op group (one pass, loop pass 2-3) | SW compute | SW memory | **SW floor** | Global compute | Global memory | **Global floor** |
|---|---|---|---|---|---|---|
| Attention projections (Q, K, V, R, gate, sink, output) | 7.11 | 1.09 | **7.11** | 7.11 | 1.09 | **7.11** |
| Attention core (relative-bias table, QK/softmax/PV, KV read) | 1.35 | 1.91 | **1.91** | 1.77 | 1.91 | **1.91** |
| MoE (router, experts gate_up + down) | 16.91 | 5.05 | **16.91** | 16.91 | 5.05 | **16.91** |
| Loop messages (message input + 4 gates; passes 2-3 only) | 0.63 | 3.87 | **3.87** | 0.63 | 3.87 | **3.87** |
| Small ops (norms, residuals, clips, convs, gate mul, depth attention) | 0.02 | 4.32 | **4.32** | 0.07 | 4.76 | **4.76** |
| **Layer pass total** | 26.02 | 16.25 | **34.12** | 26.49 | 16.69 | **34.56** |

Whole forward (48 passes + one logits row): **1552.42 ms** (1319 tok/s).

### Midfill: 2048 new tokens, 18432 cached

| Op group (one pass, loop pass 2-3) | SW compute | SW memory | **SW floor** | Global compute | Global memory | **Global floor** |
|---|---|---|---|---|---|---|
| Attention projections (Q, K, V, R, gate, sink, output) | 7.11 | 1.09 | **7.11** | 7.11 | 1.09 | **7.11** |
| Attention core (relative-bias table, QK/softmax/PV, KV read) | 1.77 | 1.95 | **1.95** | 31.69 | 2.50 | **31.69** |
| MoE (router, experts gate_up + down) | 16.91 | 5.05 | **16.91** | 16.91 | 5.05 | **16.91** |
| Loop messages (message input + 4 gates; passes 2-3 only) | 0.63 | 3.87 | **3.87** | 0.63 | 3.87 | **3.87** |
| Small ops (norms, residuals, clips, convs, gate mul, depth attention) | 0.02 | 4.32 | **4.32** | 0.07 | 4.76 | **4.76** |
| **Layer pass total** | 26.44 | 16.28 | **34.15** | 56.41 | 17.28 | **64.34** |

Whole forward (48 passes + one logits row): **1791.97 ms** (1143 tok/s).

### Decode with DSpark: verify 8 tokens (K = 7 drafts), 20480 cached

| Op group (one pass, loop pass 2-3) | SW compute | SW memory | **SW floor** | Global compute | Global memory | **Global floor** |
|---|---|---|---|---|---|---|
| Attention projections (Q, K, V, R, gate, sink, output) | 0.03 | 0.42 | **0.42** | 0.03 | 0.42 | **0.42** |
| Attention core (relative-bias table, QK/softmax/PV, KV read) | 0.01 | 0.04 | **0.04** | 0.13 | 0.66 | **0.66** |
| MoE (router, experts gate_up + down) | 0.07 | 1.08 | **1.08** | 0.07 | 1.08 | **1.08** |
| Loop messages (message input + 4 gates; passes 2-3 only) | 0.00 | 0.05 | **0.05** | 0.00 | 0.05 | **0.05** |
| Small ops (norms, residuals, clips, convs, gate mul, depth attention) | 0.00 | 0.02 | **0.02** | 0.00 | 0.02 | **0.02** |
| **Layer pass total** | 0.10 | 1.61 | **1.61** | 0.23 | 2.23 | **2.23** |

Verify forward (48 passes + 8 logits rows): **91.76 ms**. Experts touched per pass: 30.5 for 8 tokens vs 8 for one.

Draft round (block of 8):

| Draft op | Compute | Memory | **Floor** |
|---|---|---|---|
| Backbone, 3 dense layers (attention + MLP weights) | 0.27 | 4.10 | **4.10** |
| Draft attention (KV read) | 0.14 | 0.72 | **0.72** |
| LM head over the block (target unembedding) | 0.48 | 7.29 | **7.29** |
| Markov head, 7 sequential steps (unembed @ hidden_out each) | 0.05 | 6.10 | **6.10** |
| **Draft total** | | | **18.21** |

### Decode throughput

| Mode | Verify | Draft | Round | AL | tok/s |
|---|---|---|---|---|---|
| Plain decode | 49.72 | – | 49.72 | 1 | **20.1** |
| DSpark K=7 (GSM8K, temp 0 (vLLM PR #69028)) | 91.76 | 18.21 | 109.97 | 3.55 | **32.3** |
| DSpark K=7 (SPEED-Bench (DGX Spark report)) | 91.76 | 18.21 | 109.97 | 3.00 | **27.3** |
| DSpark K=7: break-even AL | | | | 2.21 | 20.1 |
| DSpark K=3 (GSM8K, temp 0 (vLLM PR #69028), geometric estimate) | 71.97 | 14.70 | 86.67 | 2.71 | **31.3** |
| DSpark K=3 (SPEED-Bench (DGX Spark report), geometric estimate) | 71.97 | 14.70 | 86.67 | 2.47 | **28.4** |
| DSpark K=3: break-even AL | | | | 1.74 | 20.1 |
