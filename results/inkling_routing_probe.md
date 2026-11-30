# Inkling-2-Mini: does the loop predict expert routing? (SSD offload feasibility)

Run 2026-11-29, base M5 32 GB. Script: `bench/inkling_routing_probe.py`.
Raw routing (all 48 visits, 8192 tokens per domain): `data/inkling/routing_{code,docs}.npz`.
Numbers: `results/inkling_routing_probe.json`.

## Method

- Real text in two domains: llama.cpp C sources ("code") and llama.cpp docs ("docs"), 8192 tokens each.
- Prefill runs in 2048-token chunks with a KV cache. The first 1024 tokens are warm-up and are not counted.
- Routing is causal, so this teacher-forced pass is the same trace that decode would produce.
- The logged top-8 sets match the indices the model used exactly (set match 1.000).

## SSD (measured)

- Method: uncached random reads from a 64 GiB file, larger than RAM.
- Result: 6.9 GB/s at queue depth ≥ 2. One 4.5 MB expert takes 0.8 ms at queue depth 1.
- This agrees with the published ~6.3 GB/s sequential read for the M5 MacBook Pro.
- `F_NOCACHE` does not evict pages that are already in the file cache. Reads of the checkpoint returned 33 GB/s, which is the cache.

## A. Cross-pass overlap: share of pass p+1's top-8 already used by the same token on pass p

Random is 0.06.

| | code | docs |
|---|---|---|
| p1 → p2, mean over layers 6–17 | 0.57 | 0.56 |
| p2 → p3 | 0.59 | 0.52 |
| p1 → p3 | 0.45 | 0.41 |
| p1 ∪ p2 (16 slots) → p3 | 0.66 | 0.59 |
| Layer 17 (last core layer), p2 → p3 | 0.30 | 0.22 |

The overlap is highest in layers 12–16 (p1 → p2 up to 0.74) and lowest at layer 17.

## B. Prefetch predictors: recall of the true top-8 (code; docs within ±0.04)

| Predictor | Lead | @8 | @16 | @32 |
|---|---|---|---|---|
| loop: same layer, previous pass (passes 2–3) | 12 layers | 0.57–0.59 | 0.76–0.80 | 0.89–0.91 |
| look3: this router on the input 3 visits back | 3 layers | 0.52–0.61 | 0.69–0.79 | 0.83–0.91 |
| look1: this router on the previous visit's input | 1 layer | 0.69–0.74 | 0.86–0.91 | 0.94–0.97 |
| prev_tok: previous token, same visit | 1 token | 0.28–0.47 | 0.41–0.66 | 0.56–0.81 |

## C. SSD-backed expert cache, LRU, decode order

- All experts total 15.67 GB. Each token touches 1.84 GB of expert weights.
- SSD time per token assumes 6.9 GB/s.

| RAM for experts | SSD GB/token, code | SSD GB/token, docs | SSD time per token |
|---|---|---|---|
| 4 GB | 0.34 | 0.40 | 50–58 ms |
| 6 GB | 0.19 | 0.24 | 28–35 ms |
| 8 GB | 0.09 | 0.14 | 13–20 ms |
| 10 GB | 0.04 | 0.07 | 6–10 ms |
| 12 GB | 0.013 | 0.024 | 2–3 ms |

- Misses by segment at 8 GB (code): prelude 0.026, pass 1 0.014, pass 2 0.010, pass 3 0.013, coda 0.028 GB/token.
- Prelude and coda account for 60% of misses, and the loop cannot predict either.
- A static set of the most-used experts, picked on the other domain, plus a 1 GB LRU is worse than plain LRU at every budget. Usage is context-dependent.

## Findings

1. **The loop does predict later passes:** 57% of pass-2 experts were already used on pass 1, 9× random. Pass-1 top-16 scores catch 76% of them, 12 layers ahead.
2. **It is less accurate than a 1-layer lookahead** (72% @8, 90% @16), and about as accurate as a 3-layer one. What the loop adds is lead time (about 12 ms at decode speed), not accuracy.
3. **An LRU cache already takes most of the loop's reuse.** Most remaining misses are in prelude and coda.
4. **Halving resident experts is feasible.** At 8 GB (about 12 GB resident in total), SSD traffic is 13–20 ms per token, which fits under 45 ms of compute if prefetch hides it. Hiding it is the open question: synchronous misses would cost about 20–30 × 0.8 ms per token.
