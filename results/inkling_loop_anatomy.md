# Inkling-2-Mini: can inference exploit the loop?

Measured 2026-11-30 on a base M5 (32 GB) with MLX 0.32.5 and the HF checkpoint (stock MLX path).
Script: `bench/inkling_loop_anatomy.py`. Numbers: `results/inkling_loop_anatomy.json`.

## Why the loop might help

Inkling runs layers 6–17 three times per token (48 layer visits from 24 stored layers).

- Each pass restarts from the prelude output (layer 5).
- A pass sees the previous one only through rank-64 depth-attention "messages" that gate the q/k/v/MLP inputs.
- Each layer visit keeps its own KV cache.
- Two of the four global-attention layers (11 and 17) are inside the loop, so 6 of the 8 global visits are loop visits.

Repeated weights invite four kinds of trick:

- reuse the work or state of one pass in another
- exit early
- run passes of different tokens in parallel
- share caches across passes

## Literature (2025–2026)

| Paper | Mechanism | Training | Reported |
|---|---|---|---|
| [WaveFront Decoding](https://arxiv.org/abs/2609.23033) | Batches different tokens at different loop depths in one call. The early-depth readout drafts the next token; the full-depth readout verifies it | None | 2.42× (Ouro-2.6B), 3.54× (Huginn) over autoregressive decoding |
| [LoopSpec](https://arxiv.org/abs/2609.17184) | Same draft-at-early-depth idea, as a branch tree. A second draft comes from a deeper readout when the readouts disagree | None | Up to 6.83×, lossless |
| [LoopAhead](https://arxiv.org/abs/2610.21594) | An 11M-parameter drafter reads early-loop states and predicts K tokens | Drafter only | Up to 7.82× |
| [Parallel Loop Transformer](https://arxiv.org/abs/2510.24824) | Loop p of token i runs alongside loop p+1 of token i−1. All loops share loop 1's KV, plus a 64-token window per loop | From scratch | Loop accuracy at near-vanilla latency |
| [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) | Per-token recursion depth, KV cached at the first recursion, depth-wise batching | From scratch | Up to 2.06× throughput (estimated) |
| [Ragged KV](https://arxiv.org/abs/2610.09013) | Early-exited tokens alias deeper KV planes to their exit depth | None for Ouro | Up to 30% fewer FLOPs and KV rows; −1.3 pass@1 |
| [Ouro](https://arxiv.org/abs/2510.25741), [depth batching](https://arxiv.org/abs/2608.09444), [negative result](https://arxiv.org/abs/2610.34436) | Sharing the last loop's KV | — | Near-lossless when shared only for decoded tokens. Sharing across the prompt costs more than 10 GSM8K points without fine-tuning |
| [KV error diagnostic](https://arxiv.org/abs/2610.41825) | Where quantization error in a looped KV cache hurts | — | Values carry most of the Fisher mass. A few cells (e.g. Ouro loop 1, layer 1 keys) dominate |
| [Looped MoE routing](https://arxiv.org/html/2611.33952v1), [LoopMoE](https://arxiv.org/html/2606.04438) | Expert reuse across loops | — | Routers reuse a large share of experts across loops |

The speedups in the speculative papers rely on models whose intermediate readouts are trained to be usable. Ouro is trained with per-loop exit losses; Huginn is trained with random recurrence depth. Inkling is not.

## Measurements on Inkling (4096 tokens of real code / real docs)

Each test is compared with the full three-pass model. For scale, the noise floor between stock MLX and our fused path is KL ≈ 0.002 and 98–99% top-1 agreement.

| Test | Code | Docs |
|---|---|---|
| **Exit after pass 1** (run layers 18–23 on pass-1 output): top-1 / KL / ΔNLL (nats per token) | 81.8% / 0.61 / +0.61 | 67.6% / 0.78 / +0.73 |
| **Exit after pass 2**: top-1 / KL / ΔNLL | 81.1% / 0.66 / +0.66 | 72.8% / 0.60 / +0.58 |
| Pass-1 and pass-2 exits agree | 81.7% | 75.6% |
| Full model matches, when the pass-1 and pass-2 exits agree | 90.2% | 81.8% |
| Full model matches, when they disagree | 40.2% | 44.7% |
| **Share pass-1 K/V in passes 2–3, global layers 11 and 17**: top-1 / KL / ΔNLL | 97.4% / 0.033 / +0.026 | 91.7% / 0.056 / +0.056 |
| Share pass-1 K/V in passes 2–3, all 12 core layers: top-1 / KL | 85.8% / 0.47 | 76.0% / 0.47 |
| K/V cosine, pass 2 vs pass 1 (global layers): K / V | 0.82 / 0.66 | 0.88 / 0.75 |
| Same, pass 3 vs pass 1 | 0.76 / 0.54 | 0.83 / 0.63 |
| Relative size of the pass-2/3 K/V delta, global layers | 0.56–0.93 | 0.45–0.83 |
| **Experts shared with the previous pass, same layer** (of 8): p1→p2 / p2→p3 / p1→p3 | 4.63 / 4.81 / 3.69 | 4.75 / 4.44 / 3.63 |
| Distinct experts per token over the 3 passes (24 if disjoint) | 14.0 | 14.2 |
| Experts shared with the adjacent token, same pass (random: 0.5) | 3.48 | 3.72 |

## What follows

1. **Early exit is not usable on Inkling.**
   - Stopping after pass 1 or 2 costs about 0.6 nats per token, and pass 2 is no better than pass 1. Inkling's intermediate states are not readable.
   - Adaptive per-token depth and Ragged KV are therefore out without training.

2. **Self-speculative decoding (WaveFront, LoopSpec) about breaks even here.**
   - Pass-1 drafts are accepted 68–82% of the time.
   - Batching three tokens at three loop depths reads the attention weights once instead of three times. But the three tokens route to different experts: a union of roughly 20 per layer instead of 8.
   - Including rejections, the estimate is about 5.4–6 GB per token, against 5.6 GB now. That is a rough estimate from the byte breakdown, not a measurement.
   - It would pay off only above roughly 90% acceptance, which needs a trained pass-1 readout. Even then it competes with DSpark (+38% today) instead of stacking with it.

3. **K/V sharing across passes would halve the global cache again, but costs 15–30× the noise in KL zero-shot.**
   - Only the two looped global layers come close.
   - K/V change a lot between passes (cosine 0.5–0.9). Storing passes 2–3 as small deltas from pass 1 will not work either.
   - Making sharing lossless means fine-tuning the K/V paths of layers 11 and 17, as the KV-sharing papers report. That is a training project.

4. **Expert reuse across passes is the loop's one free gift, and it belongs to SSD offload.**
   - A token's three passes through a core layer touch about 14 distinct experts, not 24.
   - The pass-1 router names 57% of the pass-2 experts 12 layer visits ahead.
   - `results/inkling_routing_probe.md` (2026-11-29) measured the same 0.57 and simulated an LRU expert cache over these traces: an 8 GB expert cache needs 13–20 ms of SSD reads per decoded token.
   - Its conclusion: an LRU cache already captures most of the reuse. The remaining misses fall mostly in the prelude and coda layers, which the loop cannot predict. The open problem is hiding the misses behind compute.
   - In RAM, the reuse is no help: about 1 GB of other weights is read between two passes of a layer, far beyond the on-chip cache.

## Next

- **Tier 3 (int8 attention and unembedding):** still the biggest decode win available without training. It cuts about 1.75 GB from the 5.6 GB read per token.
- **Tier 4 (SSD offload):** a runtime that hides misses (prefetch from loop and look-ahead predictors, no stalls per miss). In progress: see `results/inkling_offload.md`.
- **Training bets:**
  - K/V sharing fine-tune for layers 11 and 17: 2× smaller global cache.
  - A pass-1 readout adapter: makes WaveFront-style decoding pay off.
