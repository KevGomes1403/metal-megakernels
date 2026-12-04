# Robot-policy inference on Apple silicon: literature review (2026-12-03)

Question: what already exists, which models matter, and is a megakernel-style project here worth pursuing?

Method: web search plus direct reading of the key papers and project pages. This is not exhaustive. Entries marked **(read)** were
checked in the paper or project page text; **(snippet)** rests on a search summary only. Nothing was run on our GPU for this.

## Short answer

- Apple support for robot policies is no longer empty. Several runtimes appeared in the last few months and the PyTorch team is
  actively filling in the MLX backend.
- "Fuse the VLA kernels" is already published on NVIDIA. I found no fused or GPU-resident denoising loop on Metal.
- The room left on Apple depends on the model. Large policies (pi0.5) look close to what the hardware allows with a good MLX path.
  Small action experts (SmolVLA) may still lose a lot to per-kernel overhead; this is unmeasured.
- Recommendation: do not commit yet. Run two cheap kill tests (below) first.

## 1. Is Apple silicon a good stand-in for a robot SoC?

Partly. Both share one memory pool between CPU and GPU. The balance and software differ a lot.

| | Jetson AGX Thor | base M5 (this machine) |
|---|---|---|
| Memory | 128 GB, 273 GB/s | 32 GB, 153 GB/s spec, ~128 GB/s measured read |
| 16-bit matrix compute | 258 TFLOP/s (spec) | ~15 TFLOP/s (measured, `results/microbench_summary.md`) |
| Compute per byte at the roofline ridge | ~950 | ~120 |
| Stack | CUDA, TensorRT, CUDA graphs | Metal, MLX, Core ML / Core AI |

Thor figures: [VLA-HWBench](https://arxiv.org/abs/2610.34717) **(read)**. A kernel-level result on Metal will not carry over to
CUDA as is, and I found no robot that ships with Apple silicon onboard (one search). The realistic Mac user today is a researcher or
hobbyist driving a LeRobot arm from a laptop or Mac mini.

## 2. What exists on Apple silicon

Milliseconds per inference call (one action chunk unless noted). Chips, precision, cameras and models' settings differ, so rows are
**not comparable with each other**. All are the authors' own numbers.

| Project | Chip | SmolVLA | pi0 | pi0.5 | GR00T | ACT |
|---|---|---|---|---|---|---|
| [macbot](https://github.com/MuQY1818/macbot) (MLX; new, small project) **(read)** | M5 Pro 48 GB | 53 (MPS 296) | | 165 (MPS 270) | | 8 |
| [ExecuTorch MLX tracking issue](https://github.com/pytorch/executorch/issues/24669) **(read)** | "an M-series Mac" | 194 with a merged fix (2016 on release 1.6) | 1164 | 837 | fails | 24 |
| [vla.cpp](https://arxiv.org/abs/2606.08094) (ggml Metal; p90 request) **(read)** | M4 24 GB | 331 | 1124 | 1198 | N1.5 423, N1.7 385 | |
| [mlx-smolvla](https://pypi.org/project/mlx-smolvla/) (fp32) **(read)** | M5 Pro | 111 (MPS 205) | | | | |
| [LeRobot paper](https://arxiv.org/pdf/2602.22818) (PyTorch MPS) **(snippet)** | M1 | | | | | 43 |
| [pi0-mlx](https://huggingface.co/tokimoa/pi0-mlx) **(snippet)** | not checked | | 522 | | | |

Also: [SMJD11/mlx-vla](https://github.com/SMJD11/mlx-vla) (Alpamayo and Cosmos edge models), RobotFlow Labs' LeRobot-MLX port,
community Core AI conversions of pi0.5 ([example](https://huggingface.co/kevinqz/Pi05-Base-CoreAI)) with no latency found, all
**(snippet)**. ExecuTorch's issue says Core ML (and so the Neural Engine) is not timed yet.

The spread for the same model across runtimes (SmolVLA: 53 to 2016 ms) says the software is immature and moving quickly.

## 3. Optimization work elsewhere (mostly NVIDIA)

- [VLA-HWBench](https://arxiv.org/abs/2610.34717) **(read)**: 18 open VLAs on Jetson Thor and an AMD APU. Latency follows the number
  of action-generation iterations, not model size. Fused kernels plus 4-bit weights give 2.6-2.9x over torch.compile, for only two
  models and only on Jetson. After optimization, denoising steps are memory-bound (1.6-1.8x their weight-read bound); vision and
  long prefill are limited by software; host preprocessing becomes large.
- [FlashRT](https://arxiv.org/abs/2610.24349) **(read)**: eager pi0.5 on Thor spends an estimated 22.5% of a call in gaps between
  kernels and 31.5% in small non-matrix kernels. Deep fusion, launch overlap and state reuse: 1.3-3.7x over official compiled paths.
- [KerColle](https://arxiv.org/abs/2609.22335) **(read)**: action heads are hundreds of kernels with a median of a few microseconds
  even after torch.compile; median GPU compute-unit throughput 18-30% of peak. Running VLM and action phases naively at once roughly
  halves the action rate. Proposes a hardware scheduler change.
- [Zhou et al., ICML 2026](https://arxiv.org/abs/2604.24447) **(read, partly)**: compute-bound VLM phase, then memory-bound action expert.
- Also: [WLA-0](https://arxiv.org/abs/2606.05979) (CUDA graphs, Triton fusion), [PhyAI](https://arxiv.org/abs/2608.03682),
  [Embodied.cpp](https://arxiv.org/abs/2607.02501), TensorRT recipes for GR00T and pi0.5.
- Hiding latency instead of cutting it: [real-time chunking](https://arxiv.org/abs/2506.07339),
  [Jetson-PI](https://arxiv.org/abs/2607.12659); fewer or one denoising step through distillation and consistency training **(snippet)**.
- Edge plus datacenter splits: [VLA-Perf](https://arxiv.org/abs/2602.18397), [ActECC](https://arxiv.org/abs/2603.07949),
  [VLA-ULAP](https://arxiv.org/abs/2609.18663), [ComVLA](https://arxiv.org/abs/2609.07838) **(snippet)**. Crowded.
- Deadlines and preemption: [Pantheon](https://www.cs.cityu.edu.hk/~zhenjili/2024-MobiSys-Pantheon.pdf) (preemptible chunks on mobile
  GPUs), [LiteVLA-H](https://arxiv.org/abs/2605.00884) (deadline-first dual-rate VLA), [EdgePace](https://arxiv.org/abs/2610.37307)
  (unified memory), [fleet serving](https://arxiv.org/abs/2611.14969) (non-preemptive stages cause deadline misses),
  [Hummingbird](https://arxiv.org/abs/2601.04071) **(snippet / abstract)**.

## 4. How much room is left (estimates, not measurements)

Parameter counts read from the public weight files' headers. Bound = 16-bit weights read once per denoising step at 128 GB/s.

| Policy | Total params | Action expert | Weight-read bound per step | 10 steps |
|---|---|---|---|---|
| SmolVLA | 450 M | 98 M | 1.5 ms | 15 ms |
| pi0 | 3.5 B | 575 M | 9 ms | 90 ms |
| pi0.5 | 3.6 B | 691 M | 11 ms | 108 ms |

- Vision and prefix add compute-bound time. Rough base-M5 floors for a whole call, assuming peak compute: SmolVLA about 50 ms with
  three cameras, pi0.5 about 0.3-0.4 s. Token counts and camera setups change these a lot.
- Scaled to an M5 Pro, the pi0.5 floor is about where macbot already is (165 ms). My estimate is too coarse to size what remains,
  but I see no 2x there.
- SmolVLA on M5 Pro (53 ms) may be around 2x above its floor. On our base M5 nobody has published a number.
- Why fusion could matter for a small expert: with about 32 layers and maybe 20 dependent kernels per layer, ten steps launch several
  thousand kernels. At the ~2.5 us per tiny dependent kernel we measured, that is of the same order as the 15 ms weight bound. Both
  the kernel count and how MLX batches them are unverified.

## 5. Which models

| Model | Why | Role |
|---|---|---|
| SmolVLA (450 M) | open, native in LeRobot, runs low-cost arms, small expert so overhead matters | main test model |
| pi0.5 | the common reference in every comparison above | large, memory-bound check; expect little gain |
| ACT (52 M) | single pass, 8 ms on M5 Pro | baseline only; nothing to gain |
| Diffusion Policy (263 M) | long denoising loop; weak on ExecuTorch MLX (1360 ms, slower than MPS) | possible second loop-fusion target |
| X-VLA (0.9 B) | fastest VLA on Jetson in VLA-HWBench | optional |
| GR00T N1.7 (3.1 B), world-action models (5-6 B) | humanoid relevance; poor or no Mac support | porting work, not research; large for this machine |

## 6. Is it worth pursuing?

| Direction | Verdict |
|---|---|
| Port robot models to Mac and make them reasonably fast | No as research. Others are doing it now. Fine as open-source contribution. |
| Megakernel for the denoising loop on Metal | Unclaimed as far as I found, but narrow: small experts only, published equivalents on CUDA, and a modest ceiling. A systems result at best if SmolVLA shows 2x or more. |
| Edge plus datacenter splitting | Crowded. |
| **Deadline-safe sharing of one unified-memory GPU between a fast action loop and a slower local model**, using a GPU-resident interpreter that yields between instructions | Most interesting use of what we built. The problem is documented (KerColle, fleet serving). Preemption and deadline scheduling have much prior work; I found none doing in-kernel yielding for VLAs or on Metal, from a few searches. |

The last one only matters if two or more models run onboard (a dual-system policy, or policy plus perception). If the large model
lives entirely in the datacenter, the local GPU has no contention and this falls away.

### Kill tests, about a week, before committing

1. **Headroom.** Run SmolVLA on this M5 with the best existing MLX path and time the denoising loop alone against the 15 ms bound.
   Stop the fusion direction below 2x.
2. **Contention.** Run the action loop while a VLM prefills. Measure p50 and p99 action latency under (a) two ordinary MLX workloads,
   (b) the background work cut into short command buffers. If (b) already holds deadlines at small cost, an interpreter adds nothing.
3. **Feasibility of in-kernel yielding.** Check that a running kernel reliably sees a flag written by the CPU. Metal does not clearly
   promise this, and a persistent kernel that cannot be interrupted is a hazard here.
4. If 2 shows a real gap, do a proper prior-art pass on GPU preemption before building.

Any claim about robot SoCs needs a Jetson validation, and any claim about robot performance needs closed-loop task success, not only
latency.
