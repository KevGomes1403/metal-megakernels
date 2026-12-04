# A compiler for Apple-silicon megakernels: scope and plan

Written against HEAD `b112057` (Inkling decode, verify and fused DSpark rounds, grid 10 x 1024).
Effort numbers are my rough estimates for one person working with an agent, not measurements.

## 0. Summary

**What to build.** A Python package (`mkc/`) that takes a model description and emits one Metal
kernel per program, the instruction stream it interprets, the buffer and state layout, the
launcher, and the correctness and profiling harnesses. It is *not* a general tensor compiler.
The hand-tuned op bodies stay hand-written; the compiler owns everything around them.

**Why that split.** Every measured win in this repo came from craft inside an op body: runtime
flags out of the k loop (+12% bandwidth), branch-free token dispatch (MoE up 27.7 -> 22.7 ms),
one threadgroup per core (-9%), lane-0 epilogues, and the shared register budget. A loop-nest
code generator will not find those. What the compiler can remove is the other kind of work:
122 positional `p[i]` indices glued by string concatenation, 60 hand-sized scratch buffers,
text-patched kernel bodies, five hand-placed barrier elisions, and one-off correctness scripts.

**What it will and will not buy on Inkling** (so expectations are set before building):

| | ms/token | note |
|---|---|---|
| bandwidth floor (5.576 GB / 127.5 GB/s) | 43.7 | |
| megakernel decode | 49.3 - 49.7 | ~88% of floor; `results/inkling_mk_decode.json` |
| fused path, synchronous loop | 50.7 - 51.6 | same file |
| fused path via `generate_step` (async pipelined) | 47.1 - 47.8 | same file; **faster than the megakernel** |
| DSpark round: megakernel vs MLX | 88 vs 95 ms/round | the headline win; ~90% of the 79 ms floor |

So for plain decode the megakernel is about even with the fused MLX path, and the whole
remaining headroom is ~6 ms (12%). The compiler's value is therefore
(1) the next model costs days instead of weeks, (2) GPU-resident control loops
(speculation, sampling, stop conditions), where the megakernel does win, and (3) a place to
search schedules instead of hand-tuning. It is not "make Inkling faster". Whether small
dense models gain more is the open premise; M0 measures it before any compiler code exists.

**Agent-operated.** The compiler is also an environment for an agent running as the outer loop: every IR stage is
printable, parseable, hashable, editable and resumable, and a sandboxed evaluator scores candidates (section 11).
This constrains M1-M3, so it is designed in from the start.

**Order of work.** First reproduce Inkling bit-for-bit through the new abstractions (M1-M3),
then a second, structurally different model (M4) to find out what was Inkling-specific, then
scheduling gains (M6). Do not skip the reproduction step: it is the only regression oracle
the compiler will have.

## 1. What exists today, and who owns it in the compiler

Sizes: `megakernel/mk.py` 270 lines, `megakernel/model.py` 1,323, `megakernel/spec.py` 436, plus
the reused fused-path bodies (`inkling/prefill.py` 894, `inkling/decode_attn.py` 276,
`inkling/decode_moe.py` 371, `inkling/kvq.py` 133) and ~2,000 lines of `bench/mk_*`.

| Piece | Where | Hand-written today | Compiler owner |
|---|---|---|---|
| Grid barrier, abort word, loop | `megakernel/mk.py` `grid_sync`, SOURCE | generic already | **runtime/kernel template** (keep as is) |
| Interpreter switch + op ids | `Ops.add`, `EXT_CASES` | ids from a key tuple | codegen (op table) |
| Instruction words | `prog.raw(op, n, k, [..])` + `p[i]` in case strings | 122 positional indices; host and device sides edited separately | typed signatures -> generated encoder and struct overlay (3.2) |
| Op bodies | `gen_attn_in`, `gen_att1p`, `gen_qkv_post`, ... | `str.replace` on fused-path source (`old_st`, `MERGE_OLD/NEW`, asserts) | op library of real templates (M1) |
| Specialization | `_nx_switch`, `("gemv", ks)` keys, per-program kernels | by hand | lowering picks template args per instance |
| Layer program | `_visit` (9 steps), `forward`, `draft`, `inject` | Inkling-specific | frontend + lowering |
| Barriers | `nobar=` at 5 call sites | author's reasoning | dependency pass (3.4) |
| Scratch buffers | `MKModel.__init__` (41), `MKSpec.__init__` (19); `LDP=8704`, `ns_max` | hand sizes, hand reuse | memory planner (3.5) |
| Weight prep | `_weights` (contiguous / concat) | hand | layout pass |
| State import | `_state_from_cache`: ring RS=1040, linear, int8 + scale, conv | hand | state adapters |
| Spec control | `accept`, `commit`, `advance`, loop words patched in `launch` | hand | control-program library |
| Gates | `bench/mk_{decode,verify,spec}_check.py` | one script per program | generated from tap points (3.9) |
| Profiling | `bench/mk_profile.py`, `mk_spec_profile.py` | classifier by key name | built into the compiler (3.10) |

### Inkling specifics baked into device code (the generality debt)

These are compile-time constants inside op bodies. Each is an "op parameter" in the library:

- `D = 2304` in `mk_embed`, `mk_gate_up`, `mk_imix`; `E = 128, K = 8` in `mk_routing`;
  `8 * L <= 32` in `mk_moe_plan_sg` (one slot per lane, so L <= 4 with top-8);
  24 query heads, 8 KV heads, head dim 128 in the attention passes; rank 256 and 768 rows in
  the Markov drafter; gate-up `OPS = 4, RK = 64`.
- `LMAX = 4`: fixed block width, because wider variants raise the register allocation of the
  whole kernel. This is a compile-time program property, not a runtime one.
- `TGMEM = 31744` bytes, hand-carved by pointer casts inside `gen_att1p` / `gen_att_p1`.
- Grid from env `MK_GRID`, default 10 x 1024, with `HALF_SG`, `NSGT`, `HPT` derived from it.
- A looped architecture (6 prelude + 12 core x 3 passes + 6 coda visits sharing weights, depth
  attention across blocks). Ordinary transformers are simpler, which is good news for M4.
- Precision is "match MLX's rounding points", enforced only by the author remembering
  `rbf(...)` and `metal::precise`.

## 2. Design

### 2.1 Scope

In: batch-1 / small-block decode and verify, memory-bound regime, one chip family at a time
(M5 base first), MLX arrays as weight storage, greedy and (later) sampled decoding, GPU-resident
speculation loops. Out: prefill (stays on MLX; compute-bound, launch overhead is noise there),
multi-GPU, training, general fusion of arbitrary graphs, auto-generating GEMV or attention
inner loops.

### 2.2 Pipeline

```
 model (mlx-lm module tree / hand-written builder)
   |  frontend: walk modules, map to IR ops, record the MLX reference for each op (tap map)
   v
 Graph IR      tensors (weight | state | act) + ops, symbolic dims L (block rows), ctx
   |  passes: canonicalize, pattern fusion, format/layout (concat q|k|v, contiguous, quant)
   v
 Lowered IR    op *instances*: (OpDef, template args, partition policy, arg bindings)
   |  schedule: instruction order, work partition per op, rotation
   |  dependency analysis: footprints per threadgroup -> barrier | elide | (later) targeted wait
   |  memory plan: arena for activations with liveness (incl. WAR hazards), state buffers, ptr table
   v
 Program       instruction stream + pointer table + state/tap manifest
   |  codegen: one Metal kernel per program (op bodies + interpreter), typed encoder
   v
 Runtime       launcher, state adapters, abort/health checks, loop control, tap/knockout tooling
```

Every arrow is a pure function on a serializable stage object (section 11.3): an agent can stop after any pass,
read or edit the IR, and resume from there.

### 2.3 Op library, the central abstraction

An op is a `.metal` template plus a Python `OpDef` that describes everything the compiler needs
to know without reading the body:

```python
@op("gemv_bf16")
class GemvBF16(OpDef):
    sig = Sig(w=Ptr("bf16", ro), x=Ptr("bf16", ro), y=Ptr("bf16", wo),
              rows=U32, k=U32, w_row_off=U32, x_off=U32, y_off=U32, nx=U32, xsl=U32, ysl=U32)
    template = ("RPS", "NX", "K")                 # compile-time: separate op id per combination
    body = "ops/gemv_bb.metal"                    # real file, no str.replace
    partition = HalfSimdgroups()                  # which of the 5 work-distribution patterns
    tgmem = 0                                     # bytes of threadgroup memory it needs
    def footprint(self, a, tg, G):                # regions read / written by threadgroup `tg`
        rows = self.partition.rows_of(tg, a.rows, G)
        return Reads(a.w[rows, :], a.x[a.x_off : ...]) , Writes(a.y[rows])
    def cost(self, a):  return Bytes(a.rows * a.k * 2)         # roofline manifest
    numerics = "bf16 in, fp32 acc per lane in order, simd_sum, bf16 out"   # contract tested in M1
```

What this removes: the device case string (`_pp("const bfloat16_t", 0) + " + p[4]"`) and the
host word list (`[P(W), P(x), P(y), w_row_off, ...]`) are no longer two hand-synchronized
copies. `footprint` is the new thing, and it is what makes barrier derivation possible.

Library inventory is in section 4. The ops that exist today become the first ~30 entries
(base: embed, rms+attn-in, gemv big/small, gate-up, rms-ln, qkv-post, att1p / p1 / p2,
post-attn, router, routing, plan, moe up / down-a / down-b, msgbank, final, lm-head, argmax,
accept, commit, advance; draft: dembed, dnorm, dgemv, dglu, dqk, dattn1/2, dlmhead, rnn,
mbias, dargmax, imix, istore).

### 2.4 Typed instruction encoding

Replace positional words with a generated struct overlaid on the payload:

```metal
struct GemvArgs { uint w, x, y; uint rows, k, w_row_off, x_off, y_off, nx, xsl, ysl; };
case OP_GEMV_BF16: { const device GemvArgs& a = *(const device GemvArgs*)(in + 4); ... }
```

The host encoder is generated from the same `Sig`, so a wrong count or type fails at build time,
not as a silent wrong-offset read 20 layers later. Pointer args are table indices, resolved by
a generated `ptr<T>(a.w)`. Float args are packed as bits. Keep the 32-word instruction (the
widest op today uses `p[0..23]`); budget-check it in codegen. Specialization stays compile-time:
the lowering picks template args per instance (rows <= 256 -> small path; `NX` <= program's L)
and the codegen deduplicates sources by (op, template args), exactly what `Ops.add(key, ...)`
does by hand now.

### 2.5 Dependency analysis (the barrier rule, mechanized)

The rule from the authoring skill, made executable: a grid barrier is needed between A and B iff
some threadgroup t' in B reads or overwrites a region that a *different* threadgroup t in A
writes (RAW), reads (WAR), or writes (WAW).

1. Each instance gets a per-threadgroup footprint from its `OpDef` and its partition policy.
   Footprints are interval sets over (tensor, flat element range). Default for an op with no
   footprint function is "whole tensor, read and write": always barrier. Ops opt in to precision.
2. Walk the instruction list keeping, per tensor, the writers and readers since the last
   barrier. Emit a barrier when a conflict with a different threadgroup exists; otherwise set
   NOBAR on the previous instruction. This reproduces the five hand elisions (q/k GEMVs write
   disjoint rows of one projection buffer; the global-attention pass-1 variant is exclusive with
   `att1p`) and finds any others the author missed.
3. **Memory reuse creates hazards.** The arena planner shares scratch between ops, so
   WAR and WAW dependencies must be part of the analysis, not only RAW. Today those hazards are
   hidden because the author reuses buffers only across barriers.
4. Same-threadgroup dependencies use `threadgroup_barrier` inside the op (already the rule in
   `_vloop`).
5. **Control-flow uniformity is structural.** Ops cannot contain grid barriers; only the
   interpreter does. An op may take a data-dependent early return (the `sizes[0] <= RS` paths),
   but every threadgroup still reaches the same barriers. The compiler enforces this by
   construction instead of by author discipline.

Validation of footprints (a wrong footprint is a silent race, not a hang): section 3.

### 2.6 Scheduling

- **Partition policies** become objects (`SgStride`, `HalfSg`, `VirtualTG`, `ThreadStride`,
  `OneSimdgroup`), chosen per instance by default rules and overridable by the autotuner.
- **Single-threadgroup ops** (269 of 802 instructions at my earlier analysis, counted at the
  previous grid): the instruction format already has a rotation field that the Inkling program
  never sets. With footprints the scheduler can reorder independent instructions and rotate
  single-threadgroup ones onto different cores.
- **Preload before the barrier** (not yet tried here): weights do not depend on the previous op, so
  each threadgroup could issue its first weight loads into registers before waiting at the
  barrier and hide the per-op ramp. The skill reports a 5-20 us ramp/tail per short op and 738
  barriers per token; the prize is unknown and bounded by the ~6 ms total gap. This is the
  register-budget-sensitive experiment, so it belongs in M0 and M6, not in the first version.
- **Subset barriers / targeted waits** (MPK-style events) only matter if they enable overlap;
  barrier cost itself is ~1 us x 738 = under 2% of a token. Defer until preload shows a gain.

### 2.7 Memory planning and state

- Activations: one arena, liveness-based reuse, sizes computed from the *writer's* index math
  (the failure mode in skill section 8: a K-row writer into a one-row buffer that nothing read).
  Assert in debug mode that no op writes outside its declared footprint (canary words between
  buffers, checked by the gate).
- State is declared, not hand-copied: `StateSpec(kind, ...)` for `kv_linear(cap, dtype)`,
  `kv_ring(window, slack >= block width)`, `kv_int8(+scale)`, `conv(width, dim)`, each with an
  importer from the matching MLX cache class and a *commit rule* for speculation (ring: position
  indexed writes make rollback free; conv: rebuild at the accepted prefix, as `mk_commit` does).
  Recurrent/SSM state needs per-step snapshots; mark unsupported until a model needs it.
- Pointer table: today 905 entries, one per MLX array, with `set_wired_limit` and Python
  references keeping them alive. Planner output should be one activation/state arena plus the
  weight arrays, which shrinks the table and the lifetime surface.

### 2.8 Codegen and runtime

- Keep the interpreter design (bounded code size, proven) as the default target. Emit one kernel
  per program so each gets its own register allocation. A second backend that emits the program
  as straight-line code (constants folded, no instruction fetch, no dispatch switch) is an M0
  experiment; the compile-time and code-size risk is real, so measure before committing.
- Runtime generated around it: derive `G` from the device's core count and verify the
  co-residency rule `G * TPG <= 1024 * cores`; refuse otherwise. Every program gets the abort
  word and the host assertion; a `--dev` build lowers `BAR_LIMIT` so a compiler bug fails in
  milliseconds, not a second.
- Round loops, early exit words and `max_tokens` patching move from `launch()` to a small
  control-program API; speculative decoding (draft/verify/accept/commit/inject) becomes a
  library entry parameterized by drafter, not a copy of `MKSpec`.
- **Streaming:** today the host sees tokens only when the launch ends. Serving needs partial
  output. Options: chunked launches (each costs a launch and sync), or the host polling the
  output ring while the kernel runs (needs a thread blocked in `mx.eval`, and a visibility
  guarantee for GPU writes to shared memory that I have not verified). M0 item.
- `mx.fast.metal_kernel` limits (as far as I know): no function constants, fast math forced,
  no direct control of pipeline options, template values substituted into source. Isolate it
  behind `runtime/` so a raw Metal host path (metal-cpp / PyObjC) can replace it later if
  compile flags or argument buffers become necessary.

## 3. Verification and profiling are part of the compiler

Footprints and barrier elision are where the compiler can silently produce wrong answers that
look like numerical noise. Four mechanisms, all generated:

1. **Tap points.** Any tensor can be marked `tap`; the planner gives it a non-reused buffer. The
   frontend records which MLX module output each tap corresponds to, so the per-stage diff
   (`visit_rel_diff_max/median`, worst visit) is produced for any model, not hand-written per
   program.
2. **Conservative build as oracle.** Compile every program twice: all barriers on (no elision, no
   reordering) vs optimized. Outputs must be bit-identical.
3. **Jitter stress.** An opt-in build inserts randomized short spins before selected ops in a
   random subset of threadgroups. Missing barriers and wrong footprints show up as mismatches
   against the conservative build. Run for thousands of tokens.
4. **Bit-identity gate for refactors.** M1-M3 must leave per-stage diffs *identical* to HEAD
   (the authoring skill's rule). Reordering fp32 accumulation changes bits, so any such change
   needs your sign-off, as before.

Profiling, also built in: knockout by op class (rewrite op id to an unused value, keep the
barrier) and "alone" mode, per-instance roofline from `cost()` against a measured ceiling,
and a perf manifest checked in CI: any op instance below X% of its expected GB/s inside the
full kernel fails loudly. This is what catches the shared-register-budget regressions
(`megakernel-op-tuning` note: touching op A slowed op B by 1.4 ms).

Safety (from the persistent-kernel hang note): development runs go through a subprocess runner
that checks `gpu_health` before and after, uses the short barrier limit, and never exceeds 1024
threads per core. A compiler bug can race (silent) or deadlock (loud); the abort word covers
the second, section 3 covers the first.

## 4. Model coverage and the op library it implies

| Target | New ops needed beyond Inkling | Why it is in the plan |
|---|---|---|
| Inkling (reproduce) | none | regression oracle; M1-M3 |
| Qwen3 0.6B / 1.7B / 4B / 8B dense | GQA decode attention with q/k-norm, RoPE, SwiGLU MLP, tied embedding; **affine 4-bit and 8-bit GEMV** (MLX group quant: scales + biases, group 64) | tests the small-model premise; 4-bit is how these models are normally run in MLX, and **every dense GEMV today is bf16** |
| Llama-3.2 1B / 3B | RoPE scaling (llama3), no q/k-norm | cheap variant of the above |
| Gemma-3 | sliding window (exists), GeGLU, softcap, 4 norms per layer | exercises the existing ring-buffer sliding-window path on a standard model |
| Qwen3-30B-A3B | softmax-top-k routing, affine-4-bit grouped experts | already characterized here: MLX decode is 79-93% of the floor (`results/e2e_summary.md`), so the gain is small and the test of "does the compiler's MoE match MLX's" is the point |
| gpt-oss | attention sinks (exist), MXFP4 experts, yarn RoPE | second MoE format |
| later: SSM / hybrid, DiT | selective-scan / conv state ops; DiT blocks | only if M0 shows a launch-bound regime; large-L diffusion steps are compute-bound and will not benefit |

Frontend strategy: do **not** trace MLX graphs (as far as I know MLX exposes no stable Python graph API). Walk
the mlx-lm `nn.Module` tree. Most mlx-lm architectures are compositions of a handful of block
types, so a registry mapping module classes (`Linear`, `QuantizedLinear`, `RMSNorm`, attention
and MLP classes per architecture) to IR builders covers a family per ~100 lines. Unknown
modules fall back to an *escape-hatch op*: a user-supplied OpDef with its Metal body, so a new
architecture never blocks on compiler changes.

## 5. Milestones

Each has an acceptance test; do not start the next before the previous passes.

| # | Deliverable | Acceptance | Est. |
|---|---|---|---|
| **M0** | De-risking experiments, no compiler code (below) | go / no-go numbers recorded in `results/` | 3-5 days |
| **M1** | Op library: move every Inkling op body out of `str.replace` patching into `ops/*.metal` + `OpDef`; typed struct-overlay instruction args; program builders stay hand-written | `mk_{decode,verify,spec}_check` stage diffs **bit-identical** to HEAD; ms/token within noise (use min of interleaved reps); `_pp`/`p[i]` gone | 1-1.5 wk |
| **M2** | IR + Inkling frontend + lowering + memory planner + weight/state passes, with barrier flags still copied from the hand builder | generated instruction stream equals the hand builder's up to buffer renumbering (golden diff); gates bit-identical; the 60 hand buffers deleted | 1.5-2 wk |
| **M3** | Dependency pass derives barriers; conservative-build oracle; jitter runner | reproduces all five hand elisions; zero mismatches over >= 5,000 tokens with jitter at ctx 600 and 1500, decode and spec; reports any barrier it can additionally drop | 1 wk |
| **M4** | Second model: Qwen3 dense (bf16 first, then affine 4-bit GEMV) through the same frontend | 256-token greedy match vs `mlx_lm`; tap diffs generated automatically; ms/token vs `generate_step` and vs the floor, reported with noise | 2 wk |
| **M5** | MoE generality: Qwen3-30B-A3B and/or gpt-oss; a second quant format | token match; per-op GB/s manifest within X% of the Inkling ops | 1-2 wk |
| **M6** | Scheduler: preload-before-barrier, rotation of single-threadgroup ops, autotuner for partition and template params per instance (auto-generated micro harness) | measurable round-time gain on Inkling *or* a written negative result | 2 wk |
| **M7** | Control programs: speculation library with pluggable drafter (DSpark, MTP, n-gram), on-GPU sampling (temperature / top-p), stop conditions, streaming | DSpark round matches `MKSpec` at <= 88 ms/round; streaming latency measured | 1-2 wk |
| **M8** | Target descriptor and probes (core count, ceiling, TG placement, barrier cost), packaging, docs | runs on a second chip configuration or documents why not | open |

Realistic total for M0-M6: roughly 2-3 months. The first demo that justifies "compiler" (same
Inkling program generated, plus a second model running) is the end of M4, ~6-7 weeks in.

### Status (2026-12-02): what was built, and how well it does

**Order deviation, stated plainly.** I did not follow the M1-M3 order. M1-M3 are "port Inkling through the
compiler and prove it bit-identical to the hand-written program"; I instead built the compiler core (`mkc/`) and
brought up two *new* models through it first (the M4/M5-style demonstration), because that is what shows whether
the idea pays. **The bit-identical Inkling regression gate has not been done**, and the Inkling hand program is
untouched. M6 (scheduler) and most of M7/M8 are not done.

| Milestone | State |
|---|---|
| M1/M2 (op library, IR, memory planner) | Done for `mkc`: typed `OpDef`s, `Graph` IR, arena planner with liveness. **Not applied to Inkling.** |
| M3 (derived barriers + oracle) | Done: footprint-interval barrier derivation; `barriers="all"` oracle. Qwen3.5: 443 barriers derived vs 673 conservative; tokens and all 80 final state tensors bit-identical at ctx 64 and 700 (`bench/mkc_oracle.py`). No jitter runner yet. |
| M4 (second model, dense) | Done: Qwen3-0.6B 4-bit. |
| M5 (MoE / new architecture) | Done: Qwen3.5-35B-A3B 4-bit (gated DeltaNet + gated full attention hd=256 partial RoPE + 256-expert top-8 MoE + shared expert). |
| M6 (scheduler/autotune) | Partial: knob sweeps (`bench/mkc_tune_arch.py`) only; no scheduler, no preload-before-barrier. |
| M7 (control programs) | Partial: GPU-resident decode loop with on-GPU argmax + token feedback + stop word. No speculation, sampling or streaming. |
| M8 (target descriptor/probes) | Not started (G=10, TPG=1024 are constants; stream microbench `bench/mkc_stream_micro.py` is the seed of a probe). |

**Results** (greedy decode, batch 1, base M5, interleaved min of reps; stock = `mlx_lm.generate_step`, pipelined):

| model | ctx | mkc ms/tok | stock ms/tok | token match vs stock |
|---|---|---|---|---|
| Qwen3-0.6B 4-bit | 64 | 3.42 | 3.31 | 32/32 |
| Qwen3-0.6B 4-bit | 512 | 3.71 | 3.70-3.75 | 3/32 (stock top-2 margin 0.125 = 1 bf16 ulp; same with kb=2 and 4) |
| Qwen3.5-35B-A3B 4-bit | 64 | 16.15 | 16.07 | 32/32 |
| Qwen3.5-35B-A3B 4-bit | 512 | 16.49 | 16.32 | 32/32 |
| Qwen3.5-35B-A3B 4-bit | 2000 | 16.96 | 16.66 | 32/32 |

Reading: **the generated megakernels are at parity with MLX, 0-3% slower on the 35B model, not faster.** Stock MLX
is already at about 1.17x the byte floor on this model, and the megakernel's q4 GEMV streams ~105 GB/s against
~110-113 for MLX's kernels; the raw read-only streaming ceiling on this runtime is ~117-123 GB/s
(`bench/mkc_stream_micro.py`), so the GEMV is not far from it but not above MLX. What the megakernel does remove is
launch/sync overhead: against a *synchronous* per-token loop stock is 17.66 ms/tok vs 16.2 ms for mkc at
32 tokens/launch (-8%), and mkc is 16.7 ms even at 1 token/launch. Against the pipelined stock path (what
`generate_step` actually does) that win is not there. 673 instructions, 443 barriers; barriers cost ~0.06 ms on
Qwen3 (negligible), the empty-interpreter floor is 0.145 ms.
Where the ms go (Qwen3.5 ctx 512, knockout, ms/tok): gemv -6.9, moe_gu -3.3, attention -3.1, lm_head -2.4,
moe_down -1.5, gdn -1.3. Knocking out `moe_route` shows -1.8 ms but that is confounded (garbage expert ids change the
bytes read), so it is not evidence of a 1.8 ms router cost.
Bit-exactness: all non-reduction stages (embedding, norms, conv, router, shared expert, gate) are 100% exact vs
MLX; reduction-order differences give <=2 ulp in GEMV/attention outputs and 1 ulp state differences in DeltaNet.
Layer outputs differ from stock by a few bf16 ulps (65-90% of elements exact per layer), which is why tokens
diverge at exact bf16 logit near-ties.


#### Tuning round (2026-12-02): from parity to ~8-9% faster than stock on Qwen3.5-35B-A3B

Interleaved A/B (`bench/mkc_vs_stock.py qwen35`, alternating rounds, min of 12), same greedy tokens as stock until the first exact bf16 logit tie:

| ctx | mkc ms/tok | stock ms/tok | mkc / stock |
|---|---|---|---|
| 64 | 14.78 | 16.15 | 0.915 |
| 512 | 15.05 | 16.39 | 0.918 |
| 2000 | 16.15 | 17.38 | 0.929 |

What moved the number (end-to-end, in situ, interleaved; each ~1-3%, stacking):
1. **Fewer active simdgroups for streaming ops** (`act1=16` of 32 per threadgroup): ~2.5%. Fewer concurrent streams read DRAM more efficiently. It *hurts* the small dense Qwen3-0.6B (3.75 -> 3.86 ms): only worth it when ops are large.
2. **Dynamic work tickets** (atomic counter per op instance, next ticket drawn before computing the current one, counters zeroed per launch, ticket numbers offset by the loop iteration): ~3.5% across gemv / shared GLU / lm_head / MoE gate-up / MoE down, plus ~1% on DeltaNet. Removes static-stride quantization and core-speed imbalance tails.
3. Knob re-tuning around those (`gemv_gs=16`, `gdn_rb=1`).

Tried and not worth it (kept in the tree behind knobs, default off):
- **`ops_q4v2` row-stream generator** (x hoisted into registers, next-row prefetch, packed scale+bias, bit-identical to v1): 3-5% in an isolated microbenchmark but no better in situ, and it has performance cliffs (21-230 us for the same op depending on small parameter changes) that depend on whole-kernel compile context. The microbenchmark's independent instances hid per-op latency; always tune on the end-to-end program.
- **Stage fusion** (rmsnorm into the router, depthwise conv into the qkv GEMV epilogue; barriers 443 -> 373): bit-identical, no measurable change. A duplicate-op profile (`Graph(dup=...)`) says each extra tiny dependent op costs ~3.5 us, but removing them saved less than noise.
- Knockout of the router is confounded (garbage expert ids change the bytes read); use `dup` profiling for idempotent ops instead.

Remaining gap to the ~14.7 ms streaming floor at 120 GB/s is ~0.1-1.4 ms depending on context (barrier tails, attention, DeltaNet state traffic). Further wins most likely need multi-token verification (speculation), not more tuning.

(The paragraph below was written before this tuning round.) **What would be needed to beat MLX rather than match it**: a better GEMV than MLX's (weight repacking so each lane
streams contiguous cache lines; the stream microbench shows 119-123 GB/s is reachable), fewer, fatter MoE
instructions, and speculation (M7) which amortizes the weight stream across tokens - the real megakernel win, as in
the Inkling DSpark result. None of that is in `mkc` yet.

### M0 in detail (cheap, decides whether this is worth doing)

a. **Who benefits.** Stock `mlx_lm` decode ms/token vs bandwidth floor and launch count for
   Qwen3-0.6B, Llama-3.2-1B, Qwen3-8B (4-bit and bf16). The earlier guess that small models
   benefit most is unmeasured here. Needs model downloads (ask first). Decision rule: if the
   best case is < 10% above the floor, reframe the project around speculation/control loops.
   **Scope change (2026-12-02): one model, Qwen3-0.6B** (bf16 from HF; 4-bit quantized locally
   from the same weights with `mlx_lm convert`, g64). `bench/mk_m0a.py`, results in
   `results/megakernel_m0a_{bf16,q4}.json`; best of 3 interleaved reps, median ITL, floor at
   128 GB/s.

   | variant | floor (ms) @ depth 64 / 512 / 2048 | pipelined ITL | x floor | synchronous ITL | x floor | GPU primitives/token |
   |---|---|---|---|---|---|---|
   | bf16 (1.19 GB/token) | 9.37 / 9.77 / 11.15 | 9.68 / 10.08 / 11.33 | 1.03 / 1.03 / 1.02 | 10.21 / 10.60 / 11.85 | 1.09 / 1.09 / 1.06 | 535 |
   | 4-bit (0.335 GB/token) | 2.68 / 3.08 / 4.46 | 3.32 / 3.73 / 4.98 | 1.24 / 1.21 / 1.12 | 3.89 / 4.27 / 5.58 | 1.45 / 1.39 / 1.25 | 538 |

   Reading: the premise is **false for bf16** (2-3% above the floor; nothing to win) and **true
   but small for 4-bit**: ~0.6 ms/token of headroom on a 3.3 ms token (shrinking with depth), plus
   ~0.6 ms more if the caller needs each token synchronously (a GPU-resident loop removes that,
   as the DSpark rounds do). A megakernel pays its own costs against that: the barrier (~1 us
   each; ~250 per token is a rough guess for 28 layers, not counted) and the 5-20 us ramp/tail per short op
   that the optimization skill reports. So the best case is plausibly a wash to ~15% for plain
   4-bit decode, and the sync saving is the more certain win. By the decision rule (< 10% above
   floor) bf16 triggers the reframe; 4-bit does not clearly. Caveats: one model, floor assumes
   the 128 GB/s copy bandwidth and that KV/norm/activation traffic is negligible, primitive
   count excludes view ops by name, and ITL here is `generate_step`-style on a short prompt of
   code tokens.

   **Second model (2026-12-02): Qwen3.5-35B-A3B 4-bit** (`mlx-community`, g64 affine; Gated
   DeltaNet x30 + gated full attention x10, 256-expert top-8 MoE + shared expert, 1 MTP head
   in the checkpoint). Chosen as the "unfamiliar architecture" case; the Qwen3-30B-A3B
   checkpoints were deleted to free disk (results in `results/e2e_*.json` stay). `bench/mk_m0a.py`
   was generalized to any `mlx_lm` model (floor from safetensors headers plus the live cache:
   routed experts count top-k/num_experts, recurrent state counts read+write, KV counts per
   depth). Results: `results/megakernel_m0a_qwen35_35b_a3b_4bit.json`.

   | depth | floor (ms) | pipelined ITL | x floor | synchronous ITL | x floor |
   |---|---|---|---|---|---|
   | 64 | 13.98 | 16.31 | 1.17 | 17.82 | 1.28 |
   | 512 | 14.05 | 16.49 | 1.17 | 17.53 | 1.25 |
   | 2048 | 14.29 | 16.66 | 1.17 | 18.35 | 1.28 |

   1.66 GB of weights per token plus 129 MB of recurrent-state read+write (a recurrent-state tax
   of ~1 ms/token that has no analogue in a pure transformer); 1766 GPU primitives per token
   (391 quantized matmuls, 120 gather-QMM, 191 RMSNorm, plus many small elementwise ops). Reading:
   this one clears the < 10% rule, with ~2.3 ms of headroom pipelined and ~1.5 ms more
   synchronously, so the "unfamiliar architecture is the bull case" thesis has support: the
   same stock stack is at 1.03x for a plain dense bf16 model and 1.17x here. Do not read
   17% as the megakernel prize. On Inkling the stock fused path was ~8% above floor and the
   hand megakernel finished ~13% above it (49.5 vs 43.7 ms), i.e. not faster than stock for plain
   decode; the same outcome is plausible here. The more certain wins are the synchronous gap and
   GPU-resident speculation (this checkpoint carries an MTP head; whether `mlx_lm` can use it
   is unchecked). Caveats: the floor assumes 8 distinct experts per layer and 128 GB/s; state
   dtype is whatever `mlx_lm` allocates; the 0.6B JSONs predate the generalized floor
   accounting (closed-form bytes) but agree with it to within the noise.
b. **Preload before barrier.** Patch `op_gemv_bf16` / `mk_gemv_bb` to load the first step's weights before
   `grid_sync` returns, run `bench/mk_gemv_micro.py` and `mk_profile` on Inkling. This sizes the
   M6 prize; negative here saves two weeks.
c. **Straight-line vs interpreter.** Hand-emit a 28-layer dense decode both ways: compile time,
   code size, ms/token.
d. **Barrier cost vs G and TG count**, and cost of a subset barrier (for M6 decisions).
e. **Streaming visibility.** Does a CPU thread see GPU writes to a shared ring while the kernel runs, and with
   what fence?
f. **Standalone small-model op check.** Run the existing GEMV and attention ops at Qwen3-0.6B
   shapes (rows 1024-3072, k 1024) to see whether the Inkling-tuned ops stream well at much
   smaller sizes: small GEMVs were 20% of bandwidth before batching their loads.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Generated programs run slower than hand-built (composition effects, registers) | per-op perf manifest as a gate; M1-M3 require "within noise"; hand-written ops stay as escape hatch |
| Wrong footprint -> silent race | conservative default; conservative-build oracle; jitter runs; canary words |
| Compile time or code size explodes with specializations | measure in M0c; cap variants per program; cache compiled kernels by source hash |
| Compiler bug deadlocks the GPU | abort word in every program; short `BAR_LIMIT` dev build; subprocess runner with before/after health check; never exceed 1024 threads per core |
| Inkling idiosyncrasies leak into the IR | M4 comes right after reproduction; keep Inkling-only ops (depth attention, message gates) in a model-specific library |
| MLX dependency (pointer-table trick, wired limit, buffer lifetime) | confine to `runtime/`; one arena for state and activations |
| Numerics: "bit-identical" vs "close" | per-op numerics contract; ask before any change that reorders fp32 accumulation |
| Premise (small models gain) is false | M0a decides before M1 starts |
| Other chips behave differently (core count, TG placement, bandwidth) | `Target` descriptor with probes; refuse unverified shapes |

## 7. Non-goals

No MLIR/TVM-style general lowering, no auto-generated GEMV or attention inner loops, no prefill,
no multi-GPU, no dynamic task scheduler. From MPK I take the *ideas*: per-tile dependency by
region overlap, event fusion, BFS-style linearization, and cross-task preloading. I leave out
its dedicated scheduler cores (10 cores here; giving up even one costs more than it saves) and
its dynamic task queue (our programs are static; control flow lives in loops and state words).

## 8. Proposed first week

1. Run M0a-f, record numbers in `results/megakernel_m0.json`.
2. Decide go / reframe from M0a and M0b.
3. If go: create `mkc/` with `ops/` and move the first three ops (`gemv`, `lmhead`, `argmax`)
   behind `OpDef` plus struct-overlay args, keeping the rest hand-written, to prove the gate
   workflow before the big move.

## 9. Decisions I need from you

1. **Second target:** Qwen3 dense (recommended: exercises the small-model premise and adds the
   missing 4-bit GEMV) vs Qwen3-30B-A3B (best-characterized here, least headroom).
2. **Host path:** stay on `mx.fast.metal_kernel` through M6 (recommended), or invest early in a
   raw Metal host to get function constants and pipeline control.
3. **Bit-exactness policy** for M6 tuning: strictly identical bits, or tolerance-gated token
   agreement with a named tolerance.
4. **Location and name** (`mkc/` at repo root, or a separate repo).

## 10. Corrections to earlier material

- `docs/inkling_megakernel.html` was written against a 20 x 512 grid and a 61 ms/token run;
  HEAD defaults to 10 x 1024 and measures 49.3-49.7 ms/token, with the fused path's
  `generate_step` at 47.1-47.8 ms. The page's grid diagrams, scorecard and "320 SIMD-groups"
  split-by-threadgroup counts need regenerating.
- `kernels/megakernel/mk.py` docstring still says 16-word instructions and ~2048 threads per core;
  the code uses 32 words and asserts <= 1024 per core.


## 11. Agent-operated harness: the agent as the outermost loop

Motivation: the TVM community post "Rethinking abstractions in the agentic era" (2026-11-03) argues
that agents do not need the human-facing abstractions of a DSL, but still need compiler
*infrastructure*: shared IR, cheap structured analyses, and verification they can trust more than
their own judgment ("we may no longer need a compiler that actually compiles anything, but we will
still need compiler infrastructure to understand and verify programs"). Their concrete proposals:
expose every intermediate AST object and print it at every stage; a minimal stable core with ops and
types added at runtime through string-keyed tables; three layers that change at different rates
(kernels generated and discarded in minutes, harnesses, a stable foundation); harnesses that focus on
analysis rather than heuristic transformation. The post gives no numbers, and it does not describe
pass interception, tuning loops or an error-feedback scheme; those parts below are my design.

That argument fits this project well: the hand-tuned op bodies are the part an agent writes
directly in Metal, and the part it cannot verify by reading one kernel is the *composition*
(barriers, buffer reuse, state, register budget). That is what the compiler infrastructure is for.

### 11.1 Layering: what an agent may change

| Layer | Contents | Change rate | Agent may edit? |
|---|---|---|---|
| Stable core | IR node set, 32-word program format, grid barrier + abort word, `G * TPG <= 1024 * cores` check, evaluator, reference oracles, hold-out data | rarely | **no** (human review; lives outside the agent's writable tree) |
| Harness | passes, analyses and checkers, probes, partition policies, autotuner, tuning DB, experiment log | days | yes, gated by the regression suite and the bit-identity gate |
| Disposable | op variants (`.metal`), schedules, knob settings, instruction streams | minutes | yes, freely, through the evaluator |

Extension is by registry, not by rebuild: passes, analyses, ops, partition policies and probes are
looked up by string key from `ext/` directories loaded at runtime (the post's "runtime tables indexed
by string keys"). Compiled Metal is cached by source hash, so an edit costs one kernel compile, not a
rebuild of the compiler. (Metal compile time for the full kernel is unmeasured; M0c.) Cross-language
FFI, which is much of the post's engineering, is not needed here: a program is ~800 instructions
and 10 threadgroups, so Python analyses are fast enough.

### 11.2 Correction to the previous answer

I said the text form of the IR would be output only, with no parser. That is not enough if an
agent is to edit and resume. Two edit paths, both supported:
1. **Python API** (primary; agents write Python well): mutate the stage object with typed methods and
   a `structural_map`-style rewrite helper, as in the TVM post.
2. **Text edit**: the printed form must parse back. The lowered IR is flat records, so the syntax is
   small (one instruction per line); it is a serialization format, not a language. A test asserts
   `parse(print(x)) == x` for every stage of every model.

### 11.3 Stages are artifacts: intercept, probe, edit, resume

```
mkc compile qwen3_0p6b.py --dump run/                 # writes every stage
run/
  00-frontend.ir      graph IR (tensors, ops, tap map to MLX modules)
  10-fuse.ir          after pattern fusion
  20-layout.ir        weight concat / contiguous / quant packing
  30-lowered.ir       op instances: OpDef, template args, partition, bindings, knobs
  40-schedule.ir      instruction order, rotation
  50-deps.ir          barriers derived (+ provenance for each keep / elide)
  60-memplan.ir       arena offsets, state, pointer table
  70-program.bin      32-word instruction stream
  70-kernel.metal     generated source (+ hash)
  manifest.json       stage hashes, pass versions, options, target descriptor
mkc resume run/40-schedule.ir --from schedule        # edited IR re-enters here
mkc compile ... --pipeline "fuse,layout,lower,MY_PASS@after:schedule,deps,memplan"
```

Properties every stage object must have, and tests enforce:
- **Printable and parseable**, canonical order, stable names (so diffs are small).
- **Content-hashed**; the manifest records hashes, so "did my edit reach the compiled kernel?" is
  checkable. (This project lost a dozen sweeps to variants silently running the baseline; see the
  zsh note in the optimization skill.)
- **Pure passes**: `IR -> IR + Report`; no hidden global state, so any prefix can be cached and any
  pass replaced or inserted. Hooks `before(pass)` / `after(pass)` give interception without
  forking the pipeline.
- **Provenance on every decision**: each barrier kept or elided, each partition, each fusion applied
  or refused carries a reason code and the facts behind it. `mkc explain barrier 412` prints the
  conflicting footprints (which threadgroup writes which rows of which tensor, which one reads them);
  `mkc explain fusion rms_gemv@L11` says why a pattern did not match. This is the structured
  feedback an agent can act on, rather than a log to interpret.

### 11.4 The edit surface: typed knobs, then structural edits

Each op instance exposes **knobs** with declared legal domains in its `OpDef`: partition policy,
rows per step, batch size of loads (`NB`), template args (`NX`, `RPS`), `nobar`, rotation, whether to
preload. Setting a knob is validated at once (legal value, still fits instruction width, threadgroup
memory, template variant exists) and returns a structured error, so most bad proposals die in
milliseconds. Structural edits (add, delete, reorder, split or merge instructions; new op with a
new `.metal` body) are allowed but go through more checks and a longer evaluation ladder.

### 11.5 Static checkers (no GPU, no model call)

Run after every edit, in order of cost; any failure returns the offending instruction and reason:

1. **Grid legality**: `G * TPG <= 1024 * cores`; abort word present. Hard fail, not overridable.
2. **Instruction well-formedness**: arity and types against `Sig`; pointer indices in the table; width <= 32 words.
3. **Barrier soundness**: re-run the dependency analysis (2.5) on the *edited* IR in verify mode.
   An agent that sets `nobar` on an instruction gets either "proved safe from footprints" or the
   conflicting pair. This is what makes "suggest an optimization" cheap and safe.
4. **Uniform control flow**: nothing that reaches a barrier depends on a non-uniform value.
5. **Resources**: threadgroup memory <= TGMEM; scratch sizes recomputed from writer index math;
   WAR/WAW hazards under arena reuse.
6. **Work conservation**: total weight and KV bytes referenced per token by the IR must match the
   model's (modulo data-dependent MoE traffic). An edit that quietly drops an op fails here, before
   it can look like a speedup.
7. **Cost-model screen**: roofline prediction per instance; candidates predicted no better than
   the incumbent by a margin are not sent to the GPU.

Footprints come from op authors, so checker 3 is only as good as they are. Default is the
conservative whole-tensor footprint (always barrier); ops opt in to precision, and the dynamic
tests below are the backstop.

### 11.6 Evaluation ladder (sandboxed, one GPU worker)

| Level | What | Typical cost | Stops on |
|---|---|---|---|
| L0 | static checkers | ms | any failure |
| L1 | Metal compile (cache by source hash) | seconds on miss | compile error with mapped line numbers (MLX reports them against its concatenated `utils.h`; the harness remaps) |
| L2 | correctness: tap diffs vs MLX reference; bit-identity vs the conservative build; token match | seconds | first diverging tap (visit, row, tensor) |
| L3 | race stress: jitter build, thousands of tokens, compared with the conservative build | minutes | any mismatch |
| L4 | performance: same-process, **interleaved** A/B vs the incumbent, min of reps, scored as x-floor over a context sweep with round-robin timing (the project's scoring convention) | minutes | verdict |
| L5 | full gates + hold-out contexts/prompts, for promotion only | tens of minutes | any failure |

Result schema (values illustrative, not measured):

```json
{"candidate": "c-0412", "base_ir": "7f3a91", "cand_ir": "b20c44",
 "applied": {"ir_differs": true, "src_hash_differs": true},
 "L0": "pass", "L1": {"compile_s": 6.1, "cache": "miss"},
 "L2": {"bit_identical_to_conservative": true, "tap_diff_max": 0.0217, "first_bad_tap": null},
 "L3": {"tokens": 2000, "mismatches": 0},
 "L4": {"ms_base": 49.6, "ms_cand": 48.9, "delta_pct": -1.4, "ci95_pct": [-2.9, 0.1],
        "reps": 9, "interleaved": true, "verdict": "inconclusive"},
 "gpu": {"util_before": 0.03, "util_after": 0.04}}
```

Performance verdicts are `better | worse | inconclusive` with an interval, never a bare number:
session noise here is 10-20% and single-run differences under ~3% are noise. Any accepted gain is
re-run once before it enters the incumbent, to avoid selecting on noise.

### 11.7 Probes the agent can call

- **Knockout** by op class and by single instruction (802 instructions x a short launch is
  minutes of batch time), and "alone" mode, as `bench/mk_profile.py` does by class today.
- **In-op ablations** from the optimization skill (no weight loads, no activation loads, no decode,
  no FMAs, no epilogue) as named variants an op can declare.
- **Per-barrier arrival skew** (new): in an instrumented build each threadgroup writes its spin count
  `n` from `grid_sync` into a stats buffer per epoch. The spread across threadgroups at each barrier
  is a direct load-imbalance signal for each instruction, and it needs no clock. Per-instruction GPU
  timestamps would be better, but I do not know that MSL exposes a usable counter, so I would not plan on it.
- **Roofline report** per instance (bytes, ms, GB/s, gap to the measured ceiling), the "work queue"
  of Step 1 in the optimization skill, generated rather than assembled by hand.
- **Interaction check**: after an edit to op A, automatically re-time every op above a time-share
  threshold, because the shared register allocation means touching A can slow B (the +1.4 ms case).

### 11.8 Safety: a bad candidate can wedge the machine

This is the main way this domain differs from CUDA kernel agents. A deadlocked persistent kernel
outlives its process, pins the GPU at 100%, and made every later job ~30x slower. An agent loop
generating thousands of candidates makes that the dominant operational risk.

- Each candidate runs in a **subprocess** with a short dev `BAR_LIMIT` and the abort word; the host asserts
  the abort word. Grid-size limits live in the stable core and are not agent-editable.
- **GPU health check before and after every candidate**; on a failed check the worker stops,
  quarantines the candidate, refuses to run more, and surfaces the problem to the human rather than
  carrying on over a degraded GPU.
- **One GPU job at a time**: the evaluator is a single queue; the agent may think and prepare many
  candidates in parallel, but they are scored serially.
- Memory: model + state on a 32 GB machine leaves little slack; candidates that raise the wired footprint
  are rejected statically.

### 11.9 Guarding against gaming

An agent optimizing ms/token will find any cheap route: skip work (a knockout *is* a speedup),
loosen tolerances, overfit one context length, or pick noise. The defenses are structural:
the oracles, tolerances and hold-out data sit outside its writable tree; work-conservation
(checker 6); token identity and, where claimed, bit identity; the x-floor-over-a-sweep objective
rather than a single point; interleaved timing with intervals and a confirmation re-run.

### 11.10 The loop, and what makes it self-improving

Roles, from cheapest to riskiest:

- **A. Tuner**: sets knobs on existing IR. Much of this can be classical search (grid or Bayesian)
  that the agent configures and interprets, rather than an LLM call per candidate.
- **B. Op author**: writes a new or revised `.metal` body and `OpDef`. Evaluated first by a micro
  harness auto-generated from the `OpDef` (chained over real weights, as `bench/mk_gemv_micro.py`
  does by hand), then in the full kernel, with the interaction check.
- **C. Schedule rewriter**: reorders, rotates, preloads, drops barriers (checker 3 proves or refutes).
- **D. Harness maintainer**: adds checkers, probes, passes. Gated by the regression suite.

Every proposal must carry a **hypothesis and a falsifying experiment**, following the optimization
skill (most "obvious" micro-optimizations here measured flat or negative). The harness records:

- an **experiment log**: IR hash, edit, hypothesis, ladder results (append-only);
- a **tuning DB** keyed by (op, shape, dtype, chip) holding the best known knobs, so a second model
  starts from what the first learned;
- a **negative-results DB**: the skill's "experiments that did not pay" list becomes queryable, so
  the agent checks it before repeating one;
- **checker promotion**: every bug found (the undersized scratch buffer nobody read, a variant that
  never applied) becomes a checker or a regression test, proposed by the agent and approved by a human.
  This is the compounding part: the harness catches more each time.

### 11.11 How to know the harness works: a rediscovery benchmark

Ground truth exists. The skills record fixes with known effect: 20x512 -> 10x1024 (-9% per round), runtime
dtype/stride words in GEMV loops -> template (+12% bandwidth), per-token `break` in MoE -> branch-free
dispatch (27.7 -> 22.7 ms), lane-0 epilogue -> one lane per result. Build a "regressed Inkling" by
reverting each (the pre-fix source of at least the early state is in
`data/inkling/inkling_mk_model_v1_ref.py`; the rest are small patches), then ask the agent, with only the harness and the
skills' *method* but not the solutions, to recover the time. Score: which regressions it finds, in how
many evaluations, with how many false positives. Also run it on the unmodified program, where the
correct outcome is mostly "inconclusive" and no accepted change that fails the gates.

### 11.12 Effect on the milestones

| Track | Work | When | Est. |
|---|---|---|---|
| H0 | IR text round-trip, stage dump, content hashing, provenance, string-key registries | alongside M1-M2 (cheap now, expensive to retrofit) | +3-4 days |
| H1 | static checkers 1-7, ladder L0-L4, subprocess sandbox with health checks, experiment log | with M3 | 1-1.5 wk |
| H2 | probes (knockout per instruction, arrival skew, roofline, interaction check); knob domains on all ops | with M4-M5 | 1 wk |
| H3 | agent loop v1 at roles A and C; rediscovery benchmark | after M4 | 1-2 wk |
| H4 | role B (op author) with auto micro-harness; tuning and negative-results DBs; checker promotion | with M6 | 2 wk |

These are rough estimates and overlap the main milestones. H0 changes two earlier choices: IR stages
must be parseable and hashable from M1, and passes must be pure.

### 11.13 Open questions

1. Footprint trust: how often will agent- or human-written footprints be wrong, and is jitter testing
   enough to catch it, or is an instrumented store log (debug build records written ranges) worth building?
2. Evaluation throughput: a compile miss (unmeasured) plus minutes at L3-L4 limits candidates per hour; measure
   in M0c and size the ladder (and how much to screen with the cost model) accordingly.
3. Can an agent beat a classical autotuner at role A, or is its value only in roles B-D? The
   rediscovery benchmark should include a plain search baseline.
4. Where is the human gate: every promotion, or only changes to the harness and stable core?


## gpt-oss-20b (2026-12-02)

Second MoE architecture ported after Qwen3.5: `mkc/models/gptoss.py`, ops in `mkc/ops_gptoss.py`. New pieces: MXFP4 expert GEMVs (E8M0 scales, e2m1 nibbles) with biases and clamped `swiglu_oai`; 8-bit affine router + top-4 + softmax-over-selected; biased q/k/v/o; YaRN rope; per-head attention sinks; alternating sliding-window (128) and full layers.

Numerics: every stage up to and including the router is bit-exact against stock; expert path differs only in fp32 accumulation order (layer outputs 86-90% bf16-exact, max|d| a few ulp except layer 23). Greedy next-token agreement 24/24 on random prompts of 48-1200 tokens (`bench/mkc_first_token.py`); a 32-token continuation diverges only at exact bf16 logit ties (stock top-2 margin 0 or 0.125).

Speed (interleaved A/B, `bench/mkc_vs_stock.py gptoss`): 15.5 / 15.8 / 16.7 ms per token at ctx 64 / 512 / 2000 vs stock 17.2 / 17.5 / 18.3, i.e. **0.90x stock**. Bytes per token are 1.958 GB (attention 0.36, 4/32 active experts 1.27, lm_head 0.33), so the floor is 15.35 ms at the 127.5 GB/s GPU peak (17.8 ms at the 110 GB/s I first assumed, which stock's 17.5 ms already beat). mkc at ctx 512 (15.8 ms) streams ~124 GB/s, within ~3% of that floor; stock streams ~112 GB/s. Remaining headroom is ~0.4 ms at short context, plus ~0.7 ms of attention inefficiency at ctx 2000.

What mattered: the first version was 1.11-1.13x *slower* than stock. Knockouts showed moe_gu = 8.3 ms, moe_down = 4.4 ms; replacing the arithmetic fp4 decode by a 256-entry byte->float2 threadgroup LUT removed 3.3 ms (19.3 -> 15.9) with identical numerics (the `nodec` ablation put the ALU-free ceiling at 15.9, so the LUT reaches it). Then dynamic tickets (+4%), `act1=16`, attention split `ch=32 kb=4 gsplit=4` (-2%).


## Nemotron-3-Nano-30B-A3B (2026-12-02)

Third architecture: `mkc/models/nemotron.py`, ops in `mkc/ops_nemotron.py` (Mamba2 hybrid MoE; 23 Mamba2 + 23 MoE + 6 attention blocks). New ops: conv1d with bias + silu, Mamba2 SSM step (fp32 state [64,64,128] updated in place, arithmetic copied from mlx_lm's `ssm_update` kernel incl. `fast::exp` and MLX's `log1p`/softplus), gated group rms-norm (8 groups of 512), bf16 router (not quantized), sigmoid + score-bias top-6 routing (n_group = 1) with sum-normalization and 2.5x scaling, ReLU^2 routed experts (one up matrix, no gate) and shared expert (`gemv_q4(act="relu2")`), no-rope attention (`kv_store` + `attn_p1` + `attn_p2(sinks=False)`; hd 128, 32 q / 2 kv heads).

Numerics: written once, layer outputs bit-identical (100.0% exact, max|d| 0) to stock for Mamba2, MoE and attention layers at 0, 1, 2, 3, 5, 12, 28, 50, 51; conv state identical, SSM state differs <= 1e-6 in 5-12% of fp32 elements (rounding order). Greedy next-token agreement 24/24 on random prompts; a 32-token continuation diverged once at ctx 64 at a stock top-2 margin of 0.125 (one bf16 ulp of the logit).

Speed (interleaved A/B): 15.1 / 15.3 / 15.7 ms per token at ctx 64 / 512 / 2000 vs stock 16.6 / 16.9 / 17.3 = **0.91x stock**. Bytes per token 1.925 GB (Mamba2 0.50, attention 0.08, routed experts 0.78, shared experts + routers 0.27, lm_head 0.20, SSM state read+write 0.10): floor 15.09 ms at 127.5 GB/s; mkc streams 126 GB/s (stock 114), i.e. within 1.5% of the floor with default knobs (no tuning done or needed).


## GLM-4.7-Flash (2026-12-02): MLA attention, dense first layer, 64-expert MoE

Fourth port: `mkc/models/glm.py`; ops in `mkc/ops_mla.py` (+ `ops_nemotron.route_sigmoid`, `router_bf16_norm`, `MOE_COMBINE3`). 47 layers, 20 heads, q LoRA 768, KV latent 512 + 64 rope dims (cache = one latent + one k_pe vector per position), absorbed-q decode (`embed_q` 192 -> 512 and `unembed_out` 512 -> 256 as per-head quantized GEMVs), layer 0 dense MLP, 64 experts top-4 with sigmoid routing, shared expert, bf16 router.

**Stock numerics:** mlx_lm decodes MLA through the *unfused* bf16 path (no fused SDPA kernel for head dim 512): scores = bf16(bf16(q*scale) @ latent^T), + bf16 rope scores, bf16 softmax, bf16(probs @ latent). A flash-style fp32 online softmax (more accurate) matches an fp32 reference 92% but stock only 58%; replicating the roundings gives 100% of the attention output and a 100%-exact layer 0/1. Layer outputs on the other layers are 86-97% exact (fp32 accumulation order), token agreement 32/32 over random prompts.

**Speed** (interleaved A/B, bit-exact rounding path): **0.951x / 0.941x / 0.958x stock at ctx 64 / 512 / 2000** (18.2 / 18.5 / 20.3 ms vs 19.2 / 19.6 / 21.2). Byte floor 2.02 GB/token = 15.9 ms; stock and mkc stream ~104-110 GB/s here; the gap is ~750 -> 650 barriers/token plus attention.

How it got there (first working version was 1.10x / 1.26x / 1.34x *slower*):
1. Register cliff: attention items with 4-5 heads or key batches of 3-4 spilled; a megakernel has ONE register allocation, so a heavy op slows every op (even at ctx 64). `gq=1, kb=2` took 24.5 -> 19.2 ms. Rule: keep every op under ~64 live floats per thread; sweep batch knobs of every new op.
2. Fusions that cut barriers (16 -> 13 per MoE layer): q_a layernorm into the q_b GEMV prologue, kv_a layernorm into the rope/cache-store op, router + MLP rmsnorm in one op that also emits `xn`.
3. Score dots with the latent across lanes need two `simd_sum`s per (key, head) = ~80 instructions per 512 FMAs (instruction-bound, 66 us/layer at ctx 2000). Keys-across-lanes with q in threadgroup memory halved the long-context cost; **simdgroup_matrix MMA** (`#include <metal_simdgroup_matrix>` works in `mx.fast.metal_kernel`; bf16 x bf16 -> fp32 and transposed key-tile loads verified exact) is what finally beat stock at ctx 2000 (attention 9.5 -> ~4.5 ms).
4. Ops that use threadgroup memory must fence their own start and end: the interpreter issues no threadgroup barrier between instructions without a grid barrier.
5. A runtime-selected item decomposition with runtime-indexed `simdgroup_matrix` arrays spilled and slowed the whole program (even ctx 64); two statically unrolled code paths chosen at runtime fixed it.


## Summary of ports vs stock mlx_lm (2026-12-02, interleaved A/B, mkc ms vs stock ms, speedup = stock/mkc, `bench/mkc_vs_stock.py <arch>`; min ms/token)

| model | ctx 64 | ctx 512 | ctx 2000 | byte floor @127.5 GB/s | token agreement |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B 4bit (GDN hybrid MoE) | 14.67 vs 15.93 (1.09x faster) | 14.91 vs 16.22 (1.09x faster) | 15.62 vs 16.67 (1.07x faster) | 14.0 ms | 32/32 each |
| gpt-oss-20b MXFP4 (sliding/full + sinks) | 15.5 vs 17.2 (1.11x faster) | 15.8 vs 17.5 (1.11x faster) | 16.7 vs 18.3 (1.10x faster) | 15.35 ms | 24/24 prompts |
| Nemotron-3-Nano-30B-A3B (Mamba2 hybrid MoE) | 15.1 vs 16.6 (1.10x faster) | 15.3 vs 16.9 (1.10x faster) | 15.7 vs 17.3 (1.10x faster) | 15.09 ms | 24/24 prompts |
| GLM-4.7-Flash 4bit (MLA + MoE) | 18.2 vs 19.2 (1.05x faster) | 18.5 vs 19.6 (1.06x faster) | 20.3 vs 21.2 (1.04x faster) | 15.86 ms | 32/32 prompts |
| Qwen3-0.6B | ~parity (not a target) | | | | |

Where the remaining time goes: Nemotron and gpt-oss are within 1.5-3% of the byte floor; Qwen3.5 ~5%; GLM ~15% (47 layers x ~13 barriers, MLA attention ~3-4.5 ms). A barrier itself costs ~0.8 us (all op bodies emptied: 0.31 ms for 373 barriers); the rest of the "barrier overhead" is per-phase ramp-up (first weight loads at DRAM latency) and tail imbalance (~4 us per phase), which only cross-barrier weight prefetch or fewer phases can remove.

## Speculative decoding in one megakernel (2026-12-02): Qwen3 dense, draft + verify fused

**What was built.** A speculation round is one pass over one instruction stream: `k` draft steps (an unrolled single-token net, or the
in-kernel n-gram matcher `ngram_draft`), the draft's KV-fill step (layers only, no LM head: after a fully accepted round the draft needs
the KV of its last draft token), a `T = k + 1` row target verify (`ops_mt`: embed, rmsnorm, GEMV / GLU / LM head, qkv_post, attention
pass 1 and 2, all T-row), and `spec_accept` (per-row argmax over the LM-head partials, longest matching draft prefix, emit m + 1 tokens,
advance position and pending token, restart the draft state). The GPU-side loop repeats rounds until `st[2] >= n`. No KV rollback is needed for
attention-only nets: positions past the accepted prefix are rewritten before they are read.

**Compiler pieces.** (1) `Qwen3Net(g, model, cache, prefix)` binds a model to any `Graph` under a name prefix and emits `step()` or
`verify(T)`; the plain decoder is a thin wrapper, so several models share one graph and one arena. (2) `passes.schedule_levels`
(`Graph(schedule="levels")`): reorder instructions by dependency depth over logical tensor ranges, before memory planning (so arena
aliasing cannot create false dependencies); independent chains (the draft's KV-fill step and the verify pass) land in the same level and
`derive_barriers` merges them into one window. Barriers 922 -> 726 on the 4B + 0.6B program. (3) Control ops as ordinary `OpDef`s.

**Correctness gate.** Verify rows reproduce the single-token ops bit for bit (same k order, same fp32 accumulation, same bf16 rounding
points), so the speculative output must equal the target's plain mkc greedy decode exactly: `tests/test_mkc_mt.py` (each T-row op vs T
single-token ops), `tests/test_mkc_spec.py` (end to end, draft == target and the 0.6B draft, k = 1..3, two prompt lengths).
Subtle point found by the gate: the lanes-per-row (`gs`) of a GEMV fixes its summation order, so each verify GEMV must use the `gs` of its
single-token counterpart; rows per worker (`rps`) and active simdgroups are free.

**Verify GEMV performance (bench/mkc_mt_micro.py, 4096 x 12288 q4, effective GB/s of weights, distinct weights per instance).** One row per
worker (the single-token structure) re-loads and unpacks `x` for every weight row: 119 (T=1), 114 (2), 92 (3), 74 (4), 62 (5). Two weight
rows per worker share each `x` load, and an fp32 copy of `x` removes the per-weight unpack: 119, 116 (3), 102 (4), 87 (5). Four rows per worker and
T >= 6 spill registers (62 -> 27 GB/s). Two-stream GLU needs one row per worker. The FMA formulation is ALU-bound from T = 4 (decode about
3 ops per weight plus T FMAs against a budget of about 7 at 127 GB/s), so larger T needs `simdgroup_matrix`, which cannot be bit-identical to the
single-token path.

**Results against the like-for-like baseline** (greedy, batch 1, base M5, min of interleaved reps, `bench/mkc_spec_tasks.py`;
`mlx_lm.speculative_generate_step` with the same 0.6B draft and k). The fused kernel is **slower than `mlx_lm` speculative** in all
24 (prompt, k in 1..3) cases on the 8B and 4B targets, by 1.04x to 1.30x. Best k per side, ms/token: 8B corpus text ctx 700:
stock plain 36.1, stock speculative 20.5, ours 23.7; 8B table prompt: 34.9, 14.0, 17.9; 4B corpus text ctx 700: 20.3, 12.4, 14.1.
Ours beats stock *plain* decoding by 1.14x to 1.95x, which measures speculation, not fusion. Tokens per round match within a few
percent. Our outputs equal plain greedy decoding; stock speculative departed from stock/mkc plain greedy on several prompts (on the
8B corpus prompts, where stock plain and mkc plain agree on all 97 tokens).

**Where the gap is (partly measured).** Stock 8B forward over T new tokens: 35.9, 37.2, 38.4, 41.1, 42.1 ms for T = 1..5, so extra
verify rows are very cheap in MLX. At k = 2 (corpus, ctx 700) a stock round is about 48.7 ms and ours 55.4 ms. An earlier knockout
profile put our verify near 39 ms (close to stock's 3-row forward) and our draft half near 15 ms, although three standalone mkc 0.6B
steps cost about 10.4 ms. So the first suspect is the draft inside the fused kernel (unexplained); the second is the verify at T >= 4,
where our FMA GEMV becomes ALU-bound while stock's marginal row stays cheap. Plain mkc on these dense targets is also slower than
stock (8B 39-40 vs 35-36 ms).

**A correction.** An earlier version of this section reported 1.05x to 1.50x "faster than stock". Those compared against stock
*plain* decoding. The chat-task figures were also measured with a bug: `spec_accept` advanced the draft's position twice. Output stayed
lossless (the target verifies everything), so the identity gate passed; only acceptance dropped. `tests/test_mkc_spec.py` now also
requires that a draft equal to the target is accepted fully in every round.

**Verdict.** Fusing draft and verify into one kernel works and is correct, but it is not a speed win on dense Qwen3: removing
launch and host overhead buys less than what is lost in the draft and verify execution.

**Not done.** MoE / hybrid (GDN, Mamba) targets: needs expert-union-aware T-row MoE ops and per-step recurrent-state snapshots with
rollback; tensor-unit verify GEMV for T > 4; 2-row draft catch-up instead of the KV-fill step (about 5%); adaptive k; sampling
(temperature / top-p) acceptance; tuning plain mkc for dense 4096-hidden models.

## Harness and outer loop (2026-12-03): what of section 11 is built

Built (`mkc/harness/`): frozen cases and prompts; correctness gates; paired interleaved judge with early stopping; result
fingerprints (compiled program + inputs + judge), so only changed programs are re-measured; disturbance detection against stock's
own history; coordinate-descent tuner over the adapters' typed knobs, with an end-to-end confirmation before a profile is saved;
roofline; `onboard` (new model -> gate, tune, score, diagnose) and `improve` (tune the worst case, keep only what the scorecard
confirms, remember dead ends). The structural-edit step is an agent following `.claude/skills/mkc-optimization-loop`; the static
checkers, sandbox and rediscovery benchmark of section 11 are not built.

Generalization tests so far: Qwen2.5 and Llama 3.2 through the dense adapter (attention biases, rope frequency table, float16
mode), then TinyLlama (64-wide heads, unquantized embedding) through `onboard`. Each needed an adapter or op change, then the
tuner alone brought it from behind stock (0.83x, 0.92x) to ahead.

What did not work, or misled:
- Minimum-of-rounds verdicts flipped with session drift; replaced by the paired ratio with its interquartile range.
- Measurements taken while the laptop was in use inflated and deflated ratios (stock 15-25% slow on some cases, speedups up to
  1.13x that did not reproduce), with the GPU health check passing before and after.
- Accepting single tuning steps without an end-to-end confirmation saved a profile that gained nothing.
- Level scheduling does nothing on dense models (their programs are strictly serial).
- Ledger rows from older judge versions mix with newer ones; results quoted in the README are per-case latest, not one sweep.

