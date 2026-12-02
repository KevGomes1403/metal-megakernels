---
name: apple-megakernel-authoring
description: How to design and write a persistent Metal megakernel (one dispatch that runs a whole model step or decode loop) on Apple silicon GPUs - grid sizing and co-residency, the grid barrier, the instruction-stream interpreter, pointer tables and residency, barrier elision, work distribution, op-writing rules that keep ops fast inside one shared kernel, GPU-resident loops and state, correctness gates, and how not to wedge the GPU. Use this whenever writing or extending a megakernel, persistent kernel, GPU interpreter, fused-model kernel, or megakernel compiler/framework for Metal / MLX (mx.fast.metal_kernel), or when adding a new op to one, even if the user only says "fuse the whole forward into one kernel" or "add attention to the megakernel".
---

# Writing persistent Metal megakernels on Apple silicon

A megakernel is one dispatch whose threadgroups never exit: they walk a program of
instructions, cooperate on each op, and meet at grid barriers between dependent ops. It
replaces kernel-launch boundaries (~2.5 us each for a dependent tiny kernel on M5) with spin
barriers (~1 us), and it lets loops, sampling and speculative-decode control run on the GPU
with no CPU round trip.

Be clear about where the win is. For batch-1 decode the bytes dominate: on Inkling, removing
~550 launch boundaries was worth ~1.4 ms against a 44 ms bandwidth floor. Most of the later
speedup came from making each op stream at bandwidth *inside* the shared kernel, and that is
where megakernels lose to separate kernels unless the ops are written for it (see
"Writing ops" below). The persistent design pays most for: many tiny dependent ops, GPU-side
control flow (draft -> verify -> accept loops), and multi-token rounds.

Optimization method (profiling, ablations, measured numbers) lives in the companion skill
`apple-megakernel-optimization`. Read it before tuning anything.

The reference implementation is in this repo: `kernels/megakernel/mk.py` (barrier, interpreter,
pointer table, launcher), `kernels/megakernel/model.py` (ops + program builder),
`kernels/megakernel/spec.py` (fused speculative decoding), and the explainer
`docs/inkling_megakernel.html`.

## 1. The grid: one 1024-thread threadgroup per GPU core

- **All threadgroups must be co-resident.** A grid barrier waits for every threadgroup; if one
  was never scheduled because the others fill the cores, the grid deadlocks. Keep total
  threads <= 1024 x cores (M5: 10 cores, `G * TPG <= 10240`). 2048/core can be resident but
  is slower, and beyond that it hangs. Do not raise this limit without explicit user approval
  and an abort path that has been proven to fire.
- **Use exactly one threadgroup per core, TPG = 1024 (G = core count).** With two or more
  threadgroups per core, the M5 issues almost entirely from one of them (measured relative
  speeds 1.0 / 0.12 with 2 per core; 1.0 / 0.89 / 0.16 / 0.04 with 4). Short-lived kernels
  never notice because the hardware rebalances; a persistent grid never rebalances, so half
  its simdgroups barely help hide latency. Switching 20x512 -> 10x1024 cut a round by 9%.
  Verify on new hardware with `scripts/tg_placement_probe.py` from the optimization skill.
- Consequence: you get 32 simdgroups per core, period. Separate MLX kernels with small
  threadgroups can keep more resident. Ops must hide latency with instruction-level
  parallelism, not occupancy.
- Get the core count from the device (`sysctl`/Metal) rather than hard-coding 10 when
  building a framework; sizes that divide work (rows per simdgroup, heads per threadgroup)
  should be derived from G and TPG.

## 2. The grid barrier

Metal has no grid-wide barrier. Build it from one monotonically increasing device atomic:

```metal
threadgroup_barrier(mem_flags::mem_device);              // all threads' writes done
if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);  // publish
    atomic_fetch_add_explicit(bar, 1u, memory_order_relaxed);                               // arrive
    uint n = 0, ok = 1;
    while (atomic_load_explicit(bar, memory_order_relaxed) < target) {                     // target = epoch * G
        if ((++n & 255u) == 0 && atomic_load_explicit(abort_flag, memory_order_relaxed)) { ok = 0; break; }
        if (n >= BAR_LIMIT) { atomic_store_explicit(abort_flag, 1u, memory_order_relaxed); ok = 0; break; }
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);  // acquire
    tg_ok[0] = ok;
}
threadgroup_barrier(mem_flags::mem_device);              // release the rest of the threadgroup
return tg_ok[0] != 0;                                     // false: every thread exits the kernel
```

Why each piece exists:
- **Never reset the counter.** Target `epoch * G`. A reset races a fast threadgroup
  re-arriving against a slow one still reading. Passing barrier e implies all G arrived at e
  (nobody can arrive for e+1 before passing e). 32-bit wrap happens after ~4e9 arrivals;
  zero the sync buffer per launch.
- **Visibility comes from the fence chain, not the atomic.** Writer -> threadgroup barrier ->
  representative fence -> increment; observer sees count -> fence -> threadgroup barrier.
  Drop either fence and you get rare stale reads that look like numerical noise.
- **The abort word is mandatory.** A deadlocked persistent kernel keeps running after the
  host process dies. On M5 it pinned the GPU at 100% utilization and made every later job
  ~30x slower until it finished or the machine rebooted. Bounded spins alone are not enough
  (limit x hundreds of barriers = hours). One timeout sets a shared abort word; everyone
  polls it while spinning and exits. Return the sync words so the host can assert
  `abort == 0` after every launch, and write a test that forces the abort path.
- Cost: ~1 us per barrier at 1024 threads/core; 855 barriers per round measured 1.0 ms total.
  Barrier count is rarely your bottleneck; per-op ramp/tail around each barrier (~5-20 us on
  short memory-bound ops) can be.

## 3. The interpreter

Each thread holds its own `pc` and runs the same program:

```metal
for (uint pc = 0; pc < NINS; pc++) {
    const device uint* in = prog + pc * IW;       // fixed-width instruction, e.g. 32 x uint32
    const uint op = in[0], n = in[1], k = in[2], flags = in[3];
    const device uint* p = in + 4;                // op-specific words
    if (op == 0) break;
    switch (op) { case 15: /* loop */ break; case 16: ...; default: break; }   // unknown op = no-op
    if (!(flags & NOBAR) && !grid_sync(bar, (++epoch) * G, tid, abort_flag, tg_ok)) return;
}
```

Design rules that paid off:
- **Fixed-width instructions with an op id, shape words, a flags word and payload words.**
  Flags: bit "no barrier after this", a threadgroup rotation field (so single-threadgroup ops
  can land on different cores). Unknown opcodes must be no-ops: knockout profiling depends on
  rewriting an op id to an unused value while keeping its barrier.
- **Ops are generated device functions + switch cases** collected per program (a
  `key -> id` table; source deduplicated by key). Each program (decode, verify, spec round)
  compiles to its own kernel, because one kernel gets one register allocation: instantiating
  wide variants (e.g. 8-row templates) in a 1-row program slows every op of that program.
- **All control flow that reaches a barrier must be uniform across the grid.** An op may
  branch on data (e.g. "short context: att path A returns early, path B does the work"), but
  every threadgroup must execute the same sequence of barriers. Data-dependent branching
  decided from memory is fine only if the word was written before the previous barrier.
- **Loops on the GPU:** a loop instruction jumps back while `++loop_i < count`, with an
  optional early exit read from a state word (e.g. tokens emitted >= limit). Every
  threadgroup evaluates it itself; they agree because the word was written before a barrier.
  The host patches the count/limit words per launch; `count = 0` (program ends at its first
  instruction) is a cheap compile-only launch.

## 4. Pointer table and residency

One kernel cannot bind hundreds of buffers (Metal argument limit ~31 buffers). Bind only
`prog`, a `uint64` address table and a sync buffer; every op reaches arrays as
`(device T*)(ptrs[p[i]])`.
- Get addresses with a one-thread helper kernel: `a[0] = (ulong)(&x[0]);`.
- **Evaluate every array before taking its address, and keep Python references** for the
  life of the program (the framework no longer sees these reads/writes, so it can neither keep
  the arrays alive nor order other work against them).
- **Make them resident:** `mx.set_wired_limit()` large enough for all referenced arrays.
- State the megakernel mutates (KV caches, conv/recurrent state, counters) is copied out of the
  framework's caches once and then owned by the kernel. Preallocate everything: nothing can be
  reallocated while the kernel runs, so `max_new`/capacity is fixed at construction.
- When host code writes state words in place (e.g. `np.array(buf, copy=False)[0] = pos`),
  remember the table holds that buffer's address: never replace the array object.

## 5. Where barriers are needed

Put a barrier between A and B if a threadgroup in B may touch data a *different* threadgroup
in A writes, and at least one access is a write. Legal elisions (each must be argued, because
a wrong one is a silent race that may only show under different timing):
- disjoint outputs, shared inputs (e.g. q/k/v projections into different rows);
- mutually exclusive paths (only one of two attention ops does work at a given position);
- dependencies that stay inside one threadgroup (use `threadgroup_barrier` within the op;
  virtual-threadgroup loops need one between iterations that reuse threadgroup memory).
Independent-op overlap via elided barriers rarely beat just making each op fast; try it last.

## 6. Distributing work over a fixed grid

| Pattern | Index math | Good for |
|---|---|---|
| grid-wide simdgroup stride | `for (it = gsg; it < items; it += nsg)`, `gsg = tg * (TPG/32) + sgi` | expert blocks, LM head, small GEMVs |
| half the simdgroups | only `sgi < TPG/64`, `gsg' = tg * (TPG/64) + sgi` | dense bf16 GEMV streaming (measured best) |
| virtual threadgroups | `for (v = tg; v < nv; v += G)` runs an nv-threadgroup kernel body | row ops, per-head attention |
| thread stride | `for (c = tg * TPG + tid; c < total; c += G * TPG)` | elementwise / combine |
| one simdgroup | `if (tg == 0 && sgi == 0)` with simd shuffles / prefix sums | planning, dedup, accept logic |

Avoid `if (tg == 0 && tid == 0)` serial code: a single thread with large local arrays ran the
MoE expert dedup at ~20 us per layer; one simdgroup (one slot per lane, `simd_shuffle` to
compare, `simd_prefix_exclusive_sum` to number uniques) did it in < 1 us with identical output.

## 7. Writing ops for a shared kernel

These rules come from measurements where the *same* op was 12-25% slower in the megakernel
than standalone. Each was confirmed with an A/B on identical instructions.

1. **Specialize at compile time; keep runtime words out of inner loops.** Every op reads its
   configuration from instruction words. A dtype flag or stride used inside the k-loop cost
   ~12% bandwidth on a big GEMV (125 vs 111 us). Make dtypes, K, rows-per-step template
   parameters; emit separate op ids per specialization; compute offsets once outside loops.
   Assert in the program builder that each call site matches its specialization.
2. **No data-dependent exits inside a token/row loop.** `for (j < MAXC) { if (j >= cnt) break;
   load x[j]; FMAs }` forces loads and FMA chains to run one token at a time. Dispatch once on
   the (simdgroup-uniform) count to branch-free bodies templated on C (a `switch` macro over
   C = 1..MAXC). 4-token MoE up-projection: 27.7 -> 22.7 ms, identical math.
3. **No heavy work on lane 0.** `if (lane == 0) { tanh; exp; ... }` serializes the epilogue
   while 31 lanes idle. `simd_sum` broadcasts, so assign result i to lane i
   (`if (lane == i) capture`) and run the epilogue on all lanes at once.
4. **Registers are a kernel-wide budget.** One allocation covers every op in the program. A
   register-hungry change in op A (deeper prefetch, cross-item prefetch, 8 rows per step,
   holding 32 decoded half2 values) slowed op B that was not touched (+1.4 ms). After any
   change, re-time the *other* heavy ops, not only the one you edited.
5. **Decode quantized weights once per load, not once per token.** Reuse decoded values across
   all tokens; keep the per-token expression order identical if bit-exactness matters.
6. **Software-pipeline loads one step ahead** when an op is ALU-heavy: issue step k+1's weight
   words before step k's arithmetic. Only one step: deeper costs registers (rule 4).
7. **Dense streaming shape:** one row per simdgroup step on half the simdgroups streamed best
   (LM head 116 -> 135 GB/s). Multi-row steps on all simdgroups were consistently worse.
8. **Precise transcendentals where you replace framework ops.** `mx.fast.metal_kernel`
   compiles with fast math; MLX's own elementwise ops are precise. Use
   `metal::precise::{tanh,exp,log,rsqrt}` and keep the reference's bf16 rounding points
   (`float(bfloat16_t(x))`) to match it.
9. **Use bit tricks over per-lane table lookups for FP4/FP8 decode.** A divergent per-lane
   constant-table lookup serializes. NVFP4: nibble -> fp16 bits `(sign << 12) | (mag << 9)` is
   value / 2^14, two nibbles per integer op; MXFP8: byte -> fp16 bits `(sign << 8) | (mag << 7)`
   is value / 2^8. Scale back by a power of two (exact).

## 8. Correctness gates (build these before optimizing)

- **Per-stage diff against a reference**, not only final tokens: dump each layer visit's
  hidden state from both paths and report max/median relative difference and the worst
  (visit, row). A wrong barrier or race shows up as one visit drifting.
- **Greedy token agreement over N tokens** for decode, and for speculative decoding: drafts
  equal, accepted counts, emitted tokens identical to the reference loop.
- **Bit-identity check for optimizations that claim to preserve math:** the stage-diff numbers
  must be identical before/after, not just "close".
- Snapshot/restore caches for reference comparisons rather than relying on rollback logic.
- Run every gate after every kernel change, including "obviously safe" refactors.
- Gates do not catch writes into memory nobody reads. A drafter LM head wrote K rows of
  argmax partials into a one-row scratch buffer; outputs were correct, so it went unnoticed
  until the buffer was resized for another reason. When an op's grid mapping changes
  (simdgroup count, rows per step), recompute every scratch buffer's size from the writer's
  index math, and size scratch generously.

## 9. Framework-specific traps (MLX `mx.fast.metal_kernel`)

- The kernel cache is keyed by name: put every specialization parameter (G, TPG, program
  name, op count) in the name, or a stale compile is reused silently.
- Template parameters and placeholders substituted into source must be substituted in every
  code path that builds that source (benches, capture scripts, standalone harnesses).
- `init_value=0` zeroes outputs per launch: use it for the sync buffer.
- MLX may run independent kernels concurrently: when benchmarking a chain of separate kernels
  for comparison, make each input depend on the previous output.
- Metal source errors report line numbers in MLX's concatenated `utils.h`; print the
  generated source to a file to map them back.

## 10. Safety checklist before running anything new

- `G * TPG <= 1024 * cores`, abort path present, host asserts the abort word after launch.
- Before benchmarking: idle GPU utilization near 0
  (`ioreg -r -d 1 -w 0 -c IOAccelerator | grep "Device Utilization"`) and a copy-bandwidth
  sanity check (the optimization skill ships `scripts/gpu_health.py`). A degraded number
  means an orphaned kernel is still running.
- Never run two heavy GPU jobs at once; results and the GPU both suffer.
