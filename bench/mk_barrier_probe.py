"""Megakernel feasibility: a grid-wide barrier inside one Metal kernel (via MLX).

G threadgroups run P phases. In each phase every threadgroup writes G words of data, then
all threadgroups meet at a barrier (monotonic atomic counter, thread 0 spins, bounded so a
non-resident grid cannot hang the GPU), then each threadgroup reads every other
threadgroup's words and checks them. Reports: correctness, timeouts, us per barrier, for
grids up to and past the co-resident limit, and for plain vs atomic reads of peer data.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_barrier_probe
"""

import time

import mlx.core as mx

SRC = """
    const uint tg = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    device atomic_uint* cnt = (device atomic_uint*)(sync);
    uint bad = 0, timeouts = 0;
    for (uint p = 0; p < P; p++) {
        // phase work: write my slots
        for (uint i = tid; i < W; i += TPG) data[(p & 1) * G * W + tg * W + i] = p * 1000003u + tg * 7919u + i;
        // grid barrier
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
            uint n = 0;
            while (atomic_load_explicit(cnt, memory_order_relaxed) < G * (p + 1) && n < LIMIT) n++;
            if (n >= LIMIT) timeouts++;
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        threadgroup_barrier(mem_flags::mem_device);
        // read peers' slots
        for (uint j = tid; j < G * W; j += TPG) {
            uint t2 = j / W, i = j % W;
#if ATOMIC_READ
            uint v = atomic_load_explicit((device atomic_uint*)(data + (p & 1) * G * W + j), memory_order_relaxed);
#else
            uint v = data[(p & 1) * G * W + j];
#endif
            if (v != p * 1000003u + t2 * 7919u + i) bad++;
        }
    }
    if (tid == 0) { stats[tg * 2] = timeouts; }
    // reduce bad over the threadgroup via atomics on stats
    atomic_fetch_add_explicit((device atomic_uint*)(stats + tg * 2 + 1), bad, memory_order_relaxed);
"""


def run(G, TPG, P, W=8, atomic_read=False, limit=1 << 12):
    k = mx.fast.metal_kernel(name=f"mk_barrier_{int(atomic_read)}", input_names=["dummy"],
                             output_names=["sync", "data", "stats"],
                             source=SRC.replace("ATOMIC_READ", str(int(atomic_read))), atomic_outputs=False)
    dummy = mx.zeros((1024,), mx.uint32)

    def call():
        return k(inputs=[dummy], template=[("G", G), ("TPG", TPG), ("P", P), ("W", W), ("LIMIT", limit)],
                 grid=(G * TPG, 1, 1), threadgroup=(TPG, 1, 1),
                 output_shapes=[(1024,), (2 * G * W,), (2 * G,)], output_dtypes=[mx.uint32] * 3, init_value=0)

    out = call()
    mx.eval(out)
    stats = out[2].reshape(G, 2)
    timeouts, bad = int(stats[:, 0].sum().item()), int(stats[:, 1].sum().item())
    ok = timeouts == 0 and bad == 0
    ts = []
    if ok:
        for _ in range(5):
            mx.synchronize()
            t = time.perf_counter()
            mx.eval(call())
            ts.append(time.perf_counter() - t)
    us = sorted(ts)[2] / P * 1e6 if ts else float("nan")
    return ok, timeouts, bad, us


def main():
    # WARNING: a grid that is not co-resident deadlocks, and the spinning GPU work outlives
    # the process (2026-11-30: GPU stuck at 100% after this probe). Keep G * TPG <= 10240.
    P = 1024
    for atomic_read in (False, True):
        for TPG in (256, 1024):
            for G in (10, 20, 40):
                if G * TPG > 10 * 1024:
                    continue
                ok, to, bad, us = run(G, TPG, P, atomic_read=atomic_read)
                print(f"read={'atomic' if atomic_read else 'plain ':6s} TPG={TPG:4d} G={G:4d}: "
                      f"{'OK ' if ok else 'BAD'} timeouts={to} bad_reads={bad}  {us:6.2f} us/barrier", flush=True)
                if to:
                    break


if __name__ == "__main__":
    main()
