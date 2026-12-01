"""Are a persistent grid's threadgroups spread evenly over the GPU cores?

G identical threadgroups each run a fixed ALU loop and count iterations until any one of them reaches
TARGET (a stop flag), with a hard iteration cap (no grid barrier, cannot hang). Threadgroups sharing a
core with more others run slower, so the per-threadgroup counts show the placement: even placement
gives equal counts; e.g. 3 + 1 per core gives two speed classes. A count of 0 = not co-resident.

    python tg_placement_probe.py [--G 20 --TPG 512]   (any Python with mlx)
"""

import argparse
import time

import mlx.core as mx
import numpy as np

SRC = """
    const uint tg = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    device atomic_uint* stop = (device atomic_uint*)(out + 1023);
    threadgroup uint flag[1];
    float a = float(tid) * 1e-3f, b = 1.0001f;
    uint it = 0;
    for (; it < CAP; it++) {
        for (int i = 0; i < 256; i++) a = fma(a, b, 1e-7f);     // ALU work
        if (tid == 0) flag[0] = atomic_load_explicit(stop, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (flag[0] != 0) break;
        if (tid == 0 && it + 1 == TARGET) atomic_store_explicit(stop, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { out[tg] = it; }
    if (a == 12345.0f) out[1022] = 1;
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=int, default=20)
    ap.add_argument("--TPG", type=int, default=512)
    ap.add_argument("--target", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cores", type=int, default=10, help="GPU cores (base M5: 10)")
    a = ap.parse_args()
    assert a.G * a.TPG <= 1024 * a.cores, "keep <= 1024 threads per core (co-residency)"
    k = mx.fast.metal_kernel(name="tg_place", input_names=["dummy"], output_names=["out"], source=SRC)
    for r in range(a.reps):
        mx.synchronize()
        t0 = time.perf_counter()
        out = k(inputs=[mx.zeros(1)], template=[("CAP", 4 * a.target), ("TARGET", a.target)],
                grid=(a.G * a.TPG, 1, 1), threadgroup=(a.TPG, 1, 1), output_shapes=[(1024,)], output_dtypes=[mx.uint32],
                init_value=0)[0]
        c = np.array(out)[: a.G].astype(float)
        dt = time.perf_counter() - t0
        rel = c / c.max()
        thr = c.sum() * a.TPG * 256 / dt / 1e9    # dependent FMAs per second (all threads), G per s
        print(f"G={a.G} TPG={a.TPG} run {r}: {dt * 1e3:.1f} ms, total {thr:.0f} G FMA/s; relative speed (sorted): "
              f"{np.round(np.sort(rel), 2).tolist()}", flush=True)


if __name__ == "__main__":
    main()
