"""Persistent-kernel feasibility: a software grid barrier on Metal.

Metal has no cooperative launch / grid sync. A megakernel must implement barriers
with device atomics + spinning, which only works if every threadgroup is resident at
once (no forward-progress guarantee otherwise). This test:
  - launches G threadgroups that hit ROUNDS grid barriers,
  - bounds every spin (SPIN_LIMIT) so a non-resident grid reports failure instead of
    hanging the GPU,
  - reports per-barrier cost = (t(ROUNDS) - t(1)) / (ROUNDS - 1), and the largest G
    that completes.
Ordering is relaxed atomics + threadgroup_barrier(mem_device) as the fence; this
measures cost and residency, not memory-model correctness of data handoff.
"""

import mlx.core as mx

from .common import save, timeit

SRC = """
    uint lid = thread_position_in_threadgroup.x;
    uint ntg = threadgroups_per_grid.x;
    threadgroup uint abort_flag;
    if (lid == 0) abort_flag = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < ROUNDS; ++r) {
        threadgroup_barrier(mem_flags::mem_device);
        if (lid == 0) {
            atomic_fetch_add_explicit(&sync[0], 1u, memory_order_relaxed);
            uint target = ntg * (r + 1);
            uint spins = 0;
            while (atomic_load_explicit(&sync[0], memory_order_relaxed) < target) {
                if (++spins > SPIN_LIMIT) {
                    atomic_fetch_add_explicit(&sync[1], 1u, memory_order_relaxed);
                    abort_flag = 1;
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (abort_flag) break;
    }
"""

kern = mx.fast.metal_kernel(name="grid_barrier", input_names=["dummy"], output_names=["sync"],
                            source=SRC, atomic_outputs=True)
SPIN_LIMIT = 1 << 20


def launch(G, tg, rounds, dummy):
    return kern(inputs=[dummy], template=[("ROUNDS", rounds), ("SPIN_LIMIT", SPIN_LIMIT)],
                grid=(G * tg, 1, 1), threadgroup=(tg, 1, 1),
                output_shapes=[(2,)], output_dtypes=[mx.uint32], init_value=0)[0]


def main():
    dummy = mx.zeros((1,), dtype=mx.uint32)
    mx.eval(dummy)
    ROUNDS = 1000
    rows = []
    print("== software grid barrier ==")
    print(f"{'tg':>5} {'G':>6} {'ok':>4} {'us/barrier':>11} {'us(1 round)':>11}")
    for tg in (256, 1024):
        for G in (1, 2, 5, 10, 20, 40, 80, 160, 320, 640):
            out = launch(G, tg, ROUNDS, dummy)
            mx.eval(out)
            count, aborts = out.tolist()
            ok = aborts == 0 and count == G * ROUNDS
            row = {"tg": tg, "G": G, "ok": ok, "count": count, "aborts": aborts}
            if ok:
                t1 = timeit(lambda: launch(G, tg, 1, dummy), warmup=2, iters=10)
                tn = timeit(lambda: launch(G, tg, ROUNDS, dummy), warmup=2, iters=10)
                row["us_per_barrier"] = (tn["median"] - t1["median"]) / (ROUNDS - 1) * 1e6
                row["us_one_round"] = t1["median"] * 1e6
                print(f"{tg:5d} {G:6d} {'yes':>4} {row['us_per_barrier']:11.2f} {row['us_one_round']:11.1f}")
            else:
                print(f"{tg:5d} {G:6d} {'NO':>4}   (count={count}, aborted threadgroups={aborts})")
            rows.append(row)
            if not ok:
                break  # larger grids won't be resident either
    save("persistent", {"rounds": ROUNDS, "spin_limit": SPIN_LIMIT, "rows": rows})


if __name__ == "__main__":
    main()
