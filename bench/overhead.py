"""Dispatch / sync overhead: what a megakernel would remove.

- chain_builtin:   N dependent tiny elementwise ops (x = x + 1 on 256 floats), one eval.
- indep_builtin:   N independent tiny ops, one eval (MLX can skip barriers between them).
- chain_custom:    N dependent tiny mx.fast.metal_kernel launches (what our runtime will emit).
- graph_build:     Python-side cost of building the N-op graph, without eval.
- eval_sync:       one tiny op + mx.eval per step (commit + wait on GPU round trip).
- compiled_chain:  the same 64-op chain under mx.compile (MLX fuses elementwise ops)
                   vs uncompiled; a lower bound on what simple fusion already buys.

Wall-clock only: these numbers are max(CPU encode, GPU exec) per op. The Metal System
Trace step later separates CPU encode time from GPU-side gaps.
"""

import time

import mlx.core as mx

from .common import save, scale, timeit

N = 2000
TINY = 256

add_k = mx.fast.metal_kernel(
    name="tiny_add", input_names=["x"], output_names=["out"],
    source="uint i = thread_position_in_grid.x; out[i] = x[i] + 1.0f;",
)


def custom_add(x):
    return add_k(inputs=[x], grid=(TINY, 1, 1), threadgroup=(TINY, 1, 1),
                 output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


def main():
    x0 = mx.zeros((TINY,), dtype=mx.float32)
    mx.eval(x0)
    res = {}

    def chain(op):
        def fn():
            x = x0
            for _ in range(N):
                x = op(x)
            return x
        return fn

    res["chain_builtin"] = scale(timeit(chain(lambda x: x + 1), iters=10), N)
    res["chain_custom"] = scale(timeit(chain(custom_add), iters=10), N)
    res["indep_builtin"] = scale(timeit(lambda: [x0 + i for i in range(N)], iters=10), N)

    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        x = x0
        for _ in range(N):
            x = x + 1
        ts.append(time.perf_counter() - t0)
        mx.eval(x)
    ts.sort()
    res["graph_build_builtin"] = {"median": ts[len(ts) // 2] / N}
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        x = x0
        for _ in range(N):
            x = custom_add(x)
        ts.append(time.perf_counter() - t0)
        mx.eval(x)
    ts.sort()
    res["graph_build_custom"] = {"median": ts[len(ts) // 2] / N}

    S = 300

    def sync_steps():
        x = x0
        for _ in range(S):
            x = x + 1
            mx.eval(x)
        return x

    res["eval_sync"] = scale(timeit(sync_steps, warmup=1, iters=5), S)

    def chain64(x):
        for _ in range(64):
            x = x * 1.0001 + 1
        return x

    big = mx.zeros((1 << 20,), dtype=mx.float32)  # 4MB: big enough that GPU work is visible
    mx.eval(big)
    comp = mx.compile(chain64)
    res["chain64_uncompiled_4MB"] = timeit(lambda: chain64(big), iters=10)
    res["chain64_compiled_4MB"] = timeit(lambda: comp(big), iters=10)

    us = lambda k: res[k]["median"] * 1e6
    print("== dispatch / sync overhead (per op, wall clock) ==")
    for k in ("chain_builtin", "chain_custom", "indep_builtin", "graph_build_builtin", "graph_build_custom", "eval_sync"):
        print(f"{k:>22}: {us(k):7.2f} us")
    print(f"{'chain64 4MB uncompiled':>22}: {us('chain64_uncompiled_4MB'):7.1f} us total (128 kernels)")
    print(f"{'chain64 4MB compiled':>22}: {us('chain64_compiled_4MB'):7.1f} us total")
    save("overhead", {"N": N, "results": res})


if __name__ == "__main__":
    main()
