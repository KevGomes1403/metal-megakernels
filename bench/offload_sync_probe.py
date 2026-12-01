"""Can the GPU wait for the CPU mid-command-buffer? (expert offload without per-layer syncs)

1. sync cost: a chain of 48 small dependent kernels, evaluated once vs with a CPU round
   trip (mx.eval + read a value) after each one.
2. GPU->CPU->GPU handshake inside one command buffer, through unified memory:
   kernel A atomically stores a request word and then spins on a flag; the CPU (main
   thread, after mx.async_eval) polls the request word through a NumPy view of the same
   buffer and sets the flag. Does each side see the other's writes, and how fast?

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.offload_sync_probe
"""

import time

import mlx.core as mx
import numpy as np

_STEP = """
    uint i = thread_position_in_grid.x;
    y[i] = x[i] * 1.0001f + 1.0f;
"""

_HS = """
    // one thread: post request, spin on flag (bounded), report spins
    device atomic_uint* rq = (device atomic_uint*)(req);
    device atomic_uint* fl = (device atomic_uint*)(flag);
    atomic_store_explicit(rq, TAG, memory_order_relaxed);
    uint n = 0;
    while (atomic_load_explicit(fl, memory_order_relaxed) != TAG && n < LIMIT) n++;
    out[0] = n;
    out[1] = atomic_load_explicit(fl, memory_order_relaxed);
"""


def sync_cost():
    k = mx.fast.metal_kernel(name="probe_step", input_names=["x"], output_names=["y"], source=_STEP)
    x0 = mx.zeros((4096,), mx.float32)

    def step(x):
        return k(inputs=[x], grid=(4096, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

    res = {}
    for name, sync in (("one_eval", False), ("eval_each", True), ("item_each", "item")):
        ts = []
        for _ in range(20):
            x = x0
            t = time.perf_counter()
            for _ in range(48):
                x = step(x)
                if sync == "item":
                    x[0].item()
                elif sync:
                    mx.eval(x)
            mx.eval(x)
            ts.append(time.perf_counter() - t)
        res[name] = sorted(ts)[len(ts) // 2] * 1e6
    print(f"48 dependent tiny kernels: one eval {res['one_eval']:.0f} us, eval each {res['eval_each']:.0f} us, "
          f".item() each {res['item_each']:.0f} us -> {(res['item_each'] - res['one_eval']) / 48:.1f} us per round trip")
    return res


def handshake(limit=1 << 24, trials=20):
    k = mx.fast.metal_kernel(name="probe_hs", input_names=["req", "flag"], output_names=["out"], source=_HS)
    req = mx.zeros((4096,), mx.uint32)
    flag = mx.zeros((4096,), mx.uint32)
    mx.eval(req, flag)
    rq, fl = np.array(req, copy=False), np.array(flag, copy=False)
    print("numpy views share memory:", rq.__array_interface__["data"][0] != 0)
    seen, lat, spins = 0, [], []
    for t in range(1, trials + 1):
        out = k(inputs=[req, flag], template=[("TAG", t), ("LIMIT", limit)], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                output_shapes=[(2,)], output_dtypes=[mx.uint32])[0]
        mx.async_eval(out)
        t0 = time.perf_counter()
        ok = False
        while time.perf_counter() - t0 < 2.0:
            if rq[0] == t:
                ok = True
                break
        t1 = time.perf_counter()
        fl[0] = t
        mx.eval(out)
        t2 = time.perf_counter()
        o = np.array(out)
        seen += ok
        lat.append(((t1 - t0) * 1e6, (t2 - t1) * 1e6))
        spins.append(int(o[0]))
        if t <= 3 or not ok or o[1] != t:
            print(f"trial {t}: cpu saw request={ok} after {(t1 - t0) * 1e6:.0f} us; gpu spins={o[0]} "
                  f"(limit {limit}) flag seen={o[1] == t}; flag->done {(t2 - t1) * 1e6:.0f} us")
    lat = np.array(lat)
    print(f"handshake: cpu saw request {seen}/{trials}; median wait for request {np.median(lat[:, 0]):.0f} us, "
          f"flag->kernel done {np.median(lat[:, 1]):.0f} us; gpu spins median {int(np.median(spins))}, "
          f"timeouts {sum(s >= limit for s in spins)}")


if __name__ == "__main__":
    pass
    handshake()
