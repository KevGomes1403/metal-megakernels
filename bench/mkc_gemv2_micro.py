"""GEMV v1 vs v2 streaming microbench (many instances over distinct weights, > SLC) + exactness vs v1.
    uv run python -m bench.mkc_gemv2_micro [--k 2048 --n 8192]
"""
import argparse
import time

import mlx.core as mx
import numpy as np

from mkc import ops_q4 as Q
from mkc import ops_q4v2 as V
from mkc.core import Graph

from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=2048)
ap.add_argument("--n", type=int, default=8192)
ap.add_argument("--reps", type=int, default=15)
args = ap.parse_args()
K, N = args.k, args.n
bytes_one = N * K * 0.5 + 2 * N * K // 64 * 2
inst = max(8, int(400e6 // bytes_one))
mx.random.seed(0)
base = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
wq = [mx.quantize(base + 0.001 * i, group_size=64, bits=4) for i in range(4)]
ws = [tuple(mx.array(t) for t in wq[i % 4]) for i in range(inst)]
sbs = [V.pack_sb(a[1], a[2]) for a in ws]
mx.eval(ws, sbs)
x = mx.random.normal((K,)).astype(mx.bfloat16)
mx.eval(x)
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
check()
CFG = [("v1 gs32 rps1", lambda: Q.gemv_q4(K, gs=32, rps=1), 1), ("v1 gs16 rps2", lambda: Q.gemv_q4(K, gs=16, rps=2), 1)]
for act in (8, 12, 16, 20, 24, 32):
    for D, rps in ((1, 1), (1, 2), (1, 4), (2, 2)):
        CFG.append((f"v2 act{act} d{D} rps{rps}", (lambda D=D, act=act, rps=rps: V.gemv_v2(K, gs=32, depth=D, rps=rps, act=act)), 2))
progs = []
for name, mk, ver in CFG:
    g = Graph("m")
    xt = g.external("x", x, "io")
    outs = []
    for i in range(inst):
        y = g.tensor(f"y{i}", (N,), "bf16", "io")
        outs.append(y)
        if ver == 1:
            g.emit(mk(), w=g.external(f"w{i}", ws[i][0]), sc=g.external(f"s{i}", ws[i][1]), bi=g.external(f"b{i}", ws[i][2]), x=xt, y=y, n=N)
        else:
            g.emit(mk(), w=g.external(f"w{i}", ws[i][0]), sb=g.external(f"s{i}", sbs[i]), x=xt, y=y, n=N)
    p = g.compile()
    p.run(compile_only=True)
    progs.append((name, p, outs[0]))
best = {n: 1e9 for n, _, _ in progs}
for rep in range(args.reps):
    for n, p, _ in progs:
        t0 = time.perf_counter(); p.run(); best[n] = min(best[n], time.perf_counter() - t0)
ref = np.array(progs[0][1].tap(progs[0][2]).astype(mx.float32))
for n, p, o in progs:
    ok = np.array_equal(np.array(p.tap(o).astype(mx.float32)), ref)
    print(f"{n:<20} {bytes_one * inst / best[n] / 1e9:6.1f} GB/s  bit-exact vs v1: {ok}")
check()
