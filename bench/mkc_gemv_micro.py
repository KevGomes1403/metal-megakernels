"""q4 GEMV streaming microbenchmark on the mkc runtime: many instances over distinct weights (> SLC), no barriers
between independent instances. GB/s of weight + scale/bias bytes.

    uv run python -m bench.mkc_gemv_micro [--k 1024 --n 2048]
"""
import argparse
import time

import mlx.core as mx

from mkc import ops_q4 as Q
from mkc.core import Graph

from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=1024)
ap.add_argument("--n", type=int, default=2048)
ap.add_argument("--inst", type=int, default=0)
args = ap.parse_args()
K, N = args.k, args.n
bytes_one = N * K * 0.5 + 2 * N * K // 64 * 2
inst = args.inst or max(8, int(300e6 // bytes_one))
mx.random.seed(0)
w = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
wq = [mx.quantize(w + 0.001 * i, group_size=64, bits=4) for i in range(4)]   # 4 distinct sets, replicated below
ws = []
for i in range(inst):
    a = wq[i % 4]
    ws.append(tuple(mx.array(t) + (0 if t.dtype != mx.uint32 else 0) for t in a))   # fresh buffers (copies)
mx.eval(ws)
x = (mx.random.normal((K,))).astype(mx.bfloat16)
nw = mx.ones((K,), mx.bfloat16)
mx.eval(x, nw)
mx.set_wired_limit(24 << 30)
check()
res = {}
for gs, rps, abl in [(32, 1, ""), (16, 2, ""), (32, 1, "nodec"), (32, 1, "wonly"), (16, 2, "wonly"), (8, 2, "wonly"), (32, 2, "wonly")]:
    g = Graph("m")
    xt, nwt = g.external("x", x, "io"), g.external("nw", nw)
    for i in range(inst):
        y = g.tensor(f"y{i}", (N,), "bf16", "io")
        g.emit(Q.gemv_q4(K, norm=False, rps=rps, gs=gs, ablate=abl), w=g.external(f"w{i}", ws[i][0]), sc=g.external(f"s{i}", ws[i][1]),
               bi=g.external(f"b{i}", ws[i][2]), x=xt, y=y, n=N)
    p = g.compile()
    p.run(compile_only=True)
    ts = []
    for _ in range(7):
        t0 = time.perf_counter(); p.run(); ts.append(time.perf_counter() - t0)
    res[(gs, rps, abl)] = (min(ts), p.stats()["barriers"])
for (gs, rps, abl), (t, nb) in res.items():
    print(f"K={K} N={N} gs={gs} rps={rps} {abl or 'full':6s}: {t / inst * 1e6:7.1f} us/instance, {bytes_one * inst / t / 1e9:6.1f} GB/s  (barriers {nb}, {inst} instances)")
check()
