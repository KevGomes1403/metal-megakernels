"""Effective weight bandwidth of the T-row q4 GEMV vs T (does the FMA path stay memory-bound?).

    uv run python -m bench.mkc_mt_micro [--K 4096 --N 12288 --copies 40] [--gs 16] [--act 32]
"""
import argparse
import time

import mlx.core as mx

from bench.gpu_health import check
from mkc import ops_mt as M
from mkc import ops_q4 as Q
from mkc.core import Graph

ap = argparse.ArgumentParser()
ap.add_argument("--K", type=int, default=4096)
ap.add_argument("--N", type=int, default=12288)
ap.add_argument("--copies", type=int, default=40)
ap.add_argument("--gs", type=int, default=16)
ap.add_argument("--act", type=int, default=32)
ap.add_argument("--rps", type=int, default=1)
ap.add_argument("--xf", action="store_true")
ap.add_argument("--dyn", action="store_true")
ap.add_argument("--xs", action="store_true")
ap.add_argument("--T", default="1,2,3,4,5,6,8")
ap.add_argument("--kind", default="plain")
a = ap.parse_args()
check()
mx.random.seed(0)
w0 = mx.quantize((mx.random.normal((a.N, a.K)) * 0.05).astype(mx.bfloat16), group_size=64, bits=4)
ws = []
for i in range(a.copies):   # distinct weight bytes per instance (defeats the caches)
    ws.append(tuple(mx.array(x) + 0 if x.dtype != mx.uint32 else mx.array(x) + mx.array(0, mx.uint32) for x in w0))
mx.eval(ws)
nbytes = sum(x.nbytes for x in ws[0]) * (a.copies // (2 if a.kind == 'glu' else 1) * (2 if a.kind == 'glu' else 1))
for T in (int(t) for t in a.T.split(",")):
    g = Graph("mt")
    xb = (mx.random.normal((T, a.K)) * 0.5).astype(mx.bfloat16)
    x = g.external("x", xb.astype(mx.float32) if a.xf else xb, "io")
    y = g.tensor("y", (T * a.N,), "bf16", "io")
    if a.xs:
        sums = g.tensor("xs", (T * a.K // 32,), "f32")
        g.emit(M.chunk_sums(a.K, T, a.xf), x=x, xs=sums)
    glu = a.kind == "glu"
    if glu:
        y = g.tensor("y", (T * a.N,), "f32" if a.xf else "bf16", "io")
    step = 2 if glu else 1
    for i in range(0, len(ws) - step + 1, step):
        kw = {}
        for si in range(step):
            t = [g.external(f"w{i + si}{n}", arr) for n, arr in zip("wsb", ws[i + si])]
            kw.update({f"w{si}": t[0], f"s{si}": t[1], f"b{si}": t[2]})
        op = M.gemv_mt(a.K, T, a.kind, a.gs, a.act, a.rps, a.xf, y32=glu and a.xf, dyn=a.dyn, xs=a.xs)
        if a.xs:
            kw["xs"] = sums
        g.emit(op, x=x, y=y, n=a.N, **kw)
    p = g.compile()
    p.run()
    best = 1e9
    for _ in range(8):
        t0 = time.perf_counter(); p.run(); best = min(best, time.perf_counter() - t0)
    print(f"T={T}: {best * 1e3:7.2f} ms  {nbytes / best / 1e9:6.1f} GB/s  ({best / (a.copies // (2 if a.kind == 'glu' else 1)) * 1e6:.1f} us per matrix, {p.stats()})")
check()
