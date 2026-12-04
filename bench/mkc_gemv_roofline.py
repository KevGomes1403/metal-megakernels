"""GEMV roofline for a given matrix shape: stock mx.quantized_matmul vs mkc variants (static / dynamic row distribution), on
distinct weight copies (> SLC), chained through barriers exactly as a decode loop would run them. GB/s of weight + scale/bias bytes.

    uv run python -m bench.mkc_gemv_roofline --shapes 4096x12288,4096x4096 [--variants g16r2,g32r1,g16r2dy] [--T 1,3]

Shapes are NxK. T > 1 uses the verify ops (gemv_mt) and stock with a [T, K] input.
"""
import argparse
import re
import time

import mlx.core as mx

from mkc import ops_mt as M
from mkc import ops_q4 as Q
from mkc.core import Graph, OpDef

from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="4096x12288,4096x4096,1024x4096,12288x4096")
ap.add_argument("--variants", default="g16r2,g32r1,g32r1a16,g32r1dy,g32r1dya16,g16r1dya16,g16r2dya16,g32r2dya16")
ap.add_argument("--T", default="1")
ap.add_argument("--mb", type=int, default=600, help="weight bytes per run (MB)")
ap.add_argument("--reps", type=int, default=7)
a = ap.parse_args()
mx.set_wired_limit(24 << 30)
check()
mx.random.seed(0)
for shape in a.shapes.split(","):
    N, K = map(int, shape.split("x"))
    bytes_one = N * K // 2 + 2 * N * K // 64 * 2
    inst = max(6, int(a.mb * 1e6 // bytes_one))
    base = mx.quantize((mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16), group_size=64, bits=4)
    ws = [tuple(mx.array(t) + mx.array(0, t.dtype) for t in base) for _ in range(inst)]
    mx.eval(ws)
    for T in map(int, a.T.split(",")):
        xb = (mx.random.normal((T, K)) * 0.5).astype(mx.bfloat16)
        mx.eval(xb)

        def stock():
            outs = [mx.quantized_matmul(xb, *w, group_size=64, bits=4) for w in ws]
            mx.eval(outs)

        progs = {"stock": stock}
        for v in a.variants.split(","):
            m = re.fullmatch(r"g(\d+)r(\d+)(dy)?(?:a(\d+))?", v)
            gs, rps, dyn, act = int(m[1]), int(m[2]), bool(m[3]), int(m[4] or 32)
            if T > 1 and dyn:
                continue
            g = Graph("roof")
            x = g.external("x", xb.astype(mx.float32) if T > 1 else xb, "io")
            ctr = g.tensor("ctr", (4,), "u32", "state") if dyn else None
            st = g.tensor("st", (4,), "i32", "state") if dyn else None
            if dyn:
                g.emit(OpDef("zero_ctr", [("ctr", "u32", "w")], [], "if (tg == 0 && tid == 0) ctr[0] = 0;"), ctr=ctr)
            Q.ACT = act
            for i, w in enumerate(ws):
                t = [g.external(f"w{i}{n}", arr) for n, arr in zip("wsb", w)]
                y = g.tensor(f"y{i}", (T * N,), "bf16", "io")
                if T == 1:
                    extra = dict(ctr=ctr, st=st) if dyn else {}
                    if dyn:
                        g.emit(OpDef("zero_ctr", [("ctr", "u32", "w")], [], "if (tg == 0 && tid == 0) ctr[0] = 0;"), ctr=ctr)
                    g.emit(Q.gemv_q4(K, rps=rps, gs=gs, dyn=dyn), w=t[0], sc=t[1], bi=t[2], x=x, y=y, n=N, **extra)
                else:
                    g.emit(M.gemv_mt(K, T, "plain", gs, act, rps, True), w0=t[0], s0=t[1], b0=t[2], x=x, y=y, n=N)
            Q.ACT = 32
            p = g.compile()
            p.run(compile_only=True)
            progs[v] = p.run
        res = {n: [] for n in progs}
        for f in progs.values():
            f()
        for _ in range(a.reps):
            for n, f in progs.items():
                t0 = time.perf_counter(); f(); res[n].append(time.perf_counter() - t0)
        print(f"N={N:6d} K={K:6d} T={T}: " + "  ".join(f"{n} {bytes_one * inst / min(v) / 1e9:6.1f}" for n, v in res.items()) + "  GB/s", flush=True)
check()
