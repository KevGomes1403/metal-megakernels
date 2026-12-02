"""MoE gate/up microbench on the mkc runtime: real shape (K=2048, 512 rows, 256 experts, top-8, random ids per instance), v1 vs v2
variants, interleaved min of reps.   uv run python -m bench.mkc_moe_micro
"""
import argparse
import time

import mlx.core as mx
import numpy as np

from mkc import ops_q35 as N
from mkc import ops_q4v2 as V
from mkc.core import Graph

from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--barriers", default="all")
ap.add_argument("--inst", type=int, default=24)
args = ap.parse_args()
E, NR, K = 256, 512, 2048
mx.random.seed(0)
tabs = []
for _ in range(2):
    w = (mx.random.normal((E * NR, K)) * 0.05).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    tabs.append((wq.reshape(E, NR, -1), sc.reshape(E, NR, -1), bi.reshape(E, NR, -1)))
    mx.eval(tabs[-1])
sbs = [V.pack_sb(t[1], t[2]) for t in tabs]
mx.eval(sbs)
x = mx.random.normal((K,)).astype(mx.bfloat16)
rng = np.random.default_rng(0)
idxs = [mx.array(rng.choice(E, 8, replace=False).astype(np.uint32)) for _ in range(args.inst)]
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
bytes_one = 8 * NR * 2 * (K // 2 + K // 64 * 4)
CFG = [("v1 gs16", lambda: N.moe_gu(K, NR, gs=16), 1), ("v1 gs32", lambda: N.moe_gu(K, NR, gs=32), 1)]
for gs in (32, 16):
    for act in (32, 16):
        for D in (0, 1):
            for rps in (1,):
                CFG.append((f"v2 gs{gs} act{act} d{D} rps{rps}", (lambda gs=gs, act=act, D=D, rps=rps: V.moe_gu(K, NR, gs=gs, depth=D, rps=rps, act=act)), 2))
progs = []
for name, mk, ver in CFG:
    g = Graph("m", barriers=args.barriers)
    xt = g.external("x", x)
    outs = []
    for i in range(args.inst):
        a = g.tensor(f"a{i}", (8 * NR,), "bf16", "io")
        outs.append(a)
        if ver == 1:
            g.emit(mk(), wg=g.external("wg", tabs[0][0]), sg=g.external("sg", tabs[0][1]), bg=g.external("bg", tabs[0][2]), wu=g.external("wu", tabs[1][0]),
                   su=g.external("su", tabs[1][1]), bu=g.external("bu", tabs[1][2]), x=xt, idx=g.external(f"i{i}", idxs[i]), act=a)
        else:
            g.emit(mk(), w0=g.external("wg", tabs[0][0]), s0=g.external("sg", sbs[0]), w1=g.external("wu", tabs[1][0]), s1=g.external("su", sbs[1]),
                   x=xt, idx=g.external(f"i{i}", idxs[i]), act=a)
    p = g.compile()
    p.run(compile_only=True)
    progs.append((name, p, outs))
best = {n: 1e9 for n, _, _ in progs}
for rep in range(args.reps):
    for n, p, _ in progs:
        t0 = time.perf_counter(); p.run(); best[n] = min(best[n], time.perf_counter() - t0)
ref = [np.array(progs[0][1].tap(o).astype(mx.float32)) for o in progs[0][2][:2]]
for n, p, outs in progs:
    ok = all(np.array_equal(np.array(p.tap(o).astype(mx.float32)), r) for o, r in zip(outs[:2], ref))
    print(f"{n:<28} {best[n] / args.inst * 1e6:7.1f} us/op  {bytes_one * args.inst / best[n] / 1e9:6.1f} GB/s  exact vs v1 gs16: {ok}")
check()
