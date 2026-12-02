"""ops_q4v2 (row-streaming generator) vs the v1 ops / MLX: gemv (norm, residual), glu, lm head partials, MoE gate/up/down.
    uv run python -m tests.test_mkc_v2
"""
import mlx.core as mx
import numpy as np

from mkc import ops_q4 as Q
from mkc import ops_q4v2 as V
from mkc import ops_q35 as N
from mkc.core import Graph

mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
mx.random.seed(1)


def qw(n, k, scale=0.05):
    w = (mx.random.normal((n, k)) * scale).astype(mx.bfloat16)
    q = mx.quantize(w, group_size=64, bits=4)
    return q


def run(g):
    p = g.compile()
    p.run()
    return p


def same(name, a, b):
    a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
    ok = np.array_equal(a, b)
    print(f"{'ok  ' if ok else 'FAIL'} {name}  max|d|={np.abs(a - b).max():.3g}")
    assert ok, name


for K, n in ((2048, 100), (4096, 33), (1024, 2048), (2048, 8192)):
    wq, sc, bi = qw(n, K)
    x = mx.random.normal((K,)).astype(mx.bfloat16)
    nw = (1 + 0.1 * mx.random.normal((K,))).astype(mx.bfloat16)
    y0 = mx.random.normal((n,)).astype(mx.bfloat16)
    sb = V.pack_sb(sc, bi)
    for norm in (False, True):
        for res in (False, True):
            outs = []
            for ver in (1, 2):
                g = Graph("t")
                xt, nwt = g.external("x", x), g.external("nw", nw)
                y = g.external("y", mx.array(y0), "io")
                kw = dict(x=xt, y=y, n=n)
                if norm:
                    kw.update(nw=nwt, eps=1e-6)
                if ver == 1:
                    g.emit(Q.gemv_q4(K, norm=norm, residual=res, gs=32, rps=1), w=g.external("w", wq), sc=g.external("sc", sc), bi=g.external("bi", bi), **kw)
                else:
                    for gs, dep, rps, act in ((32, 1, 1, 16), (32, 0, 2, 32), (32, 2, 4, 12)):
                        pass
                    g.emit(V.gemv(K, norm=norm, residual=res, gs=32, depth=1, rps=1, act=16), w0=g.external("w", wq), s0=g.external("s", sb), **kw)
                p = run(g)
                outs.append(p.tap(y))
            same(f"gemv K={K} n={n} norm={norm} res={res}", outs[1], outs[0])
    # variants of the work distribution must not change the numbers
    ref = None
    for gs, dep, rps, act in ((32, 0, 1, 32), (32, 1, 2, 16), (32, 2, 4, 12), (32, 1, 1, 8)):
        g = Graph("t")
        y = g.external("y", mx.zeros((n,), mx.bfloat16), "io")
        g.emit(V.gemv(K, gs=gs, depth=dep, rps=rps, act=act), w0=g.external("w", wq), s0=g.external("s", sb), x=g.external("x", x), y=y, n=n)
        o = run(g).tap(y)
        ref = o if ref is None else ref
        same(f"gemv K={K} n={n} dist gs{gs} d{dep} rps{rps} act{act}", o, ref)

# glu vs v1
K, n = 2048, 512
(wg, sg, bg), (wu, su, bu) = qw(n, K), qw(n, K)
x = mx.random.normal((K,)).astype(mx.bfloat16)
nw = (1 + 0.1 * mx.random.normal((K,))).astype(mx.bfloat16)
for norm in (False, True):
    res = []
    for ver in (1, 2):
        g = Graph("t")
        y = g.external("y", mx.zeros((n,), mx.bfloat16), "io")
        kw = dict(x=g.external("x", x), y=y, n=n)
        if norm:
            kw.update(nw=g.external("nw", nw), eps=1e-6)
        if ver == 1:
            g.emit(Q.glu_q4(K, norm=norm), wg=g.external("wg", wg), sg=g.external("sg", sg), bg=g.external("bg", bg), wu=g.external("wu", wu), su=g.external("su", su), bu=g.external("bu", bu), **kw)
        else:
            g.emit(V.glu(K, norm=norm), w0=g.external("wg", wg), s0=g.external("sg", V.pack_sb(sg, bg)), w1=g.external("wu", wu), s1=g.external("su", V.pack_sb(su, bu)), **kw)
        res.append(run(g).tap(y))
    same(f"glu norm={norm}", res[1], res[0])

# lm head: the argmax over partials must agree
K, n = 2048, 20000
wq, sc, bi = qw(n, K)
nw = (1 + 0.1 * mx.random.normal((K,))).astype(mx.bfloat16)
ref_best = None
for ver in (1, 2):
    g = Graph("t")
    nwk = 10 * 32 * (32 // 32) if ver == 1 else V.n_workers(10, 32, 16)
    part = g.external("part", mx.zeros((2 * 10 * 32,), mx.float32), "io")
    st = g.external("st", mx.zeros((8,), mx.int32), "state")
    out = g.external("out", mx.zeros((8,), mx.uint32), "state")
    kw = dict(x=g.external("x", x), nw=g.external("nw", nw), part=part, n=n, eps=1e-6)
    if ver == 1:
        g.emit(Q.lmhead_q4(K, rps=1, gs=32), w=g.external("w", wq), sc=g.external("sc", sc), bi=g.external("bi", bi), **kw)
    else:
        g.emit(V.lmhead(K), w0=g.external("w", wq), s0=g.external("s", V.pack_sb(sc, bi)), **kw)
    g.emit(Q.ARGMAX_ADVANCE, part=part, st=st, out=out, np_=nwk)
    p = run(g)
    tok = int(np.array(p.tap(out))[0])
    ref = int(mx.argmax(mx.fast.rms_norm(x, nw, 1e-6) @ mx.dequantize(wq, sc, bi, group_size=64, bits=4).T))
    print(f"lmhead v{ver}: token {tok} (mlx argmax {ref})")
    if ver == 2:
        assert tok == ref_best, (tok, ref_best)
    ref_best = tok

# MoE ops vs v1 (real expert shapes: gate/up K=2048 N=512, down K=512 N=2048)
E, topk = 16, 8
idx = mx.array([3, 7, 1, 15, 0, 9, 12, 5], mx.uint32)
K, NR = 2048, 512
(wg, sg, bg), (wu, su, bu) = [tuple(mx.stack(t) for t in zip(*[qw(NR, K) for _ in range(E)])) for _ in range(2)]
x = mx.random.normal((K,)).astype(mx.bfloat16)
res = []
for ver in (1, 2):
    g = Graph("t")
    a = g.external("act", mx.zeros((topk * NR,), mx.bfloat16), "io")
    kw = dict(x=g.external("x", x), idx=g.external("idx", idx), act=a)
    if ver == 1:
        g.emit(N.moe_gu(K, NR, gs=32), wg=g.external("wg", wg), sg=g.external("sg", sg), bg=g.external("bg", bg), wu=g.external("wu", wu), su=g.external("su", su), bu=g.external("bu", bu), **kw)
    else:
        g.emit(V.moe_gu(K, NR), w0=g.external("wg", wg), s0=g.external("sg", V.pack_sb(sg, bg)), w1=g.external("wu", wu), s1=g.external("su", V.pack_sb(su, bu)), **kw)
    res.append(run(g).tap(a))
same("moe_gu", res[1], res[0])
KD, ND = 512, 2048
wd, sd, bd = tuple(mx.stack(t) for t in zip(*[qw(ND, KD) for _ in range(E)]))
act = mx.random.normal((topk * KD,)).astype(mx.bfloat16)
res = []
for ver in (1, 2):
    g = Graph("t")
    ys = g.external("ys", mx.zeros((topk * ND,), mx.bfloat16), "io")
    kw = dict(act=g.external("act", act), idx=g.external("idx", idx), ys=ys)
    if ver == 1:
        g.emit(N.moe_down(KD, ND, gs=16), w=g.external("w", wd), sc=g.external("sc", sd), bi=g.external("bi", bd), **kw)
    else:
        g.emit(V.moe_down(KD, ND, gs=16), w0=g.external("w", wd), s0=g.external("s", V.pack_sb(sd, bd)), **kw)
    res.append(run(g).tap(ys))
same("moe_down", res[1], res[0])
print("all ok")
