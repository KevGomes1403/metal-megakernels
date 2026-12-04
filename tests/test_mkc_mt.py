"""T-row (verify) ops are bit-identical to running the single-token ops row by row.

    uv run python -m tests.test_mkc_mt
"""
import math

import mlx.core as mx
import numpy as np

from bench.gpu_health import check
from mkc import ops_attn as A
from mkc import ops_mt as M
from mkc import ops_q4 as Q
from mkc.core import Graph

mx.random.seed(1)


def rnd(*s, scale=1.0):
    return (mx.random.normal(s) * scale).astype(mx.bfloat16)


def qw(n, k):
    wq, sc, bi = mx.quantize(rnd(n, k, scale=0.05), group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def same(name, a, b):
    a, b = np.array(a.astype(mx.float32)).ravel(), np.array(b.astype(mx.float32)).ravel()
    ok = np.array_equal(a, b)
    print(f"{name:<44} {'IDENTICAL' if ok else f'DIFFER: {np.mean(a != b):.2%} of {a.size} elements, max|d| {np.abs(a - b).max():.3g}'}")
    return ok


def test_gemv(K, N, T, kind, gs=16, dyn=False, xs=False, xf=True):
    g = Graph("t")
    ex = g.external
    x, nw = rnd(T, K), rnd(K, scale=0.3) + 1
    y0 = rnd(T, N)
    mx.eval(x, nw, y0)
    xt = ex("x", x, "io")
    x32 = ex("x32", x.astype(mx.float32), "io")
    ws = [qw(N, K) for _ in range(2 if kind == "glu" else 1)]
    wt = [tuple(ex(f"w{i}{n}", a) for n, a in zip("wsb", w)) for i, w in enumerate(ws)]
    if kind == "lm":
        y1, y2 = g.tensor("p1", (T * 2 * 400,), "f32", "io"), None
    else:
        y1 = ex("y1", mx.array(y0).astype(mx.float32) if kind == "glu" else mx.array(y0), "io")
        y2 = ex("y2", mx.array(y0), "io")
    kw = {}
    for i, w in enumerate(wt):
        kw.update({f"w{i}": w[0], f"s{i}": w[1], f"b{i}": w[2]})
    if kind != "lm":
        xin = x32 if xf else xt
        if kind == "glu" and not xf:
            y1 = ex("y1b", mx.array(y0), "io")
        if xs:
            kw["xs"] = g.tensor("xs", (T * K // 32,), "f32")
            g.emit(M.chunk_sums(K, T, xf), x=xin, xs=kw["xs"])
        g.emit(M.gemv_mt(K, T, kind, gs, y32=kind == "glu" and xf, dyn=dyn, xs=xs, xf=xf), x=xin, y=y1, n=N, **kw)
        for t in range(T):
            xr, yr = xt.view(t * K, K), y2.view(t * N, N)
            if kind == "glu":
                g.emit(Q.glu_q4(K, rps=1, gs=gs, norm=False), wg=wt[0][0], sg=wt[0][1], bg=wt[0][2], wu=wt[1][0], su=wt[1][1], bu=wt[1][2], x=xr, y=yr, n=N)
            else:
                g.emit(Q.gemv_q4(K, False, kind == "residual", rps=1, gs=gs), w=wt[0][0], sc=wt[0][1], bi=wt[0][2], x=xr, y=yr, n=N)
        g.compile().run()
        return same(f"gemv_mt {kind} K={K} N={N} T={T} gs={gs}{' dyn' if dyn else ''}{' xs' if xs else ''}{'' if xf else ' bf16x'}", y1.array, y2.array)
    # lm head: partials of the T-row op equal the single-token op's partials, row by row (norm fused there, so pre-normalize x via rmsnorm_mt)
    nwk = 10 * Q.ACT * (32 // gs)
    xn = g.tensor("xn", (T * K,), "f32")
    pt = g.tensor("pt", (T * 2 * nwk,), "f32", "io")
    ps = [g.tensor(f"ps{t}", (2 * nwk,), "f32", "io") for t in range(T)]
    g.emit(M.rmsnorm_mt(K, T), x=xt, nw=ex("nw", nw), y=xn, eps=1e-6)
    g.emit(M.gemv_mt(K, T, "lm", gs, dyn=dyn), x=xn, part=pt, n=N, **kw)
    for t in range(T):
        g.emit(Q.lmhead_q4(K, rps=1, gs=gs), w=wt[0][0], sc=wt[0][1], bi=wt[0][2], x=xt.view(t * K, K), nw=ex("nw2", nw), part=ps[t], n=N, eps=1e-6)
    g.compile().run()
    def argmax(part):   # (value, lowest index among equal maxima) over the worker partials
        v, ix = part[0::2], part[1::2].view(np.uint32)
        top = v.max()
        return top, ix[v == top].min()

    a = [argmax(r) for r in np.array(pt.array).reshape(T, -1)]
    b = [argmax(np.array(p.array)) for p in ps]
    ok = a == b
    print(f"{'lm_mt K=%d N=%d T=%d gs=%d (row argmax)' % (K, N, T, gs):<44} {'IDENTICAL' if ok else 'DIFFER ' + str(list(zip(a, b)))}")
    return ok


def test_rmsnorm(K, T):
    g = Graph("t")
    x, nw = rnd(T, K), rnd(K, scale=0.3) + 1
    mx.eval(x, nw)
    y = g.tensor("y", (T * K,), "f32", "io")
    g.emit(M.rmsnorm_mt(K, T), x=g.external("x", x, "io"), nw=g.external("nw", nw), y=y, eps=1e-6)
    g.compile().run()
    return same(f"rmsnorm_mt K={K} T={T} vs mx.fast.rms_norm", y.array, mx.fast.rms_norm(x, nw, 1e-6))


def test_attn(pos0, T, hq=32, hkv=8, cap=1024, theta=1e6, ch=32, kb=4, nsl=0, qs=1, dh=128):
    g = Graph("t")
    ex = g.external
    NSMAX = cap // ch + 1
    qb, kb_, vb = rnd(T, hq * dh), rnd(T, hkv * dh), rnd(T, hkv * dh)
    qn, kn = rnd(dh, scale=0.3) + 1, rnd(dh, scale=0.3) + 1
    kc0, vc0 = rnd(hkv, cap, dh), rnd(hkv, cap, dh)
    mx.eval(qb, kb_, vb, qn, kn, kc0, vc0)
    qbt, kbt, vbt = ex("qb", qb, "io"), ex("kb", kb_, "io"), ex("vb", vb, "io")
    qnt, knt = ex("qn", qn), ex("kn", kn)
    kc1, vc1, kc2, vc2 = (ex(n, mx.array(a), "state") for n, a in (("kc1", kc0), ("vc1", vc0), ("kc2", kc0), ("vc2", vc0)))
    lb = math.log2(theta)
    st = g.tensor("st", (8,), "i32", "state", init=mx.array([pos0, 0, 0, 0, 0, 0, 0, 0], mx.int32))
    qo1 = g.tensor("qo1", (T * hq * dh,), "bf16")
    po1, pm1, pl1 = (g.tensor(n, (T * hq, NSMAX) + ((dh,) if n == "po1" else ()), "f32") for n in ("po1", "pm1", "pl1"))
    out1 = g.tensor("out1", (T * hq * dh,), "f32", "io")
    g.emit(M.qkv_post_mt(hq, hkv, T, dh=dh), qb=qbt, kb=kbt, vb=vbt, qn=qnt, kn=knt, st=st, qo=qo1, kc=kc1, vc=vc1, cap=cap, eps=1e-6, lbase=lb)
    g.emit(M.attn_p1_mt(hq, hkv, T, ch, kb, nsl, qs, dh), q=qo1, kc=kc1, vc=vc1, st=st, po=po1, pm=pm1, pl=pl1, cap=cap, NSMAX=NSMAX)
    g.emit(M.attn_p2_mt(hq, T, ch, nsl=nsl, dh=dh), po=po1, pm=pm1, pl=pl1, st=st, out=out1, NSMAX=NSMAX)
    out2 = g.tensor("out2", (T * hq * dh,), "bf16", "io")
    for t in range(T):
        st_t = g.tensor(f"st{t}", (8,), "i32", "state", init=mx.array([pos0 + t, 0, 0, 0, 0, 0, 0, 0], mx.int32))
        qo2 = g.tensor(f"qo2_{t}", (hq * dh,), "bf16")
        po2, pm2, pl2 = g.tensor(f"po2_{t}", (hq, NSMAX, dh), "f32"), g.tensor(f"pm2_{t}", (hq, NSMAX), "f32"), g.tensor(f"pl2_{t}", (hq, NSMAX), "f32")
        g.emit(A.qkv_post(hq, hkv, dh=dh), qb=qbt.view(t * hq * dh, hq * dh), kb=kbt.view(t * hkv * dh, hkv * dh), vb=vbt.view(t * hkv * dh, hkv * dh),
               qn=qnt, kn=knt, st=st_t, qo=qo2, kc=kc2, vc=vc2, cap=cap, eps=1e-6, lbase=lb)
        g.emit(A.attn_p1(hq, hkv, ch, kb, nsl, 1, dh), q=qo2, kc=kc2, vc=vc2, st=st_t, po=po2, pm=pm2, pl=pl2, cap=cap, NSMAX=NSMAX)
        g.emit(A.attn_p2(hq, ch, nsl, dh), po=po2, pm=pm2, pl=pl2, st=st_t, out=out2.view(t * hq * dh, hq * dh), NSMAX=NSMAX)
    g.compile().run()
    a = same(f"attention_mt pos0={pos0} T={T} (out)", out1.array, out2.array)
    b = same(f"attention_mt pos0={pos0} T={T} (k, v cache)", mx.concatenate([kc1.array.reshape(-1), vc1.array.reshape(-1)]), mx.concatenate([kc2.array.reshape(-1), vc2.array.reshape(-1)]))
    return a and b


def main():
    check()
    ok = True
    for T in (2, 4, 5):
        for kind in ("plain", "residual", "glu"):
            ok &= test_gemv(2560, 1536, T, kind)
        ok &= test_gemv(4096, 1024, T, "plain")
        ok &= test_gemv(1024, 4000, T, "lm")
        ok &= test_rmsnorm(2560, T)
        ok &= test_gemv(4096, 1160, T, "plain", gs=32, dyn=True)     # ticketed distribution, row count not divisible by the workers
        ok &= test_gemv(2560, 1537, T, "glu", dyn=True)
        ok &= test_gemv(1024, 4001, T, "lm", gs=32, dyn=True)
        for kind in ("plain", "residual", "glu"):
            ok &= test_gemv(4096, 1160, T, kind, gs=32, dyn=True, xs=True)  # precomputed input sums
            ok &= test_gemv(12288, 520, T, kind, gs=32, dyn=True, xs=True, xf=False)   # the verify default: bf16 inputs + sums
    for pos0, T in ((300, 5), (31, 4), (1000, 2), (0, 5)):
        ok &= test_attn(pos0, T)
    for pos0, T in ((126, 5), (254, 4), (900, 3), (5, 2)):   # position-dependent chunk length: rows on both sides of a doubling
        ok &= test_attn(pos0, T, ch=16, kb=4, nsl=8)
    for hq, hkv, qs in ((12, 2, 2), (12, 2, 3), (28, 4, 2), (28, 4, 7)):   # split query groups, also unevenly, against the unsplit single op
        ok &= test_attn(200, 3, hq=hq, hkv=hkv, ch=16, qs=qs)
    for pos0, T, nsl in ((300, 4, 0), (126, 3, 8)):                                      # 64-wide heads
        ok &= test_attn(pos0, T, hq=32, hkv=8, ch=16, nsl=nsl, dh=64)
    check()
    print("ALL IDENTICAL" if ok else "MISMATCH")


main()
