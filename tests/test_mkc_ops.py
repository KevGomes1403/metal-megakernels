"""Op-level tests of the mkc q4 / attention ops against MLX. uv run python -m tests.test_mkc_ops"""
import math

import mlx.core as mx
import numpy as np

from bench.gpu_health import check
from mkc import ops_attn as A
from mkc import ops_q4 as Q
from mkc.core import Graph

mx.random.seed(0)


def rnd(*s, scale=1.0):
    return (mx.random.normal(s) * scale).astype(mx.bfloat16)


def cmp(name, got, ref):
    got, ref = np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32))
    d = np.abs(got - ref)
    ulp = np.maximum(np.abs(ref), 1e-3) * 2 ** -8
    print(f"{name:<28} exact {np.mean(d == 0):6.1%}  max|d| {d.max():.3g}  max d/ulp {np.max(d / ulp):.2f}  n={ref.size}")
    return np.mean(d == 0), np.max(d / ulp)


def qw(n, k):
    w = rnd(n, k, scale=0.05)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return wq, sc, bi


def test_gemv(K, N, norm, residual, gs=32, rps=1):
    g = Graph("t")
    wq, sc, bi = qw(N, K)
    x, nw = rnd(K), rnd(K, scale=0.3) + 1
    y0 = rnd(N)
    mx.eval(x, nw, y0)
    xt, nwt = g.external("x", x, "io"), g.external("nw", nw)
    yt = g.external("y", mx.array(y0), "io")
    ex = lambda n, a: g.external(n, a)
    op = Q.gemv_q4(K, norm, residual, rps=rps, gs=gs)
    kw = dict(w=ex("w", wq), sc=ex("sc", sc), bi=ex("bi", bi), x=xt, y=yt, n=N)
    if norm:
        kw.update(nw=nwt, eps=1e-6)
    g.emit(op, **kw)
    g.compile().run()
    xn = mx.fast.rms_norm(x, nw, 1e-6) if norm else x
    ref = mx.quantized_matmul(xn[None], wq, sc, bi, transpose=True, group_size=64, bits=4)[0]
    if residual:
        ref = (y0.astype(mx.float32) + ref.astype(mx.float32)).astype(mx.bfloat16)
    return cmp(f"gemv K={K} N={N} n={int(norm)} r={int(residual)} gs={gs} rps={rps}", yt.array, ref)


def test_glu(K, N):
    g = Graph("t")
    (wg, sg, bg), (wu, su, bu) = qw(N, K), qw(N, K)
    x, nw = rnd(K), rnd(K, scale=0.3) + 1
    mx.eval(x, nw)
    ex = g.external
    y = g.tensor("y", (N,), "bf16", "io")
    g.emit(Q.glu_q4(K), wg=ex("wg", wg), sg=ex("sg", sg), bg=ex("bg", bg), wu=ex("wu", wu), su=ex("su", su), bu=ex("bu", bu),
           x=ex("x", x, "io"), nw=ex("nw", nw), y=y, n=N, eps=1e-6)
    g.compile().run()
    xn = mx.fast.rms_norm(x, nw, 1e-6)[None]
    from mlx_lm.models.activations import swiglu
    gt = mx.quantized_matmul(xn, wg, sg, bg, transpose=True, group_size=64, bits=4)
    ut = mx.quantized_matmul(xn, wu, su, bu, transpose=True, group_size=64, bits=4)
    return cmp(f"glu K={K} N={N}", y.array, swiglu(gt, ut)[0])


def test_embed(D, V=2000):
    g = Graph("t")
    wq, sc, bi = qw(V, D)
    st = g.tensor("st", (8,), "i32", "state", init=mx.array([5, 777, 0, 0, 0, 0, 0, 0], mx.int32))
    y = g.tensor("y", (D,), "bf16", "io")
    g.emit(Q.embed_q4(D), w=g.external("w", wq), sc=g.external("sc", sc), bi=g.external("bi", bi), st=st, y=y)
    g.compile().run()
    ref = mx.dequantize(wq[777:778], sc[777:778], bi[777:778], group_size=64, bits=4)[0]
    return cmp(f"embed D={D}", y.array, ref)


def test_attn(pos, hq=16, hkv=8, cap=2048, theta=1e6, ch=32, kb=4):
    g = Graph("t")
    NSMAX = cap // ch + 1
    qb, kb_, vb = rnd(hq * 128), rnd(hkv * 128), rnd(hkv * 128)
    qn, kn = rnd(128, scale=0.3) + 1, rnd(128, scale=0.3) + 1
    kc0, vc0 = rnd(hkv, cap, 128), rnd(hkv, cap, 128)
    mx.eval(qb, kb_, vb, qn, kn, kc0, vc0)
    ex = g.external
    st = g.tensor("st", (8,), "i32", "state", init=mx.array([pos, 0, 0, 0, 0, 0, 0, 0], mx.int32))
    kc, vc = ex("kc", mx.array(kc0), "state"), ex("vc", mx.array(vc0), "state")
    qo = g.tensor("qo", (hq * 128,), "bf16")
    po, pm, pl = g.tensor("po", (hq, NSMAX, 128), "f32"), g.tensor("pm", (hq, NSMAX), "f32"), g.tensor("pl", (hq, NSMAX), "f32")
    out = g.tensor("out", (hq * 128,), "bf16", "io")
    g.emit(A.qkv_post(hq, hkv), qb=ex("qb", qb, "io"), kb=ex("kb", kb_, "io"), vb=ex("vb", vb, "io"), qn=ex("qn", qn), kn=ex("kn", kn),
           st=st, qo=qo, kc=kc, vc=vc, cap=cap, eps=1e-6, lbase=math.log2(theta))
    g.emit(A.attn_p1(hq, hkv, ch, kb), q=qo, kc=kc, vc=vc, st=st, po=po, pm=pm, pl=pl, cap=cap, NSMAX=NSMAX)
    g.emit(A.attn_p2(hq, ch), po=po, pm=pm, pl=pl, st=st, out=out, NSMAX=NSMAX)
    p = g.compile()
    p.run()
    q = mx.fast.rms_norm(qb.reshape(1, hq, 1, 128), qn, 1e-6)
    k = mx.fast.rms_norm(kb_.reshape(1, hkv, 1, 128), kn, 1e-6)
    q = mx.fast.rope(q, 128, traditional=False, base=theta, scale=1.0, offset=pos)
    k = mx.fast.rope(k, 128, traditional=False, base=theta, scale=1.0, offset=pos)
    kfull = mx.array(kc0)
    vfull = mx.array(vc0)
    kfull[:, pos] = k[0, :, 0]
    vfull[:, pos] = vb.reshape(hkv, 128)
    ref = mx.fast.scaled_dot_product_attention(q, kfull[None, :, :pos + 1], vfull[None, :, :pos + 1], scale=128 ** -0.5)
    r1 = cmp(f"qkv_post q pos={pos}", p.tap(qo), q.reshape(-1))
    r2 = cmp(f"kcache pos={pos}", kc.array[:, pos], k[0, :, 0])
    r3 = cmp(f"attention pos={pos}", out.array, ref.reshape(-1))


def main():
    check()
    for K, N in ((1024, 2048), (1024, 1024), (2048, 1024), (3072, 1024), (2048, 512), (512, 256)):
        for norm, res in ((False, False), (True, False), (False, True)):
            if K % 1024 and K != 512 and False:
                continue
            test_gemv(K, N, norm, res)
    for gs in (4, 8, 16):
        for rps in (1, 2):
            for K, N in ((1024, 1000), (3072, 1024), (512, 256)):
                test_gemv(K, N, True, False, gs, rps)
                test_gemv(K, N, False, True, gs, rps)
    test_glu(1024, 3072)
    test_embed(1024)
    for pos in (0, 5, 31, 32, 63, 64, 700, 2000):
        test_attn(pos)
    test_attn(333, ch=16, kb=2)
    test_attn(333, ch=64, kb=8)
    check()


main()
