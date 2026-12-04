"""The top-k expert block (mkc/ops_moe.py), on small random quantized weights:
  - one row matches stock mlx_lm's Qwen3MoeSparseMoeBlock (same experts, values within bf16 rounding of the sums);
  - a T-row program is bit-identical to T one-row programs, including rows that share experts (and rows that share all of them).

    uv run python -m tests.test_mkc_moe
"""
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock

from bench.gpu_health import check
from mkc import ops_moe as E
from mkc import ops_q4 as Q
from mkc.core import Graph

D, N, EPS = 512, 256, 1e-6
mx.random.seed(3)


def block(experts):
    b = Qwen3MoeSparseMoeBlock(SimpleNamespace(hidden_size=D, moe_intermediate_size=N, num_experts=experts, num_experts_per_tok=8, norm_topk_prob=True))
    sw = b.switch_mlp
    for lin in (sw.gate_proj, sw.up_proj, sw.down_proj):
        lin.weight = mx.random.normal(lin.weight.shape) * 0.04
    b.gate.weight = mx.random.normal(b.gate.weight.shape) * 0.05
    b.set_dtype(mx.bfloat16)
    nn.quantize(b, group_size=64, bits=4)
    mx.eval(b.parameters())
    return b


def run(b, x, nw, h0, T, dyn, loops=1):
    """The mkc block over rows x [T, D] with residual h0 [T, D]. Returns (h, idx, plan)."""
    sw, experts = b.switch_mlp, b.gate.weight.shape[0]
    g = Graph("moe")
    ex = g.external
    W = lambda n, lin: [ex(f"{n}{i}", a) for i, a in zip("wsb", (lin.weight, lin.scales, lin.biases))]
    r, eg, eu, ed = W("r", b.gate), W("eg", sw.gate_proj), W("eu", sw.up_proj), W("ed", sw.down_proj)
    nwt = ex("nw", nw)
    h = ex("h", mx.array(h0), "io")
    xt = h if loops > 1 else ex("x", x, "io")   # looping: each iteration routes on the previous one's output
    xn, lg = g.tensor("xn", (T * D,), "bf16"), g.tensor("lg", (T * experts,), "bf16")
    idx = g.tensor("idx", (T * 8,), "u32", "io")
    wts, plan = g.tensor("wts", (T * 8,), "f32"), g.tensor("plan", (E.plan_words(T),), "u32", "io")
    act, ys = g.tensor("act", (T * 8, N), "bf16"), g.tensor("ys", (T * 8, D), "bf16")
    st = g.tensor("st", (8,), "i32", "state")
    dk = dict(st=st) if dyn else {}
    for t in range(T):
        g.emit(Q.gemv_q4(D, norm=True, emit_x=True, gs=16, dyn=dyn), w=r[0], sc=r[1], bi=r[2], x=xt.view(t * D, D), nw=nwt,
               y=lg.view(t * experts, experts), xo=xn.view(t * D, D), n=experts, eps=EPS, **dk)
    g.emit(E.moe_route(experts, T), lg=lg, idx=idx, wts=wts)
    c = (g.ticket(), g.ticket()) if dyn else ()
    g.emit(E.moe_plan(T, dyn), idx=idx, plan=plan, **dict(zip(("c1", "c2"), c)))
    g.emit(E.moe_gu(D, N, T, 16, 16, dyn), wg=eg[0], sg=eg[1], bg=eg[2], wu=eu[0], su=eu[1], bu=eu[2], x=xn, plan=plan, out=act, **({"ctr": c[0]} if dyn else {}))
    g.emit(E.moe_down(N, D, T, 8, 16, dyn), w=ed[0], sc=ed[1], bi=ed[2], x=act, plan=plan, out=ys, **({"ctr": c[1]} if dyn else {}))
    g.emit(E.moe_add(D, T), ys=ys, wts=wts, h=h)
    if loops > 1:   # h feeds back through the residual, so routing and the number of distinct experts differ between iterations
        g.loop(1)
    p = g.compile()
    p.run(iters=loops)
    return np.array(h.array.astype(mx.float32)).reshape(T, D), np.array(idx.array).reshape(T, 8), np.array(plan.array)


def main():
    check()
    ok = True
    for experts, dyn in ((128, True), (128, False), (32, True)):     # 32 experts: 5 rows must share heavily
        b = block(experts)
        nw = (mx.random.normal((D,)) * 0.2 + 1).astype(mx.bfloat16)
        for T, same_rows in ((1, False), (3, False), (5, False), (4, True)):
            x = mx.random.normal((T, D)).astype(mx.bfloat16)
            if same_rows:
                x = mx.tile(x[:1], (T, 1))
            h0 = mx.random.normal((T, D)).astype(mx.bfloat16)
            mx.eval(x, h0, nw)
            h, idx, plan = run(b, x.reshape(-1), nw, h0.reshape(-1), T, dyn)
            U = int(plan[0])
            plan_ok = U == len(np.unique(idx)) and sorted(plan[1: 1 + U].tolist()) == np.unique(idx).tolist()
            xn = mx.fast.rms_norm(x, nw, EPS)
            ref = np.array((h0 + b(xn[None])[0]).astype(mx.float32))
            gates = mx.softmax(b.gate(xn).astype(mx.bfloat16), axis=-1, precise=True)
            ridx = np.array(mx.argpartition(gates, kth=-8, axis=-1)[..., -8:])
            same_set = all(set(idx[t]) == set(ridx[t]) for t in range(T))
            err = float(np.abs(h - ref).max() / np.abs(ref).max())
            rows = [run(b, x[t], nw, h0[t], 1, dyn)[0][0] for t in range(T)]
            identical = np.array_equal(h, np.stack(rows))
            good = plan_ok and same_set and identical and err < 0.03
            ok &= good
            print(f"E={experts:<3} T={T} {'same rows ' if same_rows else ''}dyn={int(dyn)}: {U:2d} distinct of {8 * T}  experts {'==' if same_set else '!='} stock  "
                  f"max err vs stock {err:.2e}  rows {'IDENTICAL' if identical else 'DIFFER'}  {'ok' if good else 'FAIL'}")
    # several iterations in one launch against the same iterations as separate launches
    b = block(32)
    nw = (mx.random.normal((D,)) * 0.2 + 1).astype(mx.bfloat16)
    for T, dyn in ((1, True), (3, True), (5, True), (3, False)):
        h0 = mx.random.normal((T, D)).astype(mx.bfloat16)
        mx.eval(h0, nw)
        looped = run(b, None, nw, h0.reshape(-1), T, dyn, loops=6)[0]
        step, counts = h0, []
        for _ in range(6):
            h, _, plan = run(b, step.reshape(-1), nw, step.reshape(-1), T, dyn)
            counts.append(int(plan[0]))
            step = mx.array(h).astype(mx.bfloat16)
            mx.eval(step)
        good = np.array_equal(looped, np.array(step.astype(mx.float32)))
        ok &= good
        print(f"loop T={T} dyn={int(dyn)}: distinct experts per iteration {counts}  {'IDENTICAL to separate launches' if good else 'DIFFER  FAIL'}")
    check()
    print("ok" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
