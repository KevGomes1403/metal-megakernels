"""Anatomy of a speculation round, measured directly (not by knockout): each part as its own program, on both sides, interleaved, min of reps.

    mkc    plain target step | plain draft step | draft half alone (2-row step + k - 1 single steps) | verify half alone (T = k + 1 rows) | fused round
    stock  target forward over 1 / k + 1 rows   | draft forward over 1 token (x k, one sync per token as mlx_lm drafts)

    uv run python -m bench.mkc_spec_anatomy --target models/mlx/Qwen3-8B-4bit [--draft ...] [--k 2] [--ctx 700] [--tknobs k=v] [--dknobs k=v]

"fused - (draft half + verify half)" is what fusion itself costs or saves; "mkc part - stock part" says which half to fix.
"""
import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import trim_prompt_cache

from mkc import ops_mt as M
from mkc.core import Graph
from mkc.generate import prefill
from mkc.models.qwen3 import Qwen3Decoder, Qwen3Net
from mkc.spec import SpecDecoder, emit_draft

from .e2e_mlx import corpus_tokens
from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="models/mlx/Qwen3-8B-4bit")
ap.add_argument("--draft", default="models/mlx/Qwen3-0.6B-4bit")
ap.add_argument("--k", type=int, default=2)
ap.add_argument("--ctx", type=int, default=700)
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--tknobs", default="")
ap.add_argument("--dknobs", default="")
a = ap.parse_args()
kv = lambda s: {k: int(v) for k, v in (x.split("=") for x in s.split(",") if x)}
tk, dk, k, T, R = kv(a.tknobs), kv(a.dknobs), a.k, a.k + 1, a.rounds
tm, tok = load(a.target)
dm, _ = load(a.draft)
ids = list(corpus_tokens(tok, a.ctx + 64))
check()
cap = R * T + 16


def pair():
    tc, first = prefill(tm, ids[:a.ctx])
    dc, _ = prefill(dm, ids[:a.ctx])
    return tc, dc, first


def reset(first, *states):
    for st in states:
        w = np.array(st.array, copy=False)
        w[0], w[1], w[2], w[3] = a.ctx, first, 0, 0


parts = {}   # name -> callable returning ms per unit
tc, dc, first = pair()
for name, m, c, kn in (("mkc plain target step", tm, tc, tk), ("mkc plain draft step", dm, dc, dk)):
    dec = Qwen3Decoder(m, c, max_new=cap, knobs=kn)
    dec.prog.run(iters=1, compile_only=True)

    def f(d=dec):
        d.offset = a.ctx
        t0 = time.perf_counter(); d.run(first, R * 2); return (time.perf_counter() - t0) / (R * 2) * 1e3
    parts[name] = f

# draft half alone: exactly the draft instructions of a fused round, restarted at the same position every iteration
tc, dc, first = pair()
g = Graph("draft_half", schedule="levels")
net = Qwen3Net(g, dm, dc, "d.", cap, dk, slack=T)
sd0, dtd = g.tensor("sd0", (8,), "i32", "state"), g.tensor("dtd", (4,), "u32", "state")
sd, dt = g.tensor("sd", (8,), "i32", "state"), g.tensor("dt", (16,), "u32", "state")
emit_draft(g, net, k, sd0, dtd, sd, dt)
g.loop(1)
dprog = g.compile()
dprog.run(iters=1, compile_only=True)


def f_draft(p=dprog):
    w = np.array(sd0.array, copy=False)
    w[0], w[1], w[3] = a.ctx - 1, ids[a.ctx - 1], 0
    np.array(dtd.array, copy=False)[0] = first
    t0 = time.perf_counter(); p.run(iters=R); return (time.perf_counter() - t0) / R * 1e3


parts[f"mkc draft half ({k} drafts)"] = f_draft

# verify half alone
tc, dc, first = pair()
g2 = Graph("verify_half", schedule="levels")
tnet = Qwen3Net(g2, tm, tc, "t.", cap, tk, slack=T)
sv, dt2 = g2.tensor("sv", (8,), "i32", "state"), g2.tensor("dt", (16,), "u32", "state")
out, stats = g2.tensor("out", (cap + 2 * T + 8,), "u32", "state"), g2.tensor("stats", (16,), "u32", "state")
part, np_ = tnet.verify(T, sv, dt2)
g2.emit(M.spec_accept(T, False, False), part=part, dt=dt2, sv=sv, out=out, stats=stats, np_=np_)
g2.loop(1)
vprog = g2.compile()
vprog.run(iters=1, compile_only=True)


def f_ver(p=vprog, st=sv):
    reset(first, st)
    t0 = time.perf_counter(); p.run(iters=R); return (time.perf_counter() - t0) / R * 1e3


parts[f"mkc verify half (T={T})"] = f_ver

tc, dc, first = pair()
spec = SpecDecoder(tm, tc, dm, dc, k=k, max_new=cap, tknobs=tk, dknobs=dk, prompt_ids=ids[:a.ctx])
spec.prog.run(iters=1, compile_only=True)


def f_fused():
    spec.reset(first)
    t0 = time.perf_counter(); spec.prog.run(iters=R, stop_limit=1 << 30); return (time.perf_counter() - t0) / R * 1e3


parts["mkc fused round"] = f_fused

stc, sdc, first = pair()


def stock_forward(m, c, n, times=1):
    def f():
        best = []
        t0 = time.perf_counter()
        for _ in range(times):
            y = mx.argmax(m(mx.array(ids[a.ctx - 1:a.ctx - 1 + n])[None], cache=c)[0], axis=-1)
            mx.eval(y)
            trim_prompt_cache(c, n)
        return (time.perf_counter() - t0) / times * 1e3
    return f


for n in sorted({1, T}):
    parts[f"stock target forward, {n} rows"] = stock_forward(tm, stc, n, 3)
parts["stock draft forward, 1 token"] = stock_forward(dm, sdc, 1, 8)
parts["stock draft forward, 2 tokens"] = stock_forward(dm, sdc, 2, 8)

res = {n: [] for n in parts}
for f in parts.values():
    f()
for _ in range(a.reps):
    for n, f in parts.items():
        res[n].append(f())
check()
r = {n: min(v) for n, v in res.items()}
print(f"\n{a.target} + {a.draft}, k={k}, ctx {a.ctx} (ms, min of {a.reps} interleaved reps)")
for n, v in r.items():
    print(f"  {n:<34} {v:8.2f}")
d, v, f_ = r[f"mkc draft half ({k} drafts)"], r[f"mkc verify half (T={T})"], r["mkc fused round"]
sv_, sd1, sd2 = r[f"stock target forward, {T} rows"], r["stock draft forward, 1 token"], r["stock draft forward, 2 tokens"]
print(f"  fused - (draft half + verify half) {f_ - d - v:+8.2f}   (cost of fusion itself)")
print(f"  verify: mkc - stock                {v - sv_:+8.2f}")
print(f"  draft:  mkc half - stock (k - 1 single tokens + one 2-token step) {d - ((k - 1) * sd1 + sd2):+8.2f}")
print(f"  draft half - k plain steps          {d - k * r['mkc plain draft step']:+8.2f}   (price of the 2-row first step over k single steps)")
