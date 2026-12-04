"""Knockout profile of the fused speculative program: ms per ROUND with one op class emptied at a time (by op-name prefix).
Draft ops are the single-token ops (gemv_q4, glu_q4, qkv_post, attn_p1_, attn_p2_, lmhead_q4, embed_q4, argmax_advance); the target only emits
T-row ops (gemv_mt_*, rmsnorm_mt, qkv_post_mt, attn_p1_mt, attn_p2_mt, embed_mt, spec_accept). Rounds are fixed (no stop), so acceptance changes don't matter.

    uv run python -m bench.mkc_spec_profile --target models/mlx/Qwen3-4B-4bit --k 2 --ko gemv_mt_plain,gemv_mt_lm,attn_p1_mt
"""
import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from mkc.generate import prefill
from mkc.spec import SpecDecoder

from .e2e_mlx import corpus_tokens
from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="models/mlx/Qwen3-4B-4bit")
ap.add_argument("--draft", default="models/mlx/Qwen3-0.6B-4bit")
ap.add_argument("--k", type=int, default=2)
ap.add_argument("--ctx", type=int, default=700)
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--ko", default="")
ap.add_argument("--nobar", action="store_true")
ap.add_argument("--tknobs", default="")
ap.add_argument("--dknobs", default="")
a = ap.parse_args()
kv = lambda s: {k: int(v) for k, v in (x.split("=") for x in s.split(",") if x)}
tm, tok = load(a.target)
dm, _ = load(a.draft)
ids = corpus_tokens(tok, a.ctx + 8)[:a.ctx]
tc, first = prefill(tm, ids)
V = {"base": {}}
if a.nobar:
    V["no barriers"] = {"barriers": "none"}
for k in filter(None, a.ko.split(",")):
    V[f"ko {k}"] = {"knockout": (k,)}
check()
decs, res = {}, {name: [] for name in V}
for name, opts in V.items():
    tc, _ = prefill(tm, ids)
    dc, _ = prefill(dm, ids)
    decs[name] = SpecDecoder(tm, tc, dm, dc, k=a.k, max_new=a.rounds * (a.k + 1) + 8, tknobs=kv(a.tknobs), dknobs=kv(a.dknobs), prompt_ids=ids, **opts)
    decs[name].prog.run(iters=1, compile_only=True)
for _ in range(a.reps):
    for name, d in decs.items():
        d.reset(first)
        t0 = time.perf_counter(); d.prog.run(iters=a.rounds, stop_limit=1 << 30); res[name].append((time.perf_counter() - t0) / a.rounds * 1e3)
base = min(res["base"])
print(f"k={a.k} ctx {a.ctx}: {a.rounds} rounds/launch, min of {a.reps} interleaved reps (ms per round)")
for name, r in res.items():
    print(f"{name:<24} {min(r):8.3f} ms/round  barriers {decs[name].prog.stats()['barriers']:4d}  delta {min(r) - base:+.3f}")
check()
