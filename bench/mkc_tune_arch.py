"""Sweep mkc knobs end to end for any supported architecture (all settings built in one process, rounds interleaved, min of reps).

    uv run python -m bench.mkc_tune_arch gptoss --ctx 512 --sweep act1=16,24 --sweep moe_gs=8,16 [--also k=v,k=v]
"""
import argparse
import itertools
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from .e2e_mlx import corpus_tokens
from .gpu_health import check
from .mkc_archs import arch

ap = argparse.ArgumentParser()
ap.add_argument("arch")
ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--tokens", type=int, default=16)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--sweep", action="append", default=[], help="knob=v1,v2,...; several --sweep give a grid")
ap.add_argument("--also", action="append", default=[], help="extra single setting k=v,k=v (e.g. the baseline {} as 'x=0')")
args = ap.parse_args()
path, Dec, pick = arch(args.arch)
model, tok = load(path)
lm = pick(model)
ids = corpus_tokens(tok, args.ctx + 8)
cache = make_prompt_cache(lm)
first = int(mx.argmax(lm(mx.array(ids[:args.ctx])[None], cache=cache)[0, -1]))
mx.eval([c.state for c in cache])
axes = {k: [int(x) for x in v.split(",")] for k, v in (s.split("=") for s in args.sweep)}
settings = [dict(zip(axes, vals)) for vals in itertools.product(*axes.values())] if axes else []
settings += [{k: int(v) for k, v in (kv.split("=") for kv in a.split(","))} for a in args.also]
check()
decs = []
for kn in settings:
    d = Dec(model, cache, max_new=args.tokens + 8, knobs=kn)
    d.prog.run(iters=1, compile_only=True)
    decs.append(d)
res = [[] for _ in decs]
for _ in range(args.reps):
    for i, d in enumerate(decs):
        d.offset = args.ctx
        t0 = time.perf_counter(); d.run(first, args.tokens); res[i].append((time.perf_counter() - t0) / args.tokens * 1e3)
for kn, r in sorted(zip(settings, res), key=lambda x: min(x[1])):
    print(f"{min(r):7.3f} ms/tok (median {sorted(r)[len(r)//2]:.3f})  {kn}")
check()
