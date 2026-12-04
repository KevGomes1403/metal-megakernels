"""Knockout profile (ms/token) of any registered architecture: each variant empties one op class (by op-name prefix); `dup:` variants emit
the class twice (idempotent ops only). Interleaved reps, min.

    uv run python -m bench.mkc_profile_arch glm --ctx 512 --ko gemv_q4,glu_q4,mla_scores --dup rmsnorm [--knobs k=v]
"""
import argparse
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
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--ko", default="", help="comma list of op-name prefixes to knock out, one variant each")
ap.add_argument("--dup", default="", help="comma list of op-name prefixes to emit twice, one variant each")
ap.add_argument("--knobs", default="")
ap.add_argument("--model", default="", help="model directory (default: the arch's)")
ap.add_argument("--nobar", action="store_true", help="add a barrier-free variant (wrong results, timing only)")
args = ap.parse_args()
path, Dec, pick = arch(args.arch)
knobs = {k: int(v) for k, v in (kv.split("=") for kv in args.knobs.split(",") if kv)}
model, tok = load(args.model or path)
lm = pick(model)
ids = corpus_tokens(tok, args.ctx + 8)
cache = make_prompt_cache(lm)
first = int(mx.argmax(lm(mx.array(ids[:args.ctx])[None], cache=cache)[0, -1]))
mx.eval([c.state for c in cache])
V = {"base": {}}
if args.nobar:
    V["no barriers"] = {"barriers": "none"}
for k in filter(None, args.ko.split(",")):
    V[f"ko {k}"] = {"knockout": (k,)}
for k in filter(None, args.dup.split(",")):
    V[f"dup {k}"] = {"dup": (k,)}
check()
decs, res = {}, {}
for name, opts in V.items():
    decs[name] = Dec(model, cache, max_new=args.tokens + 8, knobs=knobs, **opts)
    decs[name].prog.run(iters=1, compile_only=True)
    res[name] = []
for _ in range(args.reps):
    for name, d in decs.items():
        d.offset = args.ctx
        t0 = time.perf_counter(); d.run(first, args.tokens); res[name].append((time.perf_counter() - t0) / args.tokens * 1e3)
base = min(res["base"])
print(f"{args.arch} ctx {args.ctx}, {args.tokens} tokens/launch, min of {args.reps} interleaved reps")
for name, r in res.items():
    print(f"{name:<22} {min(r):7.3f} ms/tok  barriers {decs[name].prog.stats()['barriers']:4d}  delta {min(r) - base:+.3f}")
check()
