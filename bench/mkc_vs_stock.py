"""Interleaved A/B: mkc megakernel vs stock mlx_lm decode, any supported architecture. Rounds alternate so drift hits both equally;
min / median ms per token and the ratio. Also checks the greedy tokens against stock (first divergence + stock top-2 margin).

    uv run python -m bench.mkc_vs_stock gptoss [--ctx 64,512] [--rounds 10] [--tokens 32] [--knobs k=v,...]
    uv run python -m bench.mkc_vs_stock qwen35
"""
import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

from .e2e_mlx import corpus_tokens
from .gpu_health import check


from .mkc_archs import arch


ap = argparse.ArgumentParser()
ap.add_argument("arch")
ap.add_argument("--ctx", default="64,512")
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--knobs", default="")
ap.add_argument("--no-match", action="store_true")
args = ap.parse_args()
path, Dec, pick = arch(args.arch)
knobs = {k: int(v) for k, v in (kv.split("=") for kv in args.knobs.split(",") if kv)}
model, tok = load(path)
lm = pick(model)
ids = corpus_tokens(tok, 2100)
check()


def stock_ms(ctx):
    c2 = make_prompt_cache(lm)
    t = []
    for _ in generate_step(mx.array(ids[:ctx]), lm, max_tokens=args.tokens + 1, prompt_cache=c2):
        t.append(time.perf_counter())
    return (t[-1] - t[1]) / (len(t) - 2) * 1e3


for ctx in (int(c) for c in args.ctx.split(",")):
    cache = make_prompt_cache(lm)
    first = int(mx.argmax(lm(mx.array(ids[:ctx])[None], cache=cache)[0, -1]))
    mx.eval([c.state for c in cache])
    dec = Dec(model if args.arch == "gptoss" else model, cache, max_new=args.tokens + 8, knobs=knobs)
    mk = dec.run(first, args.tokens)
    note = ""
    if not args.no_match:
        ref, y, margins = [], mx.array([first]), []
        for _ in range(args.tokens):
            lg = lm(y[None], cache=cache)[0, -1].astype(mx.float32)
            top = np.sort(np.array(mx.topk(lg, 2)))[::-1]
            margins.append(float(top[0] - top[1]))
            y = mx.argmax(lg, keepdims=True)
            ref.append(int(y[0]))
        ag = next((i for i, (a, b) in enumerate(zip(mk, ref)) if a != b), args.tokens)
        note = f"tokens agree {ag}/{args.tokens}" + (f" (stock top-2 margin there {margins[ag]:.3g})" if ag < args.tokens else "")
    dec.prog.run(iters=1, compile_only=True)
    stock_ms(ctx)
    mk_t, st_t = [], []
    for _ in range(args.rounds):
        dec.offset = ctx
        t0 = time.perf_counter(); dec.run(first, args.tokens); mk_t.append((time.perf_counter() - t0) / args.tokens * 1e3)
        st_t.append(stock_ms(ctx))
    med = lambda v: sorted(v)[len(v) // 2]
    print(f"ctx {ctx:5d}: {note} | mkc min {min(mk_t):.3f} med {med(mk_t):.3f} | stock min {min(st_t):.3f} med {med(st_t):.3f} | "
          f"mkc/stock min {min(mk_t) / min(st_t):.3f} med {med(mk_t) / med(st_t):.3f}  {dec.prog.stats()}")
    del dec
check()
