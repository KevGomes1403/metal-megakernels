"""Robustness check of next-token agreement: many different prompts, mkc vs stock for the first few tokens (teacher-forced:
the stock tokens drive the check, so a tie cannot cascade). Every disagreement is reported with the stock top-2 logit margin.

    uv run python -m bench.mkc_first_token gptoss [--n 24] [--steps 1]
"""
import argparse

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from .e2e_mlx import corpus_tokens
from .mkc_archs import arch

ap = argparse.ArgumentParser()
ap.add_argument("arch")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--steps", type=int, default=1, help="tokens decoded per prompt (stock-forced start; each prompt is re-prefilled)")
args = ap.parse_args()
path, Dec, pick = arch(args.arch)
model, tok = load(path)
lm = pick(model)
ids = corpus_tokens(tok, 20000)
rng = np.random.default_rng(0)
agree = tot = 0
bad = []
for i in range(args.n):
    ctx = int(rng.choice([48, 100, 200, 333, 700, 1200]))
    off = int(rng.integers(0, 15000))
    prompt = mx.array(ids[off:off + ctx])
    cache = make_prompt_cache(lm)
    lg = lm(prompt[None], cache=cache)[0, -1].astype(mx.float32)
    first = int(mx.argmax(lg))
    mx.eval([c.state for c in cache])
    dec = Dec(model, cache, max_new=args.steps + 8)
    mk = dec.run(first, args.steps)
    y, ref, margins = mx.array([first]), [], []
    for _ in range(args.steps):
        lg = lm(y[None], cache=cache)[0, -1].astype(mx.float32)
        top = np.sort(np.array(mx.topk(lg, 2)))[::-1]
        margins.append(float(top[0] - top[1]))
        y = mx.argmax(lg, keepdims=True)
        ref.append(int(y[0]))
    ok = mk[0] == ref[0]
    agree += ok
    tot += 1
    if not ok:
        bad.append((ctx, off, margins[0]))
    del dec
print(f"{args.arch}: next-token agreement {agree}/{tot}")
for ctx, off, mg in bad:
    print(f"  disagreement ctx {ctx} offset {off}: stock top-2 margin {mg:.4g}")
