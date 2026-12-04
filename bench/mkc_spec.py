"""Speculative decode in one megakernel vs the plain (target-only) mkc decode and stock MLX.

    uv run python -m bench.mkc_spec [--target models/mlx/Qwen3-4B-4bit] [--draft models/mlx/Qwen3-0.6B-4bit] [--k 3] [--ctx 64,512] [--tokens 64]

Checks the spec tokens against the plain mkc decode of the target (must be identical: verify rows are bit-identical to single-token steps),
prints the accepted-length histogram, and times interleaved rounds: spec vs plain mkc vs stock generate_step.
"""
import argparse
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

from mkc.generate import prefill
from mkc.models.qwen3 import Qwen3Decoder
from mkc.spec import SpecDecoder

from .e2e_mlx import corpus_tokens
from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="models/mlx/Qwen3-4B-4bit")
ap.add_argument("--draft", default="models/mlx/Qwen3-0.6B-4bit")
ap.add_argument("--k", default="3")
ap.add_argument("--ctx", default="64,512")
ap.add_argument("--tokens", type=int, default=64)
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--tknobs", default="", help="target knobs k=v,... (applied to plain and spec)")
ap.add_argument("--dknobs", default="", help="draft knobs")
ap.add_argument("--ngram", default="", help="nmax,nmin: use the n-gram drafter instead of the draft model")
ap.add_argument("--text", action="store_true", help="use natural text prompts (corpus) - default; --code for code-like repetition not implemented")
a = ap.parse_args()
check()
tm, ttok = load(a.target)
dm = None if a.ngram else load(a.draft)[0]
ids = corpus_tokens(ttok, 2100)
kv = lambda s: {k: int(v) for k, v in (x.split('=') for x in s.split(',') if x)}
tk, dk = kv(a.tknobs), kv(a.dknobs)


def stock_ms(ctx, n):
    c2 = make_prompt_cache(tm)
    t = []
    for _ in generate_step(mx.array(ids[:ctx]), tm, max_tokens=n + 1, prompt_cache=c2):
        t.append(time.perf_counter())
    return (t[-1] - t[1]) / (len(t) - 2) * 1e3


for ctx in (int(c) for c in a.ctx.split(",")):
    tc, first = prefill(tm, ids[:ctx])
    plain = Qwen3Decoder(tm, tc, max_new=a.tokens + 8, knobs=tk)
    ref = plain.run(first, a.tokens)
    plain.prog.run(iters=1, compile_only=True)
    plain_t = []
    for _ in range(a.rounds):
        plain.offset = ctx
        t0 = time.perf_counter(); plain.run(first, a.tokens); plain_t.append((time.perf_counter() - t0) / a.tokens * 1e3)
    for k in (int(x) for x in a.k.split(",")):
        tc2, _ = prefill(tm, ids[:ctx])
        if a.ngram:
            spec = SpecDecoder(tm, tc2, k=k, max_new=a.tokens + 8, tknobs=tk, drafter="ngram", prompt_ids=ids[:ctx], ngram=tuple(int(x) for x in a.ngram.split(",")))
        else:
            dc2, _ = prefill(dm, ids[:ctx])
            spec = SpecDecoder(tm, tc2, dm, dc2, k=k, max_new=a.tokens + 8, tknobs=tk, dknobs=dk, prompt_ids=ids[:ctx])
        out = spec.run(first, a.tokens)
        ag = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), a.tokens)
        hist = spec.accept_histogram()
        rounds = sum(hist)
        spec.prog.run(iters=1, compile_only=True)
        spec_t, stock_t = [], []
        for _ in range(a.rounds):
            spec.offset = ctx
            t0 = time.perf_counter(); spec.run(first, a.tokens); spec_t.append((time.perf_counter() - t0) / a.tokens * 1e3)
            stock_t.append(stock_ms(ctx, a.tokens))
        print(f"ctx {ctx:5d} k={k}: tokens match plain mkc {ag}/{a.tokens} | accepted/round {a.tokens / max(rounds, 1):.2f} hist {hist} | "
              f"spec {min(spec_t):.2f} ms/tok | plain mkc {min(plain_t):.2f} | stock {min(stock_t):.2f} | "
              f"{min(stock_t) / min(spec_t):.2f}x faster than stock, {min(plain_t) / min(spec_t):.2f}x faster than plain mkc  {spec.prog.stats()}")
        del spec
    del plain
check()
