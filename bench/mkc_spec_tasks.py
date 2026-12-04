"""Speculative decode: the 2x2 that separates the algorithm from the compiler.

    stock plain  mlx_lm greedy                          mkc plain  persistent megakernel greedy
    stock spec   mlx_lm speculative (same draft, k)     mkc spec   draft + verify fused in one megakernel

    uv run python -m bench.mkc_spec_tasks [--target models/mlx/Qwen3-8B-4bit] [--tokens 96] [--k 1,2,3] [--ngram-k 3]

"mkc spec / stock spec" is the like-for-like comparison. Tasks: chat (summarize a document, rewrite code, free explanation, table of numbers;
chat template, thinking off) and raw corpus text at two context lengths. Every mkc spec output is checked against the plain mkc decode of the
same target (bit-identical required); stock spec's agreement with it is reported. The four variants are timed interleaved, best of --reps.
"""
import argparse
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models.cache import make_prompt_cache

from mkc.generate import prefill
from mkc.models.qwen3 import Qwen3Decoder
from mkc.spec import SpecDecoder

from .e2e_mlx import corpus_tokens
from .gpu_health import check

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--target", default="models/mlx/Qwen3-8B-4bit")
ap.add_argument("--draft", default="models/mlx/Qwen3-0.6B-4bit")
ap.add_argument("--tokens", type=int, default=96)
ap.add_argument("--k", default="1,2,3")
ap.add_argument("--ngram-k", default="")
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--tknobs", default="")
ap.add_argument("--tasks", default="summarize,code,explain,table,corpus64,corpus700")
a = ap.parse_args()
kv = lambda s: {k: int(v) for k, v in (x.split("=") for x in s.split(",") if x)}
tk = kv(a.tknobs)
readme = (ROOT / "README.md").read_text()[:1800]
code = "\n".join((ROOT / "mkc/ops_q4.py").read_text().splitlines()[96:140])
TASKS = {
    "summarize": f"Here is a project README:\n\n{readme}\n\nSummarize it in three sentences.",
    "code": f"Rewrite this Python code with type hints and a docstring on every function. Keep the logic identical.\n\n```python\n{code}\n```",
    "explain": "Explain, in a few paragraphs, why batch-1 LLM decoding on a GPU is limited by memory bandwidth and how speculative decoding helps.",
    "table": "Give a markdown table of the first 12 prime numbers with their squares and cubes.",
}
tm, tok = load(a.target)
dm, _ = load(a.draft)
check()


def stock_ms(ids, n):
    c2 = make_prompt_cache(tm)
    t = []
    for _ in generate_step(mx.array(ids), tm, max_tokens=n + 1, prompt_cache=c2):
        t.append(time.perf_counter())
    return (t[-1] - t[1]) / (len(t) - 2) * 1e3


def stock_spec(ids, n, k):
    """mlx_lm speculative decoding. Timed between round ends (the yield of a round's non-draft token), so prefill and the first round are excluded.
    Returns (ms per token, tokens, tokens per round)."""
    toks, ends = [], []
    for tok_, _, from_draft in speculative_generate_step(mx.array(ids), tm, dm, num_draft_tokens=k, max_tokens=n + 1):
        toks.append(int(tok_))
        if not from_draft:
            ends.append((time.perf_counter(), len(toks)))
    (t0, n0), (t1, n1) = ends[0], ends[-1]
    return (t1 - t0) / (n1 - n0) * 1e3, toks, len(toks) / len(ends)


def mkc_ms(dec, ctx, first, n):
    dec.offset = ctx
    t0 = time.perf_counter(); dec.run(first, n); return (time.perf_counter() - t0) / n * 1e3


rows = []
for name in a.tasks.split(","):
    if name.startswith("corpus"):
        ids = list(corpus_tokens(tok, 2100)[: int(name[6:])])
    else:
        ids = list(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], add_generation_prompt=True, tokenize=True, enable_thinking=False))
    ctx = len(ids)
    tc, first = prefill(tm, ids)
    plain = Qwen3Decoder(tm, tc, max_new=a.tokens + 8, knobs=tk)
    ref = plain.run(first, a.tokens)
    plain.prog.run(iters=1, compile_only=True)
    variants = [("model", k) for k in a.k.split(",") if k] + [("ngram", k) for k in a.ngram_k.split(",") if k]
    for kind, k in variants:
        k = int(k)
        tc2, _ = prefill(tm, ids)
        if kind == "model":
            dc2, _ = prefill(dm, ids)
            dec = SpecDecoder(tm, tc2, dm, dc2, k=k, max_new=a.tokens + 8, tknobs=tk, prompt_ids=ids)
        else:
            dec = SpecDecoder(tm, tc2, k=k, max_new=a.tokens + 8, tknobs=tk, drafter="ngram", prompt_ids=ids, ngram=(4, 2))
        out = dec.run(first, a.tokens)
        same = out == ref
        tpr = a.tokens / sum(dec.accept_histogram())
        dec.prog.run(iters=1, compile_only=True)
        sp, ss, p, ms = [], [], [], []
        for _ in range(a.reps):
            sp.append(stock_ms(ids, a.tokens))
            if kind == "model":
                t, toks, s_tpr = stock_spec(ids, a.tokens, k)
                ss.append(t)
            p.append(mkc_ms(plain, ctx, first, a.tokens))
            ms.append(mkc_ms(dec, ctx, first, a.tokens))
        sp, p, ms, ss = min(sp), min(p), min(ms), min(ss) if ss else float("nan")
        line = f"{name:<10} ctx {ctx:4d} {kind:<5} k={k}: {'identical' if same else 'DIFFER'} {tpr:.2f} tok/round | ms/tok: stock plain {sp:.2f}  mkc plain {p:.2f}  mkc spec {ms:.2f}"
        if kind == "model":
            full = [first] + ref
            ag = next((i for i, (x, y) in enumerate(zip(toks, full)) if x != y), len(toks))
            line += f"  stock spec {ss:.2f} ({s_tpr:.2f} tok/round, agrees {ag}/{len(toks)}) | mkc spec is {ss / ms:.2f}x faster than stock spec, {sp / ms:.2f}x than stock plain"
        else:
            line += f" | mkc spec is {sp / ms:.2f}x faster than stock plain"
        print(line, flush=True)
        rows.append((name, kind, k, same, sp, p, ss, ms))
        del dec
    del plain
check()
print("all identical" if all(r[3] for r in rows) else "MISMATCH")
