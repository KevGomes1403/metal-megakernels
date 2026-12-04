"""Fused speculative decode (draft + verify in one megakernel) is lossless: its tokens equal the target's plain mkc greedy decode, exactly.

    uv run python -m tests.test_mkc_spec [--target models/mlx/Qwen3-4B-4bit] [--tokens 48]

Cases: draft == target (every draft accepted: tests the accept path, KV fill step and positions across chunk boundaries),
and the real pair (partial acceptance, rollback-free KV reuse), for k = 1, 2, 3 at two prompt lengths.
"""
import argparse

import numpy as np
import mlx.core as mx
from mlx_lm import load

from bench.e2e_mlx import corpus_tokens
from bench.gpu_health import check
from mkc.generate import prefill
from mkc.models.qwen3 import decoder_class
from mkc.spec import SpecDecoder

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="models/mlx/Qwen3-4B-4bit")
ap.add_argument("--draft", default="models/mlx/Qwen3-0.6B-4bit")
ap.add_argument("--tokens", type=int, default=48)
a = ap.parse_args()


def sync_last_prompt_position(dec, ctx):
    """The draft recomputes position ctx - 1 in its first step while the target keeps stock's prefill there. The two differ by
    rounding, which a sensitive model (expert routing) can turn into another greedy choice. Hand the target the draft's value."""
    for target, draft in zip(dec.tgt.kv, dec.drf.kv):
        for t, d in zip(target, draft):
            t.array[:, ctx - 1] = d.array[:, ctx - 1]
            mx.eval(t.array)
    dec.prog.table = None     # the arrays were replaced: the pointer table must be rebuilt


check()
tm, tok = load(a.target)
dm, _ = load(a.draft)
ids = corpus_tokens(tok, 1100)
ok = True
for dname, drafter in (("draft == 0.6B", dm), ("draft == target", tm)):
    for ctx in (30, 600):
        tc, first = prefill(tm, ids[:ctx])
        ref = decoder_class(tm)(tm, tc, max_new=a.tokens + 8).run(first, a.tokens)
        long = decoder_class(tm)(tm, prefill(tm, ids[:ctx])[0], max_new=2 * a.tokens + 24).run(first, 2 * a.tokens + 8)
        for k in (1, 2, 3):
            tc2, _ = prefill(tm, ids[:ctx])
            dc2, _ = prefill(drafter, ids[:ctx])
            dec = SpecDecoder(tm, tc2, drafter, dc2, k=k, max_new=2 * a.tokens + 24, prompt_ids=ids[:ctx])
            out = dec.run(first, a.tokens)
            same = out == ref
            ok &= same
            rounds = sum(dec.accept_histogram())
            print(f"{dname:<16} ctx {ctx:4d} k={k}: {'IDENTICAL' if same else 'DIFFER at %d' % next(i for i, (x, y) in enumerate(zip(out, ref)) if x != y)} "
                  f"({a.tokens / rounds:.2f} tok/round, hist {dec.accept_histogram()})")
            hist = dec.accept_histogram()
            dec.offset = ctx   # replay: the draft restarts from the same state
            if dec.run(first, a.tokens) != out or dec.accept_histogram() != hist:
                print("    FAILED: replaying from the prompt changed the tokens or the acceptance")
                ok = False
            # keep the overshoot of one launch and continue from it: the stream must go on exactly
            dec.offset = ctx
            a1 = dec.run(first, a.tokens - 3, overshoot=True)
            a2 = dec.run(a1[-1], long.__len__() - len(a1) - 6)
            if a1 + a2 != long[: len(a1) + len(a2)]:
                print(f"    FAILED: continuing after the overshoot ({len(a1)} tokens) left the greedy stream")
                ok = False
            if dname == "draft == target":   # lossless output alone cannot catch a broken draft state: here every draft must be accepted
                sync_last_prompt_position(dec, ctx)
                dec.offset = ctx
                dec.run(first, a.tokens)
                hist = dec.accept_histogram()
                if hist[k] != sum(hist):
                    print(f"    FAILED: draft == target must accept every draft in every round, got {hist}")
                    ok = False
check()
print("ok" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
