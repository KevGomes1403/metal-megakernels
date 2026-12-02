"""Qwen3.5-35B-A3B-4bit: per-layer stage diffs of the mkc program against the stock mlx_lm layer.

    uv run python -m tests.test_mkc_q35 [--layers 0,3] [--ctx 64]
"""
import argparse
import copy

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from bench.e2e_mlx import corpus_tokens
from bench.gpu_health import check
from mkc.models.qwen35 import Qwen35Decoder

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="0,3")
ap.add_argument("--ctx", type=int, default=64)
ap.add_argument("--model", default="models/mlx/Qwen3.5-35B-A3B-4bit")
args = ap.parse_args()
model, tok = load(args.model)
lm = model.language_model
m = lm.model
ids = corpus_tokens(tok, args.ctx + 4)
cache = make_prompt_cache(lm)
rec = {}
cls = type(m.layers[0])
orig = cls.__call__


def rec_call(self, x, mask=None, cache=None):
    rec[next(i for i, l in enumerate(m.layers) if l is self)] = x[:, -1:]
    return orig(self, x, mask, cache)


cls.__call__ = rec_call
lm(mx.array(ids[: args.ctx])[None], cache=cache)
cls.__call__ = orig
mx.eval([c.state for c in cache], list(rec.values()))
check()


def snap(c):
    d = copy.copy(c)
    if hasattr(c, "keys") and c.keys is not None:
        d.keys, d.values = mx.array(c.keys), mx.array(c.values)
    else:
        d.cache = [mx.array(a) if a is not None else None for a in c.cache]
    return d


def cmp(name, got, ref):
    got, ref = np.array(got.astype(mx.float32)).ravel(), np.array(ref.astype(mx.float32)).ravel()
    d = np.abs(got - ref)
    ulp = np.maximum(np.abs(ref), 1e-3) * 2 ** -8
    print(f"  {name:<14} exact {np.mean(d == 0):6.1%}  max|d| {d.max():.3g}  max d/ulp {np.max(d / ulp):6.2f}  mean d/ulp {np.mean(d / ulp):.3f}")


for li in (int(x) for x in args.layers.split(",")):
    x_in = rec[li]
    c_ref = snap(cache[li])
    mk_cache = [snap(c) for c in cache]            # the mk program copies its state from these (before the ref step mutates c_ref)
    dec = Qwen35Decoder(model, mk_cache, max_new=8, only_layer=li, h_in=x_in)
    ref = m.layers[li](x_in, mask=None, cache=c_ref)
    mx.eval(ref)
    st = np.array(dec.st.array, copy=False)
    st[0] = args.ctx
    dec.prog.run()
    kind = "linear" if m.layers[li].is_linear else "full"
    print(f"layer {li} ({kind}): {dec.prog.stats()}")
    cmp("layer out", dec.h.array, ref[0, 0])
    if m.layers[li].is_linear:
        cs, S = dec.state[li]
        cmp("conv state", cs.array, c_ref.cache[0].reshape(3, -1))
        cmp("delta state", S.array, c_ref.cache[1].reshape(S.array.shape))
    else:
        kc, vc = dec.state[li]
        cmp("k cache[pos]", kc.array[:, args.ctx], c_ref.keys[0, :, args.ctx])
check()
