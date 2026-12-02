"""Nemotron-3-Nano-30B-A3B-4bit: per-layer diffs of the mkc program against the stock mlx_lm block (default: a Mamba2, a MoE and an attention layer).

    uv run python -m tests.test_mkc_nemotron [--layers 0,1,5] [--ctx 600]
"""
import argparse
import copy

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from bench.e2e_mlx import corpus_tokens
from bench.gpu_health import check
from mkc.models.nemotron import NemotronDecoder

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="0,1,5")
ap.add_argument("--ctx", type=int, default=600)
ap.add_argument("--model", default="models/mlx/Nemotron-3-Nano-30B-A3B-4bit")
ap.add_argument("--knobs", default="")
args = ap.parse_args()
knobs = {k: int(v) for k, v in (kv.split("=") for kv in args.knobs.split(",") if kv)}
model, tok = load(args.model)
m = model.backbone
pat = model.args.hybrid_override_pattern
cidx = {li: i for i, li in enumerate(li for li, b in enumerate(pat) if b in "M*")}
ids = corpus_tokens(tok, args.ctx + 4)
cache = make_prompt_cache(model)
rec = {}
cls = type(m.layers[0])
orig = cls.__call__


def rec_call(self, x, mask=None, cache=None):
    rec[next(i for i, l in enumerate(m.layers) if l is self)] = x[:, -1:]
    return orig(self, x, mask, cache)


cls.__call__ = rec_call
model(mx.array(ids[: args.ctx])[None], cache=cache)
cls.__call__ = orig
mx.eval([c.state for c in cache], list(rec.values()))
check()


def snap(c):
    d = copy.copy(c)
    if hasattr(c, "cache"):
        d.cache = [mx.array(np.array(a.astype(mx.float32))).astype(a.dtype) for a in c.cache]
    else:
        d.keys, d.values = mx.array(c.keys), mx.array(c.values)
    return d


def cmp(name, got, ref):
    got, ref = np.array(got.astype(mx.float32)).ravel(), np.array(ref.astype(mx.float32)).ravel()
    d = np.abs(got - ref)
    ulp = np.maximum(np.abs(ref), 1e-3) * 2 ** -8
    print(f"  {name:<14} exact {np.mean(d == 0):6.1%}  max|d| {d.max():.3g}  max d/ulp {np.max(d / ulp):7.2f}  mean d/ulp {np.mean(d / ulp):.3f}")


for li in (int(x) for x in args.layers.split(",")):
    x_in = rec[li]
    bt = pat[li]
    c_ref = snap(cache[cidx[li]]) if li in cidx else None
    mk_cache = [snap(c) for c in cache]
    dec = NemotronDecoder(model, mk_cache, max_new=8, only_layer=li, h_in=x_in, knobs=knobs)
    ref = m.layers[li](x_in, mask=None, cache=c_ref)
    mx.eval(ref)
    st = np.array(dec.st.array, copy=False)
    st[0] = args.ctx
    dec.prog.run()
    print(f"layer {li} ({bt}): {dec.prog.stats()}")
    cmp("layer out", dec.h.array, ref[0, 0])
    if bt == "M":
        cs, SS = dec.state[li]
        cmp("conv state", cs.array, c_ref.cache[0])
        cmp("ssm state", SS.array, c_ref.cache[1])
    if bt == "*":
        kc, vc = dec.state[li]
        cmp("k[pos]", kc.array[:, args.ctx], c_ref.keys[0, :, args.ctx])
check()
