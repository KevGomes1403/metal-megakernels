"""gpt-oss-20b-MXFP4: per-layer diffs of the mkc program against the stock mlx_lm layer (one sliding and one full layer by default).

    uv run python -m tests.test_mkc_gptoss [--layers 0,1] [--ctx 600]
"""
import argparse
import copy

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from bench.e2e_mlx import corpus_tokens
from bench.gpu_health import check
from mkc.models.gptoss import GptOssDecoder

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="0,1")
ap.add_argument("--ctx", type=int, default=600)
ap.add_argument("--model", default="models/mlx/gpt-oss-20b-MXFP4-Q4")
ap.add_argument("--knobs", default="")
args = ap.parse_args()
knobs = {k: int(v) for k, v in (kv.split("=") for kv in args.knobs.split(",") if kv)}
model, tok = load(args.model)
m = model.model
ids = corpus_tokens(tok, args.ctx + 4)
cache = make_prompt_cache(model)
rec = {}
cls = type(m.layers[0])
orig = cls.__call__


def rec_call(self, x, mask, cache=None):
    rec[next(i for i, l in enumerate(m.layers) if l is self)] = x[:, -1:]
    return orig(self, x, mask, cache)


cls.__call__ = rec_call
model(mx.array(ids[: args.ctx])[None], cache=cache)
cls.__call__ = orig
mx.eval([c.state for c in cache], list(rec.values()))
check()


def snap(c):
    d = copy.copy(c)
    d.keys, d.values = mx.array(c.keys), mx.array(c.values)
    return d


def cmp(name, got, ref):
    got, ref = np.array(got.astype(mx.float32)).ravel(), np.array(ref.astype(mx.float32)).ravel()
    d = np.abs(got - ref)
    ulp = np.maximum(np.abs(ref), 1e-3) * 2 ** -8
    print(f"  {name:<14} exact {np.mean(d == 0):6.1%}  max|d| {d.max():.3g}  max d/ulp {np.max(d / ulp):7.2f}  mean d/ulp {np.mean(d / ulp):.3f}")


for li in (int(x) for x in args.layers.split(",")):
    x_in = rec[li]
    c_ref = snap(cache[li])
    mk_cache = [snap(c) for c in cache]
    dec = GptOssDecoder(model, mk_cache, max_new=8, only_layer=li, h_in=x_in, knobs=knobs)
    ref = m.layers[li](x_in, mask=None, cache=c_ref)
    mx.eval(ref)
    st = np.array(dec.st.array, copy=False)
    st[0] = args.ctx
    dec.prog.run()
    print(f"layer {li} ({m.layer_types[li]}): {dec.prog.stats()}")
    cmp("layer out", dec.h.array, ref[0, 0])
    kc, vc = dec.state[li]
    kref = c_ref._temporal_order(c_ref.keys) if hasattr(c_ref, "_temporal_order") else c_ref.keys[..., :c_ref.offset, :]
    cmp("k[pos]", kc.array[:, args.ctx], kref[0, :, -1])
check()
