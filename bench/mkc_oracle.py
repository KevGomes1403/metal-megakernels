"""Barrier-derivation oracle: the derived-barrier program and a conservative build (a barrier after every instruction)
must emit identical tokens (and identical final KV / recurrent state). Bit-exact by construction when the footprints are right.

    uv run python -m bench.mkc_oracle [--ctx 64,700] [--tokens 48]
"""
import argparse

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from mkc.models.qwen35 import Qwen35Decoder

from .e2e_mlx import corpus_tokens
from .gpu_health import check

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", default="64,700")
ap.add_argument("--tokens", type=int, default=48)
args = ap.parse_args()
model, tok = load("models/mlx/Qwen3.5-35B-A3B-4bit")
lm = model.language_model
ids = corpus_tokens(tok, 800)
check()
for ctx in (int(c) for c in args.ctx.split(",")):
    cache = make_prompt_cache(lm)
    first = int(mx.argmax(lm(mx.array(ids[:ctx])[None], cache=cache)[0, -1]))
    mx.eval([c.state for c in cache])
    outs = {}
    for mode in ("derive", "all"):
        d = Qwen35Decoder(model, cache, max_new=args.tokens + 8, barriers=mode)
        toks = d.run(first, args.tokens)
        states = [np.array(a.array.astype(mx.float32)) for li, (a, b) in sorted(d.state.items()) for a in (a, b)]
        outs[mode] = (toks, states, d.prog.stats()["barriers"])
        del d
    same_tok = outs["derive"][0] == outs["all"][0]
    same_state = all(np.array_equal(a, b) for a, b in zip(outs["derive"][1], outs["all"][1]))
    print(f"ctx {ctx}: barriers derived {outs['derive'][2]} vs conservative {outs['all'][2]}: tokens identical {same_tok}, "
          f"final states bit-identical {same_state} ({len(outs['derive'][1])} state tensors)")
check()
