"""Decode speed, megakernel vs fused generate_step, interleaved rounds (same prefilled context).

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_speed [--ctx 1500] [--tokens 64] [--rounds 4]
"""

import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

from kernels.inkling import prefill as F
from kernels.inkling.kvq import quantize_global_caches
from kernels.megakernel.model import MKDecoder

from .gpu_health import check
from .inkling_prefill_profile import MODEL, ROOT, corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=1500)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    assert check()
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 60_000)[20_000:]
    cache = quantize_global_caches(make_prompt_cache(model))
    lm = model.model.language_model
    for i in range(0, a.ctx, 2048):
        mx.eval(lm(mx.array(ids[i:min(a.ctx, i + 2048)])[None], cache=cache))
    t0 = int(mx.argmax(model(mx.array([[ids[a.ctx]]]), cache=cache)[0, -1]).item())
    mk = MKDecoder(model, cache, max_new=a.rounds * a.tokens + 8)
    mk.run(t0, 2)                                    # compile + warm
    nxt_mk, nxt_f = t0, t0
    mk_t, f_t = [], []
    for _ in range(a.rounds):
        t = time.perf_counter()
        out = mk.run(nxt_mk, a.tokens)
        mk_t.append((time.perf_counter() - t) / a.tokens * 1e3)
        nxt_mk = out[-1]
        ts = []
        for y, _ in generate_step(mx.array([nxt_f]), model, max_tokens=a.tokens, prompt_cache=cache):
            ts.append(time.perf_counter())
            nxt_f = int(y)
        f_t.append((ts[-1] - ts[1]) / (len(ts) - 2) * 1e3)
    r = {"ctx": a.ctx, "tokens": a.tokens, "mk_ms": [round(x, 2) for x in mk_t], "fused_ms": [round(x, 2) for x in f_t],
         "mk_best": round(min(mk_t), 2), "fused_best": round(min(f_t), 2)}
    print(json.dumps(r), flush=True)
    check()


if __name__ == "__main__":
    main()
