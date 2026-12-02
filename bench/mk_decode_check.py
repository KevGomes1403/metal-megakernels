"""Decode megakernel (kernels/megakernel/model.py) vs the fused MLX path: exactness and speed.

Prefill real text (fused path, int8 global KV unless --bf16-kv), take one fused decode step
(caches in decode layout), copy the state into the megakernel, then:
  1. first token: every layer visit's output hidden state, megakernel vs fused
  2. greedy continuation: N tokens from each, compared
  3. speed: ms/token, megakernel (one launch for N tokens) vs fused generate_step

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_decode_check [--ctx 600,1500] [--tokens 32]
"""

import argparse
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

from kernels.inkling import prefill as F
from kernels.inkling.kvq import quantize_global_caches
from kernels.megakernel.model import MKDecoder

from .gpu_health import check
from .inkling_prefill_profile import MODEL, ROOT, corpus

REC = []
_orig_fast_layer = F.fast_layer


def _rec_fast_layer(self, hidden_states, block_states, cache, messages):
    out = _orig_fast_layer(self, hidden_states, block_states, cache, messages)
    if hidden_states.shape[1] == 1:
        REC.append(out[0][0, 0])
    return out


def fused_greedy(model, cache, tok, n, record=False):
    F.fast_layer = _rec_fast_layer if record else _orig_fast_layer
    out, ts = [], []
    for _ in range(n):
        logits = model(mx.array([[tok]]), cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
        ts.append(time.perf_counter())
        if record:
            F.fast_layer = _orig_fast_layer
            record = False
    return out, ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="600,1500")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--bf16-kv", action="store_true")
    a = ap.parse_args()
    assert check(), "GPU degraded: see bench/gpu_health.py"
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 60_000)[20_000:]
    res = {}
    for ctx in map(int, a.ctx.split(",")):
        cache = make_prompt_cache(model)
        if not a.bf16_kv:
            quantize_global_caches(cache)
        lm = model.model.language_model
        for i in range(0, ctx, 2048):
            mx.eval(lm(mx.array(ids[i:min(ctx, i + 2048)])[None], cache=cache))
        t0 = int(mx.argmax(model(mx.array([[ids[ctx]]]), cache=cache)[0, -1]).item())   # one fused decode step
        t = time.perf_counter()
        mk = MKDecoder(model, cache, max_new=a.tokens + 1)
        build_s = time.perf_counter() - t
        # fused reference (mutates the MLX cache; the megakernel has its own copy)
        REC.clear()
        ref, ts = fused_greedy(model, cache, t0, a.tokens, record=True)
        ref_vis = mx.stack(REC)
        # megakernel: first token alone (per-visit check), then the rest in one launch
        t = time.perf_counter()
        first = mk.run(t0, 1)
        mk_first_s = time.perf_counter() - t
        hid = mk.hid.reshape(-1, mk.hid.shape[-1])[1:len(mk.visits) + 1].astype(mx.float32)
        rv = ref_vis.astype(mx.float32)
        diff = (hid - rv).abs().max(axis=1) / (rv.abs().max(axis=1) + 1e-6)
        bad = [int(i) for i in np.nonzero(np.array(diff) > 0.05)[0]]
        t = time.perf_counter()
        rest = mk.run(first[0], a.tokens - 1)
        mk_s = time.perf_counter() - t
        out = first + rest
        agree = int(np.argmin([x == y for x, y in zip(out, ref)] + [False]))
        r = {"ctx": ctx, "build_s": round(build_s, 1), "first_token_match": out[0] == ref[0],
             "visit_rel_diff_max": round(float(diff.max()), 4), "visit_rel_diff_median": round(float(np.median(np.array(diff))), 5),
             "first_bad_visits": bad[:8], "tokens_agree_prefix": agree, "n": a.tokens,
             "mk_ms_tok": round(mk_s / (a.tokens - 1) * 1e3, 2), "mk_first_launch_s": round(mk_first_s, 2),
             "fused_ms_tok": round((ts[-1] - ts[0]) / (len(ts) - 1) * 1e3, 2)}
        # fair fused baseline: generate_step (async pipelined), same cache, greedy
        tt = []
        for _ in generate_step(mx.array([ref[-1]]), model, max_tokens=a.tokens, prompt_cache=cache):
            tt.append(time.perf_counter())
        r["fused_generate_ms_tok"] = round((tt[-1] - tt[1]) / (len(tt) - 2) * 1e3, 2)
        print(json.dumps(r), flush=True)
        print("  ref:", tok.decode(ref)[:120].replace("\n", "\\n"))
        print("  mk :", tok.decode(out)[:120].replace("\n", "\\n"), flush=True)
        res[str(ctx)] = r
        del mk
    (ROOT / "results/inkling_mk_decode.json").write_text(json.dumps(res, indent=1))
    check()


if __name__ == "__main__":
    main()
