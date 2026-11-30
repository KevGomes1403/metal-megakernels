"""Correctness gate and timing for kernels/inkling_prefill.py (fused Inkling prefill).

Gate: prefill N tokens of real text, compare final hidden states and next-token
logits (every 4th position) against stock MLX. The bar is stock-vs-stock noise:
stock with 1024-token chunks vs stock with 2048-token chunks (different tilings,
same math). The fused path at 2048 must sit within that noise.

Timing: one 2048-token chunk at depth d, stock vs fused, round-robin.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_prefill_check [--time] [--n 4096]
"""

import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from kernels import inkling_prefill as F

from .inkling_prefill_profile import MODEL, ROOT, corpus


def hidden(model, ids, chunk):
    lm = model.model.language_model
    cache = make_prompt_cache(model)
    hs = []
    for i in range(0, len(ids), chunk):
        h = lm(mx.array(ids[i:i + chunk])[None], cache=cache)
        mx.eval(h)
        hs.append(h[0])
    return mx.concatenate(hs)


def logits(model, h):
    out = model.lm_head(h)
    sc = model.args.text.final_logit_softcapping
    out = mx.tanh(out.astype(mx.float32) / sc) * sc
    return out[..., : model.args.text.unpadded_vocab_size]


def compare(model, a, b):
    da = (a.astype(mx.float32) - b.astype(mx.float32))
    rel = (mx.sqrt((da * da).sum(-1)) / mx.sqrt((b.astype(mx.float32) ** 2).sum(-1))).mean().item()
    rows = mx.arange(0, a.shape[0], 4)
    top, kl, n = 0, 0.0, 0
    for i in range(0, rows.size, 256):
        r = rows[i:i + 256]
        la, lb = logits(model, a[r]), logits(model, b[r])
        pa, pb = mx.softmax(la, -1), lb - mx.logsumexp(lb, -1, keepdims=True)
        top += (la.argmax(-1) == lb.argmax(-1)).sum().item()
        kl += (pa * (mx.log(pa + 1e-30) - pb)).sum().item()
        n += r.size
    return {"hidden_rel_err": rel, "top1_agree": top / n, "mean_kl": kl / n}


def timed(model, ids, d, S, fused, reps):
    lm = model.model.language_model
    (F.patch_call if fused else F.unpatch)()
    out = []
    for r in range(reps):
        cache = make_prompt_cache(model)
        base = 5000 + 997 * r
        for j in range(0, d, 2048):
            mx.eval(lm(mx.array(ids[base + j:base + j + 2048])[None], cache=cache))
        mx.synchronize()
        t = time.perf_counter()
        mx.eval(lm(mx.array(ids[base + d:base + d + S])[None], cache=cache))
        mx.synchronize()
        out.append(time.perf_counter() - t)
        del cache
        mx.clear_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--depths", default="0,8192")
    args = ap.parse_args()
    model, tok = load(str(MODEL))
    ids = corpus(tok, 40_000)
    F.patch(model)
    res = {}
    if not args.no_check:
        seq = ids[:args.n]
        F.unpatch()
        ref = hidden(model, seq, 2048)
        ref1k = hidden(model, seq, 1024)
        F.patch_call()
        fused = hidden(model, seq, 2048)
        res["stock1024_vs_stock2048"] = compare(model, ref1k, ref)
        res["fused2048_vs_stock2048"] = compare(model, fused, ref)
        for k, v in res.items():
            print(f"{k:24s} " + "  ".join(f"{a} {b:.6g}" for a, b in v.items()), flush=True)
    if args.time:
        for d in map(int, args.depths.split(",")):
            ts = {"stock": [], "fused": []}
            for rnd in range(3):
                for name in ("stock", "fused"):
                    ts[name] += timed(model, ids, d, 2048, name == "fused", 1)
            for name, v in ts.items():
                t = min(v)
                print(f"d={d:5d} {name:5s}: {t*1e3:7.0f} ms  ({2048/t:5.0f} tok/s)  all {[round(x*1e3) for x in v]}", flush=True)
            res[f"time_d{d}"] = {k: v for k, v in ts.items()}
    p = ROOT / "results/inkling_prefill_check.json"
    p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
