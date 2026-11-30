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


def decode_hidden(model, ids, n_ctx, n_dec):
    """Prefill n_ctx tokens (stock path), then feed n_dec tokens one at a time with the
    current DecoderLayer.__call__ (stock or fused). Returns the n_dec final hidden rows."""
    lm = model.model.language_model
    call = F.Lm.DecoderLayer.__call__
    cache = make_prompt_cache(model)
    F.unpatch()   # the same stock context for every candidate
    for i in range(0, n_ctx, 2048):
        mx.eval(lm(mx.array(ids[i:min(n_ctx, i + 2048)])[None], cache=cache))
    F.Lm.DecoderLayer.__call__ = call
    hs = []
    for t in ids[n_ctx:n_ctx + n_dec]:
        h = lm(mx.array([[t]]), cache=cache)
        mx.eval(h)
        hs.append(h[0])
    return mx.concatenate(hs)


def chunk_hidden(model, ids, n_ctx, n_dec):
    """Same tokens, the last n_dec fed as one stock chunk (the noise reference for decode)."""
    lm = model.model.language_model
    cache = make_prompt_cache(model)
    F.patch_call()
    for i in range(0, n_ctx, 2048):
        mx.eval(lm(mx.array(ids[i:min(n_ctx, i + 2048)])[None], cache=cache))
    F.unpatch()
    h = lm(mx.array(ids[n_ctx:n_ctx + n_dec])[None], cache=cache)
    mx.eval(h)
    return h[0]


def logits(model, h):
    out = model.lm_head(h)
    sc = model.args.text.final_logit_softcapping
    out = mx.tanh(out.astype(mx.float32) / sc) * sc
    return out[..., : model.args.text.unpadded_vocab_size]


def compare(model, a, b):
    da = (a.astype(mx.float32) - b.astype(mx.float32))
    rel = (mx.sqrt((da * da).sum(-1)) / mx.sqrt((b.astype(mx.float32) ** 2).sum(-1))).mean().item()
    rows = mx.arange(0, a.shape[0], 4 if a.shape[0] > 512 else 1)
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


def decode_itl(model, ids, d, fused, n=48):
    """ms per token of generate_step after a d-token prefill (fused prefill in both cases)."""
    from mlx_lm.generate import generate_step
    lm = model.model.language_model
    F.patch_call()
    cache = make_prompt_cache(model)
    for i in range(0, d, 2048):
        mx.eval(lm(mx.array(ids[i:min(d, i + 2048)])[None], cache=cache))
    (F.patch_call if fused else F.unpatch)()
    k, t0 = 0, None
    for _ in generate_step(mx.array(ids[d:d + 1]), model, max_tokens=n + 1, prompt_cache=cache):
        k += 1
        if k == 2:
            t0 = time.perf_counter()
    return (time.perf_counter() - t0) / (k - 2)


def to_dtype(model, dtype):
    """Cast every float parameter (not the quantized expert weights/scales) to dtype."""
    from mlx.utils import tree_map
    model.update(tree_map(lambda a: a.astype(dtype) if a.dtype in (mx.bfloat16, mx.float32) else a,
                          model.parameters()))


def vs_truth(model, truth, cands):
    """KL(truth || cand) and top-1 agreement with the truth, every 4th position."""
    out = {}
    for name, h in cands.items():
        rows = mx.arange(0, h.shape[0], 4 if h.shape[0] > 512 else 1)
        top, kl, n = 0, 0.0, 0
        for i in range(0, rows.size, 128):
            r = rows[i:i + 128]
            lt, lc = logits(model, truth[r]), logits(model, h[r].astype(mx.float32))
            pt = mx.softmax(lt, -1)
            kl += (pt * (mx.log(pt + 1e-30) - (lc - mx.logsumexp(lc, -1, keepdims=True)))).sum().item()
            top += (lt.argmax(-1) == lc.argmax(-1)).sum().item()
            n += r.size
        out[name] = {"kl_vs_fp32": kl / n, "top1_vs_fp32": top / n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--depths", default="0,8192")
    ap.add_argument("--decode", action="store_true", help="gate the L=1 path instead")
    ap.add_argument("--time-decode", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--truth", action="store_true",
                    help="gate against an fp32 reference model (stock path, float params in fp32)")
    ap.add_argument("--variants", default="", help="with --truth: stock_attn, stock_moe")
    args = ap.parse_args()
    model, tok = load(str(MODEL))
    ids = corpus(tok, 40_000)
    F.patch(model)
    res = {}
    if args.truth:
        n_ctx, n_dec = 2048, 384
        seq = ids[:2048]
        F.unpatch()
        c = {"stock_prefill": hidden(model, seq, 2048), "stock_decode": decode_hidden(model, ids, n_ctx, n_dec)}
        F.patch_call()
        c["fused_prefill"] = hidden(model, seq, 2048)
        c["fused_decode"] = decode_hidden(model, ids, n_ctx, n_dec)
        for v in args.variants.split(",") if args.variants else []:
            saved = (F.NAX_MIN_L, F.DECODE_MOE_MAX_L, set(F.ABLATE))
            if v == "stock_attn":       # stock attention kernels in the fused path
                F.NAX_MIN_L = 1 << 30
                F.ABLATE.add("dec_attn")
            elif v == "stock_moe":
                F.DECODE_MOE_MAX_L = 0
            c[f"fused_prefill_{v}"] = hidden(model, seq, 2048)
            c[f"fused_decode_{v}"] = decode_hidden(model, ids, n_ctx, n_dec)
            F.NAX_MIN_L, F.DECODE_MOE_MAX_L = saved[0], saved[1]
            F.ABLATE.clear(); F.ABLATE.update(saved[2])
        mx.eval(c)
        F.unpatch()
        to_dtype(model, mx.float32)
        lm = model.model.language_model
        tp = hidden(model, seq, 2048)
        cache = make_prompt_cache(model)
        mx.eval(lm(mx.array(ids[:n_ctx])[None], cache=cache))
        td = []
        for t in ids[n_ctx:n_ctx + n_dec]:
            h = lm(mx.array([[t]]), cache=cache)
            mx.eval(h)
            td.append(h[0])
        td = mx.concatenate(td)
        res.update(vs_truth(model, tp, {k: v for k, v in c.items() if "prefill" in k}))
        res.update(vs_truth(model, td, {k: v for k, v in c.items() if "decode" in k}))
        for k, v in res.items():
            print(f"{k:16s} " + "  ".join(f"{a} {b:.6g}" for a, b in v.items()), flush=True)
    elif args.decode:
        n_ctx, n_dec = 2048, 128
        F.unpatch()
        ref = decode_hidden(model, ids, n_ctx, n_dec)
        refc = chunk_hidden(model, ids, n_ctx, n_dec)
        F.patch_call()
        fused = decode_hidden(model, ids, n_ctx, n_dec)
        res["stock_chunk_vs_stock_decode"] = compare(model, refc, ref)
        res["fused_decode_vs_stock_decode"] = compare(model, fused, ref)
        for k, v in res.items():
            print(f"{k:30s} " + "  ".join(f"{a} {b:.6g}" for a, b in v.items()), flush=True)
    elif not args.no_check:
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
    if args.time_decode:
        for d in map(int, args.depths.split(",")):
            ts = {"stock": [], "fused": []}
            for rnd in range(args.rounds):
                for name in ("stock", "fused"):
                    ts[name].append(decode_itl(model, ids, max(d, 1), name == "fused"))
            for name, v in ts.items():
                print(f"decode d={d:5d} {name:5s}: {min(v)*1e3:6.2f} ms/token  all {[round(x*1e3, 2) for x in v]}", flush=True)
            res[f"decode_d{d}"] = ts
    p = ROOT / "results/inkling_prefill_check.json"
    p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
