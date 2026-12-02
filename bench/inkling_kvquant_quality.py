"""Quality cost of KV-cache quantization for Inkling-2-Mini, by context depth.

Prefills SEQ tokens of real text in 2048-token chunks through the fused path, with K and V
quantized and dequantized as they enter the cache (all later queries read them; the chunk's
own queries too, as with a quantized cache). Compares next-token predictions against the
same run with a bf16 cache, at every 2nd position from depth 2048 on:
  dNLL     mean NLL of the true next token, minus the bf16 run's (log ppl ratio)
  KL       KL(bf16 run || quantized run), nats
  top1     agreement of the argmax
Reference noise: stock MLX vs the fused path, both with a bf16 cache.

Formats are MLX's mx.quantize modes on the 128-dim head vectors (bits per value incl. scales):
  affine8 g64 (8.5), mxfp8 (8.25), affine4 g64 (4.5), affine4 g32 (5), nvfp4 (4.5), mxfp4 (4.25);
  symmetric absmax with fp32 scales: int8_h128 (8.25), int4_g32 (5), int4_g16 (6);
  real_int8: the implementation (kernels/inkling/kvq.py: int8_h128 cache, int8 MMA kernels).

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_kvquant_quality [--seq 16384]
"""

import argparse
import json

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from kernels.inkling import prefill as F

from .inkling_prefill_profile import MODEL, ROOT, corpus

FORMATS = {
    "affine8_g64": dict(group_size=64, bits=8, mode="affine"),
    "mxfp8": dict(group_size=32, bits=8, mode="mxfp8"),
    "affine4_g64": dict(group_size=64, bits=4, mode="affine"),
    "affine4_g32": dict(group_size=32, bits=4, mode="affine"),
    "nvfp4": dict(group_size=16, bits=4, mode="nvfp4"),
    "mxfp4": dict(group_size=32, bits=4, mode="mxfp4"),
}


def symq(bits, group):
    """Symmetric absmax, one fp32 scale per `group` values (q in [-(2^(b-1)-1), 2^(b-1)-1])."""
    qmax = 2 ** (bits - 1) - 1

    def f(x):
        xs = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group)
        s = mx.max(mx.abs(xs), axis=-1, keepdims=True) / qmax
        s = mx.where(s == 0, 1.0, s)
        q = mx.clip(mx.round(xs / s), -qmax, qmax)
        return (q * s).reshape(x.shape).astype(x.dtype)
    return f


SYM = {"int8_h128": (8, 128), "int4_g32": (4, 32), "int4_g16": (4, 16)}   # 8.25, 5, 6 bits


def fakeq(fmt):
    if fmt in SYM:
        return symq(*SYM[fmt])
    kw = FORMATS[fmt]

    def f(x):
        q = mx.quantize(x, **kw)
        return mx.dequantize(*q, **kw, dtype=x.dtype)
    return f


def docs_corpus(tok, n):
    ids = []
    for root in (ROOT / "third_party/llama.cpp/docs", ROOT / "third_party/mlx/docs"):
        for f in sorted([*root.rglob("*.md"), *root.rglob("*.rst")]):
            ids += tok.encode(f"\n\n# {f.name}\n\n" + f.read_text(errors="ignore"))
            if len(ids) >= n:
                return ids[:n]
    return ids


REAL_INT8 = {"v": False}   # use the real int8 global cache (kernels/inkling/kvq.py)


def hidden(model, ids):
    lm = model.model.language_model
    cache = make_prompt_cache(model)
    if REAL_INT8["v"]:
        from kernels.inkling.kvq import quantize_global_caches
        quantize_global_caches(cache)
    hs = []
    for i in range(0, len(ids), 2048):
        h = lm(mx.array(ids[i:i + 2048])[None], cache=cache)
        mx.eval(h)
        hs.append(h[0])
    return mx.concatenate(hs)


def logprobs(model, h):
    out = model.lm_head(h)
    sc = model.args.text.final_logit_softcapping
    out = mx.tanh(out.astype(mx.float32) / sc) * sc
    out = out[..., : model.args.text.unpadded_vocab_size]
    return out - mx.logsumexp(out, -1, keepdims=True)


def compare(model, ref, h, ids, buckets):
    res = {}
    tgt = mx.array(ids[1:] + [0])
    for lo, hi in buckets:
        rows = mx.arange(lo, min(hi, len(ids) - 1), 2)
        dn, kl, top, n = 0.0, 0.0, 0, 0
        for i in range(0, rows.size, 256):
            r = rows[i:i + 256]
            la, lb = logprobs(model, ref[r]), logprobs(model, h[r])
            t = tgt[r]
            dn += (mx.take_along_axis(la, t[:, None], 1) - mx.take_along_axis(lb, t[:, None], 1)).sum().item()
            kl += (mx.exp(la) * (la - lb)).sum().item()
            top += (la.argmax(-1) == lb.argmax(-1)).sum().item()
            n += r.size
        res[f"{lo // 1024}-{hi // 1024}K"] = {"dNLL": dn / n, "KL": kl / n, "top1": top / n}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=16384)
    ap.add_argument("--formats", default=",".join(FORMATS))
    ap.add_argument("--out", default="results/inkling_kvquant_quality.json")
    ap.add_argument("--global-only", action="store_true")
    a = ap.parse_args()
    model, tok = load(str(MODEL))
    F.patch(model)
    S = a.seq
    buckets = [(b, 2 * b) for b in (2048, 4096, 8192, 16384, 32768) if b < S]
    texts = {"code": corpus(tok, 200_000)[50_000:50_000 + S], "docs": docs_corpus(tok, 60_000)[:S]}
    out = {}
    for dom, ids in texts.items():
        F.unpatch()
        stock = hidden(model, ids)
        F.patch_call()
        ref = hidden(model, ids)
        mx.eval(stock, ref)
        out[dom] = {"stock_vs_fused_bf16 (noise)": compare(model, ref, stock, ids, buckets)}
        for fmt in a.formats.split(","):
            for swa in ((False,) if a.global_only or fmt == "real_int8" else (False, True)):
                if fmt == "real_int8":
                    REAL_INT8["v"] = True
                else:
                    F.KV_FAKEQ, F.KV_FAKEQ_SWA = fakeq(fmt), swa
                h = hidden(model, ids)
                F.KV_FAKEQ = None
                REAL_INT8["v"] = False
                key = f"{fmt}{'_all' if swa else '_global'}"
                out[dom][key] = compare(model, ref, h, ids, buckets)
                print(dom, key, json.dumps(out[dom][key]), flush=True)
        print(dom, "noise", json.dumps(out[dom]["stock_vs_fused_bf16 (noise)"]), flush=True)
        (ROOT / a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
