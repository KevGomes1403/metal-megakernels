"""Inkling-2-Mini at 128K context on a 32 GB M5: bf16 vs int8 global KV cache.

One pass per cache type over the same ~128K tokens of real text (llama.cpp sources) with a
passkey sentence placed early and a recall prompt at the end:
  * prefill time (2048-token chunks, fused path), cache bytes, peak GPU memory
  * passkey recall: greedy continuation after the recall prompt
  * decode ms/token at 128K
  * quality at depth: int8 vs bf16 next-token predictions on the last 8K positions
    (KL, dNLL of the true token, top-1 agreement)

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_128k [--ctx 131072]
"""

import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

from kernels import inkling_prefill as F
from kernels.inkling_kvq import quantize_global_caches

from .inkling_kvq_check import cache_bytes
from .inkling_kvquant_quality import logprobs
from .inkling_prefill_profile import MODEL, ROOT, corpus

PASSKEY = "58217"


def build(tok, n):
    head = tok.encode("// NOTE TO READER: the secret passkey is " + PASSKEY + ". Remember it; you will be asked for it.\n")
    tail = tok.encode("\n// QUESTION: what was the secret passkey given in the note at the start of this file?\n"
                      "// ANSWER: the secret passkey is ")
    body = corpus(tok, 600_000)[4096:]
    filler = body[: n - len(head) - len(tail) - 2048]
    return filler[:2048] + head + filler[2048:] + tail


def run(model, ids, q8, keep):
    lm = model.model.language_model
    cache = make_prompt_cache(model)
    if q8:
        quantize_global_caches(cache)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    tail_h = []
    n = len(ids)
    for i in range(0, n - 1, 2048):
        h = lm(mx.array(ids[i:min(n - 1, i + 2048)])[None], cache=cache)
        mx.eval(h)
        if i + 2048 > n - 1 - keep:
            tail_h.append(h[0])
    t_pre = time.perf_counter() - t0
    hid = mx.concatenate(tail_h)[-(keep - 1):]
    mx.eval(hid)
    out, times = [], []
    for tok, _ in generate_step(mx.array(ids[-1:]), model, max_tokens=40, prompt_cache=cache):
        out.append(int(tok))
        times.append(time.perf_counter())
    itl = (times[-1] - times[8]) / (len(times) - 9)
    return {"prefill_s": t_pre, "cache_GB": cache_bytes(cache) / 1e9, "peak_GB": mx.get_peak_memory() / 1e9,
            "decode_ms": itl * 1e3, "out_ids": out}, hid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=131072)
    a = ap.parse_args()
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = build(tok, a.ctx)
    keep = 8192
    res = {"ctx": len(ids)}
    hs = {}
    for name, q8 in (("bf16", False), ("int8", True)):
        r, hs[name] = run(model, ids, q8, keep)
        text = tok.decode(r.pop("out_ids"))
        r["answer"] = text[:60]
        r["passkey_recalled"] = PASSKEY in text[:12]
        res[name] = r
        print(name, json.dumps(r), flush=True)
    # quality at depth: positions len-keep .. len-2 predict the next token
    tgt = mx.array(ids[-(keep - 1):])
    dn, kl, top, cnt = 0.0, 0.0, 0, 0
    for i in range(0, keep - 1, 256):
        la, lb = logprobs(model, hs["bf16"][i:i + 256]), logprobs(model, hs["int8"][i:i + 256])
        t = tgt[i:i + 256]
        dn += (mx.take_along_axis(la, t[:, None], 1) - mx.take_along_axis(lb, t[:, None], 1)).sum().item()
        kl += (mx.exp(la) * (la - lb)).sum().item()
        top += (la.argmax(-1) == lb.argmax(-1)).sum().item()
        cnt += t.size
    res["int8_vs_bf16_last8K"] = {"dNLL": dn / cnt, "KL": kl / cnt, "top1": top / cnt}
    print("quality", json.dumps(res["int8_vs_bf16_last8K"]), flush=True)
    (ROOT / "results/inkling_128k.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
