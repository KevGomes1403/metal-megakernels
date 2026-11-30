"""Int8 global KV cache (kernels/inkling_kvq.py): kernel correctness, memory, speed.

1. The real int8 cache + int8 attention kernels must reproduce the quality study's fake
   quantization (bench/inkling_kvquant_quality.py, int8_h128 on global layers): same
   dequantized K/V, so the hidden states should match to kernel rounding.
2. Cache bytes per context length, bf16 vs int8 global layers.
3. Decode ms/token and prefill chunk time at depth, bf16 vs int8 cache (fused path).

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_kvq_check [--depths 8192,32768]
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

from .inkling_kvquant_quality import symq
from .inkling_prefill_profile import MODEL, ROOT, corpus


def make(model, q8):
    c = make_prompt_cache(model)
    return quantize_global_caches(c) if q8 else c


def run(model, ids, n_ctx, n_dec, q8, fake):
    lm = model.model.language_model
    F.KV_FAKEQ = symq(8, 128) if fake else None
    cache = make(model, q8)
    hs = []
    for i in range(0, n_ctx, 2048):
        h = lm(mx.array(ids[i:min(n_ctx, i + 2048)])[None], cache=cache)
        mx.eval(h)
        hs.append(h[0])
    for t in ids[n_ctx:n_ctx + n_dec]:
        h = lm(mx.array([[t]]), cache=cache)
        mx.eval(h)
        hs.append(h[0])
    F.KV_FAKEQ = None
    return mx.concatenate(hs), cache


def cache_bytes(cache):
    tot = 0
    for c in cache:
        kv = c[0]
        if hasattr(kv, "nbytes") and callable(kv.nbytes):
            tot += kv.nbytes()
        elif kv.keys is not None:
            o = min(kv.offset, kv.keys.shape[2])
            tot += 2 * kv.keys[..., :o, :].nbytes
    return tot


def decode_itl(model, ids, d, q8, n=32):
    lm = model.model.language_model
    cache = make(model, q8)
    for i in range(0, d, 2048):
        mx.eval(lm(mx.array(ids[i:min(d, i + 2048)])[None], cache=cache))
    k, t0 = 0, None
    for _ in generate_step(mx.array(ids[d:d + 1]), model, max_tokens=n + 1, prompt_cache=cache):
        k += 1
        if k == 2:
            t0 = time.perf_counter()
    return (time.perf_counter() - t0) / (k - 2), cache_bytes(cache)


def prefill_chunk(model, ids, d, q8):
    lm = model.model.language_model
    cache = make(model, q8)
    for i in range(0, d, 2048):
        mx.eval(lm(mx.array(ids[i:i + 2048])[None], cache=cache))
    mx.synchronize()
    t = time.perf_counter()
    mx.eval(lm(mx.array(ids[d:d + 2048])[None], cache=cache))
    mx.synchronize()
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="8192,32768")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 80_000)
    res = {}
    if not a.no_check:
        fake, _ = run(model, ids, 6144, 64, q8=False, fake=True)
        real, _ = run(model, ids, 6144, 64, q8=True, fake=False)
        for name, sl in (("prefill", slice(0, 6144)), ("decode", slice(6144, None))):
            d = (fake[sl].astype(mx.float32) - real[sl].astype(mx.float32)).abs()
            ref = fake[sl].astype(mx.float32).abs().mean().item()
            res[f"real_vs_fake_{name}"] = {"exact": (d == 0).mean().item(), "mean_abs": d.mean().item(), "mean_ref": ref}
            print(name, res[f"real_vs_fake_{name}"], flush=True)
    for d in map(int, a.depths.split(",")):
        row = {}
        for q8 in (False, True):
            ts, nb = [], 0
            for _ in range(2):
                t, nb = decode_itl(model, ids, d, q8)
                ts.append(t)
            tp = min(prefill_chunk(model, ids, d, q8) for _ in range(2))
            row["int8" if q8 else "bf16"] = {"decode_ms": min(ts) * 1e3, "cache_GB": nb / 1e9, "prefill_chunk_ms": tp * 1e3}
            print(d, "int8" if q8 else "bf16", row["int8" if q8 else "bf16"], flush=True)
        res[f"d{d}"] = row
    (ROOT / "results/inkling_kvq_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
