"""SSD expert offload, real runtime: decode speed and exactness vs expert RAM budget.

Prefill a real-text prompt, then greedy-decode N tokens with generate_step (fused kernels,
int8 global KV). Configs: everything resident (reference), and kernels/inkling_offload.py
with either the looped core pinned (layers 6-17 resident, 12 streamed visits per token)
or every layer streamed (48). The expert file is read uncached (F_NOCACHE; written with
F_NOCACHE so its pages never enter the file cache).

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_offload_decode [--tokens 96]
"""

import argparse
import gc
import json
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

from kernels import inkling_prefill as F
from kernels.inkling_kvq import quantize_global_caches
from kernels.inkling_offload import ExpertCache, repack

from .inkling_prefill_profile import MODEL, ROOT, corpus

EXPERTS = ROOT / "data/inkling/experts.bin"
CORE = range(6, 18)
CORE_GB = 12 * 128 * 4.478976e-3


def run(cfg, ids, n):
    model, _ = load(str(MODEL))
    F.patch(model)
    oc = None
    if cfg["policy"] != "resident":
        streamed = [l for l in range(24) if cfg["policy"] == "all" or l not in CORE]
        pool_gb = cfg["experts_gb"] - (CORE_GB if cfg["policy"] == "core_pin" else 0)
        oc = ExpertCache(model, EXPERTS, streamed, pool_gb)
        oc.install(model)
    gc.collect()
    mx.clear_cache()
    cache = quantize_global_caches(make_prompt_cache(model))
    lm = model.model.language_model
    pre, last = [], None
    for i in range(0, len(ids) - 1, 2048):
        mx.synchronize()
        t = time.perf_counter()
        h = lm(mx.array(ids[i:min(len(ids) - 1, i + 2048)])[None], cache=cache)
        mx.eval(h)
        pre.append(time.perf_counter() - t)
        last = h[0, -64:].astype(mx.float32)
    pstats = dict(oc.stats) if oc is not None else {}
    if oc is not None:
        oc.reset_stats()
    warm = 16
    out, ts = [], []
    for tok, _ in generate_step(mx.array(ids[-1:]), model, max_tokens=n + warm, prompt_cache=cache):
        out.append(int(tok))
        ts.append(time.perf_counter())
        if len(out) == warm and oc is not None:
            oc.reset_stats()
    ms = (ts[-1] - ts[warm - 1]) / n * 1e3
    steady = pre[1:] or pre
    r = {**cfg, "prefill_chunk_s": round(sum(steady) / len(steady), 3), "ms_tok": round(ms, 2),
         "active_GB": round(mx.get_active_memory() / 1e9, 2)}
    if pstats:
        nc = len(pre)
        r.update(pf_GB_chunk=round(pstats["bytes"] / nc / 1e9, 2),
                 pf_wait_s_chunk=round(pstats.get("pf_wait_s", 0) / nc, 3),
                 pf_load_GBps=round(pstats["bytes"] / max(pstats.get("pf_load_s", 1e-9), 1e-9) / 1e9, 2))
    if oc is not None:
        s = oc.stats
        r.update(pool_GB=round(oc.pool_gb, 2), hops_tok=s["visits"] / n, misses_tok=round(s["misses"] / n, 2),
                 ssd_MB_tok=round(s["bytes"] / n / 1e6, 1), io_ms_tok=round(s["io_s"] / n * 1e3, 2),
                 sync_ms_tok=round(s["sync_s"] / n * 1e3, 2),
                 ssd_GBps=round(s["bytes"] / max(s["io_s"], 1e-9) / 1e9, 2))
    del model, cache, oc
    gc.collect()
    mx.clear_cache()
    return r, (out, last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--prompt", type=int, default=4096)
    ap.add_argument("--configs", default="resident,core_pin:12,core_pin:10,core_pin:9,all:10,all:8,all:6")
    a = ap.parse_args()
    if not EXPERTS.exists():
        model, _ = load(str(MODEL), lazy=True)
        t = time.perf_counter()
        repack(model, EXPERTS)
        print(f"repacked experts in {time.perf_counter() - t:.0f} s", flush=True)
        del model
    model_tok = load(str(MODEL), lazy=True)[1]
    ids = corpus(model_tok, 200_000)[100_000:100_000 + a.prompt]
    res, ref = [], None
    for c in a.configs.split(","):
        pol, _, gb = c.partition(":")
        r, out = run({"policy": pol, "experts_gb": float(gb) if gb else 15.67}, ids, a.tokens)
        if ref is None:
            ref = out
        r["same_tokens_as_resident"] = out[0] == ref[0]
        r["prefill_maxdiff"] = (out[1] - ref[1]).abs().max().item()
        print(json.dumps(r), flush=True)
        res.append(r)
    (ROOT / "results/inkling_offload_decode.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
