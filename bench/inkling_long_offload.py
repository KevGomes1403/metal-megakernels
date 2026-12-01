"""Inkling-2-Mini past the resident-memory limit: long context with SSD expert offload.

Same passkey setup as bench/inkling_128k.py (real llama.cpp source, passkey ~2K tokens in,
recall prompt at the end), int8 global KV cache, fused kernels, and
kernels/inkling_offload.py with the looped core resident and the prelude/coda experts
streamed from SSD through a fixed RAM pool. Offload is bit-exact (bench/inkling_offload_decode.py),
so the run shows what fits, how fast, and that recall survives.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_long_offload --ctx 524288 --experts-gb 11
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
from kernels.inkling_offload import ExpertCache

from .inkling_128k import PASSKEY, build
from .inkling_kvq_check import cache_bytes
from .inkling_offload_decode import CORE, CORE_GB, EXPERTS
from .inkling_prefill_profile import MODEL, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=524288)
    ap.add_argument("--experts-gb", type=float, default=11.0)
    ap.add_argument("--policy", default="core_pin", choices=["core_pin", "all", "resident"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, tok = load(str(MODEL))
    F.patch(model)
    oc = None
    if a.policy != "resident":
        streamed = [l for l in range(24) if a.policy == "all" or l not in CORE]
        oc = ExpertCache(model, EXPERTS, streamed, a.experts_gb - (CORE_GB if a.policy == "core_pin" else 0))
        oc.install(model)
    mx.clear_cache()
    ids = build(tok, a.ctx)
    lm = model.model.language_model
    cache = quantize_global_caches(make_prompt_cache(model))
    mx.reset_peak_memory()
    res = {"ctx": len(ids), "policy": a.policy, "experts_GB": a.experts_gb,
           "pool_GB": oc.pool_gb if oc else 0.0, "active_after_load_GB": mx.get_active_memory() / 1e9}
    print(json.dumps(res), flush=True)
    t0 = time.perf_counter()
    n = len(ids)
    for k, i in enumerate(range(0, n - 1, 2048)):
        mx.eval(lm(mx.array(ids[i:min(n - 1, i + 2048)])[None], cache=cache))
        if k % 16 == 15:
            el = time.perf_counter() - t0
            print(f"prefill {i + 2048:>7d} tok  {el:7.0f} s  {(i + 2048) / el:5.0f} tok/s  "
                  f"peak {mx.get_peak_memory() / 1e9:5.2f} GB  ssd {oc.stats['bytes'] / 1e9 if oc else 0:7.0f} GB  "
                  f"stall {oc.stats.get('pf_wait_s', 0) if oc else 0:5.0f} s", flush=True)
    res["prefill_s"] = time.perf_counter() - t0
    res["prefill_peak_GB"] = mx.get_peak_memory() / 1e9
    res["kv_GB"] = cache_bytes(cache) / 1e9
    if oc:
        res["prefill_ssd_GB"] = oc.stats["bytes"] / 1e9
        res["prefill_stall_s"] = oc.stats.get("pf_wait_s", 0)
        oc.reset_stats()
    out, times = [], []
    for t, _ in generate_step(mx.array(ids[-1:]), model, max_tokens=40, prompt_cache=cache):
        out.append(int(t))
        times.append(time.perf_counter())
    res["decode_ms"] = (times[-1] - times[8]) / (len(times) - 9) * 1e3
    res["peak_GB"] = mx.get_peak_memory() / 1e9
    text = tok.decode(out)
    res["answer"] = text[:60]
    res["passkey_recalled"] = PASSKEY in text[:12]
    if oc:
        s = oc.stats
        res["decode_misses_tok"] = s["misses"] / len(out)
        res["decode_ssd_MB_tok"] = s["bytes"] / len(out) / 1e6
    print(json.dumps(res), flush=True)
    out_path = a.out or f"results/inkling_long_{a.ctx // 1024}k_{a.policy}.json"
    (ROOT / out_path).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
