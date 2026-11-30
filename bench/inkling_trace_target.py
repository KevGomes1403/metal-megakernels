"""Inkling-2-Mini prefill workloads to run under `xctrace record --template 'Metal System Trace'`.

Same region / marker protocol as bench/trace_target.py, so bench/trace_report.py reads it.
Each region is one prefill chunk of real text (hidden states only, as generate_step does).
INK_FUSED=1 traces the fused path (kernels/inkling_prefill.py). INK_MODE=decode traces
16 greedy decode tokens per region instead.

    xcrun xctrace record --template 'Metal System Trace' --output traces/ink_ops.trace \
        --env MLX_MAX_OPS_PER_BUFFER=1 --env PYTHONPATH=$PWD/third_party/mlx-lm-inkling \
        --launch -- $PWD/.venv-dbg/bin/python -m bench.inkling_trace_target traces/ink_ops
    python3 -m bench.trace_report traces/ink_ops --labels
"""

import json
import os
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from .inkling_prefill_profile import CHUNK, MODEL, corpus
from .trace_target import GAP, marker

names = []


def region(name, fn, meta=None):
    mx.synchronize()
    time.sleep(GAP)
    t0 = time.perf_counter_ns()
    fn()
    mx.synchronize()
    names.append({"name": name, "t0": t0, "t1": time.perf_counter_ns(), **(meta or {})})


def main():
    out = sys.argv[1]
    depths = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 8192]
    model, tok = load(str(MODEL))
    lm = model.model.language_model
    if os.environ.get("INK_FUSED"):  # kernels/inkling_prefill.py fused path
        from kernels.inkling_prefill import patch
        patch(model)
    ids = corpus(tok, 40_000)

    def fwd(cache, toks):
        mx.eval(lm(mx.array(toks)[None], cache=cache))

    fwd(make_prompt_cache(model), ids[:CHUNK])
    mode = os.environ.get("INK_MODE", "prefill")
    if mode == "decode":  # 16 greedy tokens per region via generate_step, at each depth
        from mlx_lm.generate import generate_step
        caches = {}
        for d in depths:
            cache = make_prompt_cache(model)
            for j in range(0, d, CHUNK):
                fwd(cache, ids[j:min(d, j + CHUNK)])
            caches[d] = cache
        for d, cache in caches.items():   # warm-up
            for _ in generate_step(mx.array(ids[d:d + 1]), model, max_tokens=4, prompt_cache=cache):
                pass
        t_marker = marker()
        for d, cache in caches.items():
            for r in range(2):
                def go():
                    for _ in generate_step(mx.array(ids[d + 1:d + 2]), model, max_tokens=16, prompt_cache=cache):
                        pass
                region(f"decode@{d}#{r}", go, {"d": d, "tokens": 16})
        mx.synchronize()
        time.sleep(GAP)
        with open(out + ".regions.json", "w") as fh:
            json.dump({"marker_ns": t_marker, "regions": names}, fh, indent=1)
        return
    t_marker = marker()
    for d in depths:
        for r in range(2):
            cache = make_prompt_cache(model)
            base = 7919 * (r + 1)
            for j in range(0, d, CHUNK):
                fwd(cache, ids[base + j:base + j + CHUNK])
            region(f"prefill{CHUNK}@{d}#{r}", lambda: fwd(cache, ids[base + d:base + d + CHUNK]),
                   {"S": CHUNK, "d": d, "tokens": CHUNK})
            del cache
            mx.clear_cache()
    mx.synchronize()
    time.sleep(GAP)
    with open(out + ".regions.json", "w") as fh:
        json.dump({"marker_ns": t_marker, "regions": names}, fh, indent=1)


if __name__ == "__main__":
    main()
