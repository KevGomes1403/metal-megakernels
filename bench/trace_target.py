"""Workloads to run under `xctrace record --template 'Metal System Trace'`.

Each measured region is separated by >=0.6s of GPU idle so the parser can split the
timeline. Each region's perf_counter start/end goes to <out>.regions.json, together
with an isolated marker kernel used to align the CPU clock with trace time.

Run via bench/trace_run.sh, e.g.
    MLX_MAX_OPS_PER_BUFFER=1 .venv-dbg/bin/python -m bench.trace_target traces/x  # per-op labels
    .venv/bin/python -m bench.trace_target traces/x                                 # stock timeline
"""

import json
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL

GAP = 0.6
names = []


def region(name, fn, meta=None):
    mx.synchronize()
    time.sleep(GAP)
    t0 = time.perf_counter_ns()
    fn()
    mx.synchronize()
    names.append({"name": name, "t0": t0, "t1": time.perf_counter_ns(), **(meta or {})})


def marker():
    """One tiny kernel isolated by 2s of GPU idle on each side; the report uses it to
    align perf_counter (mach_absolute_time) with trace time."""
    mx.synchronize()
    time.sleep(2.0)
    t = time.perf_counter_ns()
    mx.eval(mx.zeros((1,)) + 1)
    mx.synchronize()
    time.sleep(2.0)
    return t


def main():
    out = sys.argv[1]
    which = sys.argv[2].split(",") if len(sys.argv) > 2 else ["decode", "midfill", "prefill"]
    model, tok = load(str(MODEL))
    ids = corpus_tokens(tok, 20000)

    def fwd(cache, toks):
        mx.eval(model(mx.array(toks)[None], cache=cache)[:, -1])

    # warm up every shape we'll trace (kernel JIT/compile happens outside measured regions)
    for n in (8, 16, 32, 63, 64, 128, 256, 512):
        fwd(make_prompt_cache(model), ids[:n])

    t_marker = marker()

    def decode_reps(cache, tag, n_tok=16, reps=3):
        for r in range(reps):
            def go():
                for _ in generate_step(mx.array(ids[15000:15001]), model, max_tokens=n_tok, prompt_cache=cache):
                    pass
            region(f"decode@{tag}#{r}", go, {"tokens": n_tok + 1})
            trim_prompt_cache(cache, n_tok + 1)

    if "decode" in which:
        for depth in (512, 16384):
            cache = make_prompt_cache(model)
            for i in range(0, depth, 2048):
                fwd(cache, ids[i:min(depth, i + 2048)])
            decode_reps(cache, f"{depth}")
            del cache

    if "midfill" in which:
        for S in (64, 63, 16):
            for r in range(3):
                region(f"fwd{S}@0#{r}", lambda S=S: fwd(make_prompt_cache(model), ids[1000:1000 + S]), {"S": S})
        for r in range(3):
            def ttft():
                c = make_prompt_cache(model)
                for _ in generate_step(mx.array(ids[1000:1064]), model, max_tokens=1, prompt_cache=c):
                    break
            region(f"generate_step64@0#{r}", ttft, {"S": 64})

    if "midsweep" in which:  # S where the MoE share was only inferred from wall time
        for S in (8, 32, 128, 256):
            for r in range(3):
                region(f"fwd{S}@0#{r}", lambda S=S: fwd(make_prompt_cache(model), ids[1000:1000 + S]), {"S": S})

    if "prefill" in which:
        for r in range(2):
            region(f"fwd4096@0#{r}", lambda: fwd(make_prompt_cache(model), ids[:4096]), {"S": 4096})

    mx.synchronize()
    time.sleep(GAP)
    with open(out + ".regions.json", "w") as fh:
        json.dump({"marker_ns": t_marker, "regions": names}, fh, indent=1)


if __name__ == "__main__":
    main()
