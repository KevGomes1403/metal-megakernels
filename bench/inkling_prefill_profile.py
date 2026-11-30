"""Where does Inkling-2-Mini prefill time go in MLX? Per-component breakdown vs floor.

Runs one prefill chunk of S real-text tokens at cache depth d on the real model
(mlx-lm PR #2086, NVFP4 experts, bf16 attention). Each component is timed
exclusively, with mx.eval barriers on its inputs and outputs (nested components are
subtracted from their parent). The same chunk is also run without barriers; the
breakdown is rescaled to that true time and the barrier overhead is reported.

Floors (13.5 TFLOP/s bf16 matrix units, 128 GB/s; max of compute and bytes):
  experts   2 * 8 * (2304*2304 + 1152*2304) FLOP per token per layer pass, 48 passes;
            bytes = the expert slices touched in each pass
  attn_proj q,k,v,r,o,gate,sink: 26.9M params per pass
  attn_core 4*24*128 FLOP per (query, visible key) per pass; 40 SWA passes (window
            1024), 8 global passes (all keys)

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_prefill_profile
"""

import collections
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.inkling2 import layers as Lm

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "data/inkling/hf"
PEAK, BW = 13.5e12, 128e9
CHUNK = 2048
EXPERT_BYTES_ALL = 0.653e9 * 48   # NVFP4 (+4 FP8 layers) experts per stored layer x 48 passes

T = collections.defaultdict(float)
N = collections.Counter()
STACK = []
ON = {"v": False}


def arrays(x):
    if isinstance(x, mx.array):
        return [x]
    if isinstance(x, (list, tuple)):
        return [a for y in x for a in arrays(y)]
    if isinstance(x, dict):
        return [a for y in x.values() for a in arrays(y)]
    return []


def timed(name, fn):
    def f(*a, **k):
        if not ON["v"]:
            return fn(*a, **k)
        mx.eval(arrays(a) + arrays(k))
        STACK.append(0.0)
        t = time.perf_counter()
        out = fn(*a, **k)
        mx.eval(arrays(out))
        dt = time.perf_counter() - t
        inner = STACK.pop()
        T[name] += dt - inner
        N[name] += 1
        if STACK:
            STACK[-1] += dt
        return out
    return f


def patch():
    for cls, name in ((Lm.SlidingAttention, "swa_attn_proj+misc"), (Lm.FullAttention, "global_attn_proj+misc"),
                      (Lm.TopKRouter, "router"), (Lm.Experts, "experts"), (Lm.MessageGate, "loop_msg_gate"),
                      (Lm.ShortConvolution, "sconv"), (Lm.DynamicShortConvolution, "sconv")):
        cls.__call__ = timed(name, cls.__call__)
    Lm.relative_attention = timed("attn_core", Lm.relative_attention)
    Lm._depth_attention = timed("depth_attn", Lm._depth_attention)


def corpus(tok, n):
    src = ROOT / "third_party/llama.cpp"
    ids = []
    for f in sorted([*src.glob("src/*.cpp"), *src.glob("ggml/src/*.c"), *src.glob("tools/server/*.cpp")]):
        ids += tok.encode(f"\n// FILE: {f.relative_to(src)}\n" + f.read_text(errors="ignore"))
        if len(ids) >= n:
            return ids[:n]


def forward(model, cache, toks):
    # Hidden states only: generate_step never evaluates the logits of a prefill chunk.
    h = model.model.language_model(mx.array(toks)[None], cache=cache)
    mx.eval(h)
    return h


def floors(model, S, d, touched):
    passes = 48
    fl = {}
    fl["experts"] = max(2 * 8 * (2304 * 2304 + 1152 * 2304) * S * passes / PEAK, touched / BW)
    fl["attn_proj"] = 2 * 26.9e6 * S * passes / PEAK
    # mean visible keys per query
    swa = sum(min(1024, d + i + 1) for i in range(S)) / S
    glob = d + (S + 1) / 2
    fl["attn_core"] = 4 * 24 * 128 * S * (40 * swa + 8 * glob) / PEAK
    return fl


def run(model, ids, S, d, reps=2):
    out = {"S": S, "d": d}
    true_t = []
    for rep in range(reps):
        for barrier in (False, True):
            cache = make_prompt_cache(model)
            base = 7919 * (rep + 1) + (S + d)
            pre = ids[base:base + d]
            for j in range(0, d, CHUNK):
                forward(model, cache, pre[j:j + CHUNK])
            chunk = ids[base + d:base + d + S]
            mx.synchronize()
            if barrier:
                T.clear(); N.clear(); ON["v"] = True
            t = time.perf_counter()
            forward(model, cache, chunk)
            mx.synchronize()
            dt = time.perf_counter() - t
            ON["v"] = False
            if barrier:
                out.setdefault("barrier_s", []).append(dt)
                out.setdefault("parts", []).append(dict(T))
            else:
                true_t.append(dt)
            del cache
            mx.clear_cache()
    out["true_s"] = true_t
    tt = min(true_t)
    bt = min(out["barrier_s"])
    parts = out["parts"][out["barrier_s"].index(bt)]
    timed_sum = sum(parts.values())
    parts["other (norms, residual, embed, glue)"] = bt - timed_sum
    scale = tt / bt
    fl = floors(model, S, d, EXPERT_BYTES_ALL)  # upper bound: every expert read in every pass
    print(f"\nS={S} d={d}: true {tt*1e3:.0f} ms ({S/tt:.0f} tok/s), with barriers {bt*1e3:.0f} ms "
          f"(x{bt/tt:.2f}); floor sum {sum(fl.values())*1e3:.0f} ms ({S/sum(fl.values()):.0f} tok/s)")
    groups = {"experts": ["experts"], "router": ["router"], "attn_core": ["attn_core"],
              "attn_proj": ["swa_attn_proj+misc", "global_attn_proj+misc"]}
    for k, v in sorted(parts.items(), key=lambda x: -x[1]):
        g = next((gk for gk, gv in groups.items() if k in gv), None)
        flo = fl.get(g) if g in ("experts", "attn_core") else None
        print(f"  {k:40s} {v*scale*1e3:8.1f} ms  {100*v/bt:5.1f}%" + (f"   floor {flo*1e3:7.1f} ms  x{v*scale/flo:.2f}" if flo else ""))
    pj = (parts.get("swa_attn_proj+misc", 0) + parts.get("global_attn_proj+misc", 0)) * scale
    print(f"  {'attn_proj (swa+global) vs floor':40s} {pj*1e3:8.1f} ms          floor {fl['attn_proj']*1e3:7.1f} ms  x{pj/fl['attn_proj']:.2f}")
    out["floors_s"] = fl
    out["scaled_parts_s"] = {k: v * scale for k, v in parts.items()}
    return out


def main():
    model, tok = load(str(MODEL))
    ids = corpus(tok, 120_000)
    patch()
    forward(model, make_prompt_cache(model), ids[:2048])   # warm-up / compile
    forward(model, make_prompt_cache(model), ids[:512])
    configs = [(2048, 0), (2048, 8192), (512, 8192)] if len(sys.argv) < 2 else \
        [tuple(map(int, c.split("@"))) for c in sys.argv[1].split(",")]
    res = [run(model, ids, S, d) for S, d in configs]
    p = ROOT / "results/inkling_prefill_profile_mlx.json"
    p.write_text(json.dumps(res, indent=1))
    print("->", p)


if __name__ == "__main__":
    main()
