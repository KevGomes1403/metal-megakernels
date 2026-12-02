"""M0a: who benefits from a megakernel? Stock mlx_lm decode vs its floor, for any mlx_lm model.

    uv run python -m bench.mk_m0a <model_dir> [tag]

Floor bytes per token, from safetensors headers + the live cache (no formulas per architecture):
  weights   every tensor except vision_tower and the embedding table (one row, negligible);
            tied-embedding models read the whole table; routed experts (`switch_mlp`) count
            num_experts_per_tok / num_experts of their bytes (batch 1 = exactly top-k distinct)
  state     recurrent/conv states (ArraysCache) are read and written every token: 2 x bytes
  kv        full-attention KV read: per-token bytes x depth
Bandwidth 128 GB/s (results/bandwidth.json).

Measures pipelined ITL (`generate_step` as shipped) and synchronous ITL (eval each token), at
several depths, 3 interleaved reps, best median. Also counts GPU primitives in one decode graph.
"""

import json
import re
import statistics
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import ArraysCache, make_prompt_cache

from .common import save
from .e2e_mlx import corpus_tokens

ROOT = Path(__file__).resolve().parent.parent
BW = 128e9
DEPTHS = (64, 512, 2048)
N_DEC = 96
DT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I32": 4, "U8": 1}
# primitives that only change shape/strides: no GPU work of their own
VIEWS = {"Reshape", "Squeeze", "Transpose", "Broadcast", "Flatten", "Unflatten", "ExpandDims", "AsStrided",
         "Slice", "Full", "AsType", "StopGradient", "View", "Contiguous"}


def weight_bytes(model_dir, cfg):
    tc = cfg.get("text_config", cfg)
    topk = tc.get("num_experts_per_tok", 1)
    nexp = tc.get("num_experts", tc.get("n_routed_experts", 1))
    tensors = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name, meta in hdr.items():
            if name != "__metadata__":
                numel = 1
                for d in meta["shape"]:
                    numel *= d
                tensors[name] = numel * DT_BYTES[meta["dtype"]]
    tied = not any(k.startswith(("lm_head", "language_model.lm_head")) for k in tensors)
    cats = {"experts": 0, "dense": 0, "head": 0}
    for name, b in tensors.items():
        if "vision_tower" in name:
            continue
        if "embed_tokens" in name:
            if tied:
                cats["head"] += b
            continue
        cats["experts" if "switch_mlp" in name else "dense"] += b
    total = cats["dense"] + cats["head"] + cats["experts"] * topk / nexp
    return total, cats


def cache_bytes(cache, depth):
    """(state bytes read+written per token, KV bytes per cached token)."""
    state, kv_total, n_kv = 0, 0, 0
    for c in cache:
        if isinstance(c, ArraysCache):
            state += 2 * sum(a.nbytes for a in c.cache if a is not None)
        elif hasattr(c, "keys") and c.keys is not None:
            kv_total += c.keys[..., : c.offset, :].nbytes + c.values[..., : c.offset, :].nbytes
            n_kv += 1
    return state, kv_total / max(depth, 1)


def count_primitives(model, cache):
    y = mx.array([[1000]])
    out = model(y, cache=cache)
    p = ROOT / "traces" / "m0a_graph.dot"
    p.parent.mkdir(exist_ok=True)
    mx.export_to_dot(str(p), out)
    kinds = {}
    for lab in re.findall(r'label ="([^"]*)"', p.read_text()):
        kinds[lab] = kinds.get(lab, 0) + 1
    mx.eval(out)
    return kinds


def prefill(model, ids, depth):
    cache = make_prompt_cache(model)
    for i in range(0, depth, 512):
        model(mx.array(ids[i : min(i + 512, depth)])[None], cache=cache)
        mx.eval([c.state for c in cache])
    return cache


def itl_pipelined(model, ids, depth):
    cache = make_prompt_cache(model)
    t = []
    for _ in generate_step(mx.array(ids[:depth]), model, max_tokens=N_DEC, prompt_cache=cache):
        t.append(time.perf_counter())
    mx.synchronize()
    return sorted(b - a for a, b in zip(t, t[1:]))[2:]


def itl_sync(model, ids, depth):
    cache = prefill(model, ids, depth)
    y = mx.array([1000])
    gaps = []
    for _ in range(N_DEC):
        t = time.perf_counter()
        y = mx.argmax(model(y[:, None], cache=cache)[:, -1], axis=-1)
        mx.eval(y)
        gaps.append(time.perf_counter() - t)
    return sorted(gaps)[2:]


def stat(g):
    return {"median_ms": statistics.median(g) * 1e3, "min_ms": g[0] * 1e3, "p90_ms": g[int(0.9 * (len(g) - 1))] * 1e3}


def main():
    model_dir = Path(sys.argv[1]).resolve()
    tag = sys.argv[2] if len(sys.argv) > 2 else model_dir.name
    model, tok = load(str(model_dir))
    cfg = json.loads((model_dir / "config.json").read_text())
    ids = corpus_tokens(tok, max(DEPTHS))
    wb, cats = weight_bytes(model_dir, cfg)
    print(f"{tag}: weights read/token {wb/1e9:.3f} GB (dense {cats['dense']/1e9:.2f}, head {cats['head']/1e9:.2f}, "
          f"experts total {cats['experts']/1e9:.2f}) -> {wb/BW*1e3:.2f} ms")
    res = {"model": tag, "weight_bytes": wb, "weight_cats": cats, "bw": BW, "depths": {}}

    kinds = count_primitives(model, prefill(model, ids, 64))
    n_prim = sum(v for k, v in kinds.items() if k not in VIEWS)
    print(f"GPU primitives per decode graph: {n_prim} of {sum(kinds.values())} nodes; "
          f"top: {sorted(kinds.items(), key=lambda kv: -kv[1])[:10]}")
    res["primitives"], res["primitive_kinds"] = n_prim, kinds

    for d in DEPTHS:
        state, kv_tok = cache_bytes(prefill(model, ids, d), d)
        res["depths"][str(d)] = {"state_bytes_rw": state, "kv_bytes_per_token": kv_tok,
                                 "floor_ms": (wb + state + kv_tok * d) / BW * 1e3, "pipelined": [], "sync": []}
    for rep in range(3):
        for d in DEPTHS:
            r = res["depths"][str(d)]
            r["pipelined"].append(stat(itl_pipelined(model, ids, d)))
            r["sync"].append(stat(itl_sync(model, ids, d)))
    print(f"\n{'depth':>6} {'floor':>7} {'pipe med':>9} {'sync med':>9}  pipe/floor  sync/floor  (state r+w {state/1e6:.0f} MB)")
    for d, r in res["depths"].items():
        pm = min(x["median_ms"] for x in r["pipelined"])
        sm = min(x["median_ms"] for x in r["sync"])
        r["best"] = {"pipe_median_ms": pm, "sync_median_ms": sm,
                     "pipe_over_floor": pm / r["floor_ms"], "sync_over_floor": sm / r["floor_ms"]}
        print(f"{d:>6} {r['floor_ms']:>7.2f} {pm:>9.2f} {sm:>9.2f}  {pm/r['floor_ms']:.2f}x       {sm/r['floor_ms']:.2f}x")
    save(f"megakernel_m0a_{tag}", res)


if __name__ == "__main__":
    main()
