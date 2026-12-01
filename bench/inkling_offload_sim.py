"""Expert-offload policies on real routing traces (data/inkling/routing_{code,docs}.npz).

Decode order: token by token, 48 layer visits each; tokens 0..1023 warm the cache and are
not counted. Expert sizes: 4.48 MB (NVFP4, layers 0-19), 8.21 MB (mxfp8, layers 20-23).

Policies (budget = RAM for experts, GB):
  lru_all     one LRU over all experts. Any visit may miss -> 48 GPU->CPU hops per token.
  core_pin    layers 6-17 resident (6.88 GB: 36 of 48 visits, no hops, no misses);
              LRU over prelude/coda experts with the rest of the budget -> 12 hops.
  core_pin+B  same, Belady (evict the expert reused farthest in the future) as the bound.
  +look1@k    core_pin plus prefetch: at the hop of visit v-1 the CPU also gets the router
              scores of visit v on visit v-1's input (trace field look1) and reads the top-k
              into the cache. Prefetched bytes overlap one visit of compute.

Cost per token: hops x 0.205 ms (measured MLX GPU->CPU->GPU hop) + demand-miss bytes at
6.9 GB/s (measured uncached SSD) + prefetch bytes that do not fit under one visit (~1 ms).

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_offload_sim
"""

import collections
import json

import numpy as np

from .inkling_prefill_profile import ROOT

MB = [4.48] * 20 + [8.21] * 4
CORE = set(range(6, 18))
CORE_GB = 12 * 128 * 4.48 / 1e3
SSD_GBPS, HOP_MS, VISIT_MS = 6.9, 0.205, 47.5 / 48
WARM = 1024


def layer_of(v):
    return v if v < 6 else (6 + (v - 6) % 12 if v < 42 else 18 + v - 42)


def simulate(idx, budget_gb, policy="core_pin", look1=None, k=0):
    V, T, _ = idx.shape
    pin = policy.startswith("core_pin")
    cap = (budget_gb - (CORE_GB if pin else 0)) * 1e3
    if cap < 0:
        return None
    streamed = [v for v in range(V) if not (pin and layer_of(v) in CORE)]
    belady = policy.endswith("+B")
    if belady:   # next-use time of every (visit position, expert) access, in access order
        seq = [(t * V + v, (layer_of(v), int(e))) for t in range(T) for v in streamed for e in idx[v, t]]
        nxt, last = [0] * len(seq), {}
        for i in range(len(seq) - 1, -1, -1):
            nxt[i] = last.get(seq[i][1], 1 << 60)
            last[seq[i][1]] = seq[i][0]
        pos = 0
    lru = collections.OrderedDict()   # key -> next use (Belady) / None
    used = 0.0
    demand = pre = pre_over = 0.0
    misses = 0

    def insert(key, nu=None):
        nonlocal used
        sz = MB[key[0]]
        while used + sz > cap and lru:
            if belady:
                kv = max(lru, key=lru.get)
                del lru[kv]
            else:
                kv, _ = lru.popitem(last=False)
            used -= MB[kv[0]]
        lru[key] = nu
        used += sz

    for t in range(T):
        count = t >= WARM
        for v in streamed:
            l = layer_of(v)
            for e in idx[v, t]:
                key = (l, int(e))
                nu = None
                if belady:
                    nu = nxt[pos]
                    pos += 1
                if key in lru:
                    if belady:
                        lru[key] = nu
                    else:
                        lru.move_to_end(key)
                else:
                    if count:
                        demand += MB[l]
                        misses += 1
                    insert(key, nu)
            # prefetch for the next streamed visit, issued at this visit's hop
            if look1 is not None and k and v + 1 < V and (v + 1) in streamed:
                l2 = layer_of(v + 1)
                got = 0.0
                for e in np.argsort(-look1[v + 1, t].astype(np.float32))[:k]:
                    key = (l2, int(e))
                    if key not in lru:
                        insert(key)
                        got += MB[l2]
                if count:
                    pre += got
                    pre_over += max(0.0, got / SSD_GBPS - VISIT_MS) * SSD_GBPS
    n = T - WARM
    hops = len(streamed)
    gb_d, gb_p = demand / 1e3 / n, pre / 1e3 / n
    stall = gb_d / SSD_GBPS * 1e3 + pre_over / 1e3 / n / SSD_GBPS * 1e3
    return {"budget_GB": budget_gb, "free_GB": round(15.67 - budget_gb, 2), "hops": hops,
            "demand_GB_tok": round(gb_d, 4), "prefetch_GB_tok": round(gb_p, 4), "misses_tok": round(misses / n, 2),
            "ssd_GB_tok": round(gb_d + gb_p, 4), "added_ms_tok": round(stall + hops * HOP_MS, 2)}


def main():
    res = {}
    for dom in ("code", "docs"):
        z = np.load(ROOT / f"data/inkling/routing_{dom}.npz")
        idx, look1 = z["idx"].astype(np.int32), z["look1"]
        rows = []
        for b in (6, 8, 10, 12):
            rows.append({"policy": "lru_all", **simulate(idx, b, "lru_all")})
        for b in (7.5, 8, 9, 10, 11, 12):
            rows.append({"policy": "core_pin", **simulate(idx, b)})
            rows.append({"policy": "core_pin+B", **simulate(idx, b, "core_pin+B")})
            for k in (8, 16):
                rows.append({"policy": f"core_pin+look1@{k}", **simulate(idx, b, look1=look1, k=k)})
        for r in rows:
            print(dom, json.dumps(r), flush=True)
        res[dom] = rows
    (ROOT / "results/inkling_offload_sim.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
