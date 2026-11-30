"""Does the loop predict Inkling-2-Mini's expert routing? Expert-offload feasibility.

Logs the router of all 48 layer visits on real text (MLX, PR #2086 model), then:
  A  cross-pass overlap: same stored layer, pass p vs pass p' (top-8 sets)
  B  prefetch predictors, recall@k of the true top-8 set:
       loop      router scores of the same layer on the previous pass (lead 12 layers)
       look1/3   this layer's router applied to the router input 1 / 3 visits earlier
       prev_tok  scores of the previous token at the same visit
  C  SSD-backed expert cache simulated in decode order: SSD bytes per token vs RAM budget
Prefill gives the same routing as decode for the same tokens (causal), so a teacher-forced
pass over real text is a decode trace.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_routing_probe [--analyze-only]
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "data/inkling/hf"
OUT = ROOT / "data/inkling"
NTOK = 8192
CHUNK = 2048
WARM = 1024                      # tokens before cache statistics start
CORE = range(6, 18)
VISIT_LAYER = list(range(6)) + list(CORE) * 3 + list(range(18, 24))
SEG = ["prelude"] * 6 + ["pass1"] * 12 + ["pass2"] * 12 + ["pass3"] * 12 + ["coda"] * 6
EXPERT_MB = [4.478984] * 20 + [8.211456] * 4     # NVFP4 layers 0-19, FP8 layers 20-23
SSD_GBS, RAM_GBS = 6.9, 128.0                    # measured: uncached random 4.5 MB reads, qd>=2


def corpus(tok, domain, n):
    src = ROOT / "third_party/llama.cpp"
    files = sorted([*src.glob("src/*.cpp"), *src.glob("ggml/src/*.c")]) if domain == "code" \
        else sorted(src.glob("docs/**/*.md"))
    ids = []
    for f in files:
        ids += tok.encode(f.read_text(errors="ignore") + "\n\n")
        if len(ids) >= n:
            return ids[:n]
    raise RuntimeError("corpus too small")


def collect(domains):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.models.inkling2 import layers as Lm

    model, tok = load(str(MODEL))
    lm = model.model.language_model
    routers = []
    for layer in lm.layer_visits:
        rs = [m for _, m in layer.named_modules() if isinstance(m, Lm.TopKRouter)]
        assert len(rs) == 1
        routers.append(rs[0])
    rec = {"idx": collections.defaultdict(list), "score": collections.defaultdict(list),
           "look1": collections.defaultdict(list), "look3": collections.defaultdict(list)}
    state = {"n": 0}
    orig = Lm.TopKRouter.__call__

    def score(r, h):
        return (mx.sigmoid(h.astype(mx.float32) @ r.weight.T) + r.e_score_correction_bias).astype(mx.float16)

    def hooked(self, h):
        v = state["n"] % 48
        state["n"] += 1
        assert self is routers[v]
        idx, w = orig(self, h)
        rec["idx"][v].append(idx)
        rec["score"][v].append(score(self, h))
        for lead, key in ((1, "look1"), (3, "look3")):
            if v + lead < 48:
                rec[key][v + lead].append(score(routers[v + lead], h))
        return idx, w

    Lm.TopKRouter.__call__ = hooked
    out = {}
    for domain in domains:
        for d in rec.values():
            d.clear()
        out[domain] = run_domain(mx, make_prompt_cache, model, tok, lm, rec, state, domain)
    Lm.TopKRouter.__call__ = orig
    return out


def run_domain(mx, make_prompt_cache, model, tok, lm, rec, state, domain):
    ids = corpus(tok, domain, NTOK)
    cache = make_prompt_cache(model)
    for j in range(0, NTOK, CHUNK):
        n0 = state["n"]
        h = lm(mx.array(ids[j:j + CHUNK])[None], cache=cache)
        mx.eval(h, *[a for d in rec.values() for l in d.values() for a in l[-1:]])
        assert state["n"] - n0 == 48
        print(f"  {domain}: {j + CHUNK}/{NTOK} tokens", flush=True)

    def stack(d, width, dtype):
        out = np.zeros((48, NTOK, width), dtype)
        for v, chunks in d.items():
            out[v] = np.concatenate([np.array(c).reshape(-1, width) for c in chunks]).astype(dtype)
        return out

    arr = {"idx": stack(rec["idx"], 8, np.int16)}
    for k in ("score", "look1", "look3"):
        arr[k] = stack(rec[k], 128, np.float16)
    np.savez(OUT / f"routing_{domain}.npz", **arr)
    return arr


def topk(scores, k):
    return np.argpartition(-scores.astype(np.float32), k - 1, axis=-1)[..., :k]


def recall(pred, true):
    # pred [T, k], true [T, 8] -> mean fraction of the true 8 found in pred
    hit = (pred[:, :, None] == true[:, None, :]).any(axis=1)
    return float(hit.mean())


def analyze(arr):
    idx, score = arr["idx"].astype(np.int64), arr["score"]
    T = idx.shape[1]
    sl = slice(WARM, T)
    res = {}
    # consistency: top-8 of logged scores vs the indices the model used
    s8 = topk(score[:, sl], 8)
    res["score_vs_idx_set_match"] = float(np.mean([recall(s8[v], idx[v, sl]) for v in range(48)]))

    # A: cross-pass overlap, per core layer
    A = {}
    for c, layer in enumerate(CORE):
        v1, v2, v3 = 6 + c, 18 + c, 30 + c
        A[layer] = {"p1->p2": recall(idx[v1, sl], idx[v2, sl]), "p2->p3": recall(idx[v2, sl], idx[v3, sl]),
                    "p1->p3": recall(idx[v1, sl], idx[v3, sl]),
                    "p1|p2->p3 (16)": recall(np.concatenate([idx[v1, sl], idx[v2, sl]], 1), idx[v3, sl])}
    res["cross_pass_overlap"] = A
    res["random_baseline"] = 8 / 128

    # B: predictor recall@k by segment
    B = collections.defaultdict(dict)
    for k in (8, 16, 32):
        per = collections.defaultdict(list)
        for v in range(48):
            true = idx[v, sl]
            seg = SEG[v]
            if v >= 18 and v < 42:
                per[(seg, "loop")].append(recall(topk(score[v - 12, sl], k), true))
            if v >= 1:
                per[(seg, "look1")].append(recall(topk(arr["look1"][v, sl], k), true))
            if v >= 3:
                per[(seg, "look3")].append(recall(topk(arr["look3"][v, sl], k), true))
            per[(seg, "prev_tok")].append(recall(topk(score[v, WARM - 1:T - 1], k), true))
        for (seg, p), xs in per.items():
            B[f"{seg}/{p}"][f"recall@{k}"] = float(np.mean(xs))
    res["predictors"] = dict(B)
    return res


def simulate(arr, budget_gb, pinned=None, scratch_gb=None):
    """LRU expert cache in decode order. pinned: set of (layer, e) always resident (counted in budget)."""
    idx = arr["idx"]
    T = idx.shape[1]
    pinned = pinned or set()
    pin_mb = sum(EXPERT_MB[l] for l, _ in pinned)
    cap = (scratch_gb * 1e3) if scratch_gb is not None else budget_gb * 1e3 - pin_mb
    lru = collections.OrderedDict()
    used = 0.0
    miss_mb = collections.Counter()
    for t in range(T):
        for v in range(48):
            l = VISIT_LAYER[v]
            for e in idx[v, t]:
                key = (l, int(e))
                if key in pinned:
                    continue
                if key in lru:
                    lru.move_to_end(key)
                    continue
                if t >= WARM:
                    miss_mb[SEG[v]] += EXPERT_MB[l]
                lru[key] = None
                used += EXPERT_MB[l]
                while used > cap:
                    k2, _ = lru.popitem(last=False)
                    used -= EXPERT_MB[k2[0]]
    n = T - WARM
    return {seg: mb / n / 1e3 for seg, mb in miss_mb.items()} | {"total_gb_per_tok": sum(miss_mb.values()) / n / 1e3}


def freq_pins(arr, budget_gb):
    # pin the most-used experts, counting every visit (core experts run 3x per token)
    c = collections.Counter()
    for v in range(48):
        l = VISIT_LAYER[v]
        e, n = np.unique(arr["idx"][v], return_counts=True)
        for ei, ni in zip(e, n):
            c[(l, int(ei))] += ni
    pins, mb = set(), 0.0
    for (l, e), _ in c.most_common():
        if mb + EXPERT_MB[l] > budget_gb * 1e3:
            continue
        pins.add((l, e))
        mb += EXPERT_MB[l]
    return pins


def main():
    domains = ("code", "docs")
    if all((OUT / f"routing_{d}.npz").exists() for d in domains) or "--analyze-only" in sys.argv:
        data = {d: dict(np.load(OUT / f"routing_{d}.npz")) for d in domains}
    else:
        data = collect(domains)
    res = {"ssd_gbs": SSD_GBS, "expert_gb_per_tok": sum(8 * EXPERT_MB[l] for l in VISIT_LAYER) / 1e3}
    for d, arr in data.items():
        r = analyze(arr)
        other = data["docs" if d == "code" else "code"]
        r["cache"] = {}
        for b in (2, 4, 6, 8, 10, 12):
            r["cache"][f"{b}GB lru"] = simulate(arr, b)
            if b > 1:
                # pins chosen on the other domain; 1 GB LRU scratch catches cross-pass reuse
                r["cache"][f"{b}GB pin+1GB lru"] = simulate(arr, b, pinned=freq_pins(other, b - 1), scratch_gb=1)
        res[d] = r
        print(f"\n== {d} ==  (score/idx set match {r['score_vs_idx_set_match']:.3f})")
        print("A  cross-pass overlap of top-8 sets (random = 0.06):")
        for l, o in r["cross_pass_overlap"].items():
            print(f"   layer {l:2d}: " + "  ".join(f"{k} {v:.2f}" for k, v in o.items()))
        print("B  recall of the true top-8:")
        for k in sorted(r["predictors"]):
            print(f"   {k:20s} " + "  ".join(f"{kk} {vv:.2f}" for kk, vv in r["predictors"][k].items()))
        print("C  SSD GB per decoded token (expert total %.2f GB/token):" % res["expert_gb_per_tok"])
        for k, v in r["cache"].items():
            print(f"   {k:18s} total {v['total_gb_per_tok']:.3f}  ({v['total_gb_per_tok']/SSD_GBS*1e3:5.1f} ms at {SSD_GBS} GB/s)  "
                  + " ".join(f"{s} {v.get(s, 0):.3f}" for s in ("prelude", "pass1", "pass2", "pass3", "coda")))
    (ROOT / "results/inkling_routing_probe.json").write_text(json.dumps(res, indent=1, default=str))
    print("-> results/inkling_routing_probe.json")


if __name__ == "__main__":
    main()
