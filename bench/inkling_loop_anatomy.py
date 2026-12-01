"""What the loop gives us to exploit, measured zero-shot on real text (stock MLX path).

Core layers 6..17 run 3 passes; each pass restarts from the prelude state and sees the
previous pass only through depth-attention messages. Per corpus (one 4096-token forward):

  1. Early exit: run the exit layers after pass 1 or 2 instead of 3. Top-1 agreement with
     the full model = greedy acceptance of a free self-speculative draft (LoopSpec/WaveFront).
  2. Routing overlap: for each core layer, how many of the 8 experts pass 2/3 reuse from
     earlier passes (expert-offload cache hits / prefetch prediction; wavefront batch union).
  3. K/V drift across passes: cosine and relative delta of pass-2/3 K/V vs pass 1
     (cross-loop KV sharing, delta coding).
  4. Zero-shot KV sharing: passes 2/3 attend with pass-1 K/V (global layers 11/17 only, or
     every core layer). KL / top-1 / dNLL vs the full model.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_loop_anatomy
"""

import json

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.inkling2 import layers as LY

from .inkling_kvquant_quality import docs_corpus, logprobs
from .inkling_prefill_profile import MODEL, ROOT, corpus

S = 4096
CORE = range(6, 18)
GLOBAL_CORE = (11, 17)


class Rec:
    def __init__(self):
        self.reset(None)

    def reset(self, share):
        self.share, self.v_att, self.v_rt = share, 0, 0
        self.kv0, self.route, self.kvstat = {}, [], {}


R = Rec()


def visit(v):
    """visit index -> (layer, pass)"""
    if v < 6:
        return v, 0
    if v < 42:
        return 6 + (v - 6) % 12, (v - 6) // 12
    return 18 + v - 42, 0


_orig_att = LY.Attention._attention
_orig_rt = LY.TopKRouter.__call__


def _att(self, q, k, v, pb, sinks, cache):
    layer, p = visit(R.v_att)
    R.v_att += 1
    if layer in CORE:
        if p == 0:
            R.kv0[layer] = (k, v)
        else:
            k0, v0 = R.kv0[layer]
            st = {}
            for name, a, b in (("k", k, k0), ("v", v, v0)):
                a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
                cos = (a32 * b32).sum(-1) / (mx.linalg.norm(a32, axis=-1) * mx.linalg.norm(b32, axis=-1) + 1e-9)
                rel = mx.linalg.norm(a32 - b32, axis=-1) / (mx.linalg.norm(a32, axis=-1) + 1e-9)
                st[name + "_cos"], st[name + "_rel"] = cos.mean().item(), rel.mean().item()
            R.kvstat[(layer, p)] = st
            if R.share == "all" or (R.share == "global" and layer in GLOBAL_CORE):
                k, v = k0, v0
    return _orig_att(self, q, k, v, pb, sinks, cache)


def _rt(self, h):
    out = _orig_rt(self, h)
    R.route.append(out[0])
    R.v_rt += 1
    return out


LY.Attention._attention = _att
LY.TopKRouter.__call__ = _rt


def forward(model, ids, passes=3, share=None):
    lm = model.model.language_model
    lm.args.loop_config["num_passes"] = passes
    R.reset(share)
    h = lm(mx.array(ids)[None])
    lp = logprobs(model, h[0])
    mx.eval(lp)
    lm.args.loop_config["num_passes"] = 3
    return lp


def compare(ref, lp, ids, lo=256):
    tgt = mx.array(ids[lo + 1:])
    a, b = ref[lo:-1], lp[lo:-1]
    kl = (mx.exp(a) * (a - b)).sum(-1).mean().item()
    dn = (mx.take_along_axis(b, tgt[:, None], 1) - mx.take_along_axis(a, tgt[:, None], 1)).mean().item() * -1
    top = (a.argmax(-1) == b.argmax(-1)).astype(mx.float32).mean().item()
    return {"KL": kl, "dNLL": dn, "top1": top}


def routing_stats(route):
    """route: 48 arrays (1, L, 8) in visit order."""
    sets = {}
    for v, r in enumerate(route):
        sets[visit(v)] = np.sort(np.array(r[0]), -1)

    def inter(a, b):
        # mean |A ∩ B| per token over top-8 sets
        return np.mean([len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a, b)])

    rows = {}
    for l in CORE:
        s0, s1, s2 = sets[(l, 0)], sets[(l, 1)], sets[(l, 2)]
        union = np.mean([len(np.union1d(np.union1d(x, y), z)) for x, y, z in zip(s0, s1, s2)])
        rows[l] = {"p1&p2": inter(s0, s1), "p2&p3": inter(s1, s2), "p1&p3": inter(s0, s2),
                   "union3": union, "adjacent_tok_p1": inter(s0[1:], s0[:-1])}
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}
    return {"per_layer": {str(k): v for k, v in rows.items()}, "mean": mean}


def main():
    model, tok = load(str(MODEL))
    texts = {"code": corpus(tok, 200_000)[50_000:50_000 + S], "docs": docs_corpus(tok, 60_000)[:S]}
    res = {}
    for name, ids in texts.items():
        r = {}
        full = forward(model, ids)
        r["routing"] = routing_stats(R.route)
        ks = R.kvstat
        r["kv_drift"] = {f"{l}.p{p + 1}": v for (l, p), v in sorted(ks.items())}
        for kind, sel in (("global", GLOBAL_CORE), ("swa", [l for l in CORE if l not in GLOBAL_CORE])):
            for p in (1, 2):
                vals = [ks[(l, p)] for l in sel]
                r[f"kv_drift_mean_{kind}_p{p + 1}"] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        e1, e2 = forward(model, ids, passes=1), forward(model, ids, passes=2)
        r["exit_pass1"], r["exit_pass2"] = compare(full, e1, ids), compare(full, e2, ids)
        a1, a2, af = e1[256:-1].argmax(-1), e2[256:-1].argmax(-1), full[256:-1].argmax(-1)
        agree12 = a1 == a2
        r["gate"] = {"p1==p2": agree12.astype(mx.float32).mean().item(),
                     "full==p2 | p1==p2": ((af == a2) & agree12).sum().item() / max(1, agree12.sum().item()),
                     "full==p2 | p1!=p2": ((af == a2) & ~agree12).sum().item() / max(1, (~agree12).sum().item())}
        r["share_global"] = compare(full, forward(model, ids, share="global"), ids)
        r["share_all_core"] = compare(full, forward(model, ids, share="all"), ids)
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k not in ("kv_drift", "routing")}, indent=1),
              json.dumps(r["routing"]["mean"]), flush=True)
    (ROOT / "results/inkling_loop_anatomy.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
