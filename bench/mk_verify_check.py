"""Megakernel speculative verify (L = K + 1 rows) vs the fused MLX path: exactness of verify,
acceptance, and the committed state (conv states, KV, position) afterwards.

Block = [anchor, d1, d2, d3]: d1, d2 = the true greedy continuation, d3 = a wrong token, so a
correct verify accepts 2 drafts and emits [d1, d2, greedy-3rd]. Reference: bench/dspark_mlx
target_forward (fused layers) + rollback to the accepted prefix. Then both continue greedy
decode for N tokens from the committed state; the sequences must agree.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_verify_check [--ctx 600,1500]
"""

import argparse
import json

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from kernels import inkling_prefill as F
from kernels.inkling_kvq import quantize_global_caches
from kernels.inkling_mk_model import MKModel

from .dspark_mlx import ConvRecorder, rollback, target_forward
from .gpu_health import check
from .inkling_prefill_profile import MODEL, ROOT, corpus

REC = []
_orig = F.fast_layer


def _rec(self, hs, bs, cache, messages):
    out = _orig(self, hs, bs, cache, messages)
    REC.append(out[0][0])
    return out


def snapshot(cache):
    return [(dict(c[0].__dict__), list(c[1].cache)) for c in cache]


def restore(cache, snap):
    for c, (kd, cv) in zip(cache, snap):
        c[0].__dict__.clear()
        c[0].__dict__.update(kd)
        for i, a in enumerate(cv):
            c[1][i] = a


def greedy(model, cache, tok, n):
    out = []
    for _ in range(n):
        tok = int(mx.argmax(model(mx.array([[tok]]), cache=cache)[0, -1]).item())
        out.append(tok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="600,1500")
    ap.add_argument("--tokens", type=int, default=24)
    a = ap.parse_args()
    assert check(min_gbps=40)
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 60_000)[20_000:]
    L = 4
    res = {}
    for ctx in map(int, a.ctx.split(",")):
        cache = quantize_global_caches(make_prompt_cache(model))
        lm = model.model.language_model
        for i in range(0, ctx, 2048):
            mx.eval(lm(mx.array(ids[i:min(ctx, i + 2048)])[None], cache=cache))
        anchor = int(mx.argmax(model(mx.array([[ids[ctx]]]), cache=cache)[0, -1]).item())
        mk = MKModel(model, cache, max_new=a.tokens + 16)
        mk.build("verify", L)
        mk.build("decode", 1)
        # true continuation for the drafts (on a scratch copy of the state: run, then roll back)
        snap = snapshot(cache)
        d1 = int(mx.argmax(target_forward(model, mx.array([[anchor]]), cache)[0][-1]).item())
        d2 = int(mx.argmax(target_forward(model, mx.array([[d1]]), cache)[0][-1]).item())
        restore(cache, snap)
        d3 = (d2 + 12345) % 200000
        block = [anchor, d1, d2, d3]
        # fused verify
        REC.clear()
        F.fast_layer = _rec
        with ConvRecorder() as rec:
            lg, _ = target_forward(model, mx.array([block]), cache)
        F.fast_layer = _orig
        preds = mx.argmax(lg, axis=-1).tolist()
        acc = 0
        while acc < L - 1 and block[acc + 1] == preds[acc]:
            acc += 1
        ref_emit = block[1:acc + 1] + [preds[acc]]
        rollback(cache, rec.windows, acc + 1, L)
        ref_vis = mx.stack(REC).astype(mx.float32)          # (48, L, D)
        # megakernel verify
        st = np.array(mk.stw, copy=False)
        st[0], st[1], st[2], st[3], st[4] = mk.offset, anchor, 0, 0, 0
        np.array(mk.blk, copy=False)[:L] = block
        mk.launch("verify", 1)
        mk_preds = np.array(mk.preds)[:L].tolist()
        mk_emit = np.array(mk.outtok)[:int(st[2])].tolist()
        hid = mk.hid.reshape(-1)[: (len(mk.visits) + 1) * L * 2304].reshape(len(mk.visits) + 1, L, 2304)[1:].astype(mx.float32)
        diff = ((hid - ref_vis).abs().max(axis=2) / (ref_vis.abs().max(axis=2) + 1e-6))
        dn = np.array(diff)
        print("  worst (visit, row, rel):", [(int(i // L), int(i % L), round(float(dn.reshape(-1)[i]), 3)) for i in np.argsort(-dn.reshape(-1))[:8]],
              "\n  per-row max:", dn.max(axis=0).round(4).tolist(), flush=True)
        # continue: greedy decode from the committed state
        nxt = int(st[1])
        ref_more = greedy(model, cache, ref_emit[-1], a.tokens)
        st[1], st[2], st[3] = nxt, 0, 0
        np.array(mk.blk, copy=False)[0] = nxt
        mk.launch("decode", a.tokens)
        mk_more = np.array(mk.outtok)[:a.tokens].tolist()
        agree = int(np.argmin([x == y for x, y in zip(mk_more, ref_more)] + [False]))
        r = {"ctx": ctx, "preds_match": mk_preds == preds, "ref_preds": preds, "mk_preds": mk_preds,
             "accepted_ref": acc, "accepted_mk": int(st[3]) if False else None, "emit_match": mk_emit == ref_emit,
             "visit_rel_diff_max": round(float(diff.max()), 4), "visit_rel_diff_median": round(float(mx.median(diff.reshape(-1)).item()) if hasattr(mx, "median") else float(np.median(np.array(diff))), 5),
             "continuation_agree": agree, "n": a.tokens}
        print(json.dumps(r), flush=True)
        res[str(ctx)] = r
    (ROOT / "results/inkling_mk_verify.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
