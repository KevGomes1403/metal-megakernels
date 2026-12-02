"""Fused DSpark megakernel (kernels/megakernel/spec.py) vs MLX DSpark (bench/dspark_mlx.py).

Per prompt (gsm8k / humaneval, chat template, same as bench/inkling_dspark_mlx.py):
  1. prefill with MLX (fused target + drafter inject), copy the state into the megakernel
  2. draft only: megakernel drafts / base logits vs the MLX drafter on the same state
  3. N tokens of speculative decode, megakernel (one launch) vs MLX DSpark K=3: tokens,
     acceptance length, ms/round, tok/s

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_spec_check [--limit 2] [--tokens 128] [--kv8]
"""

import argparse
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.inkling import prefill as F
from kernels.megakernel.spec import MKSpec

from . import dspark_mlx as DS
from .gpu_health import check
from .inkling_dspark import prompts
from .inkling_dspark_mlx import HF
from .inkling_prefill_profile import ROOT


def mlx_draft_debug(dr, anchor, n, K):
    """bench/dspark_mlx.DSparkDrafter.draft, also returning the final hidden rows and base logits."""
    B = dr.block
    lm = dr.model.model.language_model
    a = mx.array([anchor], mx.int32)
    x = mx.concatenate([lm.embed(a[None]), mx.broadcast_to(dr.mask_embed, (1, B - 1, dr.mask_embed.shape[0]))], axis=1)
    for i, lw in enumerate(dr.L):
        h = mx.fast.rms_norm(x, lw["input_layernorm.weight"], DS.EPS)
        q = (h @ lw["self_attn.q_proj.weight"].T).reshape(1, B, dr.H, dr.HD)
        k = (h @ lw["self_attn.k_proj.weight"].T).reshape(1, B, dr.HKV, dr.HD)
        v = (h @ lw["self_attn.v_proj.weight"].T).reshape(1, B, dr.HKV, dr.HD).transpose(0, 2, 1, 3)
        q = dr._rope(mx.fast.rms_norm(q, lw["self_attn.q_norm.weight"], DS.EPS).transpose(0, 2, 1, 3), n)
        k = dr._rope(mx.fast.rms_norm(k, lw["self_attn.k_norm.weight"], DS.EPS).transpose(0, 2, 1, 3), n)
        ck, cv = dr.kv[i].keys_and_values() if n else (None, None)
        if ck is not None:
            if i in dr.local:
                ck, cv = ck[..., -dr.window:, :], cv[..., -dr.window:, :]
            k, v = mx.concatenate([ck, k], axis=2), mx.concatenate([cv, v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=dr.HD ** -0.5)
        x = x + o.transpose(0, 2, 1, 3).reshape(1, B, -1) @ lw["self_attn.o_proj.weight"].T
        h = mx.fast.rms_norm(x, lw["post_attention_layernorm.weight"], DS.EPS)
        g = h @ lw["mlp.gate_proj.weight"].T
        u = h @ lw["mlp.up_proj.weight"].T
        x = x + (g * mx.sigmoid(g) * u) @ lw["mlp.down_proj.weight"].T
    hid = mx.fast.rms_norm(x, dr.norm, DS.EPS)[0]
    base = dr.model.lm_head(hid[1:K + 1]).astype(mx.float32)
    drafts = dr.draft(a, n, K).tolist()
    return hid, base, drafts


def mlx_spec(model, dr, cache, anchor, n, N, K):
    """bench/dspark_mlx.generate_dspark's loop from a prefilled state. Returns tokens, rounds, seconds."""
    out, rounds, hist = [], [], []
    a_ = mx.array([anchor], mx.int32)
    t0 = time.perf_counter()
    while len(out) < N:
        drafts = dr.draft(a_, n, K)
        block = mx.concatenate([a_, drafts])[None]
        with DS.ConvRecorder() as rec:
            logits, Fe = DS.target_forward(model, block, cache)
        preds = mx.argmax(logits, axis=-1).astype(mx.int32)
        mx.eval(drafts, preds, Fe, *rec.windows)
        d, p = drafts.tolist(), preds.tolist()
        a = 0
        while a < K and d[a] == p[a]:
            a += 1
        DS.rollback(cache, rec.windows, a + 1, K + 1)
        dr.inject(Fe[: a + 1], n)
        out += d[:a] + [p[a]]
        rounds.append(a)
        hist.append([a] + d)
        n += a + 1
        a_ = mx.array([p[a]], mx.int32)
    return out, rounds, hist, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--kv8", action="store_true")
    ap.add_argument("--rps", type=int, default=2)
    ap.add_argument("--no-mlx", action="store_true", help="skip the MLX DSpark reference")
    a = ap.parse_args()
    assert check(min_gbps=40)
    model, tok = load(str(HF))
    F.patch(model)
    DS.KV8 = a.kv8
    cfg = json.loads((HF / "config.json").read_text())["mtp_config"]
    dr = DS.DSparkDrafter(HF / "mtp.safetensors", model, cfg)

    def chat(p):
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    todo = [(d, chat(p)) for d, p in prompts() if d in ("gsm8k", "humaneval")]
    todo = todo[:8:4] + todo[8:] if a.limit > 2 else [todo[0], todo[8]]
    todo = todo[: a.limit]
    res = []
    for d, ids in todo:
        cache = DS._new_cache(model)
        dr.reset()
        anchor = int(DS.prefill(model, dr, ids, cache).item())
        n = len(ids)
        mk = MKSpec(model, cache, dr, K=a.K, max_new=a.tokens + 16, rps=a.rps)
        # 2. draft only
        st = np.array(mk.stw, copy=False)
        st[0], st[1], st[2], st[3], st[4] = n, anchor, 0, 0, 0
        np.array(mk.blk, copy=False)[0] = anchor
        mk.launch("draft", 0)
        mk.launch("spec", 0)          # compile both kernels outside the timed runs
        mk.launch("draft", 1)
        mk_drafts = np.array(mk.blk)[1:a.K + 1].tolist()
        hid, base, ref_drafts = mlx_draft_debug(dr, anchor, n, a.K)
        dh = mk.dhid.astype(mx.float32)
        hrel = float(((dh - hid.astype(mx.float32)).abs().max() / hid.astype(mx.float32).abs().max()).item())
        brel = float(((mk.dbase[:, : base.shape[1]] - base).abs().max() / base.abs().max()).item())
        print(f"[{d} ctx {n}] draft: mk {mk_drafts} mlx {ref_drafts}  hidden rel {hrel:.4f}  base rel {brel:.4f}", flush=True)
        # 3. speculative decode
        mk.offset = n
        t = time.perf_counter()
        toks, hist = mk.run(anchor, a.tokens)
        mk_s = time.perf_counter() - t
        acc = [h[0] for h in hist]
        nus = np.array(mk.nu_stats)[:48] / len(hist)
        print(f"  unique experts per visit per round: mean {nus.mean():.1f} (min {nus.min():.1f}, max {nus.max():.1f})", flush=True)
        r = {"domain": d, "ctx": n, "mk_tokens": len(toks), "mk_rounds": len(hist), "mk_AL": 1 + float(np.mean(acc)),
             "mk_ms_round": mk_s / len(hist) * 1e3, "mk_tok_s": len(toks) / mk_s, "draft_match": mk_drafts == ref_drafts,
             "hidden_rel": hrel, "base_rel": brel}
        if not a.no_mlx:
            ref, rounds, rhist, ref_s = mlx_spec(model, dr, cache, anchor, n, len(toks), a.K)
            agree = int(np.argmin([x == y for x, y in zip(toks, ref)] + [False]))
            same_rounds = 0
            for x, y in zip(hist, rhist):
                if x != y:
                    break
                same_rounds += 1
            r |= {"mlx_rounds": len(rounds), "mlx_AL": 1 + float(np.mean(rounds)), "mlx_ms_round": ref_s / len(rounds) * 1e3,
                  "mlx_tok_s": len(ref) / ref_s, "tokens_agree_prefix": agree, "rounds_identical_prefix": same_rounds}
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        print("  mk :", tok.decode(toks)[:160].replace("\n", "\\n"), flush=True)
        res.append(r)
        del mk
    (ROOT / "results/inkling_mk_spec.json").write_text(json.dumps(res, indent=1))
    check()


if __name__ == "__main__":
    main()
