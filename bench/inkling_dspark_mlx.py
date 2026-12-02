"""Inkling-2-Mini + DSpark (K=7) in MLX on the same prompts as bench/inkling_dspark.py (llama.cpp).

Greedy. For each prompt: DSpark decode (acceptance per round, tok/s) and, with --plain, plain
greedy decode with the same target forward, to check the outputs match token for token.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_dspark_mlx [--plain] [--limit N] [--K 7] [--fused]
"""

import argparse
import collections
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from .dspark_mlx import DSparkDrafter, generate_dspark, generate_plain
from .inkling_dspark import MAX_TOK, longctx, prompts

ROOT = Path(__file__).resolve().parent.parent
HF = ROOT / "data/inkling/hf"
OUT = ROOT / "results/inkling_dspark_mlx.json"


def summarize(rs):
    n = sum(len(r["tokens"]) - 1 for r in rs)
    s = sum(r["decode_s"] for r in rs)
    rd = [a for r in rs for a in r["rounds"]]
    out = {"requests": len(rs), "tokens": n, "tok_s": n / s, "AL": 1 + sum(rd) / len(rd),
           "ms_per_round": s / len(rd) * 1e3, "rounds": len(rd)}
    hist = collections.Counter(rd)
    out["hist"] = [hist[i] / len(rd) for i in range(8)]
    if all("plain_decode_s" in r for r in rs):
        out["plain_tok_s"] = sum(len(r["plain_tokens"]) - 1 for r in rs) / sum(r["plain_decode_s"] for r in rs)
        out["exact_match"] = sum(r["match"] for r in rs) / len(rs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", action="store_true", help="also run plain greedy decode and compare")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="k7")
    ap.add_argument("--K", type=int, default=7, help="drafts per round")
    ap.add_argument("--fused", action="store_true", help="kernels/inkling/prefill.py fused layers")
    ap.add_argument("--kv8", action="store_true", help="int8 global-layer KV cache (with --fused)")
    a = ap.parse_args()
    model, tok = load(str(HF))
    if a.fused:
        from kernels.inkling.prefill import patch
        patch(model)
    if a.kv8:
        import bench.dspark_mlx as D
        assert a.fused
        D.KV8 = True
    cfg = json.loads((HF / "config.json").read_text())["mtp_config"]
    drafter = DSparkDrafter(HF / "mtp.safetensors", model, cfg)
    eos = set(tok.eos_token_ids)
    def chat(p):
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    todo = [(d, chat(p), MAX_TOK, eos) for d, p in prompts()]
    todo += [("longctx", tok.encode(p), 256, set()) for p in longctx()]
    if a.limit:
        todo = todo[: a.limit]
    # warm-up (kernels, compile caches)
    generate_dspark(model, drafter, todo[0][1], 16, eos, K=a.K)
    rs = []
    for i, (d, ids, max_tok, stop) in enumerate(todo):
        toks, rounds, pre_s, dec_s = generate_dspark(model, drafter, list(ids), max_tok, stop, K=a.K)
        r = {"domain": d, "prompt_n": len(ids), "tokens": toks, "rounds": rounds, "prefill_s": pre_s, "decode_s": dec_s}
        line = (f"[mlx {a.tag}] {i + 1:2d}/{len(todo)} {d:9s} ctx {len(ids):5d} out {len(toks):3d} "
                f"{(len(toks) - 1) / dec_s:5.1f} tok/s AL {1 + sum(rounds) / len(rounds):.2f} "
                f"{dec_s / len(rounds) * 1e3:6.1f} ms/round")
        if a.plain:
            ptoks, _, pdec = generate_plain(model, list(ids), max_tok, stop)
            first = next((j for j, (x, y) in enumerate(zip(toks, ptoks)) if x != y), None)
            r |= {"plain_tokens": ptoks, "plain_decode_s": pdec, "match": toks == ptoks, "first_diff": first}
            line += f" | plain {(len(ptoks) - 1) / pdec:5.1f} tok/s match {toks == ptoks} (first diff {first})"
        print(line, flush=True)
        r["text"] = tok.decode(toks)[:400]
        rs.append(r)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    by = collections.defaultdict(list)
    for r in rs:
        by[r["domain"]].append(r)
    res[a.tag] = {"all": summarize(rs), **{d: summarize(v) for d, v in by.items()}, "requests": rs}
    OUT.write_text(json.dumps(res, indent=1))
    for d in ["all", *by]:
        s = res[a.tag][d]
        extra = f"  plain {s['plain_tok_s']:.1f} tok/s  match {s['exact_match']:.2f}" if "plain_tok_s" in s else ""
        print(f"[mlx {a.tag}] {d:9s} {s['tok_s']:5.1f} tok/s  AL {s['AL']:.2f}  {s['ms_per_round']:.1f} ms/round{extra}")


if __name__ == "__main__":
    main()
