"""Replay InferenceX AgentX v1.0 sessions (main-agent stream) on local MLX, before/after.

Dataset: huggingface.co/datasets/semianalysisai/cc-traces-weka-062126 (traces.jsonl,
393 anonymized Claude Code sessions: per request `in` context tokens, `out` tokens,
`hash_ids` = chained 64-token KV block ids). Download into data/agentx/ first.

Replay model (single user, no concurrency, think time not replayed):
  * Only sessions whose main stream stays within MAX_CTX fit next to the 17 GB of
    weights on a 32 GB M5; subagent branches are not replayed.
  * Token content: each hash block id maps deterministically to 64 tokens of real
    code text, so shared prefixes are shared tokens and routing is text-like.
  * Each turn: if the request extends the previous one (prefix blocks shared), the
    KV cache is kept, including the previous reply; otherwise it is trimmed to the
    shared prefix. The new tokens (in - cached) are prefilled in one forward per
    2048-token chunk and the first token is sampled -> TTFT.
  * Then DECODE_N tokens are decoded and timed -> inter-token latency (ITL) and
    interactivity = 1 / ITL (tokens/s/user). The rest of the reply (out - DECODE_N)
    is written to the cache untimed, so the next turn sees the right context length.
    Turn latency = TTFT + (out - 1) * ITL (decode extrapolated from DECODE_N tokens).
  * before = stock MLX MoE; after = kernels.moe_midfill for prefill chunks of
    S <= CUSTOM_MAX_S tokens (stock above that and for decode). Same loop for both,
    so the comparison isolates the kernel (mlx-lm's S-1+1 prefill split is not used).

    uv run python -m bench.agentx_replay --sessions 3 --turns 20
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm.models.qwen3_moe as Q
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

import kernels.moe_midfill as K

from .common import save
from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL

DATA = Path(__file__).resolve().parent.parent / "data/agentx/traces.jsonl"
MAX_CTX = 65536
CHUNK = 2048
DECODE_N = 32
CUSTOM_MAX_S = 2048

ORIG = Q.Qwen3MoeSparseMoeBlock.__call__
MODE = {"custom": False}


def patched(self, x):
    n = x.shape[0] * x.shape[1]
    if not MODE["custom"] or n < 2 or n > CUSTOM_MAX_S:
        return ORIG(self, x)
    gates = mx.softmax(self.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if self.norm_topk_prob:
        scores /= mx.sum(scores, axis=-1, keepdims=True)
    y = K.moe(self.switch_mlp, x.reshape(n, -1), inds.reshape(n, -1), scores.reshape(n, -1))
    return y.reshape(x.shape)


Q.Qwen3MoeSparseMoeBlock.__call__ = patched


def pick_sessions(n, min_turns):
    """The n sessions with the most main-stream turns whose context stays <= MAX_CTX."""
    out = []
    with open(DATA) as f:
        for line in f:
            d = json.loads(line)
            main = [r for r in d["requests"] if r.get("type") in ("s", "n")]
            if len(main) >= min_turns and max(r["in"] for r in main) <= MAX_CTX:
                out.append({"id": d["id"], "requests": [{k: r[k] for k in ("in", "out", "hash_ids")} for r in main]})
    out.sort(key=lambda s: -len(s["requests"]))
    return out[:n]


def block_tokens(corpus, h):
    o = (int(h) * 2654435761) % (len(corpus) - 64)
    return corpus[o:o + 64]


def replay(model, corpus, session, turns, custom):
    MODE["custom"] = custom
    cache = make_prompt_cache(model)
    L = 0               # tokens in the KV cache
    prev = []           # hash ids of the previous request
    rows = []
    for ti, r in enumerate(session["requests"][:turns]):
        h, n_in, n_out = r["hash_ids"], r["in"], r["out"]
        k = 0
        while k < min(len(h), len(prev)) and h[k] == prev[k]:
            k += 1
        extends = prev and k >= len(prev) - 1          # same conversation, previous reply is in the cache
        if not extends and L > 64 * k:
            trim_prompt_cache(cache, L - 64 * k)
            L = 64 * k
        ctx = [t for b in h for t in block_tokens(corpus, b)][:n_in]
        new = ctx[L:] if L < n_in else ctx[-1:]
        mx.synchronize()
        t0 = time.perf_counter()
        for j in range(0, len(new), CHUNK):
            logits = model(mx.array(new[j:j + CHUNK])[None], cache=cache)
        y = mx.argmax(logits[:, -1], axis=-1)
        mx.eval(y)
        ttft = time.perf_counter() - t0
        L += len(new)
        nd = max(1, min(DECODE_N, n_out))
        t1 = time.perf_counter()
        for _ in range(nd - 1):
            y = mx.argmax(model(y[:, None], cache=cache)[:, -1], axis=-1)
            mx.eval(y)
        dec = time.perf_counter() - t1
        L += nd - 1
        itl = dec / (nd - 1) if nd > 1 else float("nan")
        rest = max(0, n_out - nd)                   # remainder of the reply, untimed
        if rest and L + rest <= MAX_CTX + 4096:
            filler = [corpus[(L + i) % len(corpus)] for i in range(rest)]
            for j in range(0, rest, CHUNK):
                mx.eval(model(mx.array(filler[j:j + CHUNK])[None], cache=cache)[:, -1])
            L += rest
        prev = h
        rows.append({"turn": ti, "ctx": n_in, "new": len(new), "out": n_out, "ttft_s": ttft, "itl_s": itl,
                     "turn_s": ttft + (n_out - 1) * (itl if nd > 1 else 0)})
    return rows


def pct(v, p):
    v = sorted(x for x in v if x == x)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--turns", type=int, default=20)
    a = ap.parse_args()
    model, tok = load(str(MODEL))
    corpus = corpus_tokens(tok, 200_000)
    sessions = pick_sessions(a.sessions, a.turns)
    res = {"before": [], "after": []}
    # warm up both paths, and compile every tuned kernel variant before anything is timed
    sw = model.model.layers[0].mlp.switch_mlp
    for S in sorted({8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048}):
        x = mx.zeros((S, 2048), dtype=mx.bfloat16)
        inds = (mx.arange(S * 8) % 128).reshape(S, 8).astype(mx.uint32)
        mx.eval(K.moe(sw, x, inds, mx.full((S, 8), 0.125, dtype=mx.bfloat16)))
    replay(model, corpus, sessions[0], 2, False)
    replay(model, corpus, sessions[0], 2, True)
    for i, s in enumerate(sessions):
        order = ("before", "after") if i % 2 == 0 else ("after", "before")
        for name in order:
            rows = replay(model, corpus, s, a.turns, name == "after")
            for r in rows:
                r["session"] = s["id"][:12]
            res[name] += rows
            print(f"{s['id'][:12]} {name:6s}: {len(rows)} turns, TTFT p50 {pct([r['ttft_s'] for r in rows], .5)*1e3:.0f} "
                  f"p90 {pct([r['ttft_s'] for r in rows], .9)*1e3:.0f} ms, ITL p50 {pct([r['itl_s'] for r in rows], .5)*1e3:.1f} ms",
                  flush=True)
            save("agentx_replay_partial", {"rows": res})   # keep data if the run is stopped
    MODE["custom"] = False
    summ = {}
    for name, rows in res.items():
        summ[name] = {m: {"p50": pct([r[k] * sc for r in rows], .5), "p90": pct([r[k] * sc for r in rows], .9)}
                      for m, k, sc in (("ttft_ms", "ttft_s", 1e3), ("itl_ms", "itl_s", 1e3), ("turn_s", "turn_s", 1))}
        summ[name]["interactivity_tok_s"] = {"p50": 1e3 / summ[name]["itl_ms"]["p50"], "p90": 1e3 / summ[name]["itl_ms"]["p90"]}
    new = [r["new"] for r in res["before"]]
    print(f"\n{len(res['before'])} turns over {len(sessions)} sessions; new tokens per turn p50 {pct(new, .5)} p90 {pct(new, .9)}")
    for m in ("ttft_ms", "itl_ms", "interactivity_tok_s", "turn_s"):
        b, f = summ["before"][m], summ["after"][m]
        print(f"{m:>20}: before p50 {b['p50']:8.1f}  p90 {b['p90']:8.1f} | after p50 {f['p50']:8.1f}  p90 {f['p90']:8.1f}")
    save("agentx_replay", {"sessions": [s["id"] for s in sessions], "turns": a.turns, "decode_n": DECODE_N,
                           "custom_max_s": CUSTOM_MAX_S, "rows": res, "summary": summ})


if __name__ == "__main__":
    main()
