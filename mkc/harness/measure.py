"""Gates. Correctness before speed, and speed only against what stock MLX actually does for the same job.

Decode correctness: the megakernel's greedy tokens must equal stock mlx_lm's; where they differ, stock itself must rate the two
choices within `TIE` logits (the two sum in a different order, so exact ties can fall either way). Several prompts per model, so one
early tie cannot hide a later error. Speculation correctness: tokens identical to the megakernel's own plain decode, and a replay
gives the same tokens and acceptance (the target verifies everything, so a broken draft state shows only in acceptance).

Speed: interleaved rounds after a GPU health check, in alternating order. speedup = the median over rounds of the paired ratio
stock ms / ours ms (higher is better), reported with its interquartile range. A case is a `win` only if the median is at least 1.01 AND
the whole interquartile range is above 1, a `LOSS` only in the mirror case, otherwise a `tie`: session drift on this GPU is a few
percent, and a minimum-of-N comparison flips verdicts at that level. Speculative cases compare our best option (plain or fused spec at
its best k) against the best stock option (mlx_lm plain or speculative decode with the same draft at its best k), all in the same rounds.
"""
import time

import mlx.core as mx
import numpy as np
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models.cache import make_prompt_cache

TIE = 0.25      # logits: two bf16 steps at magnitude 16 .. 32
WIN, LOSS = 1.01, 0.99
OUTLIER = 1.08      # a round this much slower than its side's lower quartile was hit by something else on the machine
DISTURBED = 1.06    # stock this much slower than its own history on a case: the machine was not in its normal state


def quiet_rounds(ours, stock):
    """Mask of the rounds in which neither side ran far slower than usual (bursts: a browser repainting, a video). A pair is dropped
    whole, so neither side gains from it. If fewer than 3 rounds would remain, all are kept."""
    o, s = np.asarray(ours, float), np.asarray(stock, float)
    ok = (o <= OUTLIER * np.percentile(o, 25, method="lower")) & (s <= OUTLIER * np.percentile(s, 25, method="lower"))
    return ok if ok.sum() >= 3 else np.ones(len(o), bool)


def case_key(row):
    return f"{row['kind']}|{row['model']}|{row['case']}"


def sensors(row):
    """The times in a row that do not depend on our code: stock MLX on the same inputs."""
    if row["kind"] == "decode":
        return {"stock": row["stock_ms"]}
    return {"stock plain": row["stock_plain_ms"], "stock spec": row["stock_spec_ms"]}


def baselines(rows, last=12):
    """case -> {sensor: lower quartile over the case's last healthy measurements}. Disturbed rows stay in, so that a lasting change of
    the environment (an MLX upgrade) becomes the new normal instead of being flagged for ever."""
    seen = {}
    for r in rows:
        if r.get("healthy"):
            seen.setdefault(case_key(r), []).append(sensors(r))
    return {k: {n: float(np.percentile([s[n] for s in v[-last:]], 25)) for n in v[-1]} for k, v in seen.items()}


def slowdown(row, base):
    """How much slower stock ran than its history on this case (largest sensor ratio; 1 without history). Sustained load slows stock and
    us differently, so such a row's ratio cannot be trusted even when its rounds agree with each other."""
    return max((v / base[n] for n, v in sensors(row).items() if n in base), default=1.0) if base else 1.0


def compare(ours, stock):
    """Paired rounds (ms) -> dict(speedup, lo, hi, verdict, ours_ms, stock_ms)."""
    q = quiet_rounds(ours, stock)
    ours, stock = list(np.asarray(ours, float)[q]), list(np.asarray(stock, float)[q])
    r = np.array(stock) / np.array(ours)
    lo, med, hi = (float(v) for v in np.percentile(r, (25, 50, 75)))
    verdict = "win" if med >= WIN and lo > 1 else "LOSS" if med <= LOSS and hi < 1 else "tie"
    return dict(speedup=med, lo=lo, hi=hi, verdict=verdict, ours_ms=median(ours), stock_ms=median(stock))


def stock_decode(lm, ids, n):
    """(ms per token, n greedy tokens) of stock mlx_lm decode; the first token (prefill) is not timed."""
    t, toks = [], []
    for y, _ in generate_step(mx.array(ids), lm, max_tokens=n + 1, prompt_cache=make_prompt_cache(lm)):
        t.append(time.perf_counter())
        toks.append(int(y))
    return (t[-1] - t[1]) / (len(t) - 2) * 1e3, toks


def stock_spec(lm, draft, ids, n, k):
    """mlx_lm speculative decoding, timed between round ends. Returns (ms per token, tokens per round)."""
    toks, ends = 0, []
    for _, _, from_draft in speculative_generate_step(mx.array(ids), lm, draft, num_draft_tokens=k, max_tokens=n + 1):
        toks += 1
        if not from_draft:
            ends.append((time.perf_counter(), toks))
    (t0, n0), (t1, n1) = ends[0], ends[-1]
    return (t1 - t0) / (n1 - n0) * 1e3, toks / len(ends)


def position_regrets(lm, ids, tokens, start):
    """For every position >= start of `tokens` (a continuation of `ids`): how far below stock's best logit stock rates that token, with
    stock fed the same tokens through its cache exactly as its own greedy decode is (stock_decode's tokens must score 0): the prompt
    without its last token in 2048-token pieces, then one token at a time. Another split rounds differently, and sensitive models
    (GLM-4.7-Flash) then disagree with themselves by whole logits."""
    cache = make_prompt_cache(lm)
    for i in range(0, len(ids) - 1, 2048):
        lm(mx.array(ids[i:min(i + 2048, len(ids) - 1)])[None], cache=cache)
        mx.eval([c.state for c in cache])
    lg = lm(mx.array(ids[-1:])[None], cache=cache)
    out = []
    for i, t in enumerate(tokens):
        if i >= start:
            row = lg[0, -1].astype(mx.float32)
            out.append(float(mx.max(row) - row[t]))
        if i + 1 < len(tokens):
            lg = lm(mx.array([[t]]), cache=cache)
        mx.eval(lg)
    return out


def other_paths(lm, seq, token):
    """How far below its best stock rates `token` after `seq`, minimized over two other ways of feeding stock the very same tokens:
    all at once, and all but the last at once, then the last."""
    out = []
    for split in (False, True):
        cache = make_prompt_cache(lm)
        if split:
            lm(mx.array(seq[:-1])[None], cache=cache)
            mx.eval([c.state for c in cache])
        row = lm(mx.array(seq[-1:] if split else seq)[None], cache=cache)[0, -1].astype(mx.float32)
        out.append(float(mx.max(row) - row[token]))
    return min(out)


UNSTABLE_MAX = 2     # more disputed positions than this in one stream is a failure whatever other feeding orders say


def check_tokens(lm, ids, mine, stock, regrets=position_regrets, other=other_paths):
    """Compare greedy streams that both start with the first generated token. Where ours leaves stock's, EVERY later token of ours is
    still checked: stock, fed our tokens, must rate each within TIE of its best.
    A position that fails is only excused if stock itself does not determine it - fed the same tokens in another valid order, it ranks
    ours within TIE - and every such position is listed in "unstable" (position, regret on the decode path, regret on the other).
    Returns {agree, n, gap (worst accepted or not), ties, unstable, ok}."""
    n = min(len(mine), len(stock))
    i = next((i for i in range(n) if mine[i] != stock[i]), n)
    r = {"agree": i, "n": n, "gap": 0.0, "ties": 0, "unstable": [], "ok": True}
    if i < n:
        g = regrets(lm, ids, mine[:n], i)
        over = [(i + j, x) for j, x in enumerate(g) if x > TIE]
        if len(over) <= UNSTABLE_MAX:
            for p, x in over:
                alt = other(lm, list(ids) + list(mine[:p]), mine[p])
                if alt <= TIE:
                    r["unstable"].append((p, x, alt))
                    g[p - i] = alt
        r["gap"], r["ties"] = max(g), sum(x > 0 for x in g)
        r["ok"] = r["gap"] <= TIE
    return r


def interleave(fns, reps, retire=None, min_reps=3):
    """Run every callable once to warm up, then up to `reps` interleaved rounds, every other one in reverse order (so no callable always
    runs after the same neighbour). name -> list of results, one per round.
    retire(results, live names) -> names that need no further rounds (their question is settled); asked after each round from
    `min_reps` on. Most of an evaluation's time goes into candidates that are clearly worse and cases that are clearly decided."""
    for f in fns.values():
        f()
    live = dict(fns)
    out = {n: [] for n in fns}
    for i in range(reps):
        for n, f in list(live.items())[:: -1 if i % 2 else 1]:
            out[n].append(f())
        if retire and i + 1 >= min_reps:
            for n in list(retire(out, list(live))):
                live.pop(n, None)
            if not live:
                break
    return out


def settled(ours, stock, margin=0.005):
    """Is a case's verdict clear enough to stop early? The whole interquartile range lies beyond the win (or loss) line by `margin`, or
    lies inside the tie band."""
    c = compare(ours, stock)
    return c["lo"] > WIN + margin or c["hi"] < LOSS - margin or (c["lo"] > LOSS and c["hi"] < WIN)


def timed(dec, offset, first, n):
    """ms per token of dec.run replayed from `offset`."""
    dec.offset = offset
    t0 = time.perf_counter()
    dec.run(first, n)
    return (time.perf_counter() - t0) / n * 1e3


def timed_spec(dec, offset, first, n):
    """ms per emitted token of a speculative run asked for n tokens. The last round can pass n; those tokens are real output (generate keeps
    them) and the GPU time includes them, like stock's, which is timed over whole rounds."""
    dec.offset = offset
    t0 = time.perf_counter()
    out = dec.run(first, n, overshoot=True)
    return (time.perf_counter() - t0) / len(out) * 1e3


def median(v):
    s = sorted(v)
    return float(np.median(s))
