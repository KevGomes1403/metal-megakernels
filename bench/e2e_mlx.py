"""End-to-end MLX baselines for Qwen3-30B-A3B-4bit (mlx-lm as shipped: generate_step,
prefill_step_size=2048, bf16 KV cache, greedy sampling, EOS ignored).

Prompt text is real code (llama.cpp sources) so MoE routing sees realistic tokens.

  cold      cold prefill of S tokens -> TTFT, then 128 decode tokens at depth S
  long      8k prompt / 1k output: TTFT + per-token latency over the whole response
  midfill   P cached + S new tokens ("midfill"/extend prefill). The cache is trimmed
            back after each run, which is also exactly the edited-context case
            (cache valid up to P, recompute the rest).
  idle      TTFT for a midfill right after another request vs after a 2s idle gap
            (tool-call time) -- does GPU clock ramp-down show up in TTFT?
  session   synthetic opencode-like agent session: large system prompt + tool defs,
            then turns of (tool output appended -> model reply), with tool gaps, up
            to ~30k context; occasional context edit (cache invalidated mid-context).

    uv run python -m bench.e2e_mlx [cold long midfill idle session]
"""

import random
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from .common import save
from .model_bytes import MODEL, account, decode_bytes, prefill_flops

ROOT = Path(__file__).resolve().parent.parent
BW, PEAK = 128e9, 15.5e12  # measured in step 1
MAX_CTX = 32768


def corpus_tokens(tok, n):
    src = ROOT / "third_party/llama.cpp"
    files = sorted([*src.glob("src/*.cpp"), *src.glob("ggml/src/*.c"), *src.glob("ggml/src/ggml-metal/*"),
                    *src.glob("tools/server/*.cpp")])
    ids = []
    for f in files:
        if f.is_file():
            ids += tok.encode(f"\n// FILE: {f.relative_to(src)}\n" + f.read_text(errors="ignore"))
        if len(ids) >= n:
            break
    assert len(ids) >= n, f"corpus too small: {len(ids)}"
    return ids[:n]


def run(model, prompt_ids, cache, max_tokens):
    """Returns (ttft_s, [inter-token gaps], tokens). TTFT = prefill + first token."""
    t0 = time.perf_counter()
    times, toks = [], []
    for y, _ in generate_step(mx.array(prompt_ids), model, max_tokens=max_tokens, prompt_cache=cache):
        times.append(time.perf_counter())
        toks.append(int(y))
    # generate_step feeds every yielded token back (cache gains len(prompt) + max_tokens)
    # and leaves one speculative decode step in flight; drain it outside the timing.
    mx.synchronize()
    gaps = [b - a for a, b in zip(times, times[1:])]
    return times[0] - t0, gaps, toks


def itl_stats(gaps, depth):
    g = sorted(gaps[2:]) if len(gaps) > 4 else sorted(gaps)  # drop pipeline warmup
    med = statistics.median(g)
    return {"median_ms": med * 1e3, "p90_ms": g[int(0.9 * (len(g) - 1))] * 1e3, "tok_s": 1 / med,
            "MBU": decode_bytes(depth) / med / BW, "floor_ms": decode_bytes(depth) / BW * 1e3}


def cold(model, ids):
    print("\n== cold prefill + decode-at-depth (128 tokens) ==")
    print(f"{'S':>6} {'TTFT s':>8} {'pp tok/s':>9} {'MFU':>6} {'ITL ms':>7} {'floor':>6} {'MBU':>5}")
    rows = []
    for S in (512, 1024, 2048, 4096, 8192, 16384, 32000):
        reps = 3 if S <= 8192 else 2
        ttfts, last = [], None
        for _ in range(reps):
            cache = make_prompt_cache(model)
            ttft, gaps, _ = run(model, ids[:S], cache, 129)
            ttfts.append(ttft)
            last = gaps
            del cache
            mx.clear_cache()
        ttft = min(ttfts)
        d = itl_stats(last, S + 64)
        r = {"S": S, "ttft_s": ttft, "ttft_all": ttfts, "pp_tok_s": S / ttft,
             "MFU": prefill_flops(S) / ttft / PEAK, "decode": d}
        rows.append(r)
        print(f"{S:6d} {ttft:8.2f} {S/ttft:9.0f} {r['MFU']:6.1%} {d['median_ms']:7.2f} {d['floor_ms']:6.2f} {d['MBU']:5.1%}")
    return rows


def long_gen(model, ids):
    print("\n== 8k prompt / 1k output ==")
    out = []
    for rep in range(2):
        cache = make_prompt_cache(model)
        ttft, gaps, _ = run(model, ids[:8192], cache, 1024)
        del cache
        mx.clear_cache()
        total = ttft + sum(gaps)
        buckets = [statistics.median(gaps[i:i + 128]) * 1e3 for i in range(0, len(gaps), 128)]
        out.append({"ttft_s": ttft, "decode_s": sum(gaps), "total_s": total,
                    "decode_tok_s": len(gaps) / sum(gaps), "itl_ms_per_128": buckets,
                    "decode": itl_stats(gaps, 8192 + 512)})
        print(f"rep {rep}: TTFT {ttft:.2f}s  decode {sum(gaps):.1f}s ({len(gaps)/sum(gaps):.1f} tok/s)  "
              f"total {total:.1f}s  ITL by 128-tok bucket: {' '.join(f'{b:.1f}' for b in buckets)}")
    return out


def midfill(model, ids):
    print("\n== midfill: P cached + S new ==")
    print(f"{'P':>6} {'S':>5} {'TTFT ms':>8} {'new tok/s':>9} {'MFU':>6}")
    rows = []
    for P in (0, 2048, 8192, 16384, 24576):
        cache = make_prompt_cache(model)
        if P:
            run(model, ids[:P], cache, 1)  # builds P (+1 generated) tokens
            trim_prompt_cache(cache, 1)
        for S in (64, 256, 1024, 4096):
            ttfts = []
            for _ in range(3):
                ttft, _, _ = run(model, ids[P:P + S], cache, 1)
                trim_prompt_cache(cache, S + 1)  # back to exactly P cached tokens
                ttfts.append(ttft)
            assert cache[0].offset == P, (cache[0].offset, P)
            ttft = min(ttfts)
            r = {"P": P, "S": S, "ttft_s": ttft, "ttft_all": ttfts, "new_tok_s": S / ttft,
                 "MFU": prefill_flops(S, P) / ttft / PEAK}
            rows.append(r)
            print(f"{P:6d} {S:5d} {ttft*1e3:8.1f} {S/ttft:9.0f} {r['MFU']:6.1%}")
        del cache
        mx.clear_cache()
    return rows


def idle(model, ids):
    print("\n== TTFT after idle gap (P=8192, S=256) ==")
    cache = make_prompt_cache(model)
    run(model, ids[:8192], cache, 1)
    trim_prompt_cache(cache, 1)
    res = {}
    for gap in (0.0, 2.0, 0.0, 2.0, 0.0, 2.0):
        time.sleep(gap)
        ttft, _, _ = run(model, ids[8192:8448], cache, 1)
        trim_prompt_cache(cache, 257)
        res.setdefault(str(gap), []).append(ttft)
    for g, v in res.items():
        print(f"gap {g}s: TTFT {[round(x*1e3) for x in v]} ms")
    return res


def session(model, ids, seed=0):
    """Synthetic agent session. Shapes are assumptions (see notes), not a trace."""
    rng = random.Random(seed)
    sys_len = 6000            # system prompt + tool schemas (coding harnesses ship several k tokens)
    print(f"\n== synthetic agent session (system {sys_len} tok, to ~30k ctx) ==")
    cache = make_prompt_cache(model)
    ctx = 0                   # tokens in cache
    pos = 0                   # next corpus position
    turns = []
    pending = ids[pos:pos + sys_len] + ids[pos + sys_len:pos + sys_len + 200]  # + first user msg
    pos += sys_len + 200
    t_sess = time.perf_counter()
    while True:
        out_len = min(1024, max(32, int(rng.lognormvariate(5.6, 0.8))))  # median ~270 tok
        if ctx + len(pending) + out_len > 30000:
            break
        edit = None
        if turns and rng.random() < 0.1:  # harness rewrites earlier context (e.g. truncates old tool output)
            cut = rng.randint(sys_len, ctx)
            edit = ctx - cut
            trim_prompt_cache(cache, edit)
            pending = ids[pos:pos + edit] + pending  # stand-in for the rewritten tail
            pos += edit
            ctx = cut
        cached = ctx
        ttft, gaps, toks = run(model, pending, cache, out_len)
        dec = sum(gaps)
        ctx += len(pending) + len(toks)  # generate_step caches every yielded token
        turns.append({"cached": cached, "new": len(pending), "out": len(toks), "edit_recompute": edit,
                      "ttft_s": ttft, "decode_s": dec, "itl_ms": dec / max(1, len(gaps)) * 1e3,
                      "hit_rate": cached / (cached + len(pending))})
        t = turns[-1]
        print(f"turn {len(turns):2d} ctx {cached:6d}+{t['new']:5d} hit {t['hit_rate']:5.1%} "
              f"TTFT {ttft*1e3:7.0f}ms  out {t['out']:4d} @ {t['itl_ms']:5.1f}ms"
              + (f"  [edit: recompute {edit}]" if edit else ""))
        assert cache[0].offset == ctx, (cache[0].offset, ctx)
        tool_out = min(6000, max(20, int(rng.lognormvariate(6.2, 1.2))))  # median ~490 tok, heavy tail
        pending = ids[pos:pos + tool_out]
        pos += tool_out
        time.sleep(rng.uniform(0.3, 2.0))  # tool execution: GPU idle
    wall = time.perf_counter() - t_sess
    pre = sum(t["ttft_s"] for t in turns)
    dec = sum(t["decode_s"] for t in turns)
    tot_new = sum(t["new"] for t in turns)
    tot_cached = sum(t["cached"] for t in turns)
    summary = {"turns": len(turns), "final_ctx": ctx, "prefill_s": pre, "decode_s": dec, "wall_s": wall,
               "token_hit_rate": tot_cached / (tot_cached + tot_new),
               "prefill_share_of_gpu_time": pre / (pre + dec)}
    print(f"turns {len(turns)}, final ctx {ctx}: prefill {pre:.1f}s, decode {dec:.1f}s "
          f"(prefill = {pre/(pre+dec):.0%} of model time), token hit rate {summary['token_hit_rate']:.1%}")
    del cache
    mx.clear_cache()
    return {"summary": summary, "turns": turns,
            "assumptions": {"system_tokens": sys_len, "out_len": "lognormal(5.6,0.8) clip[32,1024]",
                            "tool_out": "lognormal(6.2,1.2) clip[20,6000]", "edit_prob": 0.1,
                            "tool_gap_s": "U(0.3,2.0)", "max_ctx": 30000}}


def main():
    which = sys.argv[1:] or ["cold", "long", "midfill", "idle", "session"]
    model, tok = load(str(MODEL))
    ids = corpus_tokens(tok, 80000)
    run(model, ids[:256], make_prompt_cache(model), 8)  # warm up kernels
    res = {"account": account(), "BW": BW, "PEAK": PEAK}
    fns = {"cold": cold, "long": long_gen, "midfill": midfill, "idle": idle, "session": session}
    for w in which:
        res[w] = fns[w](model, ids)
    res["peak_mem_GB"] = mx.get_peak_memory() / 1e9
    print(f"\npeak memory {res['peak_mem_GB']:.1f} GB")
    save("e2e_mlx" + ("_" + "_".join(sys.argv[1:]) if sys.argv[1:] else ""), res)


if __name__ == "__main__":
    main()
