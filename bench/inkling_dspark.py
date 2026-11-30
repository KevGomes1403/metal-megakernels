"""Inkling-2-Mini + DSpark drafter in llama.cpp: acceptance and decode speed on real prompts.

Prompts (data/inkling/spec/, fetched from the HF datasets server):
  gsm8k      first 8 test questions, "think step by step"
  humaneval  first 8 problems, "complete this function"
  mtbench    first turn of 2 prompts per category (8 categories)
  longctx    2 x 8K tokens of llama.cpp source as a raw completion, 256 tokens, ignore_eos
             (decode at depth, the same text as the inkling_bench 'long'/'midfill' rows)
Chat prompts use the chat template, temperature 0, up to 384 tokens, stopping at EOS.

Per request: the server's timings (predicted_n/ms, draft_n, draft_n_accepted). With the server
started under LLAMA_TRACE=1 the log has one 'accepted a/K draft tokens' line per round, which gives
the per-round acceptance histogram (and so the acceptance for any smaller K, since a block's drafts
do not depend on K).

    LLAMA_TRACE=1 llama-server ... --log-file LOG
    python3 bench/inkling_dspark.py --tag k7 --url http://localhost:8092 --log LOG
"""

import argparse
import collections
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "data/inkling/spec"
OUT = ROOT / "results/inkling_dspark.json"
MAX_TOK = 384
ACC = re.compile(rb"accepted\s+(\d+)/\s*(\d+) draft tokens")


def rows(name):
    return [r["row"] for r in json.load(open(SPEC / f"{name}.json"))["rows"]]


def prompts():
    out = [("gsm8k", r["question"] + "\nThink step by step, then give the final answer.") for r in rows("gsm8k")[:8]]
    out += [("humaneval", "Complete this Python function. Reply with only the code.\n\n```python\n" + r["prompt"] + "```")
            for r in rows("openai_humaneval")[:8]]
    seen = collections.Counter()
    for r in rows("mt_bench_prompts"):
        if seen[r["category"]] < 2:
            seen[r["category"]] += 1
            out.append(("mtbench", r["prompt"][0]))
    return out


def longctx(n_ctx=8192, reps=2):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "data/inkling/hf/tokenizer.json"))
    src = ROOT / "third_party/llama.cpp"
    ids = []
    for f in sorted([*src.glob("src/*.cpp"), *src.glob("ggml/src/*.c")]):
        ids += tok.encode(f"\n// FILE: {f.relative_to(src)}\n" + f.read_text(errors="ignore")).ids
        if len(ids) >= n_ctx * reps + 50_000:
            break
    # offset past the corpus the other benches used first, so the prompt cache misses
    return [tok.decode(ids[50_000 + i * n_ctx:50_000 + (i + 1) * n_ctx], skip_special_tokens=False) for i in range(reps)]


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    return d, time.perf_counter() - t0


def rounds(log, start):
    if not log:
        return []
    with open(log, "rb") as f:
        f.seek(start)
        return [(int(a), int(k)) for a, k in ACC.findall(f.read())]


def run(url, log, domain, kind, p):
    start = Path(log).stat().st_size if log else 0
    if kind == "chat":
        d, wall = post(url, "/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "temperature": 0,
                                                     "max_tokens": MAX_TOK, "cache_prompt": False})
        m = d["choices"][0]["message"]
        text, reasoning = m.get("content") or "", m.get("reasoning_content") or ""
    else:
        d, wall = post(url, "/completion", {"prompt": p, "n_predict": 256, "temperature": 0, "ignore_eos": True,
                                            "cache_prompt": False})
        text, reasoning = d["content"], ""
    time.sleep(0.2)   # let the log flush
    t = d["timings"]
    return {"domain": domain, "prompt_n": t["prompt_n"], "n": t["predicted_n"], "ms": t["predicted_ms"],
            "draft_n": t.get("draft_n", 0), "draft_acc": t.get("draft_n_accepted", 0), "rounds": rounds(log, start),
            "text": text[:400], "reasoning_chars": len(reasoning)}


def summarize(rs):
    n, ms = sum(r["n"] for r in rs), sum(r["ms"] for r in rs)
    rd = [a for r in rs for a, _ in r["rounds"]]
    s = {"requests": len(rs), "tokens": n, "tok_s": n / ms * 1e3, "ms_per_tok": ms / n}
    if rd:
        K = max(k for r in rs for _, k in r["rounds"])
        hist = collections.Counter(rd)
        s |= {"rounds": len(rd), "AL": 1 + sum(rd) / len(rd), "ms_per_round": ms / len(rd),
              "hist": [hist[i] / len(rd) for i in range(K + 1)],
              # P(position i accepted | positions < i accepted), and AL if the draft were cut to k
              "p_cond": [sum(hist[j] for j in range(i, K + 1)) / max(1, sum(hist[j] for j in range(i - 1, K + 1)))
                         for i in range(1, K + 1)],
              "AL_at_k": {k: 1 + sum(min(a, k) for a in rd) / len(rd) for k in range(1, K + 1)}}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://localhost:8092")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    post(a.url, "/completion", {"prompt": "Hello", "n_predict": 8})   # warm-up
    todo = [(d, "chat", p) for d, p in prompts()] + [("longctx", "raw", p) for p in longctx()]
    rs = []
    for i, (d, kind, p) in enumerate(todo):
        r = run(a.url, a.log, d, kind, p)
        rs.append(r)
        extra = f" AL {1 + r['draft_acc'] / max(1, len(r['rounds'])):.2f}" if r["rounds"] else ""
        print(f"[{a.tag}] {i + 1:2d}/{len(todo)} {d:9s} ctx {r['prompt_n']:5d} out {r['n']:3d} "
              f"{r['n'] / r['ms'] * 1e3:5.1f} tok/s{extra} think {r['reasoning_chars']}", flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    by = collections.defaultdict(list)
    for r in rs:
        by[r["domain"]].append(r)
    res[a.tag] = {"all": summarize(rs), **{d: summarize(v) for d, v in by.items()}, "requests": rs}
    OUT.write_text(json.dumps(res, indent=1))
    for d in ["all", *by]:
        s = res[a.tag][d]
        print(f"[{a.tag}] {d:9s} {s['tok_s']:5.1f} tok/s" + (f"  AL {s['AL']:.2f}  {s['ms_per_round']:.1f} ms/round" if "AL" in s else ""))


if __name__ == "__main__":
    main()
