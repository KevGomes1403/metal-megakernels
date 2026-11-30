"""Quick Inkling-2-Mini engine comparison over an OpenAI-compatible streaming server.

Every engine serves the same NVFP4 weights (thinkingmachines/Inkling-2-Mini; llama.cpp
reads ggml-org's NVFP4 GGUF of it) and gets byte-identical requests: real text
(llama.cpp source, tokenized with the HF tokenizer and decoded back), temperature 0,
speculative decoding off. Timing is client-side from the SSE stream:
TTFT = request -> first token, ITL = gaps between later tokens.

Workloads (2 reps each, fresh text per rep unless noted):
  short    512-token prompt, 128 decoded
  long     16K-token prompt, 128 decoded
  midfill  8K prefix sent first (untimed, warms the prefix cache), then prefix + 512
           new tokens -> TTFT is the midfill, then 128 decoded
  agentx   AgentX session 1cdb6c60ce49, first 8 main-stream turns (ctx 1.7K..25K),
           32 tokens decoded per turn (prefix cache carries shared blocks)
  quality  3 fixed prompts, 48 greedy tokens; texts saved for cross-engine agreement

    uv run python -m bench.inkling_bench --engine llamacpp --url http://localhost:8091 --pid <server pid>
"""

import argparse
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

from .common import save

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "data/inkling/hf/tokenizer.json"
TRACES = ROOT / "data/agentx/traces.jsonl"
SESSION = "1cdb6c60ce49"
REPS = 2


def corpus_ids(tok, n):
    src = ROOT / "third_party/llama.cpp"
    files = sorted([*src.glob("src/*.cpp"), *src.glob("ggml/src/*.c"), *src.glob("tools/server/*.cpp")])
    ids = []
    for f in files:
        ids += tok.encode(f"\n// FILE: {f.relative_to(src)}\n" + f.read_text(errors="ignore")).ids
        if len(ids) >= n:
            return ids[:n]
    raise RuntimeError("corpus too small")


def stream(url, prompt, max_tokens):
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                       "ignore_eos": True, "cache_prompt": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(url + "/v1/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    times, text, usage = [], [], None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                if c.get("text"):
                    times.append(time.perf_counter())
                    text.append(c["text"])
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"ttft_s": times[0] - t0, "itl_s": statistics.median(gaps) if gaps else float("nan"),
            "n_out": len(times), "usage": usage, "text": "".join(text)}


def footprint_peak_mb(pid):
    if not pid:
        return None
    out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "phys_footprint_peak" in line:
            v, unit = line.split(":")[1].split()
            return float(v) * {"KB": 1e-3, "MB": 1, "GB": 1e3}[unit]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--only", default="short,long,midfill,agentx,quality")
    ap.add_argument("--offset", type=int, default=0, help="corpus start, so reruns miss server prompt caches")
    a = ap.parse_args()
    tok = Tokenizer.from_file(str(TOK))
    ids = corpus_ids(tok, 200_000)
    dec = lambda x: tok.decode(x, skip_special_tokens=False)
    res = {"engine": a.engine, "rows": {}}
    stream(a.url, dec(ids[:64]), 8)   # warm-up
    todo = a.only.split(",")
    off = a.offset

    def fresh(n):
        nonlocal off
        p = dec(ids[off:off + n])
        off += n
        return p

    if "short" in todo:
        res["rows"]["short"] = [stream(a.url, fresh(512), 128) for _ in range(REPS)]
        save(f"inkling_{a.engine}", res)
    if "long" in todo:
        res["rows"]["long"] = [stream(a.url, fresh(16384), 128) for _ in range(REPS)]
        save(f"inkling_{a.engine}", res)
    if "midfill" in todo:
        rows = []
        for _ in range(REPS):
            base = ids[off:off + 8192 + 512]
            off += 8192 + 512
            stream(a.url, dec(base[:8192]), 1)
            rows.append(stream(a.url, dec(base), 128))
        res["rows"]["midfill"] = rows
        save(f"inkling_{a.engine}", res)
    if "agentx" in todo:
        sess = next(json.loads(l) for l in open(TRACES) if l.startswith('{"id": "' + SESSION) or SESSION in l[:80])
        main_ = [r for r in sess["requests"] if r.get("type") in ("s", "n")][:8]
        blk = lambda h: ids[(int(h) * 2654435761) % (len(ids) - 64):][:64]
        rows = []
        for r in main_:
            ctx = [t for h in r["hash_ids"] for t in blk(h)][:r["in"]]
            o = stream(a.url, dec(ctx), 32)
            o.update(ctx=r["in"], out_real=r["out"], turn_s=o["ttft_s"] + (r["out"] - 1) * o["itl_s"])
            rows.append(o)
        res["rows"]["agentx"] = rows
        save(f"inkling_{a.engine}", res)
    if "quality" in todo:
        prompts = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
                   "Explain in one paragraph why the sky is blue."]
        res["rows"]["quality"] = [stream(a.url, p, 48) for p in prompts]
    res["footprint_peak_mb"] = footprint_peak_mb(a.pid)
    for k, rows in res["rows"].items():
        if k == "quality":
            continue
        t = sorted(r["ttft_s"] for r in rows)
        i = sorted(r["itl_s"] for r in rows)
        print(f"{a.engine:10s} {k:8s} TTFT p50 {statistics.median(t)*1e3:8.0f} ms  max {t[-1]*1e3:8.0f} | "
              f"ITL p50 {statistics.median(i)*1e3:6.1f} ms ({1/statistics.median(i):5.1f} tok/s)  max {i[-1]*1e3:6.1f}",
              flush=True)
    print("quality:", [r["text"][:60] for r in res["rows"].get("quality", [])])
    print("footprint peak MB:", res["footprint_peak_mb"])
    save(f"inkling_{a.engine}", res)


if __name__ == "__main__":
    main()
