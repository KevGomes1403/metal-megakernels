"""The correctness gate alone, no timing: what to run after changing the compiler, an op or the gate itself.

    uv run python -m mkc verify [--models a,b] [--kinds decode,spec]

Decode: at every scorecard context and over the probe prompts, our greedy tokens are stock's, or stock - fed our tokens one at a
time - rates every token after the divergence within the tie margin. Speculation: every draft length emits our plain decode exactly
and replays identically. One process per model. Writes results/verify.json; exit status 1 = a failure.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import cases as C

OUT = C.ROOT / "results/verify.json"


def one(kind, key):
    """Gate one model (kind decode) or one speculative pair (kind spec) in this process. -> list of result rows."""
    from mlx_lm import load

    from bench.e2e_mlx import corpus_tokens
    from mkc.generate import prefill

    from . import profiles as P
    from . import worker as W
    model, lm, tok, Dec, path = W.load_model(key)
    kn = P.knobs(path)
    rows = []
    if kind == "decode":
        corpus = corpus_tokens(tok, 16000)
        for ctx in C.DECODE_CTX:
            ids = list(corpus[:ctx])
            cache, first = prefill(lm, ids)
            dec = Dec(model, cache, max_new=C.DECODE_TOKENS + 8, knobs=kn)
            r = W.decode_gate(model, lm, Dec, kn, ids, dec, first, C.DECODE_TOKENS)
            rows.append(dict(kind=kind, model=key, case=f"ctx{ctx}", **r))
            del dec
        probes = W.probe_gate(model, lm, Dec, kn, corpus, C.PROBES)
        for j, r in enumerate(probes):
            rows.append(dict(kind=kind, model=key, case=f"probe{j}", **r))
    else:
        dpath = C.MODELS[C.SPEC_PAIRS[key]][1]
        draft, _ = load(str(C.ROOT / dpath))
        tk, dk = P.spec_knobs(path, dpath)
        for name in C.SPEC_PROMPTS:
            ids = C.prompt_ids(tok, name)
            plain, decs, first, reference = W.spec_setup(model, lm, Dec, draft, kn, {**kn, **tk}, dk, ids, C.SPEC_KS, C.SPEC_TOKENS)
            ok, info = W.spec_gate(plain, reference(), decs, first, C.SPEC_TOKENS, len(ids))
            rows.append(dict(kind=kind, model=f"{key}+{C.SPEC_PAIRS[key]}", case=name, ok=ok, per_k={k: v["identical"] for k, v in info.items()}))
            del plain, decs
    return rows


def summary(rows):
    """One line per model and kind."""
    out = []
    for kind, model in dict.fromkeys((r["kind"], r["model"]) for r in rows):
        rs = [r for r in rows if (r["kind"], r["model"]) == (kind, model)]
        bad = [r["case"] for r in rs if not r["ok"]]
        if kind == "decode":
            n = sum(r["n"] for r in rs)
            detail = f"{len(rs)} prompts, {n} tokens, {sum(r['ties'] for r in rs)} not stock's first choice, worst {max(r['gap'] for r in rs):.3f} logits"
            odd = [f"{r['case']} token {p}: {x:.2f} on stock's decode path, {y:.2f} fed otherwise" for r in rs for p, x, y in r["unstable"]]
            detail += f"; {len(odd)} undetermined by stock itself ({'; '.join(odd)})" if odd else ""
        else:
            detail = f"{len(rs)} prompts, identical to plain decode and on replay"
        out.append(f"{'ok  ' if not bad else 'FAIL'}  {kind:<6} {model:<28} {detail}" + (f"  FAILED: {', '.join(bad)}" if bad else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc verify")
    ap.add_argument("--models", default="", help="comma-separated keys (default: every model present)")
    ap.add_argument("--kinds", default="decode,spec")
    ap.add_argument("--one", default="", help=argparse.SUPPRESS)     # internal: kind:key, run in this process
    ap.add_argument("--out", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one:
        Path(a.out).write_text(json.dumps(one(*a.one.split(":"))))
        return
    from bench.gpu_health import check
    keys = [k for k in (a.models.split(",") if a.models else C.MODELS) if C.available(k)]
    jobs = [(kind, k) for kind in a.kinds.split(",") for k in keys if kind == "decode" or (k in C.SPEC_PAIRS and C.available(C.SPEC_PAIRS[k]))]
    check()
    rows, failed, t0 = [], [], time.time()
    for kind, key in jobs:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "rows.json"
            p = subprocess.run([sys.executable, "-m", "mkc.harness.verify", "--one", f"{kind}:{key}", "--out", str(out)], cwd=C.ROOT,
                               capture_output=True, text=True)
            if p.returncode or not out.exists():
                failed.append(f"{kind} {key}")
                print(f"FAIL  {kind:<6} {key:<28} did not run: {(p.stderr.strip().splitlines() or ['?'])[-1][:150]}", flush=True)
                continue
            got = json.loads(out.read_text())
        rows += got
        print("\n".join(summary(got)), flush=True)
    check()
    OUT.write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M"), failed=failed, rows=rows), indent=1) + "\n")
    bad = sum(not r["ok"] for r in rows)
    print(f"\n{len(rows)} gates, {bad} failed, {len(failed)} jobs did not run, {time.time() - t0:.0f} s. {OUT.relative_to(C.ROOT)}")
    raise SystemExit(1 if bad or failed else 0)


if __name__ == "__main__":
    main()
