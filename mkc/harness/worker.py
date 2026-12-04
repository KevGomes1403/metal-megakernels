"""One model (or speculative pair) per process, so large models never share memory. Writes a list of case results as JSON.

    python -m mkc.harness.worker decode qwen3-8b --out FILE
    python -m mkc.harness.worker spec qwen3-8b --out FILE
"""
import argparse
import hashlib
import inspect
import json
import time

from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

import mlx.core as mx

from bench.gpu_health import check
from mkc.archs import arch
from mkc.generate import prefill

from . import cases as C
from . import measure as M
from . import profiles as P


def load_model(key):
    name, path = C.MODELS[key]
    _, Dec, pick = arch(name)
    model, tok = load(str(C.ROOT / path))
    return model, pick(model), tok, Dec, path


def fingerprint(model_dir, params, *programs):
    """Identity of one measured case: everything that decides what runs on the GPU. The compiled kernel source and instruction words
    capture the compiler, ops, knobs and context; the host-side launch code, the stock libraries and the judge are hashed beside them.
    An unchanged fingerprint means the earlier result still stands, so a change is only re-measured where it reaches."""
    import mlx_lm

    from mkc.core import Graph
    from mkc.passes import Compiled
    from mkc.spec import SpecDecoder
    h = hashlib.sha1()
    for x in (model_dir, json.dumps(params, sort_keys=True), mx.__version__, mlx_lm.__version__):
        h.update(str(x).encode())
    for f in (Compiled.run, Compiled.build_table, SpecDecoder.run, SpecDecoder.reset, M):
        h.update(inspect.getsource(f).encode())
    for d in programs:
        h.update(d.prog.key.encode())
        h.update(d.prog.words.tobytes())
    return h.hexdigest()[:16]


BUSY = []          # set once a case stayed disturbed through its retries: the load is lasting, so later cases are measured once


def quietest(measure, base, retries=2, wait=20):
    """Measure a case; while stock says the machine was disturbed, wait and measure again. Returns the quietest attempt, marked."""
    best, retries = None, 0 if BUSY else retries
    for i in range(retries + 1):
        row = measure()
        row["slowdown"] = round(M.slowdown(row, base.get(M.case_key(row))), 3)
        row["disturbed"] = row["slowdown"] > M.DISTURBED
        if best is None or row["slowdown"] < best["slowdown"]:
            best = row
        if not row["disturbed"]:
            break
        if i < retries:
            time.sleep(wait)
    if best["disturbed"] and retries:
        BUSY.append(True)
    return best


def decode_gate(model, lm, Dec, kn, ids, dec, first, tokens):
    """The correctness gate of one context: dec's greedy tokens against stock's, every token after a divergence rated by stock."""
    mine = [first] + dec.run(first, tokens - 1)
    return M.check_tokens(lm, ids, mine, M.stock_decode(lm, ids, tokens)[1])


def probe_gate(model, lm, Dec, kn, corpus, probes):
    """Correctness over several unrelated prompts (a few tokens each)."""
    out = []
    for j in range(probes):
        off, ln = 1009 * (j + 1), (48, 200, 700)[j % 3]
        ids = list(corpus[off:off + ln])
        cache, first = prefill(lm, ids)
        dec = Dec(model, cache, max_new=16, knobs=kn)
        out.append(decode_gate(model, lm, Dec, kn, ids, dec, first, 8))
        del dec
    return out


def spec_gate(plain, ref, decs, first, tokens, ctx):
    """Each speculative decoder must emit the plain reference exactly and replay to the same tokens and acceptance.
    -> (all identical, {k: dict(tpr, identical)})"""
    info, correct = {}, True
    for k, dec in decs.items():
        out = dec.run(first, tokens)
        hist = dec.accept_histogram()
        rounds, emitted = sum(hist), dec.emitted
        dec.offset = ctx
        same = out == ref and dec.run(first, tokens) == out and dec.accept_histogram() == hist
        correct &= same
        dec.prog.run(iters=1, compile_only=True)
        info[k] = dict(tpr=emitted / rounds, identical=same)
    return correct, info


def spec_setup(model, lm, Dec, draft, kn, tk, dk, ids, ks, tokens):
    """The plain decoder, one fused decoder per draft length, and the reference tokens they must reproduce."""
    from mkc.spec import SpecDecoder
    ctx = len(ids)
    cache, first = prefill(lm, ids)
    plain = Dec(model, cache, max_new=tokens + 8, knobs=kn)
    decs = {}
    for k in ks:
        tc, _ = prefill(lm, ids)
        dc, _ = prefill(draft, ids)
        decs[k] = SpecDecoder(model, tc, draft, dc, k=k, max_new=tokens + 8, tknobs=tk, dknobs=dk, prompt_ids=ids)

    def reference():
        plain.offset = ctx
        if {**kn, **tk} == kn:
            return plain.run(first, tokens)
        rc, _ = prefill(lm, ids)     # the speculative target has its own knobs: its reference is the plain decoder with the same summation order
        return Dec(model, rc, max_new=tokens + 8, knobs={**kn, **tk}).run(first, tokens)

    return plain, decs, first, reference


def decode_cases(key, ctxs, tokens, reps, probes, known, base):
    model, lm, tok, Dec, path = load_model(key)
    from bench.e2e_mlx import corpus_tokens
    kn = P.knobs(path)
    corpus = corpus_tokens(tok, 16000)
    probe = None

    for ctx in ctxs:
        ids = list(corpus[:ctx])
        cache, first = prefill(lm, ids)
        dec = Dec(model, cache, max_new=tokens + 8, knobs=kn)
        fp = fingerprint(path, dict(kind="decode", ctx=ctx, tokens=tokens, probes=probes), dec)
        if fp in known:
            yield dict(known[fp], cached=True)
            continue
        probe = probe_gate(model, lm, Dec, kn, corpus, probes) if probe is None else probe     # only if something must be measured
        corr = decode_gate(model, lm, Dec, kn, ids, dec, first, tokens)
        dec.prog.run(iters=1, compile_only=True)
        gate = corr["ok"] and all(p["ok"] for p in probe)

        def measure():
            r = M.interleave({"ours": lambda: M.timed(dec, ctx, first, tokens), "stock": lambda: M.stock_decode(lm, ids, tokens)[0]}, reps,
                             retire=lambda out, live: live if M.settled(out["ours"], out["stock"]) else [], min_reps=min(4, reps))
            return dict(kind="decode", model=key, case=f"ctx{ctx}", fingerprint=fp, **M.compare(r["ours"], r["stock"]), correct=gate,
                        rounds=len(r["ours"]), agree=f"{corr['agree']}/{corr['n']}", gap=max(c["gap"] for c in [corr] + probe),
                        ties=sum(c["ties"] for c in [corr] + probe), unstable=sum(len(c["unstable"]) for c in [corr] + probe),
                        probes=f"{sum(p['ok'] for p in probe)}/{len(probe)}", probe_exact=f"{sum(p['agree'] == p['n'] for p in probe)}/{len(probe)}", knobs=kn)

        yield quietest(measure, base)
        del dec


def spec_cases(key, prompts, ks, tokens, reps, known, base):
    model, lm, tok, Dec, path = load_model(key)
    dkey = C.SPEC_PAIRS[key]
    dpath = C.MODELS[dkey][1]
    draft, _ = load(str(C.ROOT / dpath))
    kn = P.knobs(path)
    tk, dk = P.spec_knobs(path, dpath)
    tk = {**kn, **tk}
    for name in prompts:
        ids = C.prompt_ids(tok, name)
        ctx = len(ids)
        plain, decs, first, reference = spec_setup(model, lm, Dec, draft, kn, tk, dk, ids, ks, tokens)
        fp = fingerprint(path, dict(kind="spec", prompt=name, ids=ids, tokens=tokens, ks=list(ks), draft=dpath), plain, *decs.values())
        if fp in known:
            yield dict(known[fp], cached=True)
            continue
        plain.run(first, tokens)
        ref = reference()
        plain.prog.run(iters=1, compile_only=True)
        correct, info = spec_gate(plain, ref, decs, first, tokens, ctx)
        fns = {("ours", 0): lambda: M.timed(plain, ctx, first, tokens), ("stock", 0): lambda: (M.stock_decode(lm, ids, tokens)[0], 1.0)}
        for k, dec in decs.items():
            fns["ours", k] = lambda d=dec: M.timed_spec(d, ctx, first, tokens)
            fns["stock", k] = lambda k=k: M.stock_spec(lm, draft, ids, tokens, k)

        def measure():
            ms = lambda r, n: [x[0] if n[0] == "stock" else x for x in r[n]]
            per_k = {k: dict(v) for k, v in info.items()}
            screen = M.interleave(fns, 2)   # every option of both sides, twice: only those near their side's best are worth full rounds
            near = []
            for side in ("ours", "stock"):
                t = {k: M.median(ms(screen, (side, k))) for k in [0] + list(ks)}
                near += [(side, k) for k in t if t[k] <= min(t.values()) * 1.04]

            def best(r, side):
                return min((n for n in near if n[0] == side), key=lambda n: M.median(ms(r, n)))

            r = M.interleave({n: fns[n] for n in near}, reps, min_reps=min(4, reps),
                             retire=lambda out, live: live if M.settled(ms(out, best(out, "ours")), ms(out, best(out, "stock"))) else [])
            bo, bs = best(r, "ours"), best(r, "stock")
            for k in ks:
                for side in ("ours", "stock"):
                    src = r if (side, k) in near else screen
                    per_k[k][side] = M.median(ms(src, (side, k)))
                per_k[k]["stock_tpr"] = screen["stock", k][0][1]
            return dict(kind="spec", model=f"{key}+{dkey}", case=name, ctx=ctx, fingerprint=fp, **M.compare(ms(r, bo), ms(r, bs)), correct=correct,
                       rounds=len(r[bo]), best_k=dict(ours=bo[1], stock=bs[1]), stock_plain_ms=M.median(ms(screen, ("stock", 0))),
                       stock_spec_ms=min(per_k[k]["stock"] for k in ks), ours_plain_ms=M.median(ms(screen, ("ours", 0))), per_k=per_k)

        yield quietest(measure, base)
        del decs, fns, plain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["decode", "spec"])
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", default=",".join(map(str, C.DECODE_CTX)))
    ap.add_argument("--prompts", default=",".join(C.SPEC_PROMPTS))
    ap.add_argument("--k", default=",".join(map(str, C.SPEC_KS)))
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--probes", type=int, default=C.PROBES)
    ap.add_argument("--known", default="", help="JSON file {fingerprint: row} of earlier results that still stand")
    ap.add_argument("--baseline", default="", help="JSON file {case: {sensor: ms}} of stock's usual times (measure.baselines)")
    a = ap.parse_args()
    known = json.loads(open(a.known).read()) if a.known else {}
    base = json.loads(open(a.baseline).read()) if a.baseline else {}
    healthy = check()
    if a.kind == "decode":
        gen = decode_cases(a.model, [int(c) for c in a.ctx.split(",")], a.tokens or C.DECODE_TOKENS, a.reps, a.probes, known, base)
    else:
        gen = spec_cases(a.model, a.prompts.split(","), [int(k) for k in a.k.split(",")], a.tokens or C.SPEC_TOKENS, max(4, a.reps - 2), known, base)
    rows = []
    for r in gen:
        r.setdefault("healthy", healthy)
        rows.append(r)
        open(a.out, "w").write(json.dumps(rows, indent=1))   # after every case: an interrupted run keeps what it measured
    if not all(r.get("cached") for r in rows) and not check():
        for r in rows:
            r["healthy"] = r["healthy"] and bool(r.get("cached"))
        open(a.out, "w").write(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
