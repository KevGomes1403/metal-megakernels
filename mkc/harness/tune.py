"""In-situ autotuner: coordinate descent over a model's knobs, judged only inside the real megakernel (isolated microbenchmarks
mislead on this GPU: one register allocation per kernel, and neighbouring ops share the caches).

    uv run python -m mkc tune qwen3-8b [--passes 1] [--ctx 512] [--dry]

The search space is derived from the architecture's knob dict, so a new model gets tuned without writing a search for it. Every
candidate is built, checked (greedy tokens equal to stock's, or stock rates the difference a near-tie) and timed in the same rounds as
the incumbent; it replaces the incumbent only if the median paired ratio improves by at least --gain with its whole interquartile range
above 1 (the scorecard's statistic). The result is
written to profiles/<model>.json, which the scorecard, the roofline and the CLI read.
"""
import argparse
import platform
import subprocess
import time

import numpy as np
from mlx_lm import load

from bench.gpu_health import check
from mkc.archs import arch
from mkc.generate import prefill

from . import cases as C
from . import measure as M
from . import profiles as P


def knob_defaults(name):
    import importlib
    name = "qwen3" if name in ("qwen2", "llama", "mistral", "dense") else name
    mod = importlib.import_module({"qwen3": "mkc.models.qwen3", "qwen3moe": "mkc.models.qwen3moe", "qwen35": "mkc.models.qwen35", "gptoss": "mkc.models.gptoss",
                                   "nemotron": "mkc.models.nemotron", "glm": "mkc.models.glm"}[name])
    return dict(mod.KNOBS)


def axes(kn):
    """Search axes derived from knob names. Coupled knobs (lanes per row, rows per worker of one op family) move together."""
    out = []
    if "levels" in kn:   # attention chunk size and instruction scheduling interact (shorter items fill the windows level scheduling opens)
        if "nsl" in kn:
            chunks = [{"ch": 16, "nsl": 0}, {"ch": 32, "nsl": 0}, {"ch": 16, "nsl": 48}, {"ch": 16, "nsl": 32}]
        else:
            chunks = [{"ch": c} for c in (16, 32, 64)] if "ch" in kn else [{}]
        out.append([{"levels": v, **c} for v in (0, 1) for c in chunks])
    for k in sorted(kn):
        if k.endswith("_gs") and not k.startswith("v_"):
            r = k[:-3] + "_rps"
            if r in kn:
                out.append([{k: g, r: p} for g, p in ((32, 1), (32, 2), (16, 1), (16, 2))])
            else:
                out.append([{k: g} for g in (16, 32)])
        elif k == "dyn" and kn[k] in (0, 1):
            out.append([{k: 0}, {k: 1}])
        elif k.startswith("act") or k == "moe_act":
            out.append([{k: v} for v in (16, 24, 32)])
        elif k == "qs":
            out.append([{k: v} for v in (1, 2, 3)])
        elif k == "bal":
            out.append([{k: v} for v in (0, 1)])
        elif k == "kb":
            out.append([{k: v} for v in (2, 4)])
    return out


def hopeless(out, live, gain):
    """Names (of `live`) whose rounds so far already rule them out: even their upper quartile does not reach the gain a change needs.
    The incumbent leaves with the last challenger."""
    ref = out.get("incumbent")
    if ref is None:
        return []
    gone = [n for n in live if n != "incumbent" and M.compare(out[n], ref[: len(out[n])])["hi"] < 1 + gain]
    return list(live) if all(n == "incumbent" or n in gone for n in live) else gone


def changes(kn, name, under=None):
    """Only what differs from the adapter's defaults (and from the profile layer `under`) is stored, so a better default later is not
    pinned back by an old profile."""
    d = {**knob_defaults(name), **(under or {})}
    return {k: v for k, v in kn.items() if d.get(k) != v}


def chip():
    return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or platform.machine()


def signature(program):
    """What would run on the GPU: kernel source and instruction words of every compiled program in `program` (a decoder or a dict of them)."""
    ds = program.values() if isinstance(program, dict) else [program]
    return tuple((d.prog.key, d.prog.words.tobytes()) for d in ds)


def search(build, space, start, check_fn, measure_fn, gain=0.01, passes=1, log=print, sig=signature):
    """Generic coordinate descent. build(knobs) -> program or None (invalid combination); check_fn(program) -> bool;
    measure_fn({name: program}) -> {name: [ms, ...]}. A candidate whose compiled program equals the incumbent's (a knob that does not
    reach this model) is never measured: timing identical programs can only "find" noise. Returns (knobs, incumbent ms, history)."""
    best_kn, best = dict(start), build(start)
    assert best is not None and check_fn(best), "the starting configuration must build and pass the correctness gate"
    best_ms, history = None, []
    for _ in range(passes):
        changed = False
        for axis in space:
            cands, seen, same = {}, {sig(best)}, []
            for step in axis:
                kn = {**best_kn, **step}
                if kn == best_kn:
                    continue
                p = build(kn)
                if p is None:
                    continue
                name = " ".join(f"{k}={v}" for k, v in step.items())
                if sig(p) in seen:
                    same.append(name)
                    continue
                if check_fn(p):
                    seen.add(sig(p))
                    cands[name] = (kn, p)
            if same:
                log(f"  (same program as the incumbent or another candidate, not measured: {', '.join(same)})")
            if not cands:
                continue
            res = measure_fn({"incumbent": best, **{n: p for n, (_, p) in cands.items()}})
            best_ms = M.median(res["incumbent"])
            win, line = None, [f"incumbent {best_ms:.2f}"]
            for n, (kn, p) in cands.items():
                c = M.compare(res[n], res["incumbent"][: len(res[n])])   # speedup = incumbent ms / candidate ms
                history.append(dict(knobs=n, ms=c["ours_ms"], speedup=c["speedup"]))
                line.append(f"{n}: slower at some context" if c["ours_ms"] == float("inf") else f"{n}: {c['speedup']:.3f}x")
                if c["speedup"] >= 1 + gain and c["lo"] > 1 and (win is None or c["speedup"] > win[0]):
                    win = (c["speedup"], n, kn, p, c["ours_ms"])
            log("  " + " | ".join(line) + (f"  -> take {win[1]}" if win else ""))
            if win:
                _, _, best_kn, best, best_ms = win
                changed = True
        if not changed:
            break
    return best_kn, best_ms, history


def per_round(res, name, keys):
    """One number per round for a candidate measured at several workloads: the geometric mean over them."""
    return [float(np.exp(np.mean([np.log(res[name, k][i]) for k in keys]))) for i in range(len(res[name, keys[0]]))]


def measure_across(fns, keys, reps, gain):
    """Interleaved rounds of every (candidate, workload) in `fns`; a candidate leaves once its composite over the workloads can no
    longer reach the gain. -> {(candidate, workload): [ms, ...]}"""
    names = {n for n, _ in fns}

    def retire(out, live):
        if "incumbent" not in names:
            return []
        alive = {n for n, _ in live}
        gone = set(hopeless({n: per_round(out, n, keys) for n in alive}, alive, gain))
        return [k for k in live if k[0] in gone]

    return M.interleave(fns, reps, retire=retire)


def guard(res, keys, regress):
    """name -> per-round composite over the workloads; a candidate that slows ANY workload beyond `regress` is disqualified."""
    names = list(dict.fromkeys(n for n, _ in res))
    out = {n: per_round(res, n, keys) for n in names}
    if "incumbent" in out:
        for n in names:
            size = len(res[n, keys[0]])     # retired candidates stopped early
            if any(M.compare(res[n, k], res["incumbent", k][:size])["speedup"] < 1 - regress for k in keys):
                out[n] = [float("inf")] * size
    return out


def spec_axes(kn):
    """Target knobs of the fused program. The v_* knobs never change bits. Lanes per row do (they fix the summation order), so the
    correctness reference is the plain decoder built with the same knobs."""
    gs = [[{k: v} for v in (16, 32)] for k in sorted(kn) if k.endswith("_gs") and not k.startswith("v_")]
    gs += [[{"moe_act": v} for v in (16, 24, 32)]] if "moe_act" in kn else []
    bal = [[{"bal": v} for v in (0, 1)]] if "bal" in kn else []
    attn = [[{"ch": c, "kb": b} for c in (16, 32) for b in (2, 4)]] if "ch" in kn else []
    attn += [[{"nsl": v} for v in (0, 32, 48)]] if "nsl" in kn else []
    attn += [[{"qs": v} for v in (1, 2, 3)]] if "qs" in kn else []
    return bal + attn + gs + [[{"v_act": v} for v in (16, 24, 32)], [{"v_rps": v} for v in (1, 2)], [{"v_glu_rps": v} for v in (1, 2)], [{"v_xf_rows": v} for v in (1, 2, 3)],
            [{"v_dyn": v} for v in (0, 1)]]


def tune_spec(a):
    """Two searches on the fused program. Target verify knobs: the tokens must equal the plain decode. Draft knobs: their summation order
    changes what is drafted, never what is emitted. Both are judged by round time across every draft length the scorecard tries (one
    profile serves them all): geometric mean, with no length allowed to get slower than --regress."""
    from mkc.spec import SpecDecoder
    assert a.model in C.SPEC_PAIRS, f"no draft model registered for {a.model}"
    name, path = C.MODELS[a.model]
    dname, dpath = C.MODELS[C.SPEC_PAIRS[a.model]]
    _, Dec, pick = arch(name)
    model, tok = load(str(C.ROOT / path))
    draft, _ = load(str(C.ROOT / dpath))
    ids = C.prompt_ids(tok, f"corpus{a.ctx}")
    cache, first = prefill(model, ids)
    ks = [int(k) for k in a.k.split(",")]
    rounds, T = 8, max(ks) + 1
    tk0, dk0 = P.spec_knobs(path, dpath)
    refs = {}

    def reference(tk):
        """Greedy tokens of the plain decoder with the target's knobs (one per summation order)."""
        key = tuple(sorted((k, v) for k, v in tk.items() if k.endswith("gs") or k in ("bal", "ch", "kb", "nsl")))
        if key not in refs:
            c, _ = prefill(model, ids)
            refs[key] = Dec(model, c, max_new=rounds * T + 8, knobs=tk).run(first, rounds)
        return refs[key]

    base_t = {**knob_defaults(name), **tk0}
    base_d = {**knob_defaults(dname), **dk0}

    def build(tk, dk):
        try:
            ds = {}
            for k in ks:
                dc, _ = prefill(draft, ids)
                ds[k] = SpecDecoder(model, cache, draft, dc, k=k, max_new=rounds * T + 8, tknobs=tk, dknobs=dk, prompt_ids=ids)
                ds[k].prog.run(iters=1, compile_only=True)
            return ds
        except (AssertionError, RuntimeError, ValueError) as e:
            print(f"  (skipped invalid combination: {str(e).splitlines()[0][:100]})")
            return None

    def ok(ds):
        for k, d in ds.items():
            d.offset = a.ctx
            out = d.run(first, rounds)
            if out != reference(d.tgt.knobs)[: len(out)]:
                print(f"  (rejected: tokens differ from the plain decode at k={k})")
                return False
        return True

    def round_ms(d):
        d.offset = a.ctx
        d.reset(first)
        t0 = time.perf_counter()
        d.prog.run(iters=rounds, stop_limit=1 << 30)
        return (time.perf_counter() - t0) / rounds * 1e3

    def across(progs):
        return measure_across({(n, k): (lambda d=d: round_ms(d)) for n, ds in progs.items() for k, d in ds.items()}, ks, a.reps, a.gain)

    def measure(progs):
        return guard(across(progs), ks, a.regress)

    check()
    print("target verify knobs:")
    tk, _, _ = search(lambda kn: build(kn, base_d), spec_axes(base_t), base_t, ok, measure, a.gain, a.passes)
    print("draft knobs:")
    daxes = [x for x in axes({k: v for k, v in base_d.items() if k != "levels"})] + [[{"v_act": v} for v in (16, 24, 32)]]
    dk, _, _ = search(lambda kn: build(tk, kn), daxes, base_d, ok, measure, a.gain, a.passes)
    res = across({"start": build(base_t, base_d), "tuned": build(tk, dk)})
    check()
    c = M.compare(per_round(res, "tuned", ks), per_round(res, "start", ks))
    before, after = c["stock_ms"], c["ours_ms"]
    each = {k: M.compare(res["tuned", k], res["start", k])["speedup"] for k in ks}
    diff = lambda new, old: {k: v for k, v in new.items() if old.get(k) != v}
    print(f"\n{a.model} + {C.SPEC_PAIRS[a.model]}: round {before:.2f} ms -> {after:.2f} ms ({c['speedup']:.3f}x; "
          + ", ".join(f"k={k} {v:.3f}x" for k, v in each.items()) + f"); target {diff(tk, base_t) or '-'}, draft {diff(dk, base_d) or '-'}")
    confirmed = c["speedup"] > 1 and c["lo"] > 1 and min(each.values()) >= 1 - a.regress
    if not a.dry and confirmed:
        from pathlib import Path
        P.save(path, spec={Path(dpath).name: dict(tknobs=changes(tk, name, P.knobs(path)), dknobs=changes(dk, dname, P.knobs(dpath)), date=time.strftime("%Y-%m-%d"), chip=chip(), k=ks, round_ms_before=before, round_ms_after=after)})
        print(f"wrote {P.path(path).relative_to(C.ROOT)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc tune")
    ap.add_argument("model", choices=list(C.MODELS))
    ap.add_argument("--ctx", default="", help="context length(s); decode default 64,512,2000 (geometric mean, none may get slower), --spec default 512")
    ap.add_argument("--regress", type=float, default=0.015, help="a knob change may not slow any single context by more than this")
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--gain", type=float, default=0.005, help="relative improvement needed to change a knob")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--dry", action="store_true", help="do not write the profile")
    ap.add_argument("--spec", action="store_true", help="tune the fused speculative program of this target and its draft model instead of plain decode")
    ap.add_argument("--k", default=",".join(map(str, C.SPEC_KS)), help="--spec: draft lengths judged while tuning")
    a = ap.parse_args(argv)
    if a.spec:
        a.ctx = int(a.ctx or 512)
        return tune_spec(a)
    name, path = C.MODELS[a.model]
    _, Dec, pick = arch(name)
    model, tok = load(str(C.ROOT / path))
    lm = pick(model)
    ctxs = [int(c) for c in (a.ctx or ",".join(map(str, C.DECODE_CTX))).split(",")]
    prompts = {c: C.prompt_ids(tok, f"corpus{c}") for c in ctxs}
    pre = {c: prefill(lm, prompts[c]) for c in ctxs}
    stock_tokens = {c: M.stock_decode(lm, prompts[c], a.tokens)[1] for c in ctxs}
    start = {**knob_defaults(name), **P.knobs(path)}
    space = axes(start)
    t0 = time.time()

    def build(kn):
        try:
            ds = {}
            for c in ctxs:   # one decoder per context length: each owns its KV state
                cache = prefill(lm, prompts[c])[0]
                ds[c] = Dec(model, cache, max_new=a.tokens + 8, knobs=kn)
                ds[c].prog.run(iters=1, compile_only=True)
            return ds
        except (AssertionError, RuntimeError, ValueError) as e:
            print(f"  (skipped invalid combination: {str(e).splitlines()[0][:100]})")
            return None

    def ok(ds):
        for c, d in ds.items():
            first = pre[c][1]
            d.offset = c
            r = M.check_tokens(lm, prompts[c], [first] + d.run(first, a.tokens - 1), stock_tokens[c])
            if not r["ok"]:
                print(f"  (rejected: wrong tokens at ctx {c}, position {r['agree']}, stock logit gap {r['gap']:.3g})")
                return False
        return True

    def per_ctx(progs):
        return measure_across({(n, c): (lambda d=d, c=c: M.timed(d, c, pre[c][1], a.tokens)) for n, ds in progs.items() for c, d in ds.items()},
                              ctxs, a.reps, a.gain)

    def measure(progs):
        return guard(per_ctx(progs), ctxs, a.regress)

    check()
    kn, ms, history = search(build, space, start, ok, measure, a.gain, a.passes)
    d0, d1 = build(start), build(kn)
    res = per_ctx({"start": d0, "tuned": d1})
    stock = {c: M.median([M.stock_decode(lm, prompts[c], a.tokens)[0] for _ in range(a.reps)]) for c in ctxs}
    check()
    changed = {k: v for k, v in kn.items() if start.get(k) != v}
    gm = lambda v: float(np.exp(np.mean(np.log(v))))
    med = {k: M.median(v) for k, v in res.items()}
    before, after = gm([med["start", c] for c in ctxs]), gm([med["tuned", c] for c in ctxs])
    for c in ctxs:
        print(f"  ctx {c:5d}: start {med['start', c]:7.2f}  tuned {med['tuned', c]:7.2f}  stock {stock[c]:7.2f} ms/token  ({stock[c] / med['tuned', c]:.3f}x faster than stock)")
    print(f"\n{a.model}: {before:.2f} -> {after:.2f} ms/token (geometric mean over ctx {ctxs}, {before / after:.2f}x); changed {changed or 'nothing'} in {time.time() - t0:.0f} s")
    composite = {n: per_round(res, n, ctxs) for n in ("start", "tuned")}
    e2e = M.compare(composite["tuned"], composite["start"])
    confirmed = e2e["speedup"] > 1 and e2e["lo"] > 1     # single steps can each win on noise; the end result must win too
    if changed and not confirmed:
        print(f"not saved: tuned against start end to end is {e2e['speedup']:.3f}x (IQR {e2e['lo']:.3f}-{e2e['hi']:.3f})")
    if not a.dry and changed and confirmed:
        P.save(path, knobs=changes(kn, name), tuned=dict(date=time.strftime("%Y-%m-%d"), chip=chip(), ctx=ctxs, ms_before=before, ms_after=after,
                                                        stock_ms=gm([stock[c] for c in ctxs])))
        print(f"wrote {P.path(path).relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
