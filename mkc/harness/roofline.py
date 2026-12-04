"""Where does a decode step lose time against the memory floor? Works on any architecture, with no per-model code: the compiler
knows which weight bytes every instruction reads, and the interpreter can empty any op class (knockout).

    uv run python -m mkc roofline qwen3-8b [--ctx 512] [--min-ms 0.2]

Per op class: time = full - knocked out (ms/token), bytes = weight regions its instructions read, GB/s = bytes / time, gap =
time - bytes / PEAK. The classes with the largest gap are the work queue. Data-dependent ops (expert-routed MoE) declare whole
expert tables as read, so their byte count is an upper bound: they are flagged where the implied bandwidth is impossible.
"""
import argparse
import json

import numpy as np
from mlx_lm import load

from bench.gpu_health import check
from mkc.archs import arch
from mkc.generate import prefill

from . import cases as C
from . import measure as M
from . import profiles as P

PEAK = 127.5e9      # measured GPU copy bandwidth of this M5 (bytes / s); streaming GEMVs reach 130 - 135


def weight_bytes(g, ctx):
    """op name -> (bytes read per loop iteration, instructions): weight regions, plus `ctx` positions of every KV cache an op reads.
    Embedding lookups read one row of their table and count as nothing."""
    out = {}
    for ins in g.insts:
        if ins.kind != "op":
            continue
        b = 0
        for nm, r in ins.bufs.items():
            mode = next(x[2] for x in ins.op.bufs if x[0] == nm)
            if "r" not in mode or ins.op.name.startswith("embed"):
                continue
            if r.t.kind == "weight":
                b += r.n * r.t.esize
            elif r.t.kind == "state" and nm in ("kc", "vc") and ins.op.name.startswith(("attn", "mla")):
                s = r.t.shape   # [heads, capacity, dim]: only the filled positions are read
                b += s[0] * ctx * s[-1] * r.t.esize
        t = out.setdefault(ins.op.name, [0, 0])
        t[0] += b
        t[1] += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc roofline")
    ap.add_argument("model", choices=list(C.MODELS))
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--min-bytes", type=float, default=20e6, help="knock out op classes reading at least this much, plus any --also")
    ap.add_argument("--also", default="", help="op-name prefixes to knock out regardless of size (attention, state updates)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    name, path = C.MODELS[a.model]
    _, Dec, pick = arch(name)
    model, tok = load(str(C.ROOT / path))
    lm, kn = pick(model), P.knobs(path)
    ids = C.prompt_ids(tok, f"corpus{a.ctx}")
    cache, first = prefill(lm, ids)
    base = Dec(model, cache, max_new=a.tokens + 8, knobs=kn)
    classes = weight_bytes(base.g, a.ctx)
    total = sum(b for b, _ in classes.values())
    pick_ = [n for n, (b, _) in classes.items() if b >= a.min_bytes or any(n.startswith(p) for p in filter(None, a.also.split(",")))]
    attn = [n for n in classes if n.startswith(("attn", "mla")) and n not in pick_]
    pick_ += attn
    check()
    decs = {"": base}
    for n in pick_:
        decs[n] = Dec(model, cache, max_new=a.tokens + 8, knobs=kn, knockout=(n,))
    for d in decs.values():
        d.prog.run(iters=1, compile_only=True)
    res = M.interleave({n: (lambda d=d: M.timed(d, a.ctx, first, a.tokens)) for n, d in decs.items()}, a.reps)
    stock = min(M.stock_decode(lm, ids, a.tokens)[0] for _ in range(3))
    check()
    full = min(res[""])
    floor = total / PEAK * 1e3
    print(f"\n{a.model} ctx {a.ctx}: ours {full:.2f} ms/token, stock {stock:.2f}, weight floor {floor:.2f} ms ({total / 1e9:.3f} GB at {PEAK / 1e9} GB/s)")
    print(f"{'op class':<52} {'inst':>4} {'ms':>7} {'MB':>8} {'GB/s':>6} {'gap ms':>7}")
    rows = []
    for n in pick_:
        b, cnt = classes[n]
        t = full - min(res[n])
        gbs = b / t / 1e6 if t > 0.05 else float("nan")
        suspect = b > 0 and not np.isnan(gbs) and gbs > 160
        gap = float("nan") if suspect else t - b / PEAK * 1e3
        rows.append(dict(op=n, instructions=cnt, ms=t, bytes=b, gbps=gbs, gap_ms=gap, data_dependent=bool(suspect)))
    for r in sorted(rows, key=lambda r: -np.nan_to_num(r["gap_ms"], nan=-1e9)):
        flag = "  data-dependent bytes" if r["data_dependent"] else ""
        print(f"{r['op']:<52} {r['instructions']:4d} {r['ms']:7.2f} {r['bytes'] / 1e6:8.1f} {r['gbps']:6.1f} {r['gap_ms']:7.2f}{flag}")
    print(f"{'(everything else: small ops, barriers, loop)':<52} {'':>4} {full - sum(r['ms'] for r in rows):7.2f}")
    if a.json:
        open(a.json, "w").write(json.dumps(dict(model=a.model, ctx=a.ctx, ms=full, stock_ms=stock, floor_ms=floor, classes=rows), indent=1))


if __name__ == "__main__":
    main()
