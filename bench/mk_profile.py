"""Where a megakernel decode token spends its time: knock out one op class at a time.

Builds the decode program at a given context (real prefill), then times N-token launches
with all instructions of one class turned into no-ops (their grid barriers kept; buffers
keep earlier valid contents, so indices stay in range). Saved time = that class's cost.
Also: every op a no-op (= barriers + loop overhead alone).

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_profile [--ctx 1500]
"""

import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from kernels.inkling import prefill as F
from kernels.inkling.kvq import quantize_global_caches
from kernels.megakernel.mk import megakernel
from kernels.megakernel.model import G, TGMEM, TPG, MKDecoder

from .gpu_health import check
from .inkling_prefill_profile import MODEL, corpus


def classify(mk):
    names = {}
    for key, i in mk.ops.ids.items():
        names[i] = key if isinstance(key, str) else key[0]
    cls = []
    for ins in mk.progs['decode'][0].ins:
        name = names.get(ins[0], "loop" if ins[0] == 15 else "?")
        if name == "gemv":
            name = "gemv_gate" if ins[1] <= 256 else ("gemv_oproj" if ins[1] == 2304 else "gemv_qkv")
        if name == "moe_up" and ins[4 + 8]:
            name = "moe_up_mx8"
        if name == "moe_down_a" and ins[4 + 6]:
            name = "moe_down_a_mx8"
        cls.append(name)
    return cls


def timed(mk, prog, n, reps=3):
    p = prog.copy()
    p[mk.progs['decode'][1], 4] = n
    arr = mx.array(p.reshape(-1))
    ts = []
    for _ in range(reps):
        st = np.array(mk.stw, copy=False)
        st[0], st[1], st[2], st[4] = mk.offset, 100, 0, 0
        mx.synchronize()
        t = time.perf_counter()
        out = megakernel(arr, mk.table, G, TPG, ext=mk.ext, tgmem=TGMEM)
        mx.eval(out)
        ts.append(time.perf_counter() - t)
        assert out[1].item() == 0
    return min(ts) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=1500)
    ap.add_argument("--tokens", type=int, default=16)
    a = ap.parse_args()
    assert check()
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 60_000)[20_000:]
    cache = quantize_global_caches(make_prompt_cache(model))
    lm = model.model.language_model
    for i in range(0, a.ctx, 2048):
        mx.eval(lm(mx.array(ids[i:min(a.ctx, i + 2048)])[None], cache=cache))
    model(mx.array([[ids[a.ctx]]]), cache=cache)
    mk = MKDecoder(model, cache, max_new=4 * a.tokens + 8)
    mk.run(100, 1)
    base = np.array(mk.progs['decode'][0].array()).reshape(-1, 32)
    cls = classify(mk)
    full = timed(mk, base, a.tokens)
    counts = {}
    for c in cls:
        counts[c] = counts.get(c, 0) + 1
    print(f"ctx {a.ctx}: {full:.2f} ms/token, {len(cls)} instructions/token", flush=True)
    null = base.copy()
    for i, c in enumerate(cls):
        if c not in ("loop",):
            null[i, 0] = 127      # unknown op: no-op, barrier kept
    print(f"  all ops no-op (barriers only): {timed(mk, null, a.tokens):.2f} ms/token", flush=True)
    rows = []
    for c in sorted(counts):
        if c in ("loop", "argmax", "accept", "advance"):
            continue
        p = base.copy()
        for i, ci in enumerate(cls):
            if ci == c:
                p[i, 0] = 127
        rows.append((full - timed(mk, p, a.tokens), c, counts[c]))
    for saved, c, n in sorted(rows, reverse=True):
        print(f"  {c:14s} x{n:4d}/token  {saved:6.2f} ms  ({saved / n * 1e3:6.1f} us each)", flush=True)
    check()


def split_main():
    """Streaming ops only vs small ops only (each with all barriers kept)."""
    import sys
    ctx = 1500
    assert check()
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 60_000)[20_000:]
    cache = quantize_global_caches(make_prompt_cache(model))
    lm = model.model.language_model
    mx.eval(lm(mx.array(ids[:ctx])[None], cache=cache))
    model(mx.array([[ids[ctx]]]), cache=cache)
    mk = MKDecoder(model, cache, max_new=200)
    mk.run(100, 1)
    base = np.array(mk.progs['decode'][0].array()).reshape(-1, 32)
    cls = classify(mk)
    big = {"gemv_qkv", "gemv_oproj", "lmhead", "moe_up", "moe_down_a", "att1p", "attp1", "gemv_gate", "gate_up", "router"}
    for label, keep in (("full", lambda c: True), ("streaming ops only", lambda c: c in big),
                        ("small ops only", lambda c: c not in big)):
        p = base.copy()
        for i, c in enumerate(cls):
            if c not in ("loop", "argmax", "accept", "advance") and not keep(c):
                p[i, 0] = 127
        ts = [timed(mk, p, 16) for _ in range(3)]
        print(f"{label:20s} {min(ts):6.2f} ms/token  (runs {', '.join(f'{t:.2f}' for t in ts)})", flush=True)
    check()


def op_bytes(mk, cls):
    """Weight/KV bytes each streaming instruction reads (by class), for in-situ GB/s."""
    out = []
    S = mk.offset + 1
    for ins, c in zip(mk.progs['decode'][0].ins, cls):
        n, k, w = ins[1], ins[2], ins[4:]
        b = 0
        if c.startswith("gemv") or c == "lmhead":
            b = n * k * 2
        elif c == "router":
            b = n * k * 4
        elif c.startswith("moe_up"):
            b = 8 * 2304 * ((2304 + 72) if w[8] else (1152 + 144))
        elif c.startswith("moe_down_a"):
            b = 8 * 2304 * ((1152 + 36) if w[6] else (576 + 72))
        elif c == "att1p":
            b = 8 * min(S, 1024) * 128 * 4
        elif c == "attp1":
            b = 8 * S * (128 * 2 + 8) if S > 1024 else 0
        elif c == "gate_up":
            b = w[5] * 2 * 2304 * 64 * 4
        out.append(b)
    return out


def only_main():
    """Each streaming class alone (all other ops no-op, barriers kept): in-situ time and GB/s."""
    ctx = 1500
    assert check()
    model, tok = load(str(MODEL))
    F.patch(model)
    ids = corpus(tok, 60_000)[20_000:]
    cache = quantize_global_caches(make_prompt_cache(model))
    lm = model.model.language_model
    mx.eval(lm(mx.array(ids[:ctx])[None], cache=cache))
    model(mx.array([[ids[ctx]]]), cache=cache)
    mk = MKDecoder(model, cache, max_new=400)
    mk.run(100, 1)
    base = np.array(mk.progs['decode'][0].array()).reshape(-1, 32)
    cls = classify(mk)
    nbytes = op_bytes(mk, cls)
    null = base.copy()
    for i, c in enumerate(cls):
        if c not in ("loop", "argmax", "accept", "advance"):
            null[i, 0] = 127
    t0 = min(timed(mk, null, 16) for _ in range(2))
    full = min(timed(mk, base, 16) for _ in range(2))
    tot_b = sum(nbytes)
    print(f"full {full:.2f} ms/token; barriers-only {t0:.2f}; streaming bytes {tot_b / 1e9:.3f} GB/token "
          f"-> floor at 128 GB/s {tot_b / 128e6:.2f} ms", flush=True)
    acc = 0.0
    for c in ("plan", "commit", "moe_down_b", "gemv_qkv", "gemv_oproj", "lmhead", "moe_up", "moe_up_mx8", "moe_down_a", "moe_down_a_mx8", "att1p", "attp1", "router", "gemv_gate", "gate_up"):
        p = null.copy()
        b = 0
        for i, ci in enumerate(cls):
            if ci == c:
                p[i] = base[i]
                b += nbytes[i]
        t = min(timed(mk, p, 16) for _ in range(2)) - t0
        acc += t
        print(f"  {c:12s} alone: {t:6.2f} ms  {b / 1e6:7.1f} MB  {b / max(t, 1e-6) / 1e6:6.1f} GB/s", flush=True)
    print(f"  sum of classes alone {acc:.2f} ms (+ barriers {t0:.2f}) vs full {full:.2f}", flush=True)
    check()


if __name__ == "__main__":
    import sys
    if "--only" in sys.argv:
        only_main()
        raise SystemExit
    if "--split" in sys.argv:
        sys.argv.remove("--split")
        split_main()
    else:
        main()
