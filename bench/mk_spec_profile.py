"""Where a fused DSpark round (kernels/megakernel/spec.py) spends its time: knockout profiling.

Prefill one real prompt, build MKSpec, then time N-round launches of the spec program with every
instruction of one op class turned into a no-op (grid barrier kept), and the draft-only program.
Rounds are fixed (no early exit), so acceptance changes don't change the work per round.
Caveats: "alone" MoE times reuse one stale plan for every visit (the routing ops are knocked out), and
knocking out an op that feeds routing changes later plans; for MoE costs on real routing use
bench/mk_moe_micro.py.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_spec_profile [--rounds 12] [--only]
"""

import argparse
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.inkling import prefill as F
from kernels.megakernel.mk import megakernel
from kernels.megakernel.model import G, TGMEM, TPG
from kernels.megakernel.spec import MKSpec

from . import dspark_mlx as DS
from .gpu_health import check
from .inkling_dspark import prompts
from .inkling_dspark_mlx import HF


def classify(mk, name):
    names = {i: (k if isinstance(k, str) else k[0]) for k, i in mk.op_ids[name].items()}
    out = []
    for ins in mk.progs[name][0].ins:
        c = names.get(ins[0], "loop" if ins[0] == 15 else "?")
        if c == "gemv":
            c = "gemv_gate" if ins[1] <= 256 else ("gemv_oproj" if ins[1] == 2304 else "gemv_qkv")
        if c == "moe_up" and ins[4 + 8]:
            c = "moe_up_mx8"
        if c == "moe_down_a" and ins[4 + 6]:
            c = "moe_down_a_mx8"
        if c == "dgemv":
            c = "dgemv_down" if ins[2] == 9216 else "dgemv_o" if ins[2] == 3072 else "dgemv_qkv"
        out.append(c)
    return out


def timed(mk, name, prog, rounds, reps=2):
    arr = mx.array(prog.reshape(-1))
    ts = []
    for _ in range(reps):
        st = np.array(mk.stw, copy=False)
        st[0], st[1], st[2], st[3], st[4] = mk.offset, mk._anchor, 0, 0, 0
        np.array(mk.blk, copy=False)[0] = mk._anchor
        mx.synchronize()
        t = time.perf_counter()
        out = megakernel(arr, mk.table, G, TPG, ext=mk.progs[name][2], tgmem=TGMEM)
        mx.eval(out)
        ts.append(time.perf_counter() - t)
        assert out[1].item() == 0
    return min(ts) / rounds * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--only", action="store_true", help="also time each class alone")
    ap.add_argument("--classes", default="", help="comma list: profile only these classes")
    ap.add_argument("--progs", default="spec,draft")
    a = ap.parse_args()
    assert check(min_gbps=40)
    model, tok = load(str(HF))
    F.patch(model)
    cfg = json.loads((HF / "config.json").read_text())["mtp_config"]
    dr = DS.DSparkDrafter(HF / "mtp.safetensors", model, cfg)
    p = [p for d, p in prompts() if d == "gsm8k"][0]
    ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    cache = DS._new_cache(model)
    anchor = int(DS.prefill(model, dr, ids, cache).item())
    mk = MKSpec(model, cache, dr, K=3, max_new=4 * a.rounds + 16)
    mk._anchor = anchor
    mk.run(anchor, 4)       # compile + pointer table
    R = a.rounds
    res = {}
    for name in a.progs.split(","):
        prog, loop_pc, _ = mk.progs[name]
        base = np.array(prog.array()).reshape(-1, 32)
        base[loop_pc, 4] = R
        if name == "spec":
            base[loop_pc, 8] = 1 << 30
        cls = classify(mk, name)
        full = timed(mk, name, base, R)
        null = base.copy()
        for i, c in enumerate(cls):
            if c != "loop":
                null[i, 0] = 127
        t0 = timed(mk, name, null, R)
        counts = {}
        for c in cls:
            counts[c] = counts.get(c, 0) + 1
        print(f"{name}: {full:.2f} ms/round, {len(cls)} instructions, barriers+loop only {t0:.2f} ms", flush=True)
        rows = []
        for c in sorted(counts):
            if c in ("loop",) or (a.classes and c not in a.classes.split(",")):
                continue
            pk = base.copy()
            for i, ci in enumerate(cls):
                if ci == c:
                    pk[i, 0] = 127
            saved = full - timed(mk, name, pk, R)
            alone = None
            if a.only:
                po = null.copy()
                for i, ci in enumerate(cls):
                    if ci == c:
                        po[i] = base[i]
                alone = timed(mk, name, po, R) - t0
            rows.append((saved, c, counts[c], alone))
        for saved, c, n, alone in sorted(rows, reverse=True):
            extra = f"  alone {alone:6.2f} ms" if alone is not None else ""
            print(f"  {c:16s} x{n:4d}  {saved:6.2f} ms{extra}", flush=True)
        res[name] = {"ms_round": full, "barriers_ms": t0, "classes": {c: [s, n, al] for s, c, n, al in rows}}
    check()


if __name__ == "__main__":
    main()
