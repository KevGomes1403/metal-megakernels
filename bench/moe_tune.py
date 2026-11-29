"""Search kernels.moe_midfill knobs per S on the real-routing fixtures.

For each S, times every config round-robin (bench.moe_kernel_bench.evaluate) and
keeps the fastest one that passes the correctness gate. Writes the winners to
kernels/moe_midfill_tuned.json, which kernels.moe_midfill.moe() uses when called
without explicit knobs.

    uv run python -m bench.moe_tune                       # default grid, P=8192
    uv run python -m bench.moe_tune --S 16,64 --P 0
"""

import argparse
import functools
import json
from pathlib import Path

import kernels.moe_midfill as K

from .common import save
from .moe_fixtures import S_SWEEP
from .moe_kernel_bench import evaluate

OUT = Path(K.__file__).with_name("moe_midfill_tuned.json")

# Explicit candidate list (rp only matters for sched="rp"). kb=2, pf=0, opk=16 won every
# earlier sweep; opk=32 / pf=1 / skip=1 / bt="bfloat" never helped (see the kernel docstring).
CANDIDATES = (
    [dict(sched="rp", mc=mc, rp=rp) for mc in (1, 2) for rp in (1, 2, 4)]
    + [dict(sched="items", mc=mc, dual=d) for mc in (1, 2) for d in ((0, 1) if mc > 1 else (0,))]
    + [dict(sched="items", mc=2, dual=1, rg=2), dict(sched="items", mc=2, dual=1, rg=2, wn_gu=2, wn_dn=2)]
)


def name(cfg):
    return ",".join(f"{k}={v}" for k, v in cfg.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=8192)
    ap.add_argument("--S", default=",".join(map(str, S_SWEEP)))
    a = ap.parse_args()
    cfgs = [{"kb": 2, "pf": 0, "opk": 16, **c} for c in CANDIDATES]
    impls = {name(c): functools.partial(K.moe, **c) for c in cfgs}
    best = json.loads(OUT.read_text()) if OUT.exists() else {}
    allrows = []
    for S in map(int, a.S.split(",")):
        out = evaluate(impls, [a.P], [S], reps=7, warm=2, verbose=False)
        row = out["rows"][0]
        ok = {n: r for n, r in row["impls"].items() if r["pass"]}
        win = min(ok, key=lambda n: ok[n]["ms"])
        top = sorted(ok, key=lambda n: ok[n]["ms"])[:4]
        print(f"S={S:4d} floor {row['floor_ms']:5.1f} ms | " +
              "  ".join(f"{n}: {ok[n]['ms']:.1f} ({ok[n]['x_floor']:.2f}x)" for n in top), flush=True)
        best[str(S)] = next(c for c in cfgs if name(c) == win)
        allrows.append(row)
    OUT.write_text(json.dumps(best, indent=1, sort_keys=True))
    save(f"moe_tune_P{a.P}", {"candidates": cfgs, "rows": allrows, "best": best})
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
