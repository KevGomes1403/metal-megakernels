"""The standing results: the latest trustworthy measurement of every case in the ledger, as markdown tables. No GPU work.

    uv run python -m mkc results

Trustworthy means a full (not --quick) run that was correct, on a healthy GPU, and not disturbed (stock no more than
measure.DISTURBED times its usual time on that case). Cases may come from different runs: this is not one sweep.
"""
import argparse
from collections import Counter

from . import cases as C
from . import measure as M
from .scorecard import ledger_rows


def standing(rows):
    """(kind, model, case) -> latest row that counts."""
    base, out = M.baselines(rows), {}
    for r in rows:
        if r["quick"] or not (r["healthy"] and r["correct"]):
            continue
        if r.get("disturbed") or M.slowdown(r, base.get(M.case_key(r))) > M.DISTURBED:
            continue
        out[r["kind"], r["model"], r["case"]] = r
    return out


def cell(r):
    return "-" if r is None else f"{r['speedup']:.3f}x" + ("" if r["verdict"] == "win" else f" {r['verdict']}")


def decode_table(latest, ctxs):
    lines = ["| model | " + " | ".join(f"ctx {c}" for c in ctxs) + " |", "|---" * (len(ctxs) + 1) + "|"]
    for m in dict.fromkeys(m for k, m, _ in latest if k == "decode"):
        lines.append(f"| {m} | " + " | ".join(cell(latest.get(("decode", m, f"ctx{c}"))) for c in ctxs) + " |")
    return "\n".join(lines)


def spec_table(latest):
    lines = ["| target + draft | prompt | mlx_lm plain ms | mlx_lm best ms | mkc best ms | speedup |", "|---|---|---|---|---|---|"]
    for (kind, m, case), r in sorted(latest.items()):
        if kind == "spec":
            lines.append(f"| {m} | {case} | {r['stock_plain_ms']:.1f} | {r['stock_ms']:.1f} | {r['ours_ms']:.1f} | {cell(r)} |")
    return "\n".join(lines)


def main(argv=None):
    argparse.ArgumentParser(prog="mkc results").parse_args(argv)
    latest = standing(ledger_rows())
    order = {k: i for i, k in enumerate(C.MODELS)}
    latest = dict(sorted(latest.items(), key=lambda kv: (kv[0][0], order.get(kv[0][1], len(order)), kv[0][2])))
    n = Counter(r["verdict"] for r in latest.values())
    print(f"{len(latest)} cases: {n['win']} faster than stock, {n['tie']} ties, {n['LOSS']} slower.\n")
    print(decode_table(latest, C.DECODE_CTX) + "\n\n" + spec_table(latest))
