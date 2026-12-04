"""The unattended part of the outer loop.

    uv run python -m mkc improve [--models a,b] [--kinds decode,spec] [--minutes 60]

Repeat: score (unchanged programs are not re-measured) -> take the worst case that is not a win -> autotune what decides it (the
model's decode knobs, or the speculative pair at that case's context and k) -> score the model again and KEEP the new profile only if
the scorecard, which the tuner does not see, agrees: no wrong output and the model's cases are not worse overall; otherwise restore it.
A search that changed nothing (or was reverted) is remembered together with a hash of the compiler sources and profiles, and is not
repeated until one of them changes. What is left when nothing can be searched needs design work: it is written to
results/improve/report.md with a roofline for every such decode case. Exit status 1 = a wrong output somewhere.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time

from . import cases as C
from . import profiles as P
from .scorecard import score

OUT = C.ROOT / "results/improve"


def search_state(action):
    """Hash of everything that decides what a search can find: the compiler, ops, adapters and tuner, and the profiles involved."""
    h = hashlib.sha1(repr(action).encode())
    files = sorted(C.ROOT.glob("mkc/*.py")) + sorted(C.ROOT.glob("mkc/models/*.py")) + [C.ROOT / "mkc/harness/tune.py"]
    for key in [action[1]] + ([C.SPEC_PAIRS[action[1]]] if action[0] == "spec" else []):
        files.append(P.path(C.MODELS[key][1]))
    for f in files:
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def action_for(row):
    """The search that bears on a scorecard row."""
    if row["kind"] == "decode":
        return ("decode", row["model"])
    return ("spec", row["model"].split("+")[0], row["ctx"])


def tune_args(action):
    return [action[1]] if action[0] == "decode" else [action[1], "--spec", "--ctx", str(action[2])]


def run_tune(action):
    return subprocess.run([sys.executable, "-m", "mkc", "tune", *tune_args(action)], cwd=C.ROOT).returncode


def affected(key):
    """Models whose scorecard cases a change of `key`'s profile can reach: itself, and every target that drafts with it."""
    return [key] + [t for t, d in C.SPEC_PAIRS.items() if d == key and C.available(t)]


def overall(rows):
    """Geometric mean speedup over stock of a set of rows."""
    return math.exp(sum(math.log(r["speedup"]) for r in rows) / len(rows))


def improve(keys, kinds, minutes, score_fn=score, tune_fn=run_tune, state_fn=search_state, memo=None, profile_path=None,
            slack=0.01, log=print, clock=time.time):
    """Returns (latest rows by (model, case), decisions). Dependencies are parameters so the policy is testable without a GPU."""
    memo = {} if memo is None else memo
    profile_path = profile_path or (lambda key: P.path(C.MODELS[key][1]))
    t0 = clock()
    rows, failed = score_fn(keys, kinds)
    latest = {(r["model"], r["case"]): r for r in rows}
    decisions, tries = [], {}
    if failed:
        decisions.append(f"jobs failed: {failed}")
    while all(r["correct"] for r in latest.values()):
        queue = sorted((r for r in latest.values() if r["verdict"] != "win" and not r.get("disturbed")), key=lambda r: r["speedup"])
        todo = [(r, action_for(r)) for r in queue]
        todo = [(r, a) for r, a in todo if memo.get(repr(a)) != state_fn(a) and tries.get(repr(a), 0) < 2]
        if not todo:
            decisions.append("nothing left to search")
            break
        if clock() - t0 > minutes * 60:
            decisions.append(f"time budget of {minutes} min used up with {len(todo)} searches left")
            break
        row, action = todo[0]
        key = action[1]
        tries[repr(action)] = tries.get(repr(action), 0) + 1
        log(f"\n=== worst open case: {row['model']} {row['case']} {row['speedup']:.3f}x -> tune {' '.join(tune_args(action))}")
        path = profile_path(key)
        before = path.read_bytes() if path.exists() else None
        if tune_fn(action):
            decisions.append(f"{action}: tuner failed")
            memo[repr(action)] = state_fn(action)
            continue
        if (path.read_bytes() if path.exists() else None) == before:
            decisions.append(f"{action}: no knob change helps")
            memo[repr(action)] = state_fn(action)
            continue
        new, failed = score_fn(affected(key), kinds)     # speculative pairs inherit decode knobs: they must be rescored too
        new = {(r["model"], r["case"]): r for r in new}
        both = [k for k in new if k in latest]
        usable = [k for k in both if not new[k].get("disturbed") and not latest[k].get("disturbed")]
        wrong = failed or any(not r["correct"] for r in new.values())
        unclear = 2 * len(usable) < len(both)
        gain = overall([new[k] for k in usable]) / overall([latest[k] for k in usable]) if usable else 1.0
        lost = [k for k in usable if latest[k]["verdict"] == "win" and new[k]["verdict"] != "win"]   # the goal is every case: none is traded away
        if wrong or unclear or lost or gain < 1 - slack:
            if before is None:
                path.unlink()
            else:
                path.write_bytes(before)
            why = ("wrong output or failure" if wrong else "machine disturbed, cannot confirm" if unclear
                   else f"no longer faster than stock: {', '.join(' '.join(k) for k in lost)}" if lost else f"scorecard says {gain:.3f}x")
            decisions.append(f"{action}: REVERTED ({why})")
            if wrong or not unclear:
                memo[repr(action)] = state_fn(action)
            else:                         # worth repeating, but in a later run: the machine is busy now
                tries[repr(action)] = 2
        else:
            latest.update(new)
            decisions.append(f"{action}: kept new profile (model's cases {gain:.3f}x on the scorecard)")
    return latest, decisions


def report(latest, decisions):
    left = sorted((r for r in latest.values() if r["verdict"] != "win"), key=lambda r: r["speedup"])
    lines = [f"# mkc improve, {time.strftime('%Y-%m-%d %H:%M')}", "",
             f"{len(latest)} cases, {len(latest) - len(left)} faster than stock, {len(left)} not, "
             f"{sum(not r['correct'] for r in latest.values())} incorrect.", "", "## Decisions", ""] + [f"- {d}" for d in decisions]
    lines += ["", "## Still not faster than stock (knobs exhausted unless the budget ran out)", ""]
    for r in left:
        if r.get("disturbed"):
            lines.append(f"- {r['model']} {r['case']}: not judged, the machine was disturbed (stock {r['slowdown']:.2f}x its usual time)")
            continue
        extra = f", best k ours/stock {r['best_k']['ours']}/{r['best_k']['stock']}" if r["kind"] == "spec" else ""
        lines.append(f"- {r['model']} {r['case']}: {r['speedup']:.3f}x (IQR {r['lo']:.3f}-{r['hi']:.3f}) {r['verdict']}{extra}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc improve")
    ap.add_argument("--models", default="", help="comma-separated keys (default: every model present)")
    ap.add_argument("--kinds", default="decode,spec")
    ap.add_argument("--minutes", type=float, default=60, help="no new search starts after this long")
    ap.add_argument("--no-roofline", action="store_true")
    a = ap.parse_args(argv)
    keys = [k for k in (a.models.split(",") if a.models else C.MODELS) if C.available(k)]
    OUT.mkdir(parents=True, exist_ok=True)
    memo_file = OUT / "memo.json"
    memo = json.loads(memo_file.read_text()) if memo_file.exists() else {}
    try:
        latest, decisions = improve(keys, tuple(a.kinds.split(",")), a.minutes, memo=memo,
                                    score_fn=lambda k, kinds: score(k, kinds, note="improve"))
    finally:
        memo_file.write_text(json.dumps(memo, indent=1, sort_keys=True) + "\n")
    text = report(latest, decisions)
    slow = sorted({r["model"] for r in latest.values() if r["kind"] == "decode" and r["verdict"] != "win"})
    if not a.no_roofline:
        for key in slow:
            ctx = max(int(r["case"][3:]) for r in latest.values() if r["model"] == key and r["verdict"] != "win")
            p = subprocess.run([sys.executable, "-m", "mkc", "roofline", key, "--ctx", str(ctx)], cwd=C.ROOT, capture_output=True, text=True)
            text += f"\n## roofline {key}, ctx {ctx}\n\n```\n{p.stdout[-3500:]}\n```\n"
    (OUT / "report.md").write_text(text)
    print("\n" + text)
    raise SystemExit(0 if all(r["correct"] for r in latest.values()) else 1)


if __name__ == "__main__":
    main()
