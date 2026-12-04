"""Run every case (one process per model), print the table, append to the ledger.

    uv run python -m mkc scorecard [--models qwen3-8b,gptoss-20b] [--kinds decode,spec] [--quick] [--note "what changed"]

A case passes only if it is correct AND faster than stock (mkc.harness.measure for the statistic). The command exits nonzero if any case is wrong; losses are listed, not hidden.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import cases as C
from . import measure as M

LEDGER = C.ROOT / "results/scorecard/ledger.jsonl"


def git_rev():
    run = lambda *a: subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "--short", "HEAD") + ("+dirty" if run("status", "--porcelain", "mkc", "profiles") else "")


def table(rows):
    out = [f"{'model':<26} {'case':<10} {'ours ms':>8} {'stock ms':>9} {'speedup':>8} {'(IQR)':>13}  {'verdict':<7} correct"]
    for r in rows:
        extra = f"agree {r['agree']}, probes {r['probes']}" if r["kind"] == "decode" else f"stock plain {r['stock_plain_ms']:.1f} / spec {r['stock_spec_ms']:.1f}"
        out.append(f"{r['model']:<26} {r['case']:<10} {r['ours_ms']:8.2f} {r['stock_ms']:9.2f} {r['speedup']:7.3f}x ({r['lo']:.3f}-{r['hi']:.3f})  {r['verdict']:<7} "
                   f"{'yes' if r['correct'] else 'NO'}  ({extra}){'' if r['healthy'] else '  [GPU DEGRADED]'}{'  (unchanged)' if r.get('cached') else ''}{f"  [DISTURBED: stock {r['slowdown']:.2f}x its usual time, not judged]" if r.get('disturbed') else ''}")
    return "\n".join(out)


def ledger_rows():
    return [json.loads(line) for line in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def known_results(rows):
    """fingerprint -> latest ledger row that may stand in for a new measurement: correct, healthy GPU, and stock not slower than its
    history on that case (checked here as well, so rows recorded before a disturbance was recognisable are measured again)."""
    base, out = M.baselines(rows), {}
    for r in rows:
        if r.get("fingerprint"):
            if r["correct"] and r["healthy"] and not r.get("disturbed") and M.slowdown(r, base.get(M.case_key(r))) <= M.DISTURBED:
                out[r["fingerprint"]] = r
            else:
                out.pop(r["fingerprint"], None)
    return out


def temp_json(data):
    f = Path(tempfile.mkstemp(suffix=".json")[1])
    f.write_text(json.dumps(data))
    return f


def run_job(kind, key, extra, files):
    """One model in its own process. Returns (rows, error text or None); rows measured before a failure or interrupt are kept."""
    out = Path(tempfile.mkstemp(suffix=".json")[1])
    cmd = [sys.executable, "-m", "mkc.harness.worker", kind, key, "--out", str(out), *extra]
    for flag, f in files.items():
        cmd += [flag, str(f)]
    try:
        p = subprocess.run(cmd, cwd=C.ROOT, capture_output=True, text=True)
        err = (p.stdout + p.stderr)[-3000:] if p.returncode else None
    finally:
        text = out.read_text()
        rows = json.loads(text) if text else []
        out.unlink()
    return rows, err


def record(rows, note, quick):
    """Append freshly measured rows to the ledger (cached ones are already there)."""
    stamp, rev = time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        for r in rows:
            if not r.get("cached"):
                f.write(json.dumps({**r, "time": stamp, "rev": rev, "note": note, "quick": quick}) + "\n")


def score(keys, kinds=("decode", "spec"), quick=False, note="", fresh=False, prompts=""):
    """Run the cases of `keys`. Returns (rows, failed jobs)."""
    jobs = [("decode", k) for k in keys if "decode" in kinds] + [("spec", k) for k in keys if "spec" in kinds and k in C.SPEC_PAIRS]
    history = ledger_rows()
    files = {"--baseline": temp_json(M.baselines(history))}
    if not fresh:
        files["--known"] = temp_json(known_results(history))
    extra = ["--ctx", "512", "--prompts", "corpus700,table", "--reps", "5", "--probes", "3"] if quick else []
    if prompts:
        extra += ["--prompts", prompts]
    rows, failed = [], []
    for kind, key in jobs:
        t0 = time.time()
        new, err = run_job(kind, key, extra, files)
        record(new, note, quick)
        rows += new
        if new:
            print(table(new), flush=True)
        if err:
            failed.append((kind, key))
            print(f"{kind} {key}: FAILED\n{err}", flush=True)
        print(f"  ({kind} {key}: {time.time() - t0:.0f} s, {sum(bool(r.get('cached')) for r in new)} of {len(new)} unchanged since last measured)", flush=True)
    for f in files.values():
        f.unlink()
    return rows, failed


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc scorecard")
    ap.add_argument("--models", default="", help="comma-separated keys (default: every model present)")
    ap.add_argument("--kinds", default="decode,spec")
    ap.add_argument("--quick", action="store_true", help="one context, two prompts, fewer repetitions")
    ap.add_argument("--fresh", action="store_true", help="measure everything, also cases whose compiled program is unchanged")
    ap.add_argument("--note", default="")
    ap.add_argument("--prompts", default="", help="speculative cases: only these prompts")
    a = ap.parse_args(argv)
    keys = [k for k in (a.models.split(",") if a.models else C.MODELS) if C.available(k)]
    rows, failed = score(keys, a.kinds.split(","), a.quick, a.note, a.fresh, a.prompts)
    usable = [r for r in rows if not r.get("disturbed")]
    n = {v: sum(r["verdict"] == v for r in usable) for v in ("win", "tie", "LOSS")}
    wrong = [r for r in rows if not r["correct"]]
    print(f"\n{table(rows)}\n\n{len(rows)} cases: {n['win']} faster than stock, {n['tie']} ties (within noise or 1%), {n['LOSS']} slower; "
          f"{len(rows) - len(usable)} not judged (machine disturbed); {len(wrong)} incorrect; {len(failed)} jobs failed. Ledger: {LEDGER.relative_to(C.ROOT)}")
    losses = sorted((r for r in usable if r["verdict"] != "win"), key=lambda r: r["speedup"])
    if losses:
        print("work queue (worst first): " + ", ".join(f"{r['model']} {r['case']} {r['speedup']:.3f}x" for r in losses[:8]))
    raise SystemExit(1 if wrong or failed else 0)


if __name__ == "__main__":
    main()
