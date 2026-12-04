"""The judge itself, without timing anything: verdict statistics, early stopping, the tuner's elimination rule, model inspection, and
that the result cache invalidates exactly when the compiled program changes.

    uv run python -m tests.test_mkc_harness
"""
import tempfile
from pathlib import Path

import numpy as np
from mlx_lm import load

from mkc.generate import prefill
from mkc.harness import applicability as A
from mkc.harness import cases as C
from mkc.harness import improve as I
from mkc.harness import measure as M
from mkc.harness import onboard as O
from mkc.harness import tune as T
from mkc.harness import worker as W
from mkc.harness.worker import fingerprint
from mkc.models.qwen3 import Qwen3Decoder

# verdicts: a win needs the whole interquartile range above 1
assert M.compare([10.0] * 5, [10.5] * 5)["verdict"] == "win"
assert M.compare([10.0] * 5, [9.5] * 5)["verdict"] == "LOSS"
assert M.compare([10.0] * 5, [10.05] * 5)["verdict"] == "tie"
assert M.compare([10.0] * 5, [9.0, 9.0, 11.0, 11.0, 11.0])["verdict"] == "tie"      # median says 1.1x, the spread does not
assert M.settled([10.0] * 4, [10.5] * 4) and M.settled([10.0] * 4, [10.0] * 4) and not M.settled([10.0] * 4, [10.12] * 4)
# a burst that hits one side of one round is dropped with its pair; sustained load is caught by stock's own history
c = M.compare([10.0, 10.0, 14.0, 10.0, 10.0], [10.5] * 5)
assert c["verdict"] == "win" and abs(c["ours_ms"] - 10.0) < 1e-9 and abs(c["lo"] - 1.05) < 1e-9, c
hist = [dict(kind="decode", model="m", case="c", stock_ms=v, healthy=True) for v in (20.0, 20.1, 19.9, 20.0)]
base = M.baselines(hist)
assert M.slowdown(dict(hist[0], stock_ms=24.0), base["decode|m|c"]) > M.DISTURBED > M.slowdown(dict(hist[0], stock_ms=20.4), base["decode|m|c"])
assert M.slowdown(hist[0], None) == 1.0
# a busy machine is retried, and after one case stayed busy through its retries, later cases are not
times = []


def busy_case():
    times.append(1)
    return dict(hist[0], stock_ms=30.0)


assert W.quietest(busy_case, base, wait=0)["disturbed"] and len(times) == 3
assert W.quietest(busy_case, base, wait=0)["disturbed"] and len(times) == 4
W.BUSY.clear()
# interleave: retired callables get no further rounds
calls = {"a": 0, "b": 0}
r = M.interleave({n: (lambda n=n: calls.__setitem__(n, calls[n] + 1) or 1.0) for n in calls}, 8, retire=lambda out, live: ["b"] if "b" in live else [])
assert len(r["a"]) == 8 and len(r["b"]) == 3, r
# the tuner drops candidates that cannot reach the gain, and stops when none are left
out = {"incumbent": [10.0] * 3, "worse": [10.2] * 3, "better": [9.7] * 3}
assert T.hopeless(out, ["incumbent", "worse", "better"], 0.005) == ["worse"]
assert sorted(T.hopeless(out, ["incumbent", "worse"], 0.005)) == ["incumbent", "worse"]
# the search never measures a candidate that compiles to the same program, and takes a real improvement
measured = []


def fake_measure(progs):
    measured.append(sorted(progs))
    return {n: [10.0 - p] * 5 for n, p in progs.items()}


kn, _, _ = T.search(lambda kn: kn["x"], [[{"noop": 1}, {"noop": 2}], [{"x": 1}]], {"x": 0, "noop": 0}, lambda p: True, fake_measure,
                    gain=0.005, log=lambda s: None, sig=lambda p: p)
assert kn == {"x": 1, "noop": 0} and measured == [["incumbent", "x=1"]], (kn, measured)
# the gate checks every token after our stream leaves stock's, not just the first one that differs
seen = []
r = M.check_tokens(None, [1], [5, 6, 7, 8], [5, 6, 9, 9], regrets=lambda lm, ids, tok, start: seen.append((tok, start)) or [0.1, 0.0])
assert r["ok"] and r["agree"] == 2 and r["ties"] == 1 and r["gap"] == 0.1 and seen == [([5, 6, 7, 8], 2)], r
never = lambda lm, seq, token: 3.0
assert not M.check_tokens(None, [1], [5, 6, 7, 8], [5, 9, 9, 9], regrets=lambda *a: [0.1, 0.0, 0.5], other=never)["ok"]     # fine at first, wrong later
# a failing position is excused only if stock, fed the same tokens another way, accepts ours - and it is listed, never silent
r = M.check_tokens(None, [1], [5, 6, 7, 8], [5, 9, 9, 9], regrets=lambda *a: [0.1, 0.0, 6.0], other=lambda lm, seq, token: 0.0 if (seq, token) == ([1, 5, 6, 7], 8) else 9.0)
assert r["ok"] and r["unstable"] == [(3, 6.0, 0.0)] and r["gap"] == 0.1, r
r = M.check_tokens(None, [1], [5, 6, 7, 8], [5, 9, 9, 9], regrets=lambda *a: [6.0, 6.0, 6.0], other=lambda *a: 0.0)     # many disputes: no excuses
assert not r["ok"] and not r["unstable"], r
assert M.check_tokens(None, [1], [5, 6], [5, 6], regrets=None)["ok"]
# a change judged at several workloads may not buy one of them with another
res = {("incumbent", k): [10.0] * 4 for k in (1, 2)}
res.update({("trade", 1): [8.0] * 4, ("trade", 2): [10.4] * 4, ("both", 1): [9.8] * 4, ("both", 2): [9.8] * 4})
g = T.guard(res, [1, 2], 0.015)
assert g["trade"] == [float("inf")] * 4 and abs(g["both"][0] - 9.8) < 1e-9 and abs(g["incumbent"][0] - 10.0) < 1e-9, g
assert {"moe_gs", "down_gs", "moe_act", "gemv_gs"} <= {k for axis in T.spec_axes(T.knob_defaults("qwen3moe")) for step in axis for k in step}
assert I.affected("qwen3-0.6b")[0] == "qwen3-0.6b" and set(I.affected("qwen3-0.6b")) >= {t for t, d in C.SPEC_PAIRS.items() if d == "qwen3-0.6b" and C.available(t)}
# the unattended loop: tunes the worst case first, keeps a profile only if the scorecard agrees, reverts otherwise, remembers dead ends


def run_improve(effect, noisy=()):
    prof = Path(tempfile.mkdtemp())
    speed = {"a": 0.9, "b": 0.99}
    tuned = []

    def fake_score(keys, kinds):
        return [dict(kind="decode", model=k, case="ctx64", speedup=speed[k], lo=speed[k], hi=speed[k], correct=True, disturbed=k in noisy and k in tuned,
                     slowdown=1.2, verdict="win" if speed[k] > 1.01 else "tie") for k in keys], []

    def fake_tune(action):
        key = action[1]
        tuned.append(key)
        new = effect.pop(key, None)
        if new is not None:
            (prof / key).write_text(str(new))
            speed[key] = new
        return 0

    memo = {}
    latest, log = I.improve(["a", "b"], ("decode",), 60, score_fn=fake_score, tune_fn=fake_tune, state_fn=lambda a: "s", memo=memo,
                            profile_path=lambda k: prof / k, log=lambda s: None)
    return latest, log, tuned, prof, memo


latest, log, tuned, prof, memo = run_improve({"a": 1.05, "b": 0.8})
assert tuned == ["a", "b"], tuned                                    # worst first; a became a win, b's change was no good
assert latest["a", "ctx64"]["speedup"] == 1.05 and (prof / "a").exists()
assert not (prof / "b").exists() and any("REVERTED" in d for d in log) and len(memo) == 1, (log, memo)
latest, log, tuned, *_ = run_improve({})
assert tuned == ["a", "b"] and sum("no knob change" in d for d in log) == 2, log
latest, log, tuned, prof, memo = run_improve({"a": 1.05}, noisy=("a",))
assert not (prof / "a").exists() and any("cannot confirm" in d for d in log) and "('decode', 'a')" not in memo and tuned == ["a", "b"], (log, memo, tuned)
# ... and never trades away a case that was already faster than stock, however much the others gain
won = {("a", "x"): 1.05, ("a", "y"): 0.9}
now = dict(won)


def two_cases(keys, kinds):
    return [dict(kind="decode", model=m, case=c, speedup=v, lo=v, hi=v, correct=True, disturbed=False, slowdown=1.0,
                 verdict="win" if v > 1.01 else "tie") for (m, c), v in now.items() if m in keys], []


def trade(action):
    prof.joinpath("a").write_text("new")
    now.update({("a", "x"): 1.0, ("a", "y"): 1.2})
    return 0


prof = Path(tempfile.mkdtemp())
latest, log = I.improve(["a"], ("decode",), 60, score_fn=two_cases, tune_fn=trade, state_fn=lambda a: "s", memo={}, profile_path=lambda k: prof / k, log=lambda s: None)
assert latest["a", "x"]["speedup"] == 1.05 and not (prof / "a").exists() and any("no longer faster" in d for d in log), log
# the speculation bound: dense targets read the same bytes for T tokens; experts that never repeat make T tokens cost T times
b1, t = A.bounds(100.0, [])
assert b1 == 100.0 and t[3]["max_speedup"] == 3.0
distinct = np.arange(40).reshape(20, 2)
b1, t = A.bounds(10.0, [(distinct, 5.0)])
assert b1 == 20.0 and abs(t[2]["bytes_ratio"] - 1.5) < 1e-9 and abs(t[2]["max_speedup"] - 2 / 1.5) < 1e-9, (b1, t[2])
b1, t = A.bounds(10.0, [(np.zeros((20, 2), int), 5.0)])
assert b1 == 15.0 and t[5]["max_speedup"] == 5.0
# static inspection of every local model
for key, (arch, d) in C.MODELS.items():
    if C.available(key):
        got, why = O.inspect(C.ROOT / d)
        assert got and (not why or got not in O.DENSE), (key, got, why)
# the cache key: same case -> same key; any change to what runs -> another key
path = str(C.ROOT / C.MODELS["qwen3-0.6b"][1])
model, tok = load(path)
ids = C.prompt_ids(tok, "corpus64")


def fp(ctx=64, **knobs):
    cache, _ = prefill(model, ids[:ctx])
    return fingerprint(path, dict(kind="t", ctx=ctx), Qwen3Decoder(model, cache, max_new=16, knobs=knobs))


# the checker walks stock's own path: stock's greedy tokens have no regret at all
own = M.stock_decode(model, ids[:64], 8)[1]
assert max(M.position_regrets(model, ids[:64], own, 0)) == 0.0
assert fp() == fp()
assert len({fp(), fp(kb=4), fp(ch=16), fp(qs=2), fp(ctx=32)}) == 5
assert fp(levels=1) == fp()   # a strictly serial program: level scheduling moves nothing, so nothing needs re-measuring
print("ok")
