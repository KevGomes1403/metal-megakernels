"""Harness for midfill MoE kernels: one score, real routing, correctness-gated.

A candidate implements the routed-expert part of one Qwen3 MoE layer
(router excluded):

    impl(sw, x, inds, scores) -> y
      sw      mlx_lm SwitchGLU of that layer (quantized gate/up/down_proj)
      x       [S, 2048] bf16      MoE block input
      inds    [S, 8] uint32       routed experts
      scores  [S, 8]              normalized router weights
      y       [S, 2048]           sum_k scores[:, k] * expert_k(x)

For each fixture (P, S) from bench.moe_fixtures:
  * correctness: per-layer relative RMS error vs the fp32 CPU reference
  * time: all 48 layers in one eval, each layer made to depend on the previous
    layer's output (mx.depends, no extra compute) so kernels serialize like in the
    model; impls are timed round-robin, median (and min) of reps after warmup
  * floor: bytes of the distinct experts each layer touches / 128 GB/s

Score = geometric mean of time/floor over the S sweep (per P). Lower is better.
A candidate fails a fixture if its max layer error exceeds max(1.5 x stock, 1e-2)
(stock's error is computed even when stock isn't being timed).

    uv run python -m bench.moe_kernel_bench                       # stock + rhs_pad baselines
    uv run python -m bench.moe_kernel_bench --impl mypkg.mod:fn   # add a candidate
    uv run python -m bench.moe_kernel_bench --P 0 --S 16,64
"""

import argparse
import importlib
import math
import statistics
import time

import mlx.core as mx
import mlx_lm.models.switch_layers as SL
from mlx_lm import load

from .common import save
from .model_bytes import MODEL, account
from .moe_fixtures import FIXTURES, P_SWEEP, S_SWEEP

BW = 128e9


# ---------------------------------------------------------------- baselines
def combine(y, scores):
    return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)


def stock(sw, x, inds, scores):
    """mlx-lm as shipped: SwitchGLU (sort at >=64 rows, MLX's B/E>=4 rhs heuristic)."""
    return combine(sw(x, inds), scores)


def rhs_pad(sw, x, inds, scores):
    """Step 3a probe: pad sorted rows to 4E so MLX always picks gather_qmm_rhs."""
    xs, idx, inv = SL._gather_sort(mx.expand_dims(x, (-2, -3)), inds)
    B, pad = idx.size, max(0, 4 * sw.up_proj.num_experts - idx.size)
    if pad:
        xs = mx.concatenate([xs, mx.zeros((pad, *xs.shape[1:]), dtype=xs.dtype)])
        idx = mx.concatenate([idx, mx.broadcast_to(idx[-1:], (pad,))])
    xu = sw.up_proj(xs, idx, sorted_indices=True)
    xg = sw.gate_proj(xs, idx, sorted_indices=True)
    y = sw.down_proj(sw.activation(xu, xg), idx, sorted_indices=True)[:B]
    y = SL._scatter_unsort(y, inv, inds.shape).squeeze(-2)
    return combine(y, scores)


BASELINES = {"stock": stock, "rhs_pad": rhs_pad}


# ---------------------------------------------------------------- harness
def load_fixture(P, S):
    d = mx.load(str(FIXTURES / f"P{P}_S{S}.safetensors"))
    n = sum(1 for k in d if k.startswith("x."))
    return [(d[f"x.{l}"], d[f"inds.{l}"], d[f"scores.{l}"], d[f"ref.{l}"]) for l in range(n)]


def rel_err(y, ref):
    d = y.astype(mx.float32) - ref
    return math.sqrt((d * d).sum().item() / max((ref * ref).sum().item(), 1e-30))


def time_chains(impls, sws, fx, reps, warm):
    """Time each impl over all layers, round-robin across impls so drift (clocks,
    thermals) hits every variant equally. Returns {name: (median, min)} seconds."""
    def make(impl):
        def run():
            prev = None
            for sw, (x, inds, sc, _) in zip(sws, fx):
                if prev is not None:
                    x = mx.depends(x, prev)
                prev = impl(sw, x, inds, sc)
            mx.eval(prev)
        return run

    runs = {n: make(f) for n, f in impls.items()}
    for _ in range(warm):
        for r in runs.values():
            r()
    ts = {n: [] for n in runs}
    for _ in range(reps):
        for n, r in runs.items():
            t0 = time.perf_counter()
            r()
            ts[n].append(time.perf_counter() - t0)
    return {n: (statistics.median(v), min(v)) for n, v in ts.items()}


def evaluate(impls, Ps=P_SWEEP, Ss=S_SWEEP, reps=9, warm=3, verbose=True):
    """impls: {name: fn}. Returns {"rows": [...], "score": {name: {P: geomean}}}."""
    model, _ = load(str(MODEL))
    sws = [L.mlp.switch_mlp for L in model.model.layers]
    e_bytes = account()["categories"]["experts"]["bytes"] / len(sws) / sws[0].up_proj.num_experts
    rows = []
    for P in Ps:
        for S in Ss:
            fx = load_fixture(P, S)
            uniq = [len(set(f[1].reshape(-1).tolist())) for f in fx]
            floor = sum(uniq) * e_bytes / BW
            res = {}
            times = time_chains(impls, sws, fx, reps, warm)
            for name, fn in impls.items():
                errs = [rel_err(fn(sw, x, i, s), ref) for sw, (x, i, s, ref) in zip(sws, fx)]
                med, best = times[name]
                res[name] = {"ms": med * 1e3, "min_ms": best * 1e3, "x_floor": med / floor, "x_floor_min": best / floor,
                             "err_mean": statistics.mean(errs), "err_max": max(errs)}
            stock_err = res["stock"]["err_max"] if "stock" in res else max(
                rel_err(stock(sw, x, i, s), ref) for sw, (x, i, s, ref) in zip(sws, fx))
            tol = max(1.5 * stock_err, 1e-2)
            for r in res.values():
                r["pass"] = r["err_max"] <= tol
            rows.append({"P": P, "S": S, "experts_per_layer": sum(uniq) / len(uniq),
                         "rows_per_expert": S * 8 * len(uniq) / sum(uniq), "floor_ms": floor * 1e3,
                         "tol": tol, "impls": res})
            if verbose:
                line = "  ".join(f"{n} {r['ms']:6.1f}ms {r['x_floor']:4.2f}x (min {r['x_floor_min']:4.2f}) err {r['err_max']:.4f}{'' if r['pass'] else ' FAIL'}"
                                 for n, r in res.items())
                print(f"P={P:5d} S={S:4d} rows/exp {rows[-1]['rows_per_expert']:4.1f} floor {floor*1e3:5.1f}ms | {line}", flush=True)
    score = {}
    for name in impls:
        score[name] = {}
        for P in Ps:
            xs = [r["impls"][name]["x_floor"] for r in rows if r["P"] == P]
            ok = all(r["impls"][name]["pass"] for r in rows if r["P"] == P)
            score[name][P] = {"geomean_x_floor": math.exp(statistics.mean(map(math.log, xs))), "all_pass": ok}
    if verbose:
        for name, s in score.items():
            print(f"score {name:>10}: " + "  ".join(f"P={P}: {v['geomean_x_floor']:.3f}x{'' if v['all_pass'] else ' (FAIL)'}"
                                                   for P, v in s.items()))
    return {"rows": rows, "score": score}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", action="append", default=[], help="module:function, repeatable")
    ap.add_argument("--P", default=",".join(map(str, P_SWEEP)))
    ap.add_argument("--S", default=",".join(map(str, S_SWEEP)))
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--save", default=None, help="results/<name>.json")
    a = ap.parse_args()
    impls = {} if a.no_baselines else dict(BASELINES)
    for spec in a.impl:
        mod, fn = spec.split(":")
        impls[fn] = getattr(importlib.import_module(mod), fn)
    out = evaluate(impls, [int(p) for p in a.P.split(",")], [int(s) for s in a.S.split(",")])
    if a.save:
        save(a.save, out)


if __name__ == "__main__":
    main()
