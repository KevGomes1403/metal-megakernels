"""Hypothesis test for the MLX short-midfill cliff (not a fix).

MLX v0.32.5 GatherQMM::eval_gpu only uses the batched gather_qmm_rhs kernel when
    M == 1 && B >= 16 && right_sorted && B / E >= 4
with E = *total* experts (128). Below 64 tokens (64*8 = 512 rows) it falls back to a
per-row qmv that re-reads an expert's weights for every token routed to it.

Test: pad the sorted (token, expert) rows up to 4*E with zero rows assigned to the
last (largest-index) expert already in use -- keeps indices sorted, adds no new
experts -- forcing the rhs kernel. Compare forward latency and logits.

    uv run python -m bench.rhs_pad_probe
"""

import statistics
import time

import mlx.core as mx
import mlx_lm.models.switch_layers as SL
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from .common import save
from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL

ORIG = SL.SwitchGLU.__call__


def padded_call(self, x, indices):
    x = mx.expand_dims(x, (-2, -3))
    indices = mx.stop_gradient(indices)
    E = self.up_proj.num_experts
    if indices.size < 64:
        return ORIG(self, x.squeeze((-2, -3)), indices)
    xs, idx, inv = SL._gather_sort(x, indices)
    B = idx.size
    pad = max(0, 4 * E - B)
    if pad:
        xs = mx.concatenate([xs, mx.zeros((pad, *xs.shape[1:]), dtype=xs.dtype)])
        idx = mx.concatenate([idx, mx.broadcast_to(idx[-1:], (pad,))])
    xu = self.up_proj(xs, idx, sorted_indices=True)
    xg = self.gate_proj(xs, idx, sorted_indices=True)
    y = self.down_proj(self.activation(xu, xg), idx, sorted_indices=True)
    if pad:
        y = y[:B]
    return SL._scatter_unsort(y, inv, indices.shape).squeeze(-2)


def main():
    model, tok = load(str(MODEL))
    ids = corpus_tokens(tok, 5000)

    def fwd(n):
        c = make_prompt_cache(model)
        out = model(mx.array(ids[1000:1000 + n])[None], cache=c)[:, -1]
        mx.eval(out)
        return out

    def med(n):
        for _ in range(2):
            fwd(n)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            fwd(n)
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    rows = []
    print(f"{'n':>4} {'mlx ms':>7} {'padded ms':>9} {'speedup':>7} {'max|dlogit|':>11} {'argmax same':>11}")
    for n in (8, 16, 24, 32, 48, 56, 63, 64, 96, 128):
        SL.SwitchGLU.__call__ = ORIG
        t0, l0 = med(n), fwd(n)
        SL.SwitchGLU.__call__ = padded_call
        t1, l1 = med(n), fwd(n)
        SL.SwitchGLU.__call__ = ORIG
        d = mx.abs(l0.astype(mx.float32) - l1.astype(mx.float32)).max().item()
        same = bool((mx.argmax(l0, -1) == mx.argmax(l1, -1)).all().item())
        rows.append({"n": n, "mlx_s": t0, "padded_s": t1, "max_abs_dlogit": d, "argmax_same": same})
        print(f"{n:4d} {t0*1e3:7.1f} {t1*1e3:9.1f} {t0/t1:6.2f}x {d:11.3f} {str(same):>11}")
    save("rhs_pad_probe", {"rows": rows})


if __name__ == "__main__":
    main()
