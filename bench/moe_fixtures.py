"""Capture real-routing MoE fixtures for the midfill kernel harness.

For each (P, S) in the sweep, runs a real forward over S new tokens of real code
text after a P-token cached prefix and records, per layer, the MoE block's input
x [S, 2048] (bf16), routing inds [S, 8] and normalized scores [S, 8], exactly as
Qwen3MoeSparseMoeBlock computes them. It also records an fp32 reference for the
routed-expert part (SwitchGLU + score combine), computed on the CPU from
dequantized weights, so the harness measures only the kernel's arithmetic error.

Random tokens route far more uniformly than real text (step 3a), so all fixtures
come from real text.

    uv run python -m bench.moe_fixtures            # writes fixtures/moe/P{P}_S{S}.safetensors
"""

import time
from pathlib import Path

import mlx.core as mx
import mlx_lm.models.qwen3_moe as Q
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures/moe"
S_SWEEP = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
P_SWEEP = [0, 8192]

_rec = None  # list to append (x, inds, scores) to while recording
_orig = Q.Qwen3MoeSparseMoeBlock.__call__


def _hooked(self, x):
    if _rec is not None:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores /= mx.sum(scores, axis=-1, keepdims=True)
        _rec.append((x.reshape(-1, x.shape[-1]), inds.reshape(-1, self.top_k), scores.reshape(-1, self.top_k)))
    return _orig(self, x)


Q.Qwen3MoeSparseMoeBlock.__call__ = _hooked


def reference(sw, x, inds, scores):
    """fp32 CPU reference of SwitchGLU + combine for one layer. x [S, D] bf16."""
    with mx.stream(mx.cpu):
        xf = x.astype(mx.float32)
        flat = inds.reshape(-1)
        y = mx.zeros((x.shape[0], x.shape[1]), dtype=mx.float32)
        experts = sorted(set(flat.tolist()))

        def deq(lin, e):
            return mx.dequantize(lin.weight[e], lin.scales[e], lin.biases[e],
                                 group_size=lin.group_size, bits=lin.bits).astype(mx.float32)

        rows_all = mx.arange(flat.size) // inds.shape[1]
        for e in experts:
            sel = mx.array([i for i, v in enumerate(flat.tolist()) if v == e])
            tok = rows_all[sel]
            xe = xf[tok]
            g = xe @ deq(sw.gate_proj, e).T
            u = xe @ deq(sw.up_proj, e).T
            h = (g * mx.sigmoid(g)) * u
            o = h @ deq(sw.down_proj, e).T
            w = scores.reshape(-1)[sel].astype(mx.float32)[:, None]
            y = y.at[tok].add(o * w)
        mx.eval(y)
    return y


def main():
    global _rec
    FIXTURES.mkdir(parents=True, exist_ok=True)
    model, tok = load(str(MODEL))
    ids = corpus_tokens(tok, 20000)
    layers = model.model.layers
    for P in P_SWEEP:
        cache = make_prompt_cache(model)
        for i in range(0, P, 2048):
            mx.eval(model(mx.array(ids[i:i + 2048])[None], cache=cache)[:, -1])
        start = 1000 if P == 0 else P
        for S in S_SWEEP:
            t0 = time.perf_counter()
            _rec = []
            mx.eval(model(mx.array(ids[start:start + S])[None], cache=cache)[:, -1])
            rec, _rec = _rec, None
            mx.eval(rec)
            trim_prompt_cache(cache, S)
            out = {}
            n_exp = []
            for l, (L, (x, inds, sc)) in enumerate(zip(layers, rec)):
                inds = inds.astype(mx.uint32)
                out[f"x.{l}"], out[f"inds.{l}"], out[f"scores.{l}"] = x, inds, sc
                out[f"ref.{l}"] = reference(L.mlp.switch_mlp, x, inds, sc)
                n_exp.append(len(set(inds.reshape(-1).tolist())))
            path = FIXTURES / f"P{P}_S{S}.safetensors"
            mx.save_safetensors(str(path), out, metadata={"P": str(P), "S": str(S), "start": str(start)})
            print(f"P={P:5d} S={S:4d}: experts/layer {sum(n_exp)/len(n_exp):5.1f}  "
                  f"rows/active expert {S*8*len(n_exp)/sum(n_exp):5.1f}  ({time.perf_counter()-t0:.1f}s) -> {path.name}")


if __name__ == "__main__":
    main()
