"""End-to-end check of kernels.moe_midfill inside the real model forward.

Patches Qwen3MoeSparseMoeBlock so the routed experts run through the custom
kernels (the router is unchanged), then for each (P, S):
  * time one model forward over S new tokens after a P-token cached prefix,
    stock vs custom, alternating;
  * compare the logits of every new position with a reference whose MoE runs in
    fp32 from dequantized weights (everything else identical): relative logit RMS
    and argmax agreement, for stock and custom.

    uv run python -m bench.moe_e2e
"""

import statistics
import time

import mlx.core as mx
import mlx_lm.models.qwen3_moe as Q
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

import kernels.moe_midfill as K

from .common import save
from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL

ORIG = Q.Qwen3MoeSparseMoeBlock.__call__
USE = {"custom": False}


def ref_moe(sw, x, inds, scores):
    """fp32 routed-expert MoE from dequantized weights (accuracy reference)."""
    xf = x.astype(mx.float32)
    flat = inds.reshape(-1)
    y = mx.zeros(xf.shape, dtype=mx.float32)
    tok = mx.arange(flat.size) // inds.shape[1]
    sc = scores.reshape(-1).astype(mx.float32)

    def deq(lin, e):
        return mx.dequantize(lin.weight[e], lin.scales[e], lin.biases[e], group_size=lin.group_size, bits=lin.bits).astype(mx.float32)

    fl = flat.tolist()
    for e in sorted(set(fl)):
        sel = mx.array([i for i, v in enumerate(fl) if v == e])
        t = tok[sel]
        xe = xf[t]
        g = xe @ deq(sw.gate_proj, e).T
        u = xe @ deq(sw.up_proj, e).T
        o = ((g * mx.sigmoid(g)) * u) @ deq(sw.down_proj, e).T
        y = y.at[t].add(o * sc[sel][:, None])
    return y.astype(x.dtype)


def patched(self, x):
    if USE["custom"] is False:
        return ORIG(self, x)
    gates = mx.softmax(self.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if self.norm_topk_prob:
        scores /= mx.sum(scores, axis=-1, keepdims=True)
    shp = x.shape
    f = ref_moe if USE["custom"] == "ref" else K.moe
    y = f(self.switch_mlp, x.reshape(-1, shp[-1]), inds.reshape(-1, self.top_k), scores.reshape(-1, self.top_k))
    return y.reshape(shp)


Q.Qwen3MoeSparseMoeBlock.__call__ = patched


def main():
    model, tok = load(str(MODEL))
    ids = corpus_tokens(tok, 20000)
    rows = []
    for P in (0, 8192):
        cache = make_prompt_cache(model)
        for i in range(0, P, 2048):
            mx.eval(model(mx.array(ids[i:i + 2048])[None], cache=cache)[:, -1])
        start = 1000 if P == 0 else P
        for S in (8, 16, 32, 64, 128, 256):
            x = mx.array(ids[start:start + S])[None]

            def fwd(custom, full=False):
                USE["custom"] = custom
                out = model(x, cache=cache)
                out = out if full else out[:, -1]
                mx.eval(out)
                trim_prompt_cache(cache, S)
                return out

            ls, lc, lr = fwd(False, True), fwd(True, True), fwd("ref", True).astype(mx.float32)

            def err(l):   # vs the fp32-MoE reference: relative logit RMS, argmax agreement
                d = l.astype(mx.float32) - lr
                return (mx.sqrt((d * d).mean() / (lr * lr).mean()).item(),
                        (mx.argmax(l, -1) == mx.argmax(lr, -1)).astype(mx.float32).mean().item())
            (es, as_), (ec, ac) = err(ls), err(lc)
            for c in (False, True, False, True):
                fwd(c)
            ts = {False: [], True: []}
            for _ in range(7):
                for c in (False, True):
                    t0 = time.perf_counter()
                    fwd(c)
                    ts[c].append(time.perf_counter() - t0)
            t_s, t_c = statistics.median(ts[False]), statistics.median(ts[True])
            rows.append({"P": P, "S": S, "stock_ms": t_s * 1e3, "custom_ms": t_c * 1e3,
                         "stock_vs_ref": {"rel_rms": es, "argmax": as_}, "custom_vs_ref": {"rel_rms": ec, "argmax": ac}})
            print(f"P={P:5d} S={S:4d}: stock {t_s*1e3:6.1f} ms  custom {t_c*1e3:6.1f} ms  ({t_s/t_c:.2f}x) | vs fp32-MoE ref: "
                  f"stock rms {es:.4f} top1 {as_:.3f}  custom rms {ec:.4f} top1 {ac:.3f}", flush=True)
    USE["custom"] = False
    save("moe_e2e", {"rows": rows})


if __name__ == "__main__":
    main()
