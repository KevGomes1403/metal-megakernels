"""Step 3a: where does an MLX short midfill (S new tokens) spend its time?

For S in a small sweep (P=0 unless noted):
  ttft         generate_step TTFT (reference, what e2e_mlx measured)
  fwd          one raw model forward over S tokens (+ eval of last logits)
  fwd_S-1+1    the two forwards generate_step actually runs: S-1 prefill, then 1 token
  components   per-component time summed over all 48 layers, on *captured real* inputs
               and real routing, each chained layer->layer in one eval:
                 attn  = input norm + self_attn (cache=None, causal)
                 moe   = post norm + router + SwitchGLU + combine
                 swiglu= SwitchGLU + combine only, with captured routing (router = moe - swiglu)
  experts      distinct experts per layer with real routing -> real memory floor
  sort         SwitchGLU with mlx-lm's sort path forced on vs off (it turns on at
               indices.size >= 64, i.e. M >= 8 tokens)

    uv run python -m bench.midfill_probe
"""

import statistics
import time

import mlx.core as mx
import mlx_lm.models.switch_layers as SL
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from .common import save
from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL, account

BW = 128e9
SWEEP = [8, 16, 32, 64, 128, 256]


def t_med(fn, reps=5, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def capture(model, x_ids):
    """Real per-layer inputs for attention and MoE, and real routing, at P=0."""
    layers = model.model.layers
    h = model.model.embed_tokens(x_ids)
    caps = []
    for L in layers:
        a_in = h
        r = L.self_attn(L.input_layernorm(h), "causal", None)
        h = h + r
        m_in = L.post_attention_layernorm(h)
        gates = mx.softmax(L.mlp.gate(m_in), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]
        sc = mx.take_along_axis(gates, inds, axis=-1)
        sc = sc / mx.sum(sc, axis=-1, keepdims=True)
        h = h + L.mlp(m_in)
        caps.append((a_in, m_in, inds, sc))
    mx.eval(caps)
    return caps


def main():
    model, tok = load(str(MODEL))
    ids = corpus_tokens(tok, 20000)
    acct = account()
    c = acct["categories"]
    layers = model.model.layers
    rows = []
    for S in SWEEP:
        r = {"S": S}
        x = mx.array(ids[1000:1000 + S])[None]

        def ttft():
            cache = make_prompt_cache(model)
            for _ in generate_step(mx.array(ids[1000:1000 + S]), model, max_tokens=1, prompt_cache=cache):
                break
            mx.synchronize()

        r["ttft"] = t_med(ttft)

        def fwd(n):
            cache = make_prompt_cache(model)
            mx.eval(model(x[:, :n], cache=cache)[:, -1])
            return cache

        r["fwd"] = t_med(lambda: fwd(S))

        def two():
            cache = fwd(S - 1)
            mx.eval(model(x[:, S - 1:], cache=cache)[:, -1])

        r["fwd_S-1+1"] = t_med(two)

        caps = capture(model, x)

        def attn_stack():
            h = caps[0][0]
            for L, (a_in, _, _, _) in zip(layers, caps):
                h = L.self_attn(L.input_layernorm(h), "causal", None)
            mx.eval(h)

        def moe_stack():
            h = caps[0][1]
            for L in layers:
                h = L.mlp(L.post_attention_layernorm(h))
            mx.eval(h)

        def swiglu_stack():
            h = caps[0][1]
            for L, (_, _, inds, sc) in zip(layers, caps):
                y = L.mlp.switch_mlp(h, inds)
                h = (y * sc[..., None]).sum(axis=-2).astype(y.dtype)
            mx.eval(h)

        r["attn_48"] = t_med(attn_stack)
        r["moe_48"] = t_med(moe_stack)
        r["swiglu_48"] = t_med(swiglu_stack)
        r["router_48"] = r["moe_48"] - r["swiglu_48"]

        uniq = [len(np.unique(np.array(cp[2]))) for cp in caps]
        r["experts_per_layer_mean"] = float(np.mean(uniq))
        ebytes = c["experts"]["bytes"] / 48 / 128
        r["floor_experts_48"] = sum(uniq) * ebytes / BW
        r["floor_total"] = (c["dense"]["bytes"] + c["lm_head"]["bytes"] + sum(uniq) * ebytes) / BW

        # sort path on/off
        orig = SL.SwitchGLU.__call__
        thresholds = {"sort_on(mlx default)": 64, "sort_off": 10**9, "sort_always": 0}
        for name, thr in thresholds.items():
            def patched(self, x, indices, _thr=thr):
                x = mx.expand_dims(x, (-2, -3))
                indices = mx.stop_gradient(indices)
                do_sort = indices.size >= _thr
                idx, inv = indices, None
                if do_sort:
                    x, idx, inv = SL._gather_sort(x, indices)
                xu = self.up_proj(x, idx, sorted_indices=do_sort)
                xg = self.gate_proj(x, idx, sorted_indices=do_sort)
                x = self.down_proj(self.activation(xu, xg), idx, sorted_indices=do_sort)
                if do_sort:
                    x = SL._scatter_unsort(x, inv, indices.shape)
                return x.squeeze(-2)
            SL.SwitchGLU.__call__ = patched
            r[f"swiglu_48[{name}]"] = t_med(swiglu_stack)
        SL.SwitchGLU.__call__ = orig

        rows.append(r)
        ms = lambda k: r[k] * 1e3
        print(f"\nS={S}: ttft {ms('ttft'):.0f}  fwd {ms('fwd'):.0f}  fwd(S-1)+fwd(1) {ms('fwd_S-1+1'):.0f}  ms")
        print(f"  48 layers: attn {ms('attn_48'):.1f}  router {ms('router_48'):.1f}  swiglu {ms('swiglu_48'):.1f}  ms")
        print(f"  experts/layer {r['experts_per_layer_mean']:.1f}  -> expert floor {ms('floor_experts_48'):.1f} ms, total floor {ms('floor_total'):.1f} ms")
        print("  swiglu by sort mode: " + "  ".join(f"{k.split('[')[1][:-1]} {r[k]*1e3:.1f}" for k in r if k.startswith("swiglu_48[")))

    # midfill on a long cached prefix: how much is attention?
    print("\n== P=8192: fwd over S with cache ==")
    cache = make_prompt_cache(model)
    for i in range(0, 8192, 2048):
        mx.eval(model(mx.array(ids[i:i + 2048])[None], cache=cache)[:, -1])
    deep = []
    for S in (16, 64, 256):
        x = mx.array(ids[8192:8192 + S])[None]

        def f():
            mx.eval(model(x, cache=cache)[:, -1])
            trim_prompt_cache(cache, S)

        t = t_med(f)
        base = next(rr["fwd"] for rr in rows if rr["S"] == S)
        deep.append({"S": S, "fwd_P8192": t, "fwd_P0": base})
        print(f"S={S}: fwd {t*1e3:.0f} ms at P=8192 vs {base*1e3:.0f} ms at P=0 -> attention over prefix +{(t-base)*1e3:.0f} ms")
    save("midfill_probe", {"rows": rows, "deep": deep})


if __name__ == "__main__":
    main()
