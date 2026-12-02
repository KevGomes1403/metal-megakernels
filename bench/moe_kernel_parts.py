"""Per-launch breakdown of kernels.moe.midfill on real fixtures.

Times each stage over all 48 layers separately (inputs precomputed, layers chained
with mx.depends) with the tuned config for S, and compares it with its own floor.
Inputs are not pre-permuted here, so outputs are wrong but timings are not:
  sort     argsort + gather of the routing (glue)
  gate_up  2/3 of the active experts' bytes
  down     1/3 of the active experts' bytes
  combine  reads ybuf (B x 2048) + writes out

    uv run python -m bench.moe_kernel_parts --P 8192 --S 16,64,256 --mc 2
"""

import argparse
import statistics
import time

import mlx.core as mx
from mlx_lm import load

import kernels.moe.midfill as K

from .model_bytes import MODEL, account
from .moe_kernel_bench import BW, load_fixture


def chain_time(fns, reps=5, warm=2):
    def run():
        prev = None
        for f in fns:
            prev = f(prev)
        mx.eval(prev)
    for _ in range(warm):
        run()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def dep(a, prev):
    return a if prev is None else mx.depends(a, prev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P", type=int, default=8192)
    ap.add_argument("--S", default="16,64,256")
    ap.add_argument("--mc", type=int, default=0)
    ap.add_argument("--wn_gu", type=int, default=4)
    ap.add_argument("--wn_dn", type=int, default=4)
    a = ap.parse_args()
    model, _ = load(str(MODEL))
    sws = [L.mlp.switch_mlp for L in model.model.layers]
    e_bytes = account()["categories"]["experts"]["bytes"] / len(sws) / 128
    for S in map(int, a.S.split(",")):
        fx = load_fixture(a.P, S)
        cfg = K.config_for(S)
        mc = a.mc or cfg["mc"]
        rp = cfg["rp"]
        kv = (cfg["kb"], cfg["pf"], cfg["bt"], cfg["skip"], cfg["opk"], cfg["xperm"])
        uniq = sum(len(set(f[1].reshape(-1).tolist())) for f in fx)
        floor = uniq * e_bytes / BW
        pre = []
        for sw, (x, inds, sc, _) in zip(sws, fx):
            flat = inds.reshape(-1).astype(mx.uint32)
            order = mx.argsort(flat).astype(mx.uint32)
            se = flat[order]
            offs = K._kernel("offsets", 0)(inputs=[se], template=[("NE", 128)], grid=(128, 1, 1), threadgroup=(128, 1, 1),
                                           output_shapes=[(256,)], output_dtypes=[mx.uint32])[0]
            pre.append((sw, x, order, offs, sc.reshape(-1)))
        mx.eval([p[1:] for p in pre])
        B = S * 8
        g_k, d_k, c_k = K._kernel("gate_up", mc, *kv), K._kernel("down", mc, *kv), K._kernel("combine", 0)

        def gu(sw, x, order, se, prev):
            g, u = sw.gate_proj, sw.up_proj
            return g_k(inputs=[dep(x, prev), order, se, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases],
                       template=[("WN", a.wn_gu), ("MC", mc), ("TOPK", 8), ("RP", rp)],
                       grid=(32 * a.wn_gu * (768 // (16 * a.wn_gu)) * rp, 128, 1), threadgroup=(32 * a.wn_gu, 1, 1),
                       output_shapes=[(B, 768)], output_dtypes=[mx.bfloat16])[0]

        acts = [gu(sw, x, o, se, None) for sw, x, o, se, _ in pre]
        mx.eval(acts)

        def dn(sw, act, order, se, sc, prev):
            d = sw.down_proj
            return d_k(inputs=[dep(act, prev), order, se, sc, d.weight, d.scales, d.biases],
                       template=[("WN", a.wn_dn), ("MC", mc), ("TOPK", 8), ("OutT", mx.bfloat16), ("RP", rp)],
                       grid=(32 * a.wn_dn * (2048 // (32 * a.wn_dn)) * rp, 128, 1), threadgroup=(32 * a.wn_dn, 1, 1),
                       output_shapes=[(B, 2048)], output_dtypes=[mx.bfloat16])[0]

        ybufs = [dn(p[0], act, p[2], p[3], p[4], None) for p, act in zip(pre, acts)]
        mx.eval(ybufs)

        def cb(yb, prev):
            return c_k(inputs=[dep(yb, prev)], template=[("TOPK", 8), ("InT", mx.bfloat16)],
                       grid=(S * 2048 // 4, 1, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(S, 2048)], output_dtypes=[mx.bfloat16])[0]

        def srt(inds, prev):
            flat = dep(inds, prev).reshape(-1).astype(mx.uint32)
            o = mx.argsort(flat).astype(mx.uint32)
            return flat[o]

        t = {
            "sort": chain_time([lambda prev, f=f: srt(f[1], prev) for f in fx]),
            "gate_up": chain_time([lambda prev, p=p: gu(p[0], p[1], p[2], p[3], prev) for p in pre]),
            "down": chain_time([lambda prev, p=p, act=act: dn(p[0], act, p[2], p[3], p[4], prev) for p, act in zip(pre, acts)]),
            "combine": chain_time([lambda prev, yb=yb: cb(yb, prev) for yb in ybufs]),
        }
        fl = {"gate_up": floor * 2 / 3, "down": floor / 3, "combine": 48 * (B * 2048 * 2 + S * 2048 * 2) / BW, "sort": 0}
        print(f"P={a.P} S={S} mc={mc}: expert floor {floor*1e3:.1f} ms, sum of parts {sum(t.values())*1e3:.1f} ms")
        for k, v in t.items():
            x = f"{v / fl[k]:.2f}x its floor ({fl[k]*1e3:.1f})" if fl[k] else ""
            print(f"   {k:>8}: {v*1e3:6.1f} ms  {x}")


if __name__ == "__main__":
    main()
