"""Megakernel thesis test: stream one decode token's weights through a single persistent kernel.

1. Op checks vs MLX on real Inkling weights: bf16 GEMV (fused attention projections),
   fp32 router GEMV, NVFP4 MoE up (SwiGLU) and down (weighted combine).
2. Skeleton token: 48 layer visits x [attention-projection GEMV, o_proj GEMV, router GEMV,
   MoE up, MoE down] + LM head, chained through scratch buffers, one dispatch, grid barrier
   between ops. Real weights, fixed routing (8 experts per visit). GB/s vs the 128 GB/s
   machine rate, for several grid shapes.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_stream_probe
"""

import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.inkling import prefill as F
from kernels.megakernel.mk import Program, Ptrs, f2u, megakernel

from .inkling_prefill_profile import MODEL


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return ((a - b).abs().max() / (b.abs().max() + 1e-9)).item()


def main():
    mx.set_wired_limit(24 << 30)
    model, _ = load(str(MODEL))
    F.patch(model)
    lm = model.model.language_model
    L = lm.layers
    P = Ptrs()
    D = 2304
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal(D).astype(np.float32)).astype(mx.bfloat16).astype(mx.float32)
    y = mx.zeros((16384,), mx.float32)
    y2 = mx.zeros((D,), mx.float32)
    rl = mx.zeros((128,), mx.float32)
    act = mx.zeros((8 * 1152,), mx.float32)
    lmo = mx.zeros((201024,), mx.float32)
    idx = mx.array(rng.choice(128, 8, replace=False).astype(np.uint32))
    wts = mx.array(rng.random(8).astype(np.float32))

    # ---- 1. op checks (layer 0)
    l0 = L[0]
    W = l0._ink.W
    ex = l0.mlp.experts
    gu, dn = ex.gate_up_proj, ex.down_proj
    prog = Program()
    prog.add("gemv_bf16", W.shape[0], D, [P(W), P(x), P(y)])
    prog.add("gemv_f32", 128, D, [P(l0.mlp.gate.weight), P(x), P(rl)])
    prog.add("moe_up_nvfp4", 2304, D, [P(gu.weight), P(gu.scales), P(gu.global_scale), P(idx), P(x), P(act)],
             [f2u(ex.act_fn.gate_softcap), f2u(ex.act_fn.up_softcap), 8])
    prog.add("moe_down_nvfp4", D, 1152, [P(dn.weight), P(dn.scales), P(dn.global_scale), P(idx), P(act), P(y2)],
             [0, 0, 8, P(wts)])
    table = P.table()
    sync = megakernel(prog.array(), table)
    mx.eval(sync, y, rl, act, y2)
    xb = x.astype(mx.bfloat16)
    ref_y = (xb.astype(mx.float32) @ W.astype(mx.float32).T)
    ref_rl = x @ l0.mlp.gate.weight.T
    g = gu(mx.broadcast_to(xb, (8, 1, D)), idx)[:, 0]        # (8, 2304)
    ref_act = ex.act_fn(g[..., 0::2], g[..., 1::2])
    ref_dn = dn(ref_act[:, None, :], idx)[:, 0].astype(mx.float32)   # (8, D)
    ref_y2 = (ref_dn * wts[:, None]).sum(0)
    print("err word", sync[1].item())
    print(f"gemv_bf16 rel err {rel(y[:W.shape[0]], ref_y):.2e} | gemv_f32 {rel(rl, ref_rl):.2e} | "
          f"moe_up {rel(act.reshape(8, 1152), ref_act):.2e} | moe_down {rel(y2, ref_y2):.2e}", flush=True)

    # ---- 2. skeleton token
    visits = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    prog = Program()
    nbytes = 0
    h = x
    for v, li in enumerate(visits):
        layer = L[li]
        Wa = layer._ink.W
        o = layer.self_attn.o_proj.weight
        exl = L[li if li < 20 else li - 4].mlp.experts      # mxfp8 layers: stand in with NVFP4 bytes
        g1, d1 = exl.gate_up_proj, exl.down_proj
        prog.add("gemv_bf16", Wa.shape[0], D, [P(Wa), P(h), P(y)])
        prog.add("gemv_bf16", D, 3072, [P(o), P(y), P(y2)])
        prog.add("gemv_f32", 128, D, [P(layer.mlp.gate.weight), P(y2), P(rl)])
        prog.add("moe_up_nvfp4", 2304, D, [P(g1.weight), P(g1.scales), P(g1.global_scale), P(idx), P(y2), P(act)],
                 [f2u(4.0), f2u(25.0), 8])
        prog.add("moe_down_nvfp4", D, 1152, [P(d1.weight), P(d1.scales), P(d1.global_scale), P(idx), P(act), P(h)],
                 [0, 0, 8, P(wts)])
        nbytes += Wa.nbytes + o.nbytes + layer.mlp.gate.weight.nbytes + 8 * (g1.weight[0].nbytes + g1.scales[0].nbytes
                                                                              + d1.weight[0].nbytes + d1.scales[0].nbytes)
    head = model.lm_head.weight if hasattr(model, "lm_head") else model.model.lm_head.weight
    prog.add("gemv_bf16", head.shape[0], D, [P(head), P(h), P(lmo)])
    nbytes += head.nbytes
    pa = prog.array()
    table = P.table()
    n_ops = len(prog.ins)
    print(f"skeleton: {n_ops} ops, {nbytes / 1e9:.2f} GB of weights, floor at 128 GB/s = {nbytes / 128e9 * 1e3:.1f} ms",
          flush=True)
    for G, TPG in ((10, 1024), (10, 512), (20, 512), (20, 256), (40, 256)):   # <= 1024 threads per core
        ts = []
        for _ in range(6):
            mx.synchronize()
            t = time.perf_counter()
            s = megakernel(pa, table, G, TPG)
            mx.eval(s)
            ts.append(time.perf_counter() - t)
        t = sorted(ts)[2]
        print(f"G={G:3d} TPG={TPG:4d}: {t * 1e3:6.2f} ms  {nbytes / t / 1e9:6.1f} GB/s  err={s[1].item()}", flush=True)


if __name__ == "__main__":
    main()
