"""Compute microbenchmarks.

1. Dense square matmul in fp32 / fp16 / bf16 (is MLX using the M5 matmul units?).
   Batched as a *dependent* chain: independent matmuls in one eval get dispatched
   concurrently by MLX and contend (~10 vs ~15.5 TFLOPS measured), which is a
   scheduling artifact, not the hardware peak. Also records fp32 accuracy vs fp64
   (MLX "fp32" matmul on M5 measured ~1e-3 rel err, i.e. reduced-precision path).
2. 4-bit quantized_matmul on the model's real projection shapes, sweeping M (tokens):
   M=1 reads as bandwidth (decode), large M as FLOPS (prefill); the crossover is
   where real ops go from memory- to compute-bound. Weights rotate through a pool
   larger than any cache so every launch reads from DRAM.
3. MoE expert block (mlx-lm's SwitchGLU -> gather_qmm), real expert shapes, 8 of 128
   experts per token with random routing, chained layer->layer like the model.
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import SwitchGLU

from .common import (BITS, EXPERT_PARAMS, GROUP, HIDDEN, KV_DIM, MOE_INTER, N_EXPERTS, Q_DIM, TOPK, VOCAB,
                     clamp, fmt_bytes, save, scale, timeit)

M_SWEEP = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
POOL_BYTES = 768 << 20
EST_BW, EST_FLOPS = 120e9, 8e12  # only used to size batches


def dense():
    print("== dense matmul ==")
    out = []
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        for n in (2048, 4096, 8192):
            a = (mx.random.normal((n, n)) * (n ** -0.5)).astype(dt)
            mx.eval(a)
            R = max(2, (8192 // n) ** 3 // 4)

            def fn():
                b = a
                for _ in range(R):
                    b = b @ a
                return b

            s = scale(timeit(fn, warmup=2, iters=8), R)
            tf = 2 * n**3 / s["median"] / 1e12
            out.append({"dtype": str(dt), "n": n, "sec": s, "TFLOPS": tf})
            print(f"{str(dt):>14} n={n:5d}: {tf:6.2f} TFLOPS")
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((2048, 2048)), rng.standard_normal((2048, 2048))
    ref = A @ B
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        o = np.array((mx.array(A).astype(dt) @ mx.array(B).astype(dt)).astype(mx.float32)).astype(np.float64)
        err = float(np.linalg.norm(o - ref) / np.linalg.norm(ref))
        out.append({"dtype": str(dt), "accuracy_rel_err_vs_fp64": err})
        print(f"{str(dt):>14} rel err vs fp64: {err:.1e}")
    return out


def qmm_shape(name, N, K):
    w0 = (mx.random.normal((N, K)) * 0.02).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w0, group_size=GROUP, bits=BITS)
    mx.eval(wq, sc, bi)
    wbytes = wq.nbytes + sc.nbytes + bi.nbytes
    copies = clamp(math.ceil(POOL_BYTES / wbytes), 3, 256)
    pool = [(wq, sc, bi)]
    for _ in range(copies - 1):  # distinct buffers so launches can't hit in cache
        pool.append(tuple(t + 0 for t in (wq, sc, bi)))
    mx.eval(pool)
    del w0
    qmm = lambda x, w: mx.quantized_matmul(x, *w, transpose=True, group_size=GROUP, bits=BITS)
    rows = []
    print(f"\n-- qmm {name}: N={N} K={K} weight={fmt_bytes(wbytes)} pool={copies} --")
    print(f"{'M':>5} {'us/call':>9} {'GB/s(w)':>8} {'TFLOPS':>7}")
    for M in M_SWEEP:
        x = (mx.random.normal((M, K)) * 0.1).astype(mx.bfloat16)
        mx.eval(x)
        flops = 2 * M * N * K
        R = clamp(math.ceil(3e-3 / max(wbytes / EST_BW, flops / EST_FLOPS)), 1, 256)
        st = {"i": 0}

        def fn():
            outs = []
            for _ in range(R):
                outs.append(qmm(x, pool[st["i"] % copies]))
                st["i"] += 1
            return outs

        s = scale(timeit(fn, warmup=2, iters=8), R)
        row = {"M": M, "R": R, "sec": s, "GBps_weights": wbytes / s["median"] / 1e9,
               "TFLOPS": flops / s["median"] / 1e12}
        if M == 1 and N >= K:  # dependent chain: realistic decode, no overlap between launches
            st["i"] = 0

            def fn_dep():
                y = x
                for _ in range(R):
                    y = qmm(y, pool[st["i"] % copies])[:, :K]
                    st["i"] += 1
                return y

            sd = scale(timeit(fn_dep, warmup=2, iters=8), R)
            row["dep"] = {"sec": sd, "GBps_weights": wbytes / sd["median"] / 1e9}
        rows.append(row)
        dep = f"   dependent: {row['dep']['sec']['median']*1e6:.1f}us {row['dep']['GBps_weights']:.1f}GB/s" if "dep" in row else ""
        print(f"{M:5d} {s['median']*1e6:9.1f} {row['GBps_weights']:8.1f} {row['TFLOPS']:7.2f}{dep}")
    return {"name": name, "N": N, "K": K, "weight_bytes": wbytes, "pool": copies, "sweep": rows}


def moe():
    print("\n== MoE block: SwitchGLU (gather_qmm), 8 of 128 experts, random routing ==")
    L = 4
    layers = []
    for _ in range(L):
        sg = SwitchGLU(HIDDEN, MOE_INTER, N_EXPERTS)
        sg.set_dtype(mx.bfloat16)
        nn.quantize(sg, group_size=GROUP, bits=BITS)
        mx.eval(sg.parameters())
        layers.append(sg)
    ebytes = EXPERT_PARAMS * (0.5 + 4 / GROUP)
    print(f"{L} layers x {fmt_bytes(ebytes * N_EXPERTS)} ; expert = {fmt_bytes(ebytes)}")
    print(f"{'M':>5} {'uniq_exp':>8} {'us/layer':>9} {'GB/s(uniq w)':>12} {'TFLOPS':>7}")
    rows = []
    for M in M_SWEEP:
        routes, scores = [], []
        for _ in range(L):
            scores.append(mx.softmax(mx.random.normal((1, M, TOPK)), axis=-1).astype(mx.bfloat16))
            r = mx.random.uniform(shape=(1, M, N_EXPERTS))
            routes.append(mx.argpartition(-r, kth=TOPK - 1, axis=-1)[..., :TOPK].astype(mx.uint32))
        mx.eval(routes, scores)
        uniq = float(np.mean([len(np.unique(np.array(r))) for r in routes]))
        bytes_ = uniq * ebytes
        flops = 2 * M * TOPK * EXPERT_PARAMS
        x0 = (mx.random.normal((1, M, HIDDEN)) * 0.1).astype(mx.bfloat16)
        mx.eval(x0)
        R = clamp(math.ceil(5e-3 / max(bytes_ / EST_BW, flops / EST_FLOPS)), L, 256)

        def fn():
            x = x0
            for i in range(R):
                # same combine as mlx_lm qwen3_moe: weighted sum over the 8 expert outputs
                y = layers[i % L](x, routes[i % L])
                x = (y * scores[i % L][..., None]).sum(axis=-2).astype(y.dtype)
            return x

        s = scale(timeit(fn, warmup=2, iters=8), R)
        row = {"M": M, "R": R, "unique_experts": uniq, "bytes": bytes_, "sec": s,
               "GBps": bytes_ / s["median"] / 1e9, "TFLOPS": flops / s["median"] / 1e12}
        rows.append(row)
        print(f"{M:5d} {uniq:8.1f} {s['median']*1e6:9.1f} {row['GBps']:12.1f} {row['TFLOPS']:7.2f}")
    return {"layers": L, "expert_bytes": ebytes, "sweep": rows}


def main():
    import sys
    only = sys.argv[1:]  # optional: subset of dense qmm moe
    d = dense() if not only or "dense" in only else None
    q = [qmm_shape(*a) for a in (("q_proj", Q_DIM, HIDDEN), ("o_proj", HIDDEN, Q_DIM),
                                  ("kv_proj", KV_DIM, HIDDEN), ("lm_head", VOCAB, HIDDEN))] \
        if not only or "qmm" in only else None
    m = moe() if not only or "moe" in only else None
    save("compute" + ("_" + "_".join(only) if only else ""), {"dense": d, "qmm": q, "moe": m})


if __name__ == "__main__":
    main()
