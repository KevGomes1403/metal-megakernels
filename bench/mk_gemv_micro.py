"""Microbenchmark: dense bf16 GEMV variants inside the megakernel, on real Inkling weights.

A program = 48 chained GEMVs (grid barrier after each) of one weight shape over L input rows:
  oproj  o_proj   2304 x 3072  (per visit)
  qkv    attention projections 8600 x 2304
  head   LM head  201024 x 2304 (fused per-row argmax partials, as mk_lmhead), 4 chained
Variants (all numerically identical to mk_gemv: each lane accumulates its k-slice in order, then simd_sum):
  RPS rows per simdgroup step, SG simdgroups per threadgroup used (of TPG / 32), U k-steps whose loads are
  issued before the FMAs. All variants are cases of one kernel (one compile); the program picks one.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_gemv_micro [--L 4] [--shapes oproj,qkv,head]
"""

import argparse
import itertools
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.megakernel import model as M
from kernels.megakernel.mk import Program, Ptrs, megakernel

from .inkling_prefill_profile import MODEL

SRC = r"""
// the megakernel's GEMV before specialization (runtime dtype flags / row groups), for comparison
// ---- bf16 GEMV over NX input vectors: y_l[r] = W[r, :k] . x_l, x_l = x + (r / xg) * xs + l * xsl,
//      y_l = y + l * ysl (elements); y f32 (rounded to bf16) or bf16. Each weight row is read once.
template <int RPS, int NX>
inline void mk_gemv(const device uint* W, const device void* xv, device void* yv, uint n, uint k, bool xbf, bool ybf,
                    uint xg, uint xs, uint xsl, uint ysl, uint gsg, uint nsg, uint lane) {
    const uint kw = k / 2, eb = xbf ? 2 : 4;
    for (uint r0 = gsg * RPS; r0 < n; r0 += nsg * RPS) {
        const uint xo = (r0 / xg) * xs;
        float acc[RPS][NX];
        for (int r = 0; r < RPS; r++) for (int l = 0; l < NX; l++) acc[r][l] = 0.0f;
        for (uint kk = lane * 8; kk < k; kk += 256) {
            uint4 w[RPS];
            for (int r = 0; r < RPS; r++) w[r] = r0 + r < n ? *(const device uint4*)(W + size_t(r0 + r) * kw + kk / 2) : uint4(0);
            for (int l = 0; l < NX; l++) {
                float x8[8];
                load8((const device char*)xv + size_t(xo + l * xsl) * eb, xbf, kk, x8);
                for (int r = 0; r < RPS; r++) acc[r][l] += dot8bf(w[r], x8);
            }
        }
        for (int r = 0; r < RPS; r++)
            for (int l = 0; l < NX; l++) {
                const float sm = simd_sum(acc[r][l]);
                if (lane == 0 && r0 + r < n) {
                    if (ybf) ((device bfloat16_t*)yv)[l * ysl + r0 + r] = bfloat16_t(sm);
                    else ((device float*)yv)[l * ysl + r0 + r] = rbf(sm);
                }
            }
    }
}

template <int RPS, int NX, int U, bool HEAD>
inline void gv(const device uint* W, const device bfloat16_t* x, device bfloat16_t* y, device float2* part,
               uint n, uint k, uint gsg, uint nsg, uint lane) {
    const uint kw = k / 2;
    float best[NX];
    uint best_i[NX];
    for (int l = 0; l < NX; l++) { best[l] = -INFINITY; best_i[l] = 0xffffffffu; }
    for (uint r0 = gsg * RPS; r0 < n; r0 += nsg * RPS) {
        float acc[RPS][NX];
        for (int r = 0; r < RPS; r++) for (int l = 0; l < NX; l++) acc[r][l] = 0.0f;
        uint kk = lane * 8;
        for (; kk + (U - 1) * 256 < k; kk += U * 256) {
            uint4 w[U][RPS];
            for (int u = 0; u < U; u++)
                for (int r = 0; r < RPS; r++)
                    w[u][r] = r0 + r < n ? *(const device uint4*)(W + size_t(r0 + r) * kw + (kk + u * 256) / 2) : uint4(0);
            for (int u = 0; u < U; u++)
                for (int l = 0; l < NX; l++) {
                    float x8[8];
                    load8(x + l * k, true, kk + u * 256, x8);
                    for (int r = 0; r < RPS; r++) acc[r][l] += dot8bf(w[u][r], x8);
                }
        }
        for (; kk < k; kk += 256) {
            uint4 w[RPS];
            for (int r = 0; r < RPS; r++) w[r] = r0 + r < n ? *(const device uint4*)(W + size_t(r0 + r) * kw + kk / 2) : uint4(0);
            for (int l = 0; l < NX; l++) {
                float x8[8];
                load8(x + l * k, true, kk, x8);
                for (int r = 0; r < RPS; r++) acc[r][l] += dot8bf(w[r], x8);
            }
        }
        for (int r = 0; r < RPS; r++)
            for (int l = 0; l < NX; l++) {
                const float sm = simd_sum(acc[r][l]);
                if (HEAD) {
                    const float s = rbf(sm);
                    if (r0 + r < n && s > best[l]) { best[l] = s; best_i[l] = r0 + r; }
                } else if (lane == 0 && r0 + r < n) y[l * n + r0 + r] = bfloat16_t(sm);
            }
    }
    if (HEAD && lane == 0)
        for (int l = 0; l < NX; l++) part[l * nsg + gsg] = float2(best[l], as_type<float>(best_i[l]));
}
"""


def variants():
    out = []
    for rps, sg, u in itertools.product((1, 2, 4, 8), (16, 32), (1, 2, 3)):
        if rps * u > 16:
            continue
        out.append((rps, sg, u))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--shapes", default="oproj,qkv,head")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--variants", default="", help="semicolon list rps,sg,u (default: grid)")
    ap.add_argument("--ballast", type=float, default=0, help="GB of extra resident MLX arrays (memory-footprint effect)")
    a = ap.parse_args()
    mx.set_wired_limit(24 << 30)
    ballast = [mx.ones((256 << 20,), mx.uint32) for _ in range(int(a.ballast))]
    mx.eval(ballast)
    model, _ = load(str(MODEL))
    from kernels.inkling import prefill as F
    F.patch(model)
    lm = model.model.language_model
    L = a.L
    vs = [tuple(int(t) for t in v.split(",")) for v in a.variants.split(";")] if a.variants else variants()
    P, ops = Ptrs(), M.Ops()
    ops.add("src", SRC, "")
    x = (mx.random.normal((L, 3072)) * 0.5).astype(mx.bfloat16)
    y = mx.zeros((L, 201024), mx.bfloat16)
    part = mx.zeros((L * 320,), mx.float32).reshape(-1, 2)
    part = mx.zeros((L * 320 * 2,), mx.float32)
    for rps, sg, u in vs:
        for head in (0, 1):
            call = (f"if (sgi < {sg}) gv<{rps}, {L}, {u}, {'true' if head else 'false'}>("
                    + ", ".join([M._pp("const uint", 0), M._pp("const bfloat16_t", 1), M._pp("bfloat16_t", 2), M._pp("float2", 3)])
                    + f", n, k, tg * {sg} + sgi, G * {sg}, lane);")
            ops.add((rps, sg, u, head), None, call)
    # the model's own ops: big mk_gemv (runtime NX switch, as MKModel._gemv) and mk_lmhead
    args = ("((const device uint*)(ptrs[p[0]])), (const device void*)(ptrs[p[1]]), (device void*)(ptrs[p[2]]), n, k, true, true, "
            "1u << 30, 0u, k, n")
    ops.add("real", None, "if (sgi < TPG / 64) { " + M._nx_switch("mk_gemv<4, NX>(" + args + ", tg * (TPG / 64) + sgi, G * (TPG / 64), lane)",
                                                              L).replace("NXV", str(L)) + " }")
    # exactly MKModel._gemv's case (small path + big path, runtime flags)
    margs = ("((const device uint*)(ptrs[p[0]])) + size_t(p[3]) * (k / 2), "
             "(const device void*)(ptrs[p[1]] + p[4] * (p[7] ? 2 : 4)), "
             "(device void*)(ptrs[p[2]] + p[5] * (p[6] ? 2 : 4)), n, k, p[7] != 0, p[6] != 0, p[8], p[9], p[10], p[11]")
    small = M._nx_switch("mk_gemv<1, NX>(" + margs + ", gsg, nsg, lane)", L).replace("NXV", "p[12]")
    big = M._nx_switch("mk_gemv<4, NX>(" + margs + ", tg * (TPG / 64) + sgi, G * (TPG / 64), lane)", L).replace("NXV", "p[12]")
    ops.add("modelcase", None, f"if (n <= 256) {{ {small} }} else if (sgi < TPG / 64) {{ {big} }}")
    ops.add("modelbig", None, f"if (sgi < TPG / 64) {{ {big} }}")
    ops.add("realhead", None, M._nx_switch("mk_lmhead<NX>(" + M._pp("const uint", 0) + ", " + M._pp("const bfloat16_t", 1)
                                           + ", (device float*)(ptrs[p[2]]), " + M._pp("float2", 3) + ", n, n, k, false, gsg, nsg, lane)",
                                           L).replace("NXV", str(L)))
    ext = ops.ext(f"gemv_micro_{L}_{len(ops.ids)}")
    Ws = {"oproj": [lm.layers[i].self_attn.o_proj.weight for i in range(24)] * 2,
          "qkv": [lm.layers[i]._ink.W for i in range(24)] * 2,
          "head": [model.lm_head.weight] * 4}
    pidx = {k: [P(w) for w in v] for k, v in Ws.items()}
    px, py, ppart = P(x), P(y), P(part)
    table = P.table()

    def run(shape, key, iters):
        prog = Program()
        for wi, w in zip(pidx[shape], Ws[shape]):
            if key in ("modelcase", "modelbig"):   # [W, x, y, w_row_off, x_off, y_off, ybf, xbf, xg, xs, xsl, ysl, L]
                prog.raw(ops.ids[key], w.shape[0], w.shape[1], [wi, px, py, 0, 0, 0, 1, 1, 1 << 30, 0, w.shape[1], w.shape[0], L])
            else:
                prog.raw(ops.ids[key], w.shape[0], w.shape[1], [wi, px, py, ppart])
        prog.raw(15, 0, 0, [iters, 0])
        arr = prog.array()
        best = 1e9
        for _ in range(3):
            mx.synchronize()
            t0 = time.perf_counter()
            out = megakernel(arr, table, M.G, M.TPG, ext=ext, tgmem=M.TGMEM)
            mx.eval(out)
            best = min(best, time.perf_counter() - t0)
            assert out[1].item() == 0
        return best / iters

    run("oproj", (vs[0][0], vs[0][1], vs[0][2], 0), 1)   # compile
    for shape in a.shapes.split(","):
        nbytes = sum(w.nbytes for w in Ws[shape])
        res = []
        for rps, sg, u in vs:
            t = run(shape, (rps, sg, u, int(shape == "head")), a.iters)
            res.append((t, rps, sg, u))
        t = run(shape, "realhead" if shape == "head" else "real", a.iters)
        res.append((t, "model", "op", 0))
        if shape != "head":
            for key in ("modelcase", "modelbig"):
                res.append((run(shape, key, a.iters), key, "-", 0))
        res.sort()
        print(f"{shape} (L={L}, {len(Ws[shape])} x {Ws[shape][0].shape}, floor at 127.5 GB/s "
              f"{nbytes / 127.5e9 * 1e3 / len(Ws[shape]) * 1e3:.0f} us each):", flush=True)
        for t, rps, sg, u in res:
            print(f"  RPS={rps} SG={sg!s:>2} U={u}: {t * 1e6 / len(Ws[shape]):7.1f} us each, {nbytes / t / 1e9:6.1f} GB/s", flush=True)


if __name__ == "__main__":
    main()
