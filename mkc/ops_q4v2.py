"""q4 row-streaming ops v2, one generator for every GEMV-shaped op (gemv, glu, lm head, MoE gate/up, MoE down).

vs ops_q4: the activation vector is hoisted into registers once per worker (lossless packed bf16), the next row group's weights
are prefetched while the current one computes, scale+bias travel as one uint32 (sb = bf16 sc | bf16 bi << 16), and only `act`
simdgroups per threadgroup work (fewer concurrent streams read DRAM more efficiently). Same k order and fp32 accumulation
as v1, so results are bit-identical at equal gs.

An op is a set of weight streams (w, sb) read at the same rows, an item -> weight-row map, and an epilogue run by lane `sub == 0`
of each row's group with the reduced accumulators acc[stream].
"""

from .core import OpDef
from .ops_q4 import DEVICE

from .passes import DEVICE_SEP

DEVICE2 = DEVICE + DEVICE_SEP + """
// x held as packed bf16 (8 per uint4): unpack on the fly. Accumulation order identical to dotq.
inline float dotq_p(uint4 q, thread const uint4* xp) {
    float a = 0.0f;
    for (int wi = 0; wi < 4; wi++) {
        const uint w = q[wi];
        const uint4 xw = xp[wi];
        for (int j = 0; j < 4; j++) {
            const uint xx = xw[j];
            a += float((w >> (8 * j)) & 0xFu) * bf_lo(xx);
            a += float((w >> (8 * j + 4)) & 0xFu) * bf_hi(xx);
        }
    }
    return a;
}
"""


def pack_sb(sc, bi):
    """sc, bi: mx bf16 [..., K/64] -> uint32 [..., K/64] (sc low half, bi high half)."""
    import mlx.core as mx
    return sc.view(mx.uint16).astype(mx.uint32) | (bi.view(mx.uint16).astype(mx.uint32) << 16)


def rowstream(name, K, nstream, nitems, rowmap, epilogue, bufs, scalars=(), gs=32, depth=1, rps=1, act=16,
              norm=False, xdyn=None, pre="", post="", device=DEVICE2):
    """nitems / rowmap(it) -> code assigning `size_t wrow` / epilogue see module doc. Weight buffers are named w0, s0, w1, s1, ...
    (callers rename through `bufs`, a list of (name, dtype, mode) for everything including those). x is the buffer `x`
    (hoisted) unless xdyn = expression of `it` giving a `const device bfloat16_t*` (reloaded per item)."""
    S = K // (32 * gs)
    assert S >= 1 and S * 32 * gs == K, (K, gs)
    D = depth
    xsrc = "x"
    xsetup = f"""
        float sx[S];
        uint4 xq[S][4];
        for (uint s = 0; s < S; s++) {{
            const uint kk = (sub + s * GS) * 32;
            float t[32];
            load32(XP, kk, t);
            {"for (int i = 0; i < 32; i++) t[i] = rbf(float(nw[kk + i]) * rbf(t[i] * rn));" if norm else ""}
            float a = 0.0f;
            for (int i = 0; i < 32; i++) a += t[i];
            sx[s] = a;
            for (int i = 0; i < 16; i++) xq[s][i / 4][i % 4] = ((as_type<uint>(t[2*i]) >> 16) | (as_type<uint>(t[2*i+1]) & 0xffff0000u));
        }}"""
    ws = [f"w{i}" for i in range(nstream)]
    sbn = [f"s{i}" for i in range(nstream)]

    def load(slot, grp):
        lines = []
        for st in range(nstream):
            lines.append(f"""for (uint s = 0; s < S; s++) {{
                    const uint kk = (sub + s * GS) * 32;
                    q[{slot}][{st}][r][s] = *(const device uint4*)({ws[st]} + wrow * KW + kk / 8);
                    sbv[{slot}][{st}][r][s] = {sbn[st]}[wrow * KG + kk / 64];
                }}""")
        return (f"{{ const uint g0 = ({grp}) * RPS; for (uint r = 0; r < RPS; r++) {{ const uint it = g0 + r; if (it < NITEMS) {{ size_t wrow; "
                f"{rowmap} " + " ".join(lines) + " } } }")
    pro = "".join(load(d, f"worker + {d} * nwork") for d in range(D + 1))
    steady = load(0, "grp") if D == 0 else ""
    tail = "" if D == 0 else (f"for (uint d = 0; d < {D}; d++) for (uint st = 0; st < NST; st++) for (uint r = 0; r < RPS; r++) for (uint s = 0; s < S; s++) "
                              "{ q[d][st][r][s] = q[d + 1][st][r][s]; sbv[d][st][r][s] = sbv[d + 1][st][r][s]; } " + load(D, f"grp + {D + 1} * nwork"))
    red = "".join(f"acc[st] += simd_shuffle_xor(acc[st], ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    if xdyn:
        xloop = xsetup.replace("XP", "(" + xdyn.replace("it", "min(it, NITEMS - 1)") + ")")   # per-item x: sx / xq are loop-local
        xhoist = ""
    else:
        xhoist = xsetup.replace("XP", "x")
        xloop = ""
    hf = f"const uint worker_sg = tg * {act} + sgi, nsgx = G * {act}; if (sgi < {act}) {{" if act < 32 else "const uint worker_sg = gsg, nsgx = nsg; {"
    body = f"""
        constexpr uint K = {K}, GS = {gs}, S = {S}, RPS = {rps}, NST = {nstream}, KW = K / 8, KG = K / 64, WPS = 32 / GS;
        const uint NITEMS = {nitems};
        {hf}
        const uint sub = lane % GS, worker = worker_sg * WPS + lane / GS, nwork = nsgx * WPS;
        {'const float rn = rms_rn(x, K, eps, lane);' if norm else ''}
        {pre}
        {xhoist}
        uint4 q[{D + 1}][NST][RPS][S]; uint sbv[{D + 1}][NST][RPS][S];
        {pro}
        for (uint grp = worker; grp * RPS < NITEMS; grp += nwork) {{
            {steady}
            for (uint r = 0; r < RPS; r++) {{
                const uint it = grp * RPS + r;
                {xloop}
                float acc[NST];
                for (uint st = 0; st < NST; st++) {{
                    acc[st] = 0.0f;
                    for (uint s = 0; s < S; s++) acc[st] += bf_lo(sbv[0][st][r][s]) * dotq_p(q[0][st][r][s], xq[s]) + bf_hi(sbv[0][st][r][s]) * sx[s];
                    {red}
                }}
                if (it < NITEMS) {{
                    {epilogue}
                }}
            }}
            {tail}
        }}
        {post}
        }}"""
    return OpDef(name, bufs, list(scalars), body, device)


def _wbufs(n):
    out = []
    for i in range(n):
        out += [(f"w{i}", "u32", "r"), (f"s{i}", "u32", "r")]
    return out


def tag(gs, depth, rps, act):
    return f"g{gs}d{depth}p{rps}a{act}"


def gemv(K, norm=False, residual=False, gs=32, depth=1, rps=1, act=16):
    """y[r] = W[r] . x (bf16 out); norm: x raw, normalized with nw; residual: y = bf16(y + bf16(dot)) in place."""
    bufs = _wbufs(1) + [("x", "bf16", "r")] + ([("nw", "bf16", "r")] if norm else []) + [("y", "bf16", "rw" if residual else "w")]
    sc = [("n", "u")] + ([("eps", "f")] if norm else [])
    epi = f"if (sub == 0) y[it] = bfloat16_t({'float(y[it]) + rbf(acc[0])' if residual else 'acc[0]'});"
    return rowstream(f"gv2_k{K}{'n' if norm else ''}{'r' if residual else ''}_{tag(gs, depth, rps, act)}", K, 1, "n", "wrow = it;", epi, bufs, sc,
                     gs, depth, rps, act, norm)


def glu(K, norm=True, gs=32, depth=1, rps=1, act=16):
    """y[r] = swiglu(gate_r . x, up_r . x); weights streams 0 (gate), 1 (up)."""
    bufs = _wbufs(2) + [("x", "bf16", "r")] + ([("nw", "bf16", "r")] if norm else []) + [("y", "bf16", "w")]
    sc = [("n", "u")] + ([("eps", "f")] if norm else [])
    epi = "if (sub == 0) y[it] = bfloat16_t(swiglu_bf(rbf(acc[0]), rbf(acc[1])));"
    return rowstream(f"glu2_k{K}{'n' if norm else ''}_{tag(gs, depth, rps, act)}", K, 2, "n", "wrow = it;", epi, bufs, sc, gs, depth, rps, act, norm)


def lmhead(K, gs=32, depth=1, rps=1, act=16):
    """per worker best (bf16 logit, lowest index) over its rows -> part[2 * worker]. Workers = act * G * 32 / gs."""
    bufs = _wbufs(1) + [("x", "bf16", "r"), ("nw", "bf16", "r"), ("part", "f32", "w")]
    epi = "{ const float v = rbf(acc[0]); if (sub == 0 && v > best) { best = v; best_i = it; } }"
    pre = "float best = -INFINITY; uint best_i = 0xffffffffu;"
    post = "if (sub == 0) { part[2 * worker] = best; part[2 * worker + 1] = as_type<float>(best_i); }"
    return rowstream(f"lm2_k{K}_{tag(gs, depth, rps, act)}", K, 1, "n", "wrow = it;", epi, bufs, [("n", "u"), ("eps", "f")], gs, depth, rps, act, True,
                     pre=pre, post=post)


def n_workers(G, gs, act):
    return G * act * (32 // gs)


def moe_gu(K, N, topk=8, gs=32, depth=1, rps=1, act=16):
    """act[j, r] = swiglu(gate_e[r] . x, up_e[r] . x) for e = idx[j]."""
    bufs = _wbufs(2) + [("x", "bf16", "r"), ("idx", "u32", "r"), ("act", "bf16", "w")]
    rm = f"wrow = size_t(idx[it / {N}]) * {N} + it % {N};"
    epi = f"if (sub == 0) act[it] = bfloat16_t(swiglu_bf(rbf(acc[0]), rbf(acc[1])));"
    return rowstream(f"moegu2_k{K}_{tag(gs, depth, rps, act)}", K, 2, f"{topk * N}", rm, epi, bufs, [], gs, depth, rps, act)


def moe_down(K, N, topk=8, gs=32, depth=1, rps=1, act=16):
    """ys[j, r] = bf16(down_e[r] . act[j]); the activation vector changes with j, so it is reloaded per item."""
    bufs = _wbufs(1) + [("act", "bf16", "r"), ("idx", "u32", "r"), ("ys", "bf16", "w")]
    rm = f"wrow = size_t(idx[it / {N}]) * {N} + it % {N};"
    epi = "if (sub == 0) ys[it] = bfloat16_t(acc[0]);"
    return rowstream(f"moedn2_k{K}_{tag(gs, depth, rps, act)}", K, 1, f"{topk * N}", rm, epi, bufs, [], gs, depth, rps, act,
                     xdyn=f"act + (it / {N}) * {K}")
