"""Affine 4-bit (MLX group 64, bf16 scale + bias) ops, batch 1: GEMV variants, embedding, LM head + argmax.

Weights: w uint32 [N, K / 8] (nibble j of a word = value j), sc / bi bf16 [N, K / 64].
Dequantized value = sc * q + bi. A lane owns 32 consecutive values (one uint4 of weights), so a
simdgroup covers 1024 k per step; two lanes share a quantization group.
Rounding follows the MLX reference: fp32 accumulation, bf16 outputs, fused rmsnorm output
bf16(w * bf16(x * rsqrt(mean(x^2) + eps))), SwiGLU in fp32 from bf16 gate / up.
"""

from .core import OpDef

ACT = 32   # simdgroups per threadgroup that issue work in the v1 ops (module default; fewer concurrent streams can read DRAM more efficiently)

DEVICE = """
inline void load32(const device bfloat16_t* x, uint kk, thread float* xv) {
    for (int i = 0; i < 4; i++) {
        const uint4 w = *(const device uint4*)(x + kk + 8 * i);
        xv[8 * i] = bf_lo(w.x); xv[8 * i + 1] = bf_hi(w.x); xv[8 * i + 2] = bf_lo(w.y); xv[8 * i + 3] = bf_hi(w.y);
        xv[8 * i + 4] = bf_lo(w.z); xv[8 * i + 5] = bf_hi(w.z); xv[8 * i + 6] = bf_lo(w.w); xv[8 * i + 7] = bf_hi(w.w);
    }
}
inline float dotq(uint4 q, thread const float* xv) {
    float a = 0.0f;
    for (int wi = 0; wi < 4; wi++) {
        const uint w = q[wi];
        for (int j = 0; j < 8; j++) a += float((w >> (4 * j)) & 0xFu) * xv[8 * wi + j];
    }
    return a;
}
// MLX's compiled silu(g) * u on bf16 inputs rounds after every elementwise step (exp, 1 + e, 1 / d, 1 - t, g * s, * u);
// this chain matches it bit for bit (mlx_lm.models.activations.swiglu)
inline float swiglu_bf(float g, float u) {
    const float e = rbf(metal::precise::exp(metal::abs(g)));
    const float t = rbf(1.0f / rbf(1.0f + e));
    const float s = g < 0.0f ? t : rbf(1.0f - t);
    return rbf(rbf(g * s) * u);
}
// MLX bf16 sigmoid (every step rounded to bf16) and silu = x * sigmoid(x) as a compiled bf16 graph computes them
inline float sigmoid_bf(float x) {
    const float e = rbf(metal::precise::exp(metal::abs(x)));
    const float t = rbf(1.0f / rbf(1.0f + e));
    return x < 0.0f ? t : rbf(1.0f - t);
}
inline float silu_bf(float x) { return rbf(x * sigmoid_bf(x)); }
// fp32 sigmoid (mx.sigmoid on float32)
inline float sigmoid32(float x) {
    const float t = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return x < 0.0f ? t : 1.0f - t;
}
// dynamic work distribution: each GS-lane worker draws its next row-group ticket from an atomic counter (leader lane draws, the
// group's lanes receive it by shuffle). Tickets of one execution are numbered from `base` (iteration * tickets per execution).
inline uint draw(device uint* c, uint base, uint gs, uint lane) {
    const uint leader = (lane / gs) * gs;
    uint t = 0;
    if (lane == leader) t = atomic_fetch_add_explicit((device atomic_uint*)c, 1u, memory_order_relaxed) - base;
    return simd_shuffle(t, ushort(leader));
}
// 1 / sqrt(mean(x^2) + eps) over K bf16 values, per simdgroup (every simdgroup recomputes it: K is small)
inline float rms_rn(const device bfloat16_t* x, uint K, float eps, uint lane) {
    float ss = 0.0f;
    for (uint kk = lane * 8; kk < K; kk += 256) {
        const uint4 w = *(const device uint4*)(x + kk);
        const float v[8] = {bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y), bf_lo(w.z), bf_hi(w.z), bf_lo(w.w), bf_hi(w.w)};
        for (int i = 0; i < 8; i++) ss += v[i] * v[i];
    }
    return metal::precise::rsqrt(simd_sum(ss) / float(K) + eps);
}
"""


def _rowloop(K, gs, rps, accs, row_body, norm_pre="", dyn=False, act=None):
    """Common GEMV work distribution: `gs` lanes cooperate on a row (each lane 32 values per step, K / (32 gs) steps),
    `rps` rows per worker; workers = nsg * 32 / gs. Finer workers (gs < 32) cut the last-round imbalance of small N.
    dyn: tickets from the atomic counter ctr[0] instead of a static stride (needs buffers ctr (u32 rw) and st (i32 r))."""
    head = ("""const uint ngr = (n + RPS - 1) / RPS;
        const uint base = loop_i * (ngr + G * ACT * WPS);
        uint nxt = 0;
        if (sgi < ACT) for (uint grp = draw(ctr, base, GS, lane); grp < ngr; grp = nxt) {
            nxt = draw(ctr, base, GS, lane);
            const uint r0 = grp * RPS;""" if dyn else "if (sgi < ACT) for (uint r0 = worker * RPS; r0 < n; r0 += nwork * RPS) {")
    return f"""
        constexpr uint K = {K}, GS = {gs}, RPS = {rps}, KW = K / 8, KG = K / 64, WPS = 32 / GS, ACT = {act or ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        {norm_pre}
        HEADMARK
            {accs}
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                float xv[32];
                load32(x, kk, xv);
                {{XNORM}}
                float sx = 0.0f;
                for (int i = 0; i < 32; i++) sx += xv[i];
                for (uint r = 0; r < RPS; r++) {{
                    const uint row = r0 + r;
                    if (row < n) {{
                        {row_body}
                    }}
                }}
            }}
            {{EPILOGUE}}
        }}""".replace("HEADMARK", head)


def _reduce(var):
    return "".join(f"{var} += simd_shuffle_xor({var}, ushort({o}));" for o in (16, 8, 4, 2, 1))


def gemv_q4(K, norm=False, residual=False, rps=1, gs=32, name=None, ablate="", emit_x=False, conv=0, dyn=False, bias=False, act="", nact=None):
    """y[r] = W[r] . x  (bf16 out). norm: x is the raw hidden state, normalized on the fly with weight nw.
    residual: y[r] = bf16(y[r] + bf16(dot)) in place (the same element is read and written by the same thread).
    emit_x (norm only): simdgroup 0 also stores the normalized x to `xo` (saves a separate rmsnorm stage for later consumers).
    act = "relu2": y = bf16(relu(bf16(dot))^2) (nn.relu2 of the bf16 linear output; no bias / residual / conv).
    conv = C: the result is channel `row` of a depthwise 4-tap causal conv + silu (cw bf16 [C, 4], state cs bf16 [3, C] shifted in place);
    y gets the conv output instead of the raw projection (fuses the conv stage into the projection epilogue)."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("x", "bf16", "r")]
    scalars = [("n", "u")]
    if norm:
        bufs.append(("nw", "bf16", "r"))
        scalars.append(("eps", "f"))
    if emit_x:
        assert norm
        bufs.append(("xo", "bf16", "w"))
    if conv:
        bufs += [("cw", "bf16", "r"), ("cs", "bf16", "rw")]
    if dyn:
        bufs += [("ctr", "u32", "rw"), ("st", "i32", "r")]
    if bias:   # bf16 [N]: y = bf16(bf16(dot) + bias) (nn.Linear with bias: the matmul output is rounded before the add)
        bufs.append(("bz", "bf16", "r"))
    bufs.append(("y", "bf16", "rw" if residual else "w"))
    red = "".join(f"acc[r] += simd_shuffle_xor(acc[r], ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    xo_blk = """
        if (gsg == 0) {
            for (uint kk = lane * 32; kk < K; kk += 1024) {
                float t[32];
                load32(x, kk, t);
                for (int i = 0; i < 32; i++) xo[kk + i] = bfloat16_t(rbf(float(nw[kk + i]) * rbf(t[i] * rn)));
            }
        }""" if emit_x else ""
    body = _rowloop(K, gs, rps, "float acc[RPS]; for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;",
                    "const uint4 q = *(const device uint4*)(w + size_t(row) * KW + kk / 8);\n"
                    + ("                        acc[r] += float(q.x ^ q.y ^ q.z ^ q.w);" if ablate == "wonly" else
                       "                        acc[r] += float(q.x ^ q.y ^ q.z ^ q.w) + float(sc[row * KG + kk / 64]) + float(bi[row * KG + kk / 64]);" if ablate == "nodec" else
                       "                        acc[r] += float(sc[row * KG + kk / 64]) * dotq(q, xv) + float(bi[row * KG + kk / 64]) * sx;"),
                    norm_pre=f"const float rn = {'rms_rn(x, K, eps, lane)' if norm else '1.0f'};" + xo_blk, dyn=dyn, act=nact)
    xn = "for (int i = 0; i < 32; i++) xv[i] = rbf(float(nw[kk + i]) * rbf(xv[i] * rn));" if norm else ""
    if conv:
        store = f"""{{
                    const uint c = r0 + r;
                    const float s0 = float(cs[c]), s1 = float(cs[{conv} + c]), s2 = float(cs[2 * {conv} + c]), xc = rbf(acc[r]);
                    const float cv = float(cw[c * 4]) * s0 + float(cw[c * 4 + 1]) * s1 + float(cw[c * 4 + 2]) * s2 + float(cw[c * 4 + 3]) * xc;
                    y[c] = bfloat16_t(silu_bf(rbf(cv)));
                    cs[c] = bfloat16_t(s1); cs[{conv} + c] = bfloat16_t(s2); cs[2 * {conv} + c] = bfloat16_t(xc);
                }}"""
    elif act == "relu2":
        assert not (bias or residual)
        store = "{ const float t_ = metal::max(rbf(acc[r]), 0.0f); y[r0 + r] = bfloat16_t(t_ * t_); }"
    else:
        if bias:
            val = "rbf(acc[r]) + float(bz[r0 + r])"
            store = f"y[r0 + r] = bfloat16_t({'float(y[r0 + r]) + rbf(' + val + ')' if residual else val});"
        else:
            store = f"y[r0 + r] = bfloat16_t({'float(y[r0 + r]) + rbf(acc[r])' if residual else 'acc[r]'});"
    epi = f"""for (uint r = 0; r < RPS; r++) {{
                {red}
                if (sub == 0 && r0 + r < n) {store}
            }}"""
    body = body.replace("{XNORM}", xn).replace("{EPILOGUE}", epi)
    nm = name or f"gemv_q4_k{K}{'_n' if norm else ''}{'_r' if residual else ''}{'_xo' if emit_x else ''}{'_cv' if conv else ''}{'_dy' if dyn else ''}{'_b' if bias else ''}{'_' + act if act else ''}_g{gs}r{rps}{ablate}"
    return OpDef(nm + (f"_a{nact or ACT}" if (nact or ACT) != 32 else ""), bufs, scalars, body, DEVICE)


def glu_q4(K, rps=1, gs=32, norm=True, dyn=False, nact=None):
    """act[r] = swiglu(bf16(gate_r . xn), bf16(up_r . xn)), xn = rmsnorm(x) * nw. gate and up weights separate."""
    bufs = [("wg", "u32", "r"), ("sg", "bf16", "r"), ("bg", "bf16", "r"),
            ("wu", "u32", "r"), ("su", "bf16", "r"), ("bu", "bf16", "r"),
            ("x", "bf16", "r")] + ([("nw", "bf16", "r")] if norm else []) + ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("y", "bf16", "w")]
    redg = "".join(f"ag[r] += simd_shuffle_xor(ag[r], ushort({o})); au[r] += simd_shuffle_xor(au[r], ushort({o}));"
                   for o in (1, 2, 4, 8, 16) if o < gs)
    body = _rowloop(K, gs, rps, "float ag[RPS], au[RPS]; for (uint r = 0; r < RPS; r++) { ag[r] = 0.0f; au[r] = 0.0f; }",
                    "const uint4 qg = *(const device uint4*)(wg + size_t(row) * KW + kk / 8);\n"
                    "                        const uint4 qu = *(const device uint4*)(wu + size_t(row) * KW + kk / 8);\n"
                    "                        ag[r] += float(sg[row * KG + kk / 64]) * dotq(qg, xv) + float(bg[row * KG + kk / 64]) * sx;\n"
                    "                        au[r] += float(su[row * KG + kk / 64]) * dotq(qu, xv) + float(bu[row * KG + kk / 64]) * sx;",
                    norm_pre="const float rn = rms_rn(x, K, eps, lane);" if norm else "", dyn=dyn, act=nact)
    xn = "for (int i = 0; i < 32; i++) xv[i] = rbf(float(nw[kk + i]) * rbf(xv[i] * rn));" if norm else ""
    epi = f"""for (uint r = 0; r < RPS; r++) {{
                {redg}
                if (sub == 0 && r0 + r < n) y[r0 + r] = bfloat16_t(swiglu_bf(rbf(ag[r]), rbf(au[r])));
            }}"""
    body = body.replace("{XNORM}", xn).replace("{EPILOGUE}", epi)
    return OpDef(f"glu_q4_k{K}_g{gs}r{rps}{'' if norm else '_nn'}{'_dy' if dyn else ''}{f'_a{nact or ACT}' if (nact or ACT) != 32 else ''}", bufs, [("n", "u")] + ([("eps", "f")] if norm else []), body, DEVICE)


def embed_q4(D):
    """out[d] = dequant(emb[token, d]); token = st[1]."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("st", "i32", "r"), ("y", "bf16", "w")]
    body = f"""
        constexpr uint D = {D};
        const uint token = uint(st[1]);
        for (uint d = tg * TPG + tid; d < D; d += G * TPG) {{
            const uint q = (w[size_t(token) * (D / 8) + d / 8] >> (4 * (d % 8))) & 0xFu;
            y[d] = bfloat16_t(float(sc[size_t(token) * (D / 64) + d / 64]) * float(q) + float(bi[size_t(token) * (D / 64) + d / 64]));
        }}"""
    return OpDef(f"embed_q4_d{D}", bufs, [], body)


def embed_raw(D):
    """out[d] = emb[token, d] for a checkpoint with an unquantized (16-bit) embedding table."""
    bufs = [("w", "bf16", "r"), ("st", "i32", "r"), ("y", "bf16", "w")]
    body = f"""
        constexpr uint D = {D};
        const uint token = uint(st[1]);
        for (uint d = tg * TPG + tid; d < D; d += G * TPG) y[d] = w[size_t(token) * D + d];"""
    return OpDef(f"embed_raw_d{D}", bufs, [], body)


def lmhead_q4(K, rps=1, gs=32, dyn=False, nact=None):
    """Per worker best (bf16 logit, lowest index) over its rows of norm(x) @ W^T: part[2 * worker] = (value, index).
    Workers = nsg * 32 / gs (the argmax instruction scans that many partials)."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("x", "bf16", "r"), ("nw", "bf16", "r"),
            ("part", "f32", "w")] + ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else [])
    red = "".join(f"acc[r] += simd_shuffle_xor(acc[r], ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    body = _rowloop(K, gs, rps, "float acc[RPS]; for (uint r = 0; r < RPS; r++) acc[r] = 0.0f;",
                    "const uint4 q = *(const device uint4*)(w + size_t(row) * KW + kk / 8);\n"
                    "                        acc[r] += float(sc[row * KG + kk / 64]) * dotq(q, xv) + float(bi[row * KG + kk / 64]) * sx;",
                    norm_pre="const float rn = rms_rn(x, K, eps, lane);\n        float best = -INFINITY;\n        uint best_i = 0xffffffffu;", dyn=dyn, act=nact)
    xn = "for (int i = 0; i < 32; i++) xv[i] = rbf(float(nw[kk + i]) * rbf(xv[i] * rn));"
    epi = f"""for (uint r = 0; r < RPS; r++) {{
                {red}
                const float s = rbf(acc[r]);
                if (r0 + r < n && s > best) {{ best = s; best_i = r0 + r; }}
            }}"""
    body = body.replace("{XNORM}", xn).replace("{EPILOGUE}", epi)
    body += """
        if (sub == 0 && sgi < ACT) { part[2 * worker] = best; part[2 * worker + 1] = as_type<float>(best_i); }"""
    return OpDef(f"lmhead_q4_k{K}_g{gs}r{rps}{'_dy' if dyn else ''}{f'_a{nact or ACT}' if (nact or ACT) != 32 else ''}", bufs, [("n", "u"), ("eps", "f")], body, DEVICE)


# argmax over the partials (lowest index among equal maxima), then the decode step bookkeeping:
# st = [position, next input token, tokens emitted, ...]; out[emitted] = token
ARGMAX_ADVANCE = OpDef(
    "argmax_advance", [("part", "f32", "r"), ("st", "i32", "rw"), ("out", "u32", "rw")], [("np_", "u")],
    """
        if (tg == 0 && sgi == 0) {
            float best = -INFINITY;
            uint bi = 0xffffffffu;
            for (uint i = lane; i < np_; i += 32) {
                const float v = part[2 * i];
                const uint ix = as_type<uint>(part[2 * i + 1]);
                if (v > best || (v == best && ix < bi)) { best = v; bi = ix; }
            }
            const float top = simd_max(best);
            const uint win = simd_min(best == top ? bi : 0xffffffffu);
            if (lane == 0) {
                out[st[2]] = win;
                st[1] = int(win);
                st[2] += 1;
                st[0] += 1;
            }
        }""")
