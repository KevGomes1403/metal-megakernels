"""T-row ("multi-token") ops for verification: every weight is read once and applied to T activation rows
(rows are consecutive positions pos .. pos + T - 1 of one sequence, activations [T, dim] row-major).

Each op computes row t exactly as the single-token op in ops_q4 / ops_attn computes it for position pos + t: same k order,
same fp32 accumulation order, same bf16 rounding points. A verify pass is therefore bit-identical to T single-token decode
steps (the speculation gate: spec output == plain decode output).

State words (int32 `st`): [0] position of row 0, [1] token of row 0, [2] tokens emitted, [3] round counter.
Weights quantized as in ops_q4 (affine 4-bit, group 64).
"""

from . import ops_q4 as Q
from .core import OpDef
from .ops_attn import chunk_len, key_load, rope_angle

DEVICE = Q.DEVICE


def _sub(s, **kw):
    for k, v in kw.items():
        s = s.replace("@" + k + "@", str(v))
    return s


def embed_mt(D, T):
    """y[t] = dequant(emb[token_t]); token_0 = st[1], token_t = dt[t - 1] (the draft tokens)."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("st", "i32", "r"), ("dt", "u32", "r"), ("y", "bf16", "w")]
    body = _sub("""
        constexpr uint D = @D@, T = @T@;
        for (uint i = tg * TPG + tid; i < T * D; i += G * TPG) {
            const uint t = i / D, d = i % D;
            const uint token = t == 0 ? uint(st[1]) : dt[t - 1];
            const uint q = (w[size_t(token) * (D / 8) + d / 8] >> (4 * (d % 8))) & 0xFu;
            y[i] = bfloat16_t(float(sc[size_t(token) * (D / 64) + d / 64]) * float(q) + float(bi[size_t(token) * (D / 64) + d / 64]));
        }""", D=D, T=T)
    return OpDef(f"embed_mt_d{D}_t{T}", bufs, [], body)


def embed_raw_mt(D, T):
    """y[t] = emb[token_t] (unquantized 16-bit table); token_0 = st[1], token_t = dt[t - 1]."""
    bufs = [("w", "bf16", "r"), ("st", "i32", "r"), ("dt", "u32", "r"), ("y", "bf16", "w")]
    body = _sub("""
        constexpr uint D = @D@, T = @T@;
        for (uint i = tg * TPG + tid; i < T * D; i += G * TPG) {
            const uint t = i / D;
            const uint token = t == 0 ? uint(st[1]) : dt[t - 1];
            y[i] = w[size_t(token) * D + i % D];
        }""", D=D, T=T)
    return OpDef(f"embed_raw_mt_d{D}_t{T}", bufs, [], body)


def rmsnorm_mt(K, T, f32=True):
    """y[t] = bf16(w * bf16(x[t] * rsqrt(mean(x[t]^2) + eps))), one simdgroup per row, summation order of ops_q4.rms_rn."""
    bufs = [("x", "bf16", "r"), ("nw", "bf16", "r"), ("y", "f32" if f32 else "bf16", "w")]
    cv = "float" if f32 else "bfloat16_t"
    body = _sub("""
        constexpr uint K = @K@, T = @T@;
        for (uint t = gsg; t < T; t += nsg) {
            const device bfloat16_t* xr = x + size_t(t) * K;
            const float rn = rms_rn(xr, K, eps, lane);
            for (uint kk = lane * 32; kk < K; kk += 1024) {
                float xv[32];
                load32(xr, kk, xv);
                for (int i = 0; i < 32; i++) y[size_t(t) * K + kk + i] = @CV@(rbf(float(nw[kk + i]) * rbf(xv[i] * rn)));
            }
        }""", K=K, T=T, CV=cv)
    return OpDef(f"rmsnorm_mt_k{K}_t{T}{'_f32' if f32 else ''}", bufs, [("eps", "f")], body, DEVICE)


def gemv_mt(K, T, kind="plain", gs=16, act=None, rps=2, xf=True, y32=False, dyn=False, xs=False, bias=False):
    """T-row q4 GEMV over pre-normalized rows x [T, K]. kind:
    plain    y[t, r] = bf16(W[r] . x[t])               w0 s0 b0, y bf16 [T, n]
    residual y[t, r] = bf16(y[t, r] + bf16(dot))        (y read and written)
    glu      y[t, r] = swiglu(gate_r . x[t], up_r . x[t])   streams 0 (gate) and 1 (up)
    lm       part[t, 2 w] = best (bf16 logit, lowest index) of worker w over its rows (argmax over partials: spec_accept)
    gs lanes cooperate on a row (32 / gs workers per simdgroup), `act` simdgroups per threadgroup issue loads, `rps` weight rows per
    worker share each x load (the x re-load / unpack per weight row is what limits T > 2 at rps = 1). Static stride over row groups.
    dyn: row groups are drawn from a ticket counter (compiler-supplied `ctr`) instead of a static stride: workers stay on neighbouring
    rows and uneven row counts balance out (bench/mkc_gemv_roofline.py).
    xs: take the quantization-bias term's input sums from `xs` f32 [T, K / 32] (chunk_sums) instead of re-adding x for every weight row
    (T adds per weight otherwise, as many as the useful FMAs); same summation order, so rows stay bit-identical.
    bias (plain / residual): bz bf16 [n], added to the bf16-rounded product as nn.Linear does.
    xf: x is fp32 [T, K] holding bf16-representable values (no per-weight-row unpack; producers store float(bf16 value)).
    y32 (glu): the output is fp32 (feeds an xf consumer)."""
    act = act or Q.ACT
    ns = 2 if kind == "glu" else 1
    bufs = []
    for i in range(ns):
        bufs += [(f"w{i}", "u32", "r"), (f"s{i}", "bf16", "r"), (f"b{i}", "bf16", "r")]
    bufs.append(("x", "f32" if xf else "bf16", "r"))
    if xs:
        bufs.append(("xs", "f32", "r"))
    bufs.append(("part", "f32", "w") if kind == "lm" else ("y", "f32" if y32 else "bf16", "rw" if kind == "residual" else "w"))
    if dyn:
        bufs.append(("ctr", "u32", "rw"))
    if bias:
        assert kind in ("plain", "residual")
        bufs.append(("bz", "bf16", "r"))
    dot = "rbf(rbf(acc0_@R@[t]) + float(bz[row]))" if bias else "rbf(acc0_@R@[t])"
    S, R = range(ns), range(rps)
    red = "".join(f"acc{i}_{r}[t] += simd_shuffle_xor(acc{i}_{r}[t], ushort({o}));" for i in S for r in R for o in (1, 2, 4, 8, 16) if o < gs)
    J = lambda f, it: "\n".join(f(*x) for x in it)
    SR = [(i, r) for i in S for r in R]
    epi = {"plain": "y[size_t(t) * n + row] = bfloat16_t(" + ("rbf(acc0_@R@[t]) + float(bz[row])" if bias else "acc0_@R@[t]") + ");",
           "residual": "y[size_t(t) * n + row] = bfloat16_t(float(y[size_t(t) * n + row]) + " + dot + ");",
           "glu": "y[size_t(t) * n + row] = " + ("" if y32 else "bfloat16_t") + "(swiglu_bf(rbf(acc0_@R@[t]), rbf(acc1_@R@[t])));",
           "lm": "{ const float s_ = rbf(acc0_@R@[t]); if (s_ > best[t]) { best[t] = s_; best_i[t] = row; } }"}[kind]
    lm = kind == "lm"
    best_decl = "float best[T]; uint best_i[T]; for (uint t = 0; t < T; t++) { best[t] = -INFINITY; best_i[t] = 0xffffffffu; }" if lm else ""
    part_write = ("if (sub == 0 && sgi < ACT) for (uint t = 0; t < T; t++) { part[size_t(t) * 2 * nwork + 2 * worker] = best[t]; "
                  "part[size_t(t) * 2 * nwork + 2 * worker + 1] = as_type<float>(best_i[t]); }") if lm else ""
    xload = ("const float4 xa = *(const device float4*)(x + size_t(t) * K + kk + 8 * wi), xb = *(const device float4*)(x + size_t(t) * K + kk + 8 * wi + 4); "
             "const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};") if xf else (
             "const uint4 xw = *(const device uint4*)(x + size_t(t) * K + kk + 8 * wi); "
             "const float xv[8] = {bf_lo(xw.x), bf_hi(xw.x), bf_lo(xw.y), bf_hi(xw.y), bf_lo(xw.z), bf_hi(xw.z), bf_lo(xw.w), bf_hi(xw.w)};")
    if dyn:
        loop_head = ("const uint ngr = (n + RPS - 1) / RPS, base = loop_i * (ngr + G * ACT * WPS);\n        uint nxt = 0;\n"
                     "        if (sgi < ACT) for (uint grp = draw(ctr, base, GS, lane); grp < ngr; grp = nxt) {\n"
                     "            nxt = draw(ctr, base, GS, lane);\n            const uint r0 = grp * RPS;")
    else:
        loop_head = "if (sgi < ACT) for (uint r0 = worker * RPS; r0 < n; r0 += nwork * RPS) {"
    body = _sub(f"""
        constexpr uint K = @K@, T = @T@, GS = @GS@, RPS = @RPS@, KW = K / 8, KG = K / 64, WPS = 32 / GS, ACT = @ACT@;
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        {best_decl}
        {loop_head}
            {J(lambda i, r: f"float acc{i}_{r}[T]; for (uint t = 0; t < T; t++) acc{i}_{r}[t] = 0.0f;", SR)}
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                {J(lambda r: f"const uint rw{r}_ = min(r0 + {r}, n - 1);", [(r,) for r in R])}
                {J(lambda i, r: f"const uint4 q{i}_{r} = *(const device uint4*)(w{i} + size_t(rw{r}_) * KW + kk / 8); const float sc{i}_{r} = float(s{i}[rw{r}_ * KG + kk / 64]), bz{i}_{r} = float(b{i}[rw{r}_ * KG + kk / 64]);", SR)}
                float sx[T]; {J(lambda i, r: f"float a{i}_{r}[T];", SR)}
                for (uint t = 0; t < T; t++) {{ sx[t] = {"xs[size_t(t) * (K / 32) + kk / 32]" if xs else "0.0f"}; {" ".join(f"a{i}_{r}[t] = 0.0f;" for i, r in SR)} }}
                for (uint wi = 0; wi < 4; wi++) {{
                    {J(lambda i, r: f"float f{i}_{r}[8]; {{ const uint d_ = q{i}_{r}[wi]; for (int jj = 0; jj < 8; jj++) f{i}_{r}[jj] = float((d_ >> (4 * jj)) & 0xFu); }}", SR)}
                    for (uint t = 0; t < T; t++) {{
                        {xload}
                        for (int jj = 0; jj < 8; jj++) {{ {" ".join(f"a{i}_{r}[t] += f{i}_{r}[jj] * xv[jj];" for i, r in SR)}{"" if xs else " sx[t] += xv[jj];"} }}
                    }}
                }}
                for (uint t = 0; t < T; t++) {{ {" ".join(f"acc{i}_{r}[t] += sc{i}_{r} * a{i}_{r}[t] + bz{i}_{r} * sx[t];" for i, r in SR)} }}
            }}
            for (uint t = 0; t < T; t++) {{
                {red}
                {J(lambda r: ("if (sub == 0 && r0 + @R@ < n) { const uint row = r0 + @R@; " + epi + " }").replace("@R@", str(r)), [(r,) for r in R])}
            }}
        }}
        {part_write}
        """, K=K, T=T, GS=gs, ACT=act, RPS=rps)
    return OpDef(f"gemv_mt_{kind}_k{K}_t{T}_g{gs}r{rps}" + (f"_a{act}" if act != 32 else "") + ("_xf" if xf else "") + ("_y32" if y32 else "") + ("_dy" if dyn else "") + ("_xs" if xs else "") + ("_b" if bias else ""), bufs, [("n", "u")], body, DEVICE)


def chunk_sums(K, T, xf=True):
    """xs[t, c] = sum of x[t, 32 c .. 32 c + 31] in index order: the input sums the q4 bias term needs, computed once per GEMV input."""
    bufs = [("x", "f32" if xf else "bf16", "r"), ("xs", "f32", "w")]
    load = f"const device {'float4' if xf else 'uint4'}* p = (const device {'float4' if xf else 'uint4'}*)(x + size_t(c) * 32);"
    inner = ("for (int i = 0; i < 8; i++) { const float4 v = p[i]; s += v.x; s += v.y; s += v.z; s += v.w; }" if xf else
             "for (int i = 0; i < 4; i++) { const uint4 v = p[i]; for (int j = 0; j < 4; j++) { s += bf_lo(v[j]); s += bf_hi(v[j]); } }")
    body = _sub("""
        constexpr uint N = @T@ * (@K@ / 32);
        for (uint c = tg * TPG + tid; c < N; c += G * TPG) {
            @LOAD@
            float s = 0.0f;
            @INNER@
            xs[c] = s;
        }""", K=K, T=T, LOAD=load, INNER=inner)
    return OpDef(f"chunk_sums_k{K}_t{T}{'' if xf else '_bf'}", bufs, [], body)


def qkv_post_mt(hq, hkv, T, qknorm=True, freqs=False, dh=128):
    """Per row t (position st[0] + t): q / k head rmsnorm (q_norm, k_norm) + RoPE, k and v written to cache[pos + t]. One simdgroup per head vector."""
    E = dh // 32
    bufs = [("qb", "bf16", "r"), ("kb", "bf16", "r"), ("vb", "bf16", "r"), ("qn", "bf16", "r"), ("kn", "bf16", "r"),
            ("st", "i32", "r"), ("qo", "bf16", "w"), ("kc", "bf16", "rw"), ("vc", "bf16", "rw")]
    if freqs:
        bufs.append(("fq", "f32", "r"))
    norm = """const device bfloat16_t* nw = it < HQ ? qn : kn;
                float ss = 0.0f;
                for (int e = 0; e < @E@; e++) ss += a[e] * a[e];
                const float rn = metal::precise::rsqrt(simd_sum(ss) / @DH@.0f + eps);
                for (int e = 0; e < @E@; e++) a[e] = rbf(float(nw[lane * @E@ + e]) * rbf(a[e] * rn));""".replace("@E@", str(E)).replace("@DH@", str(dh)) if qknorm else ""
    body = _sub("""
        constexpr uint HQ = @HQ@, HKV = @HKV@, T = @T@, PER = HQ + 2 * HKV;
        for (uint item = gsg; item < T * PER; item += nsg) {
            const uint t = item / PER, it = item % PER;
            const uint pos = uint(st[0]) + t;
            const device bfloat16_t* src = it < HQ ? qb + (size_t(t) * HQ + it) * @DH@ : it < HQ + HKV ? kb + (size_t(t) * HKV + it - HQ) * @DH@ : vb + (size_t(t) * HKV + it - HQ - HKV) * @DH@;
            float a[@E@];
            for (int e = 0; e < @E@; e++) a[e] = float(src[lane * @E@ + e]);
            if (it < HQ + HKV) {
                @NORM@
                float p[@E@];
                for (int e = 0; e < @E@; e++) p[e] = simd_shuffle_xor(a[e], ushort(16));
                float o[@E@];
                for (int e = 0; e < @E@; e++) {
                    const uint i = (lane % 16) * @E@ + e;
                    const float ang = @ANG@;
                    const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
                    o[e] = lane < 16 ? a[e] * c - p[e] * s : a[e] * c + p[e] * s;
                }
                for (int e = 0; e < @E@; e++) a[e] = o[e];
            }
            if (it < HQ) {
                for (int e = 0; e < @E@; e++) qo[(size_t(t) * HQ + it) * @DH@ + lane * @E@ + e] = bfloat16_t(a[e]);
            } else {
                const uint kvh = it < HQ + HKV ? it - HQ : it - HQ - HKV;
                device bfloat16_t* dst = (it < HQ + HKV ? kc : vc) + (size_t(kvh) * cap + pos) * @DH@;
                for (int e = 0; e < @E@; e++) dst[lane * @E@ + e] = bfloat16_t(a[e]);
            }
        }""", HQ=hq, HKV=hkv, T=T, NORM=norm, ANG=rope_angle(freqs, dh), E=E, DH=dh)
    return OpDef(f"qkv_post_mt_{hq}_{hkv}_t{T}" + ("" if qknorm else "_raw") + ("_fq" if freqs else "") + (f"_d{dh}" if dh != 128 else ""), bufs, [("cap", "u"), ("eps", "f"), ("lbase", "f")], body)


def attn_p1_mt(hq, hkv, T, ch=32, kb=4, nsl=0, qs=1, dh=128):
    """Pass 1 for T query rows: item (kv head, key chunk, row t) = ops_attn.attn_p1 for position st[0] + t (same chunking, same arithmetic).
    Rows are the fastest index so the T simdgroups that read one chunk of K / V run together (the second to T-th read hits cache)."""
    E = dh // 32
    VT, unk, unv = key_load(E)
    scale = {128: "0.08838834764831845f", 64: "0.125f"}[dh]
    bufs = [("q", "bf16", "r"), ("kc", "bf16", "r"), ("vc", "bf16", "r"), ("st", "i32", "r"),
            ("po", "f32", "w"), ("pm", "f32", "w"), ("pl", "f32", "w")]
    body = _sub("""
        constexpr uint HQ = @HQ@, HKV = @HKV@, KB = @KB@, GQ = HQ / HKV, T = @T@, QS = @QS@, Q = (GQ + QS - 1) / QS;
        const uint pos0 = uint(st[0]);
        uint NS = 0;   // items enumerate the longest chunk list among the rows
        for (uint t = 0; t < T; t++) { const uint e = pos0 + t + 1, ch = @CHE@; NS = max(NS, (e + ch - 1) / ch); }
        for (uint item = gsg; item < HKV * NS * T * QS; item += nsg) {
            const uint t = item % T, q0 = ((item / T) % QS) * Q, kvh = (item / T / QS) / NS, c = (item / T / QS) % NS;
            const uint end_all = pos0 + t + 1, CH = @CHA@;
            if (c * CH >= end_all) continue;
            float qv[Q][@E@], m[Q], l[Q], o[Q][@E@];
            for (uint g = 0; g < Q; g++) {
                for (int e = 0; e < @E@; e++) { qv[g][e] = @SCALE@ * float(q[(size_t(t) * HQ + kvh * GQ + min(q0 + g, GQ - 1)) * @DH@ + lane * @E@ + e]); o[g][e] = 0.0f; }
                m[g] = -INFINITY; l[g] = 0.0f;
            }
            const uint j1 = min(c * CH + CH, end_all);
            const device bfloat16_t* kb_ = kc + size_t(kvh) * cap * @DH@ + lane * @E@;
            const device bfloat16_t* vb_ = vc + size_t(kvh) * cap * @DH@ + lane * @E@;
            for (uint j0 = c * CH; j0 < j1; j0 += KB) {
                @VT@ kr[KB], vr[KB];
                for (uint b = 0; b < KB; b++) {
                    const uint j = min(j0 + b, j1 - 1);
                    kr[b] = *(const device @VT@*)(kb_ + size_t(j) * @DH@);
                    vr[b] = *(const device @VT@*)(vb_ + size_t(j) * @DH@);
                }
                float kf[KB][@E@], vf[KB][@E@];
                for (uint b = 0; b < KB; b++) {
                    @UNK@
                    @UNV@
                }
                for (uint g = 0; g < Q; g++) {
                    float sc[KB];
                    for (uint b = 0; b < KB; b++) {
                        float s = 0.0f;
                        for (int e = 0; e < @E@; e++) s += qv[g][e] * kf[b][e];
                        sc[b] = simd_sum(s);
                        if (j0 + b >= j1) sc[b] = -INFINITY;
                    }
                    float mn = m[g];
                    for (uint b = 0; b < KB; b++) mn = max(mn, sc[b]);
                    const float f = metal::precise::exp(m[g] - mn);
                    float lsum = l[g] * f;
                    for (int e = 0; e < @E@; e++) o[g][e] *= f;
                    for (uint b = 0; b < KB; b++) {
                        const float pe = metal::precise::exp(sc[b] - mn);
                        lsum += pe;
                        for (int e = 0; e < @E@; e++) o[g][e] += pe * vf[b][e];
                    }
                    l[g] = lsum; m[g] = mn;
                }
            }
            for (uint g = 0; g < Q && q0 + g < GQ; g++) {
                const size_t h = size_t(t) * HQ + kvh * GQ + q0 + g;
                for (int e = 0; e < @E@; e++) po[(h * NSMAX + c) * @DH@ + lane * @E@ + e] = o[g][e];
                if (lane == 0) { pm[h * NSMAX + c] = m[g]; pl[h * NSMAX + c] = l[g]; }
            }
        }""", HQ=hq, HKV=hkv, CHE=chunk_len("e", ch, nsl), CHA=chunk_len("end_all", ch, nsl), KB=kb, T=T, QS=qs, E=E, DH=dh, SCALE=scale, VT=VT, UNK=unk, UNV=unv)
    return OpDef(f"attn_p1_mt_{hq}_{hkv}_{ch}_{kb}_t{T}" + (f"_n{nsl}" if nsl else "") + (f"_q{qs}" if qs > 1 else "") + (f"_d{dh}" if dh != 128 else ""), bufs, [("cap", "u"), ("NSMAX", "u")], body)


def attn_p2_mt(hq, T, ch=32, f32=True, nsl=0, dh=128):
    """Pass 2: merge the chunk partials of each (row, q head) -> bf16(o / l), out [T, hq * 128]."""
    E = dh // 32
    bufs = [("po", "f32", "r"), ("pm", "f32", "r"), ("pl", "f32", "r"), ("st", "i32", "r"), ("out", "f32" if f32 else "bf16", "w")]
    body = _sub("""
        constexpr uint HQ = @HQ@, T = @T@;
        for (uint item = gsg; item < T * HQ; item += nsg) {
            const uint t = item / HQ, h = item;
            const uint end_all = uint(st[0]) + t + 1, CH = @CHA@, NS = (end_all + CH - 1) / CH;
            float mm = -INFINITY;
            for (uint i = 0; i < NS; i++) mm = max(mm, pm[h * NSMAX + i]);
            float ll = 0.0f, o[@E@] = {};
            for (uint i = 0; i < NS; i++) {
                const float f = metal::precise::exp(pm[h * NSMAX + i] - mm);
                ll += pl[h * NSMAX + i] * f;
                for (int e = 0; e < @E@; e++) o[e] += po[(size_t(h) * NSMAX + i) * @DH@ + lane * @E@ + e] * f;
            }
            for (int e = 0; e < @E@; e++) out[size_t(h) * @DH@ + lane * @E@ + e] = @OT@(bfloat16_t(o[e] / ll));
        }""", HQ=hq, CHA=chunk_len("end_all", ch, nsl), T=T, OT="float" if f32 else "", E=E, DH=dh)
    return OpDef(f"attn_p2_mt_{hq}_{ch}_t{T}{'_f32' if f32 else ''}" + (f"_n{nsl}" if nsl else "") + (f"_d{dh}" if dh != 128 else ""), bufs, [("NSMAX", "u")], body)


def spec_accept(T, model_draft=True, hist=False):
    """Round end. part: lm-head partials [T, 2 np_] -> per-row argmax win[t] (lowest index among equal maxima).
    Accept m = number of leading draft tokens dt[i] == win[i] (T - 1 drafts); emit win[0 .. m] (m + 1 tokens) to out[sv[2] ..].
    Target state sv: pos += m + 1, pending token = win[m], emitted += m + 1, round += 1. stats[m] counts rounds by accepted length.
    model_draft: restart the draft's first (2-row) step, which re-reads the last accepted token: sd0 = [pos - 1, token at pos - 1],
    dtd[0] = pending token. (The draft lacks that token's KV exactly when every draft was accepted; otherwise rewriting it is a no-op.)
    hist: the emitted tokens are also appended to the token history (hist[pos + 1 + i] = win[i]) for the n-gram drafter."""
    bufs = [("part", "f32", "r"), ("dt", "u32", "r"), ("sv", "i32", "rw")] + ([("sd0", "i32", "rw"), ("dtd", "u32", "w")] if model_draft else []) + \
           [("out", "u32", "rw"), ("stats", "u32", "rw")] + ([("hist", "u32", "rw")] if hist else [])
    body = _sub("""
        constexpr uint T = @T@;
        if (tg == 0 && sgi == 0) {
            uint win[T];
            for (uint t = 0; t < T; t++) {
                float best = -INFINITY;
                uint bi = 0xffffffffu;
                for (uint i = lane; i < np_; i += 32) {
                    const float v = part[size_t(t) * 2 * np_ + 2 * i];
                    const uint ix = as_type<uint>(part[size_t(t) * 2 * np_ + 2 * i + 1]);
                    if (v > best || (v == best && ix < bi)) { best = v; bi = ix; }
                }
                const float top = simd_max(best);
                win[t] = simd_min(best == top ? bi : 0xffffffffu);
            }
            if (lane == 0) {
                uint m = 0;
                while (m < T - 1 && dt[m] == win[m]) m++;
                const int e = sv[2];
                const uint prev = m > 0 ? win[m - 1] : uint(sv[1]);   // the token just before the new pending one
                for (uint i = 0; i <= m; i++) out[e + i] = win[i];
                @HIST@
                sv[2] = e + int(m) + 1;
                sv[0] += int(m) + 1;
                sv[1] = int(win[m]);
                sv[3] += 1;
                @SD@
                stats[m] += 1;
            }
        }""", T=T, HIST="for (uint i = 0; i <= m; i++) hist[uint(sv[0]) + 1 + i] = win[i];" if hist else "",
              SD="sd0[0] = sv[0] - 1; sd0[1] = int(prev); sd0[3] += 1; dtd[0] = win[m];" if model_draft else "")
    return OpDef(f"spec_accept_t{T}{'_md' if model_draft else ''}{'_h' if hist else ''}", bufs, [("np_", "u")], body)


# end of the draft's 2-row first step: argmax of the pending token's row -> d_1; the single-token draft steps continue after it
DRAFT_HEAD = OpDef(
    "draft_head", [("part", "f32", "r"), ("sd0", "i32", "r"), ("sd", "i32", "w"), ("dt", "u32", "w")], [("np_", "u")],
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
                dt[0] = win;
                sd[0] = sd0[0] + 2; sd[1] = int(win); sd[2] = 1; sd[3] = sd0[3];
            }
        }""")


def ngram_draft(k, nmax=4, nmin=2):
    """Prompt-lookup drafter, no weights. hist[0 .. pos] are the tokens so far (hist[pos] = the pending token, pos = sv[0]).
    Finds the most recent earlier position j whose preceding tokens match the last n (nmin <= n <= nmax, longest match preferred, ties to
    the most recent j) and proposes dt[i] = hist[j + 1 + i]. Positions past `pos` repeat the pending token; no match: all pending.
    One threadgroup (threadgroup 0): each thread tests candidates j = tid, tid + TPG, ..., packed (match length, j) keys are max-reduced."""
    bufs = [("hist", "u32", "r"), ("sv", "i32", "r"), ("dt", "u32", "w")]
    body = _sub("""
        constexpr uint K = @K@, NMAX = @NMAX@, NMIN = @NMIN@;
        if (tg == 0) {
            threadgroup uint* red = (threadgroup uint*)tgmem;
            const uint pos = uint(sv[0]);
            uint key = 0;
            for (uint j = tid; j < pos; j += TPG) {
                uint L = 0;
                while (L < NMAX && L <= j && hist[j - L] == hist[pos - L]) L++;
                if (L >= NMIN) key = max(key, (L << 22) | j);   // j < 2^22 positions
            }
            key = simd_max(key);
            if (lane == 0) red[sgi] = key;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint best = 0;
                for (uint i = 0; i < TPG / 32; i++) best = max(best, red[i]);
                const uint pend = hist[pos];
                for (uint i = 0; i < K; i++) {
                    uint tok = pend;
                    if (best != 0) { const uint idx = (best & 0x3FFFFFu) + 1 + i; if (idx <= pos) tok = hist[idx]; }
                    dt[i] = tok;
                }
            }
        }""", K=k, NMAX=nmax, NMIN=nmin)
    return OpDef(f"ngram_draft_k{k}_n{nmax}_{nmin}", bufs, [], body)
