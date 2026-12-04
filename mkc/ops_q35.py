"""Ops for Qwen3.5-A3B-style hybrid MoE decode (batch 1): gated DeltaNet layers, gated full attention with a
partial-RoPE head dim of 256, and a 256-expert top-8 MoE with a shared expert. All weights affine 4-bit.
Rounding follows mlx_lm: bf16 activations, fp32 accumulation / state, compiled-bf16 sigmoid / silu chains."""

from .core import OpDef
from . import ops_q4 as _q4
from .ops_q4 import DEVICE

# ---------------------------------------------------------------- small elementwise / reductions
RMSNORM = OpDef(
    "rmsnorm", [("x", "bf16", "r"), ("w", "bf16", "r"), ("y", "bf16", "w")], [("n", "u"), ("eps", "f")],
    """
        if (tg == 0) {
            threadgroup float* red = (threadgroup float*)tgmem;
            float ss = 0.0f;
            for (uint i = tid; i < n; i += TPG) { const float v = float(x[i]); ss += v * v; }
            ss = simd_sum(ss);
            if (lane == 0) red[sgi] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint s = 0; s < TPG / 32; s++) tot += red[s];
            const float rn = metal::precise::rsqrt(tot / float(n) + eps);
            for (uint i = tid; i < n; i += TPG) y[i] = bfloat16_t(float(w[i]) * rbf(float(x[i]) * rn));
        }""", DEVICE)

# depthwise conv (4 taps over [state(3), x]) + silu, conv state shifted in place. channel c is owned by one thread.
CONV_SILU = OpDef(
    "conv_silu", [("x", "bf16", "r"), ("cw", "bf16", "r"), ("cs", "bf16", "rw"), ("y", "bf16", "w")], [("C", "u")],
    """
        for (uint c = tg * TPG + tid; c < C; c += G * TPG) {
            const float s0 = float(cs[c]), s1 = float(cs[C + c]), s2 = float(cs[2 * C + c]), xv = float(x[c]);
            const float acc = float(cw[c * 4]) * s0 + float(cw[c * 4 + 1]) * s1 + float(cw[c * 4 + 2]) * s2 + float(cw[c * 4 + 3]) * xv;
            y[c] = bfloat16_t(silu_bf(rbf(acc)));
            cs[c] = bfloat16_t(s1); cs[C + c] = bfloat16_t(s2); cs[2 * C + c] = bfloat16_t(xv);
        }""", DEVICE)


def gdn(hk, hv, dk=128, dv=128, rb=4, act=32, dyn=False):
    """Gated delta rule, one decode step, in place on the fp32 state S[hv, dv, dk]. Per item (v head, rb value rows):
    q, k normalized (rms * Dk^-1/2 folded as mlx_lm.normalize_qk), g = exp(-exp(A_log) * softplus(a + dt_bias)),
    beta = sigmoid(b); a lane owns Dk / 32 = 4 state columns of a row."""
    assert dk == 128
    bufs = [("cq", "bf16", "r"), ("a", "bf16", "r"), ("b", "bf16", "r"), ("alog", "f32", "r"), ("dtb", "bf16", "r"),
            ("S", "f32", "rw")] + ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("y", "bf16", "w")]
    head = ("""const uint nit = HV * (DV / RB);
        const uint base = uint(st[2]) * (nit + G * ACT);
        uint nxt = 0;
        if (sgi < ACT) for (uint it = draw(ctr, base, 32, lane); it < nit; it = nxt) {
            nxt = draw(ctr, base, 32, lane);""" if dyn else "if (sgi < ACT) for (uint it = tg * ACT + sgi; it < HV * (DV / RB); it += G * ACT) {")
    body = f"""
        constexpr uint HK = {hk}, HV = {hv}, DK = {dk}, DV = {dv}, RB = {rb}, KD = HK * DK, ACT = {act};
        constexpr float ISC = 0.08838834764831845f;   // Dk^-0.5
        HEADMARK
            const uint h = it / (DV / RB), r0 = (it % (DV / RB)) * RB, kh = h / (HV / HK);
            float qv[4], kv[4];
            {{
                float sq = 0.0f, sk = 0.0f;
                for (int e = 0; e < 4; e++) {{
                    qv[e] = float(cq[kh * DK + lane * 4 + e]); kv[e] = float(cq[KD + kh * DK + lane * 4 + e]);
                    sq += qv[e] * qv[e]; sk += kv[e] * kv[e];
                }}
                const float rq = metal::precise::rsqrt(simd_sum(sq) / float(DK) + 1e-6f * ISC * ISC);
                const float rk = metal::precise::rsqrt(simd_sum(sk) / float(DK) + 1e-6f * ISC * ISC);
                for (int e = 0; e < 4; e++) {{
                    qv[e] = rbf(rbf(qv[e] * rq) * rbf(ISC * ISC));
                    kv[e] = rbf(rbf(kv[e] * rk) * rbf(ISC));
                }}
            }}
            // g, beta: scalars per v head
            const float x1 = rbf(float(a[h]) + float(dtb[h]));
            const float sp = rbf(metal::max(x1, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(x1))));
            const float g = metal::precise::exp(-metal::precise::exp(alog[h]) * sp);
            const float beta = sigmoid_bf(float(b[h]));
            for (uint rr = 0; rr < RB; rr++) {{
                const uint dvi = r0 + rr;
                device float* srow = S + (size_t(h) * DV + dvi) * DK + lane * 4;
                float s[4];
                const float4 sv = *(device float4*)srow;
                s[0] = sv.x * g; s[1] = sv.y * g; s[2] = sv.z * g; s[3] = sv.w * g;
                float km = 0.0f;
                for (int e = 0; e < 4; e++) km += s[e] * kv[e];
                km = simd_sum(km);
                const float delta = (float(cq[2 * KD + h * DV + dvi]) - km) * beta;
                float o = 0.0f;
                for (int e = 0; e < 4; e++) {{ s[e] += kv[e] * delta; o += s[e] * qv[e]; }}
                o = simd_sum(o);
                *(device float4*)srow = float4(s[0], s[1], s[2], s[3]);
                if (lane == 0) y[h * DV + dvi] = bfloat16_t(o);
            }}
        }}""".replace("HEADMARK", head)
    return OpDef(f"gdn_{hk}_{hv}_{rb}" + ("_dy" if dyn else "") + (f"_a{act}" if act != 32 else ""), bufs, [], body, DEVICE)


# per v head: out = bf16(silu32(z) * rms_norm(y, w))   (mlx_lm precise_swiglu on the normalized head)
GDN_NORM = OpDef(
    "gdn_norm", [("y", "bf16", "r"), ("z", "bf16", "r"), ("w", "bf16", "r"), ("out", "bf16", "w")], [("nh", "u"), ("eps", "f")],
    """
        for (uint h = gsg; h < nh; h += nsg) {
            float yv[4], ss = 0.0f;
            for (int e = 0; e < 4; e++) { yv[e] = float(y[h * 128 + lane * 4 + e]); ss += yv[e] * yv[e]; }
            const float rn = metal::precise::rsqrt(simd_sum(ss) / 128.0f + eps);
            for (int e = 0; e < 4; e++) {
                const float zv = float(z[h * 128 + lane * 4 + e]);
                const float xn = rbf(float(w[lane * 4 + e]) * rbf(yv[e] * rn));
                out[h * 128 + lane * 4 + e] = bfloat16_t(zv * sigmoid32(zv) * xn);
            }
        }""", DEVICE)

# ---------------------------------------------------------------- MoE
ROUTE = OpDef(
    "moe_route", [("lg", "bf16", "r"), ("idx", "u32", "w"), ("wts", "f32", "w")], [("E", "u"), ("K", "u")],
    """
        if (tg == 0 && sgi == 0) {
            float pr[8];   // E = 256: expert e = lane + 32 i
            float mx = -INFINITY;
            for (int i = 0; i < 8; i++) { pr[i] = float(lg[lane + 32 * i]); mx = max(mx, pr[i]); }
            mx = simd_max(mx);
            float sm = 0.0f;
            for (int i = 0; i < 8; i++) { pr[i] = metal::precise::exp(pr[i] - mx); sm += pr[i]; }
            sm = simd_sum(sm);
            for (int i = 0; i < 8; i++) pr[i] = rbf(pr[i] / sm);
            float vals[8]; uint wins[8];   // the selected (value, expert), largest first
            for (uint k = 0; k < 8; k++) {
                // ties (common: bf16 probabilities) go to the higher expert index, as mx.argpartition's stable sort leaves them last
                float best = -INFINITY; uint be = 0;
                for (uint i = 0; i < 8; i++) { const uint e = lane + 32 * i; if (pr[i] > best || (pr[i] == best && e > be)) { best = pr[i]; be = e; } }
                const float tv = simd_max(best);
                const uint win = simd_max(best == tv ? be : 0u);
                for (uint i = 0; i < 8; i++) if (lane + 32 * i == win) pr[i] = -INFINITY;
                vals[k] = tv; wins[k] = win;
            }
            // stock's order and rounding: experts from the smallest weight to the largest, the sum accumulated in bf16 one term at a time
            float tot = 0.0f;
            for (uint k = 8; k-- > 0;) tot = rbf(tot + vals[k]);
            if (lane < 8) { idx[lane] = wins[7 - lane]; wts[lane] = rbf(vals[7 - lane] / tot); }
        }""", DEVICE)


def _items_head(dyn):
    """loop header over item = (expert j, row) in [0, TOPK * N): static stride or atomic tickets"""
    if not dyn:
        return "if (sgi < ACT) for (uint item = worker; item < TOPK * N; item += nwork) {"
    return """const uint nit = TOPK * N;
        const uint base = uint(st[2]) * (nit + G * ACT * WPS);
        uint nxt = 0;
        if (sgi < ACT) for (uint item = draw(ctr, base, GS, lane); item < nit; item = nxt) {
            nxt = draw(ctr, base, GS, lane);"""


def moe_gu(K, n_exp_rows=512, rps=1, gs=16, topk=8, dyn=False):
    """act[j, r] = swiglu(gate_e . x, up_e . x) for the top-k experts e = idx[j]; rows of 8 experts spread over the grid."""
    bufs = [("wg", "u32", "r"), ("sg", "bf16", "r"), ("bg", "bf16", "r"), ("wu", "u32", "r"), ("su", "bf16", "r"), ("bu", "bf16", "r"),
            ("x", "bf16", "r"), ("idx", "u32", "r")] + ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("act", "bf16", "w")]
    N = n_exp_rows
    red = "".join(f"ag += simd_shuffle_xor(ag, ushort({o})); au += simd_shuffle_xor(au, ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    body = f"""
        constexpr uint K = {K}, N = {N}, GS = {gs}, KW = K / 8, KG = K / 64, WPS = 32 / GS, TOPK = {topk}, ACT = {_q4.ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        HEADMARK
            const uint j = item / N, row = item % N;
            const size_t wrow = size_t(idx[j]) * N + row;
            float ag = 0.0f, au = 0.0f;
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                float xv[32];
                load32(x, kk, xv);
                float sx = 0.0f;
                for (int i = 0; i < 32; i++) sx += xv[i];
                const uint4 qg = *(const device uint4*)(wg + wrow * KW + kk / 8);
                const uint4 qu = *(const device uint4*)(wu + wrow * KW + kk / 8);
                ag += float(sg[wrow * KG + kk / 64]) * dotq(qg, xv) + float(bg[wrow * KG + kk / 64]) * sx;
                au += float(su[wrow * KG + kk / 64]) * dotq(qu, xv) + float(bu[wrow * KG + kk / 64]) * sx;
            }}
            {red}
            if (sub == 0) act[j * N + row] = bfloat16_t(swiglu_bf(rbf(ag), rbf(au)));
        }}""".replace("HEADMARK", _items_head(dyn))
    return OpDef(f"moe_gu_k{K}_g{gs}{'_dy' if dyn else ''}{f'_a{_q4.ACT}' if _q4.ACT != 32 else ''}", bufs, [], body, DEVICE)


def moe_down(K, N, gs=16, topk=8, dyn=False):
    """ys[j, r] = bf16(down_e[r] . act[j]) for the top-k experts."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("act", "bf16", "r"), ("idx", "u32", "r")] + ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("ys", "bf16", "w")]
    red = "".join(f"acc += simd_shuffle_xor(acc, ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    body = f"""
        constexpr uint K = {K}, N = {N}, GS = {gs}, KW = K / 8, KG = K / 64, WPS = 32 / GS, TOPK = {topk}, ACT = {_q4.ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        HEADMARK
            const uint j = item / N, row = item % N;
            const size_t wrow = size_t(idx[j]) * N + row;
            float acc = 0.0f;
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                float xv[32];
                load32(act + j * K, kk, xv);
                float sx = 0.0f;
                for (int i = 0; i < 32; i++) sx += xv[i];
                const uint4 q = *(const device uint4*)(w + wrow * KW + kk / 8);
                acc += float(sc[wrow * KG + kk / 64]) * dotq(q, xv) + float(bi[wrow * KG + kk / 64]) * sx;
            }}
            {red}
            if (sub == 0) ys[j * N + row] = bfloat16_t(acc);
        }}""".replace("HEADMARK", _items_head(dyn))
    return OpDef(f"moe_down_k{K}_g{gs}{'_dy' if dyn else ''}{f'_a{_q4.ACT}' if _q4.ACT != 32 else ''}", bufs, [], body, DEVICE)


# h += bf16( bf16(sum_j bf16(ys[j] * w_j)) + bf16(sigmoid(sgate) * shared) )
MOE_COMBINE = OpDef(
    "moe_combine", [("ys", "bf16", "r"), ("wts", "f32", "r"), ("sh", "bf16", "r"), ("sgl", "bf16", "r"), ("h", "bf16", "rw")],
    [("N", "u"), ("K", "u")],
    """
        const float sg = sigmoid_bf(float(sgl[0]));
        for (uint c = tg * TPG + tid; c < N; c += G * TPG) {
            float m = 0.0f;
            for (uint j = 0; j < K; j++) m = rbf(m + rbf(float(ys[j * N + c]) * wts[j]));
            const float y = m;
            const float sy = rbf(sg * float(sh[c]));
            h[c] = bfloat16_t(float(h[c]) + rbf(y + sy));
        }""", DEVICE)
