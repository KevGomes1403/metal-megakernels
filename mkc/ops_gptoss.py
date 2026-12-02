"""Ops for gpt-oss decode (batch 1): MXFP4 expert GEMVs with bias and the OpenAI-flavoured clamped SwiGLU, an 8-bit affine router,
top-4 + softmax routing, attention with per-head sinks, sliding windows and YaRN rope (head dim 64, GQA 8).

MXFP4 (OCP microscaling): groups of 32 values share an E8M0 scale byte (2^(s-127)); each value is an e2m1 nibble (sign, 2-bit
exponent, 1-bit mantissa: {0, .5, 1, 1.5, 2, 3, 4, 6}). Packing as MLX affine: nibble j of a uint32 is value j of the 8.
"""

from . import ops_q4 as _q4
from .core import OpDef
from .ops_q35 import _items_head
from .ops_q4 import DEVICE
from .passes import DEVICE_SEP

ALPHA = 1.703125   # bf16(1.702): MLX multiplies the bf16 gate by the bf16-rounded python scalar
LIMIT = 7.0

DEVICE_MX = DEVICE + DEVICE_SEP + """
// 2 * the value of an e2m1 nibble (small exact integers: 0 1 2 3 4 6 8 12, sign in bit 3)
inline float fp4x2(uint n) {
    const uint e = (n >> 1) & 3u, m = n & 1u;
    const float v = e == 0u ? float(m) : float((2u + m) << (e - 1u));
    return (n & 8u) ? -v : v;
}
// sum_j fp4(q_j) * x_j over one group's 32 values, times 2 (the scale applies 0.5 * 2^(s-127) afterwards)
inline float dotfp4(uint4 q, thread const float* xv) {
    float a = 0.0f;
    for (int wi = 0; wi < 4; wi++) {
        const uint w = q[wi];
        for (int j = 0; j < 8; j++) a += fp4x2((w >> (4 * j)) & 0xFu) * xv[8 * wi + j];
    }
    return a;
}
// byte -> (2 * value of the low nibble, 2 * value of the high nibble), built per op into threadgroup memory
inline void build_fp4_lut(threadgroup float2* lut, uint tid, uint tpg) {
    for (uint i = tid; i < 256; i += tpg) lut[i] = float2(fp4x2(i & 15u), fp4x2(i >> 4));
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline float dotfp4_lut(uint4 q, thread const float* xv, threadgroup const float2* lut) {
    float a = 0.0f;
    for (int wi = 0; wi < 4; wi++) {
        const uchar4 bb = as_type<uchar4>(q[wi]);
        for (int b = 0; b < 4; b++) {
            const float2 t = lut[bb[b]];
            a += t.x * xv[8 * wi + 2 * b];
            a += t.y * xv[8 * wi + 2 * b + 1];
        }
    }
    return a;
}
inline float e8m0_half(uint s) { return 0.5f * as_type<float>(s << 23); }   // 0.5 * 2^(s-127)
""" + DEVICE_SEP + f"""
// gpt-oss clamped SwiGLU with the compiled-bf16 rounding after every elementwise step: (up + 1) * (gate * sigmoid(alpha * gate))
inline float swiglu_oai_bf(float gate, float up) {{
    const float g = rbf(min(gate, {LIMIT}f)), u = rbf(clamp(up, -{LIMIT}f, {LIMIT}f));
    const float t = rbf(ALPHA_C * g);
    return rbf(rbf(u + 1.0f) * rbf(g * sigmoid_bf(t)));
}}
"""


import os
FP4_IMPL = os.environ.get("MKC_FP4", "arith")   # arith | nodec (timing ablation: wrong numerics)

_FP4_BODY = {
    "arith": None,
    "nodec": "inline float fp4x2(uint n) { return float(n & 15u); }",
}


def _dev():
    dev = DEVICE_MX.replace("ALPHA_C", f"{ALPHA}f")
    body = _FP4_BODY.get(FP4_IMPL)
    if body:
        a = dev.index("inline float fp4x2")
        b = dev.index("}\n", dev.index("return (n & 8u)", a)) + 2
        dev = dev[:a] + body + "\n" + dev[b:]
    return dev


def moe_gu_mx(K, N, topk=4, gs=16, dyn=False):
    """act[j, r] = swiglu_oai(gate_e[r] . x + bg_e[r], up_e[r] . x + bu_e[r]) for the top-k experts e = idx[j]. MXFP4 weights."""
    bufs = [("wg", "u32", "r"), ("sg", "u8", "r"), ("bg", "bf16", "r"), ("wu", "u32", "r"), ("su", "u8", "r"), ("bu", "bf16", "r"),
            ("x", "bf16", "r"), ("idx", "u32", "r")] + ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("act", "bf16", "w")]
    red = "".join(f"ag += simd_shuffle_xor(ag, ushort({o})); au += simd_shuffle_xor(au, ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    body = f"""
        constexpr uint K = {K}, N = {N}, GS = {gs}, KW = K / 8, KS = K / 32, WPS = 32 / GS, TOPK = {topk}, ACT = {_q4.ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        threadgroup float2* lut = (threadgroup float2*)tgmem;
        build_fp4_lut(lut, tid, TPG);
        HEADMARK
            const uint j = item / N, row = item % N;
            const size_t wrow = size_t(idx[j]) * N + row;
            float ag = 0.0f, au = 0.0f;
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                float xv[32];
                load32(x, kk, xv);
                const uint4 qg = *(const device uint4*)(wg + wrow * KW + kk / 8);
                const uint4 qu = *(const device uint4*)(wu + wrow * KW + kk / 8);
                ag += e8m0_half(sg[wrow * KS + kk / 32]) * dotfp4_lut(qg, xv, lut);
                au += e8m0_half(su[wrow * KS + kk / 32]) * dotfp4_lut(qu, xv, lut);
            }}
            {red}
            if (sub == 0) act[item] = bfloat16_t(swiglu_oai_bf(rbf(rbf(ag) + float(bg[wrow])), rbf(rbf(au) + float(bu[wrow]))));
        }}""".replace("HEADMARK", _items_head(dyn))
    return OpDef(f"moe_gu_mx_k{K}_g{gs}{'_dy' if dyn else ''}{f'_a{_q4.ACT}' if _q4.ACT != 32 else ''}", bufs, [], body, _dev())


def moe_down_mx(K, N, topk=4, gs=16, dyn=False):
    """ys[j, r] = bf16(bf16(down_e[r] . act[j]) + bd_e[r]) for the top-k experts. MXFP4 weights."""
    bufs = [("w", "u32", "r"), ("sc", "u8", "r"), ("bz", "bf16", "r"), ("act", "bf16", "r"), ("idx", "u32", "r")] + \
           ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("ys", "bf16", "w")]
    red = "".join(f"acc += simd_shuffle_xor(acc, ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    body = f"""
        constexpr uint K = {K}, N = {N}, GS = {gs}, KW = K / 8, KS = K / 32, WPS = 32 / GS, TOPK = {topk}, ACT = {_q4.ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        threadgroup float2* lut = (threadgroup float2*)tgmem;
        build_fp4_lut(lut, tid, TPG);
        HEADMARK
            const uint j = item / N, row = item % N;
            const size_t wrow = size_t(idx[j]) * N + row;
            float acc = 0.0f;
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                float xv[32];
                load32(act + j * K, kk, xv);
                const uint4 q = *(const device uint4*)(w + wrow * KW + kk / 8);
                acc += e8m0_half(sc[wrow * KS + kk / 32]) * dotfp4_lut(q, xv, lut);
            }}
            {red}
            if (sub == 0) ys[item] = bfloat16_t(rbf(acc) + float(bz[wrow]));
        }}""".replace("HEADMARK", _items_head(dyn))
    return OpDef(f"moe_down_mx_k{K}_g{gs}{'_dy' if dyn else ''}{f'_a{_q4.ACT}' if _q4.ACT != 32 else ''}", bufs, [], body, _dev())


def router_q8(K, N):
    """lg[r] = bf16(bf16(W[r] . x) + b[r]) with 8-bit affine weights (group 64, bf16 scale + bias); one simdgroup per row."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("bz", "bf16", "r"), ("x", "bf16", "r"), ("lg", "bf16", "w")]
    body = f"""
        constexpr uint K = {K}, KW = K / 4, KG = K / 64;
        for (uint r = gsg; r < {N}; r += nsg) {{
            float acc = 0.0f;
            for (uint wi = lane; wi < KW; wi += 32) {{
                const uint wd = w[size_t(r) * KW + wi];
                const uint k0 = wi * 4;
                const float s = float(sc[r * KG + k0 / 64]), b = float(bi[r * KG + k0 / 64]);
                const uint2 xr = *(const device uint2*)(x + k0);
                acc += (s * float(wd & 0xFFu) + b) * bf_lo(xr.x) + (s * float((wd >> 8) & 0xFFu) + b) * bf_hi(xr.x)
                     + (s * float((wd >> 16) & 0xFFu) + b) * bf_lo(xr.y) + (s * float(wd >> 24) + b) * bf_hi(xr.y);
            }}
            acc = simd_sum(acc);
            if (lane == 0) lg[r] = bfloat16_t(rbf(acc) + float(bz[r]));
        }}"""
    return OpDef(f"router_q8_k{K}_n{N}", bufs, [], body, DEVICE)


# top-k of E = 32 router logits (ties to the lower index), softmax over the k selected values (fp32, rounded to bf16)
def route_top(E=32, k=4):
    assert E == 32
    body = f"""
        if (tg == 0 && sgi == 0) {{
            float v = float(lg[lane]);
            float myw = 0.0f; uint myi = 0;
            float top = 0.0f;
            for (uint r = 0; r < {k}; r++) {{
                const float tv = simd_max(v);
                const uint win = simd_min(v == tv ? lane : 32u);
                if (r == 0) top = tv;
                if (lane == r) {{ myw = tv; myi = win; }}
                if (lane == win) v = -INFINITY;
            }}
            const float e = lane < {k} ? metal::precise::exp(myw - top) : 0.0f;
            const float sm = simd_sum(e);
            if (lane < {k}) {{ idx[lane] = myi; wts[lane] = rbf(e / sm); }}
        }}"""
    return OpDef(f"route_top{k}", [("lg", "bf16", "r"), ("idx", "u32", "w"), ("wts", "f32", "w")], [], body, DEVICE)


# h += bf16(sum_j bf16(ys[j] * w_j))   (no shared expert)
MOE_COMBINE2 = OpDef(
    "moe_combine2", [("ys", "bf16", "r"), ("wts", "f32", "r"), ("h", "bf16", "rw")], [("N", "u"), ("K", "u")],
    """
        for (uint c = tg * TPG + tid; c < N; c += G * TPG) {
            float m = 0.0f;
            for (uint j = 0; j < K; j++) m += rbf(float(ys[j * N + c]) * wts[j]);
            h[c] = bfloat16_t(float(h[c]) + rbf(m));
        }""", DEVICE)


# ---------------------------------------------------------------- attention (head dim 64, sinks, sliding window, YaRN)
def qkv_rope(hq, hkv, hd=64):
    """q, k: x * mscale (bf16) then rotary (non-traditional, pairs (i, i + hd/2), theta = pos * invf[i]); v copied. One simdgroup per
    head vector. k, v go to the cache at st[0]."""
    epl = hd // 32
    pl = hd // 2 // epl
    bufs = [("qb", "bf16", "r"), ("kb", "bf16", "r"), ("vb", "bf16", "r"), ("invf", "f32", "r"), ("st", "i32", "r"),
            ("qo", "bf16", "w"), ("kc", "bf16", "rw"), ("vc", "bf16", "rw")]
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv}, HD = {hd}, EPL = {epl};
        const uint it = gsg;
        if (it < HQ + 2 * HKV) {{
            const uint pos = uint(st[0]);
            const device bfloat16_t* src = it < HQ ? qb + it * HD : it < HQ + HKV ? kb + (it - HQ) * HD : vb + (it - HQ - HKV) * HD;
            float a[EPL];
            for (int e = 0; e < EPL; e++) a[e] = float(src[lane * EPL + e]);
            if (it < HQ + HKV) {{
                for (int e = 0; e < EPL; e++) a[e] = rbf(a[e] * mscale);
                float p[EPL];
                for (int e = 0; e < EPL; e++) p[e] = simd_shuffle_xor(a[e], ushort({pl}));
                for (int e = 0; e < EPL; e++) {{
                    const uint i = (lane * EPL + e) % (HD / 2);
                    const float ang = float(pos) * invf[i];
                    const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
                    a[e] = (lane * EPL < HD / 2) ? a[e] * c - p[e] * s : a[e] * c + p[e] * s;
                }}
            }}
            if (it < HQ) {{
                for (int e = 0; e < EPL; e++) qo[it * HD + lane * EPL + e] = bfloat16_t(a[e]);
            }} else {{
                const uint kvh = it < HQ + HKV ? it - HQ : it - HQ - HKV;
                device bfloat16_t* dst = (it < HQ + HKV ? kc : vc) + (size_t(kvh) * cap + pos) * HD;
                for (int e = 0; e < EPL; e++) dst[lane * EPL + e] = bfloat16_t(a[e]);
            }}
        }}"""
    return OpDef(f"qkv_rope_{hq}_{hkv}_{hd}", bufs, [("cap", "u"), ("mscale", "f")], body)


def attn_p1(hq, hkv, hd=64, ch=32, kb=2, gsplit=1):
    """Pass 1 over key chunks [lo, pos]: lo = max(0, pos + 1 - win) when win > 0 (sliding window incl. the current key), else 0.
    Partials are indexed by the absolute chunk number c (chunks below lo / c0 are skipped)."""
    epl = hd // 32
    ldt = {2: "uint", 4: "uint2", 8: "uint4"}[epl]
    bufs = [("q", "bf16", "r"), ("kc", "bf16", "r"), ("vc", "bf16", "r"), ("st", "i32", "r"),
            ("po", "f32", "w"), ("pm", "f32", "w"), ("pl", "f32", "w")]
    unpack = "kf[b][0] = bf_lo(kr[b]); kf[b][1] = bf_hi(kr[b]); vf[b][0] = bf_lo(vr[b]); vf[b][1] = bf_hi(vr[b]);" if epl == 2 else \
        "for (int w = 0; w < EPL / 2; w++) { kf[b][2 * w] = bf_lo(kr[b][w]); kf[b][2 * w + 1] = bf_hi(kr[b][w]); vf[b][2 * w] = bf_lo(vr[b][w]); vf[b][2 * w + 1] = bf_hi(vr[b][w]); }"
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv}, HD = {hd}, EPL = {epl}, CH = {ch}, KB = {kb}, GS = {gsplit}, GQ = HQ / HKV / GS;
        const float scale = rsqrt(float(HD));
        const uint pos = uint(st[0]), end_all = pos + 1;
        const uint lo = (win > 0 && end_all > win) ? end_all - win : 0u;
        const uint c0 = lo / CH, NS = (end_all + CH - 1) / CH - c0;
        for (uint it = gsg; it < HKV * NS * GS; it += nsg) {{
            const uint kvh = it / (NS * GS), c = c0 + (it / GS) % NS, gsi = it % GS;
            float qv[GQ][EPL], m[GQ], l[GQ], o[GQ][EPL];
            for (uint g = 0; g < GQ; g++) {{
                for (int e = 0; e < EPL; e++) {{ qv[g][e] = scale * float(q[((kvh * GS + gsi) * GQ + g) * HD + lane * EPL + e]); o[g][e] = 0.0f; }}
                m[g] = -INFINITY; l[g] = 0.0f;
            }}
            const uint ja = max(c * CH, lo), j1 = min(c * CH + CH, end_all);
            const device bfloat16_t* kb_ = kc + size_t(kvh) * cap * HD + lane * EPL;
            const device bfloat16_t* vb_ = vc + size_t(kvh) * cap * HD + lane * EPL;
            for (uint j0 = ja; j0 < j1; j0 += KB) {{
                {ldt} kr[KB], vr[KB];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);   // padding keys repeat the last one and are masked below
                    kr[b] = *(const device {ldt}*)(kb_ + size_t(j) * HD);
                    vr[b] = *(const device {ldt}*)(vb_ + size_t(j) * HD);
                }}
                float kf[KB][EPL], vf[KB][EPL];
                for (uint b = 0; b < KB; b++) {{ {unpack} }}
                for (uint g = 0; g < GQ; g++) {{
                    float sc[KB];
                    for (uint b = 0; b < KB; b++) {{
                        float s = 0.0f;
                        for (int e = 0; e < EPL; e++) s += qv[g][e] * kf[b][e];
                        sc[b] = simd_sum(s);
                        if (j0 + b >= j1) sc[b] = -INFINITY;
                    }}
                    float mn = m[g];
                    for (uint b = 0; b < KB; b++) mn = max(mn, sc[b]);
                    const float f = metal::precise::exp(m[g] - mn);
                    float lsum = l[g] * f;
                    for (int e = 0; e < EPL; e++) o[g][e] *= f;
                    for (uint b = 0; b < KB; b++) {{
                        const float pe = metal::precise::exp(sc[b] - mn);
                        lsum += pe;
                        for (int e = 0; e < EPL; e++) o[g][e] += pe * vf[b][e];
                    }}
                    l[g] = lsum; m[g] = mn;
                }}
            }}
            for (uint g = 0; g < GQ; g++) {{
                const uint h = (kvh * GS + gsi) * GQ + g;
                for (int e = 0; e < EPL; e++) po[(size_t(h) * NSMAX + c) * HD + lane * EPL + e] = o[g][e];
                if (lane == 0) {{ pm[h * NSMAX + c] = m[g]; pl[h * NSMAX + c] = l[g]; }}
            }}
        }}"""
    return OpDef(f"attn_p1s_{hq}_{hkv}_{hd}_{ch}_{kb}_{gsplit}", bufs, [("cap", "u"), ("NSMAX", "u"), ("win", "u")], body)


def attn_p2(hq, hd=64, ch=32, sinks=True):
    """Merge chunk partials (same chunk range as pass 1), with the per-head sink logit when `sinks`: the sink adds exp(sink - m) to the
    softmax denominator and contributes no value. out = bf16(o / l)."""
    epl = hd // 32
    bufs = [("po", "f32", "r"), ("pm", "f32", "r"), ("pl", "f32", "r")] + ([("sinks", "bf16", "r")] if sinks else []) + [("st", "i32", "r"), ("out", "bf16", "w")]
    body = f"""
        constexpr uint HQ = {hq}, HD = {hd}, EPL = {epl}, CH = {ch};
        const uint end_all = uint(st[0]) + 1;
        const uint lo = (win > 0 && end_all > win) ? end_all - win : 0u;
        const uint c0 = lo / CH, c1 = (end_all + CH - 1) / CH;
        for (uint h = gsg; h < HQ; h += nsg) {{
            const float sk = {"float(sinks[h])" if sinks else "-INFINITY"};
            float mm = sk;
            for (uint i = c0; i < c1; i++) mm = max(mm, pm[h * NSMAX + i]);
            float ll = {"metal::precise::exp(sk - mm)" if sinks else "0.0f"}, o[EPL];
            for (int e = 0; e < EPL; e++) o[e] = 0.0f;
            for (uint i = c0; i < c1; i++) {{
                const float f = metal::precise::exp(pm[h * NSMAX + i] - mm);
                ll += pl[h * NSMAX + i] * f;
                for (int e = 0; e < EPL; e++) o[e] += po[(size_t(h) * NSMAX + i) * HD + lane * EPL + e] * f;
            }}
            for (int e = 0; e < EPL; e++) out[h * HD + lane * EPL + e] = bfloat16_t(o[e] / ll);
        }}"""
    return OpDef(f"attn_p2{'s' if sinks else 'n'}_{hq}_{hd}_{ch}", bufs, [("NSMAX", "u"), ("win", "u")], body)
