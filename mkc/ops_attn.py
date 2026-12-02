"""Decode attention ops (batch 1, GQA, head dim 128): qk-norm + RoPE + KV write, split-key attention, merge.
State `st` (int32): [0] position of the token being decoded, [1] its token id, [2] tokens emitted.
KV cache: bf16 [n_kv, cap, 128]. A lane owns 4 of a head's 128 dims."""

from .core import OpDef

DH = 128


def qkv_post(hq, hkv):
    """q: rmsnorm(q_norm) + rope -> qo; k: rmsnorm(k_norm) + rope -> cache[pos]; v -> cache[pos]. One simdgroup per head vector."""
    bufs = [("qb", "bf16", "r"), ("kb", "bf16", "r"), ("vb", "bf16", "r"), ("qn", "bf16", "r"), ("kn", "bf16", "r"),
            ("st", "i32", "r"), ("qo", "bf16", "w"), ("kc", "bf16", "rw"), ("vc", "bf16", "rw")]
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv};
        const uint it = gsg;
        if (it < HQ + 2 * HKV) {{
            const uint pos = uint(st[0]);
            const device bfloat16_t* src = it < HQ ? qb + it * 128 : it < HQ + HKV ? kb + (it - HQ) * 128 : vb + (it - HQ - HKV) * 128;
            float a[4];
            for (int e = 0; e < 4; e++) a[e] = float(src[lane * 4 + e]);
            if (it < HQ + HKV) {{
                const device bfloat16_t* nw = it < HQ ? qn : kn;
                float ss = 0.0f;
                for (int e = 0; e < 4; e++) ss += a[e] * a[e];
                const float rn = metal::precise::rsqrt(simd_sum(ss) / 128.0f + eps);
                for (int e = 0; e < 4; e++) a[e] = rbf(float(nw[lane * 4 + e]) * rbf(a[e] * rn));
                float p[4];
                for (int e = 0; e < 4; e++) p[e] = simd_shuffle_xor(a[e], ushort(16));
                float o[4];
                for (int e = 0; e < 4; e++) {{
                    const uint i = (lane % 16) * 4 + e;
                    const float ang = float(pos) * metal::exp2(-(float(i) / 64.0f) * lbase);
                    const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
                    o[e] = lane < 16 ? a[e] * c - p[e] * s : a[e] * c + p[e] * s;
                }}
                for (int e = 0; e < 4; e++) a[e] = o[e];
            }}
            if (it < HQ) {{
                for (int e = 0; e < 4; e++) qo[it * 128 + lane * 4 + e] = bfloat16_t(a[e]);
            }} else {{
                const uint kvh = it < HQ + HKV ? it - HQ : it - HQ - HKV;
                device bfloat16_t* dst = (it < HQ + HKV ? kc : vc) + (size_t(kvh) * cap + pos) * 128;
                for (int e = 0; e < 4; e++) dst[lane * 4 + e] = bfloat16_t(a[e]);
            }}
        }}"""
    return OpDef(f"qkv_post_{hq}_{hkv}", bufs, [("cap", "u"), ("eps", "f"), ("lbase", "f")], body)


def attn_p1(hq, hkv, ch=32, kb=4):
    """Pass 1: per (kv head, key chunk) simdgroup: online-softmax partials (m, l, o[128]) for the GQ q heads that
    share the kv head, over `ch` keys, `kb` keys' loads in flight per step (one pass over each K / V row for the
    whole GQA group)."""
    bufs = [("q", "bf16", "r"), ("kc", "bf16", "r"), ("vc", "bf16", "r"), ("st", "i32", "r"),
            ("po", "f32", "w"), ("pm", "f32", "w"), ("pl", "f32", "w")]
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv}, CH = {ch}, KB = {kb}, GQ = HQ / HKV;
        const uint pos = uint(st[0]), end_all = pos + 1, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < HKV * NS; it += nsg) {{
            const uint kvh = it / NS, c = it % NS;
            float qv[GQ][4], m[GQ], l[GQ], o[GQ][4];
            for (uint g = 0; g < GQ; g++) {{
                for (int e = 0; e < 4; e++) {{ qv[g][e] = 0.08838834764831845f * float(q[(kvh * GQ + g) * 128 + lane * 4 + e]); o[g][e] = 0.0f; }}
                m[g] = -INFINITY; l[g] = 0.0f;
            }}
            const uint j1 = min(c * CH + CH, end_all);
            const device bfloat16_t* kb_ = kc + size_t(kvh) * cap * 128 + lane * 4;
            const device bfloat16_t* vb_ = vc + size_t(kvh) * cap * 128 + lane * 4;
            for (uint j0 = c * CH; j0 < j1; j0 += KB) {{
                uint2 kr[KB], vr[KB];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);   // padding keys repeat the last one and are masked below
                    kr[b] = *(const device uint2*)(kb_ + size_t(j) * 128);
                    vr[b] = *(const device uint2*)(vb_ + size_t(j) * 128);
                }}
                float kf[KB][4], vf[KB][4];
                for (uint b = 0; b < KB; b++) {{
                    kf[b][0] = bf_lo(kr[b].x); kf[b][1] = bf_hi(kr[b].x); kf[b][2] = bf_lo(kr[b].y); kf[b][3] = bf_hi(kr[b].y);
                    vf[b][0] = bf_lo(vr[b].x); vf[b][1] = bf_hi(vr[b].x); vf[b][2] = bf_lo(vr[b].y); vf[b][3] = bf_hi(vr[b].y);
                }}
                for (uint g = 0; g < GQ; g++) {{
                    float sc[KB];
                    for (uint b = 0; b < KB; b++) {{
                        float s = 0.0f;
                        for (int e = 0; e < 4; e++) s += qv[g][e] * kf[b][e];
                        sc[b] = simd_sum(s);
                        if (j0 + b >= j1) sc[b] = -INFINITY;
                    }}
                    float mn = m[g];
                    for (uint b = 0; b < KB; b++) mn = max(mn, sc[b]);
                    const float f = metal::precise::exp(m[g] - mn);
                    float lsum = l[g] * f;
                    for (int e = 0; e < 4; e++) o[g][e] *= f;
                    for (uint b = 0; b < KB; b++) {{
                        const float pe = metal::precise::exp(sc[b] - mn);
                        lsum += pe;
                        for (int e = 0; e < 4; e++) o[g][e] += pe * vf[b][e];
                    }}
                    l[g] = lsum; m[g] = mn;
                }}
            }}
            for (uint g = 0; g < GQ; g++) {{
                const uint h = kvh * GQ + g;
                for (int e = 0; e < 4; e++) po[(size_t(h) * NSMAX + c) * 128 + lane * 4 + e] = o[g][e];
                if (lane == 0) {{ pm[h * NSMAX + c] = m[g]; pl[h * NSMAX + c] = l[g]; }}
            }}
        }}"""
    return OpDef(f"attn_p1_{hq}_{hkv}_{ch}_{kb}", bufs, [("cap", "u"), ("NSMAX", "u")], body)


def attn_p2(hq, ch=64):
    """Pass 2: merge the chunk partials of each q head -> bf16(o / l)."""
    bufs = [("po", "f32", "r"), ("pm", "f32", "r"), ("pl", "f32", "r"), ("st", "i32", "r"), ("out", "bf16", "w")]
    body = f"""
        constexpr uint HQ = {hq}, CH = {ch};
        const uint NS = (uint(st[0]) + 1 + CH - 1) / CH;
        for (uint h = gsg; h < HQ; h += nsg) {{
            float mm = -INFINITY;
            for (uint i = 0; i < NS; i++) mm = max(mm, pm[h * NSMAX + i]);
            float ll = 0.0f, o[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint i = 0; i < NS; i++) {{
                const float f = metal::precise::exp(pm[h * NSMAX + i] - mm);
                ll += pl[h * NSMAX + i] * f;
                for (int e = 0; e < 4; e++) o[e] += po[(size_t(h) * NSMAX + i) * 128 + lane * 4 + e] * f;
            }}
            for (int e = 0; e < 4; e++) out[h * 128 + lane * 4 + e] = bfloat16_t(o[e] / ll);
        }}"""
    return OpDef(f"attn_p2_{hq}_{ch}", bufs, [("NSMAX", "u")], body)
