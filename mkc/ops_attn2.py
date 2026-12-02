"""Generic decode attention ops (batch 1, GQA): head dim `hd` (a lane owns hd / 32 dims), partial RoPE over the first
`rot` dims (pairs (i, i + rot / 2)), optional output gate (Qwen3.5: q_proj emits [query | gate] per head).
`st` (int32): [0] position of the token being decoded, [1] token id, [2] tokens emitted. KV cache: bf16 [n_kv, cap, hd]."""

from .core import OpDef


def _ld(epl):
    return {4: ("uint2", 8), 8: ("uint4", 16)}[epl]


def qkv_post(hq, hkv, hd=128, rot=None, gate=False):
    """q: rmsnorm(q_norm) + rope -> qo; k: rmsnorm(k_norm) + rope -> cache[pos]; v -> cache[pos]. One simdgroup per head vector.
    gate: qb is [hq, 2 * hd] ([query | gate] per head)."""
    rot = rot or hd
    epl = hd // 32
    bufs = [("qb", "bf16", "r"), ("kb", "bf16", "r"), ("vb", "bf16", "r"), ("qn", "bf16", "r"), ("kn", "bf16", "r"),
            ("st", "i32", "r"), ("qo", "bf16", "w"), ("kc", "bf16", "rw"), ("vc", "bf16", "rw")]
    qstride = 2 * hd if gate else hd
    # the lanes owning dims < rot hold pairs (i, i + rot / 2): partner lane = lane ^ (rot / 2 / epl)
    pl = rot // 2 // epl
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv}, HD = {hd}, EPL = {epl}, ROT = {rot};
        const uint it = gsg;
        if (it < HQ + 2 * HKV) {{
            const uint pos = uint(st[0]);
            const device bfloat16_t* src = it < HQ ? qb + it * {qstride} : it < HQ + HKV ? kb + (it - HQ) * HD : vb + (it - HQ - HKV) * HD;
            float a[EPL];
            for (int e = 0; e < EPL; e++) a[e] = float(src[lane * EPL + e]);
            if (it < HQ + HKV) {{
                const device bfloat16_t* nw = it < HQ ? qn : kn;
                float ss = 0.0f;
                for (int e = 0; e < EPL; e++) ss += a[e] * a[e];
                const float rn = metal::precise::rsqrt(simd_sum(ss) / float(HD) + eps);
                for (int e = 0; e < EPL; e++) a[e] = rbf(float(nw[lane * EPL + e]) * rbf(a[e] * rn));
                float p[EPL];
                for (int e = 0; e < EPL; e++) p[e] = simd_shuffle_xor(a[e], ushort({pl}));
                if (lane * EPL < ROT) {{
                    for (int e = 0; e < EPL; e++) {{
                        const uint i = (lane * EPL + e) % (ROT / 2);
                        const float ang = float(pos) * metal::exp2(-(float(i) / float(ROT / 2)) * lbase);
                        const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
                        a[e] = (lane * EPL < ROT / 2) ? a[e] * c - p[e] * s : a[e] * c + p[e] * s;
                    }}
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
    return OpDef(f"qkv_post_{hq}_{hkv}_{hd}_{rot}_{int(gate)}", bufs, [("cap", "u"), ("eps", "f"), ("lbase", "f")], body)


def attn_p1(hq, hkv, hd=128, ch=32, kb=2, gsplit=1):
    """Pass 1: per (kv head, key chunk) simdgroup: online-softmax partials (m, l, o[hd]) for the GQ q heads that share the
    kv head, over `ch` keys, `kb` keys' loads in flight per step. gsplit: split the GQA group over that many simdgroups
    (more parallelism for few kv heads; each re-reads the chunk's K / V, mostly from cache)."""
    epl = hd // 32
    ldt, _ = _ld(epl)
    bufs = [("q", "bf16", "r"), ("kc", "bf16", "r"), ("vc", "bf16", "r"), ("st", "i32", "r"),
            ("po", "f32", "w"), ("pm", "f32", "w"), ("pl", "f32", "w")]
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv}, HD = {hd}, EPL = {epl}, CH = {ch}, KB = {kb}, GS = {gsplit}, GQ = HQ / HKV / GS;
        const float scale = rsqrt(float(HD));
        const uint pos = uint(st[0]), end_all = pos + 1, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < HKV * NS * GS; it += nsg) {{
            const uint kvh = it / (NS * GS), c = (it / GS) % NS, gsi = it % GS;
            float qv[GQ][EPL], m[GQ], l[GQ], o[GQ][EPL];
            for (uint g = 0; g < GQ; g++) {{
                for (int e = 0; e < EPL; e++) {{ qv[g][e] = scale * float(q[((kvh * GS + gsi) * GQ + g) * HD + lane * EPL + e]); o[g][e] = 0.0f; }}
                m[g] = -INFINITY; l[g] = 0.0f;
            }}
            const uint j1 = min(c * CH + CH, end_all);
            const device bfloat16_t* kb_ = kc + size_t(kvh) * cap * HD + lane * EPL;
            const device bfloat16_t* vb_ = vc + size_t(kvh) * cap * HD + lane * EPL;
            for (uint j0 = c * CH; j0 < j1; j0 += KB) {{
                {ldt} kr[KB], vr[KB];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);   // padding keys repeat the last one and are masked below
                    kr[b] = *(const device {ldt}*)(kb_ + size_t(j) * HD);
                    vr[b] = *(const device {ldt}*)(vb_ + size_t(j) * HD);
                }}
                float kf[KB][EPL], vf[KB][EPL];
                for (uint b = 0; b < KB; b++) {{
                    for (int w = 0; w < EPL / 2; w++) {{
                        kf[b][2 * w] = bf_lo(kr[b][w]); kf[b][2 * w + 1] = bf_hi(kr[b][w]);
                        vf[b][2 * w] = bf_lo(vr[b][w]); vf[b][2 * w + 1] = bf_hi(vr[b][w]);
                    }}
                }}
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
    return OpDef(f"attn_p1_{hq}_{hkv}_{hd}_{ch}_{kb}_{gsplit}", bufs, [("cap", "u"), ("NSMAX", "u")], body)


def attn_p2(hq, hd=128, ch=32, gate=False, gstride=0):
    """Pass 2: merge the chunk partials of each q head -> bf16(o / l); gate: * sigmoid(gate_h) (gate read from `gt`,
    row stride `gstride` per head)."""
    epl = hd // 32
    bufs = [("po", "f32", "r"), ("pm", "f32", "r"), ("pl", "f32", "r"), ("st", "i32", "r")] + \
           ([("gt", "bf16", "r")] if gate else []) + [("out", "bf16", "w")]
    body = f"""
        constexpr uint HQ = {hq}, HD = {hd}, EPL = {epl}, CH = {ch};
        const uint NS = (uint(st[0]) + 1 + CH - 1) / CH;
        for (uint h = gsg; h < HQ; h += nsg) {{
            float mm = -INFINITY;
            for (uint i = 0; i < NS; i++) mm = max(mm, pm[h * NSMAX + i]);
            float ll = 0.0f, o[EPL];
            for (int e = 0; e < EPL; e++) o[e] = 0.0f;
            for (uint i = 0; i < NS; i++) {{
                const float f = metal::precise::exp(pm[h * NSMAX + i] - mm);
                ll += pl[h * NSMAX + i] * f;
                for (int e = 0; e < EPL; e++) o[e] += po[(size_t(h) * NSMAX + i) * HD + lane * EPL + e] * f;
            }}
            for (int e = 0; e < EPL; e++) {{
                float v = rbf(o[e] / ll);
                {f"v = v * sigmoid_bf(float(gt[h * {gstride} + lane * EPL + e]));" if gate else ""}
                out[h * HD + lane * EPL + e] = bfloat16_t(v);
            }}
        }}"""
    from .ops_q4 import DEVICE
    return OpDef(f"attn_p2_{hq}_{hd}_{ch}_{int(gate)}", bufs, [("NSMAX", "u")], body, DEVICE if gate else "")
