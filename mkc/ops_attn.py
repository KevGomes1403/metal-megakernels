"""Decode attention ops (batch 1, GQA, head dim 128 or 64): qk-norm + RoPE + KV write, split-key attention, merge.
State `st` (int32): [0] position of the token being decoded, [1] its token id, [2] tokens emitted.
KV cache: bf16 [n_kv, cap, DH]. A lane owns E = DH / 32 of a head's DH dims."""

from .core import OpDef

DH = 128


def key_load(E):
    """(packed type of the E bf16 values a lane reads of one key, MSL unpacking kr[b] / vr[b] into kf[b] / vf[b])."""
    def un(dst, src):
        parts = [f"{src}[b].x", f"{src}[b].y"] if E == 4 else [f"{src}[b]"]
        return " ".join(f"{dst}[b][{2 * i}] = bf_lo({p}); {dst}[b][{2 * i + 1}] = bf_hi({p});" for i, p in enumerate(parts))
    return ("uint2" if E == 4 else "uint"), un("kf", "kr"), un("vf", "vr")


def rope_angle(freqs, dh=128):
    """MSL for the rotation angle of pair i at position pos: theta^(-i/64) from lbase = log2(theta), or a table of inverse frequencies
    (`fq` f32 [DH / 2]) for rescaled schemes (Llama 3)."""
    return "float(pos) * fq[i]" if freqs else f"float(pos) * metal::exp2(-(float(i) / {dh // 2}.0f) * lbase)"


def qkv_post(hq, hkv, qknorm=True, freqs=False, dh=128):
    """q: [rmsnorm(q_norm)] + rope -> qo; k: [rmsnorm(k_norm)] + rope -> cache[pos]; v -> cache[pos]. One simdgroup per head vector.
    qknorm=False: no head norms (Qwen2, Llama, Mistral; qn / kn are then unused). freqs: see rope_angle."""
    E = dh // 32
    bufs = [("qb", "bf16", "r"), ("kb", "bf16", "r"), ("vb", "bf16", "r"), ("qn", "bf16", "r"), ("kn", "bf16", "r"),
            ("st", "i32", "r"), ("qo", "bf16", "w"), ("kc", "bf16", "rw"), ("vc", "bf16", "rw")]
    if freqs:
        bufs.append(("fq", "f32", "r"))
    norm = """const device bfloat16_t* nw = it < HQ ? qn : kn;
                float ss = 0.0f;
                for (int e = 0; e < {E}; e++) ss += a[e] * a[e];
                const float rn = metal::precise::rsqrt(simd_sum(ss) / {dh}.0f + eps);
                for (int e = 0; e < {E}; e++) a[e] = rbf(float(nw[lane * {E} + e]) * rbf(a[e] * rn));""".replace("{E}", str(E)).replace("{dh}", str(dh)) if qknorm else ""
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv};
        const uint it = gsg;
        if (it < HQ + 2 * HKV) {{
            const uint pos = uint(st[0]);
            const device bfloat16_t* src = it < HQ ? qb + it * {dh} : it < HQ + HKV ? kb + (it - HQ) * {dh} : vb + (it - HQ - HKV) * {dh};
            float a[{E}];
            for (int e = 0; e < {E}; e++) a[e] = float(src[lane * {E} + e]);
            if (it < HQ + HKV) {{
                {norm}
                float p[{E}];
                for (int e = 0; e < {E}; e++) p[e] = simd_shuffle_xor(a[e], ushort(16));
                float o[{E}];
                for (int e = 0; e < {E}; e++) {{
                    const uint i = (lane % 16) * {E} + e;
                    const float ang = {rope_angle(freqs, dh)};
                    const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
                    o[e] = lane < 16 ? a[e] * c - p[e] * s : a[e] * c + p[e] * s;
                }}
                for (int e = 0; e < {E}; e++) a[e] = o[e];
            }}
            if (it < HQ) {{
                for (int e = 0; e < {E}; e++) qo[it * {dh} + lane * {E} + e] = bfloat16_t(a[e]);
            }} else {{
                const uint kvh = it < HQ + HKV ? it - HQ : it - HQ - HKV;
                device bfloat16_t* dst = (it < HQ + HKV ? kc : vc) + (size_t(kvh) * cap + pos) * {dh};
                for (int e = 0; e < {E}; e++) dst[lane * {E} + e] = bfloat16_t(a[e]);
            }}
        }}"""
    return OpDef(f"qkv_post_{hq}_{hkv}" + ("" if qknorm else "_raw") + ("_fq" if freqs else "") + (f"_d{dh}" if dh != 128 else ""), bufs, [("cap", "u"), ("eps", "f"), ("lbase", "f")], body)


def chunk_len(expr, ch, nsl):
    """MSL for the key-chunk length of a query with `expr` visible keys: `ch`, doubled until there are at most `nsl` chunks (nsl = 0:
    fixed). Every chunk writes and re-reads a 128-float partial per q head, so long contexts want long chunks while short ones want
    many short ones to keep the simdgroups busy. The length depends only on the position, so step and verify rows chunk alike."""
    if not nsl:
        return f"{ch}"
    q = f"(({expr}) - 1) / ({ch} * {nsl})"
    return f"({ch}u << (({expr}) > {ch} * {nsl} ? 32u - clz({q}) : 0u))"


def attn_p1(hq, hkv, ch=32, kb=4, nsl=0, qs=1, dh=128):
    """Pass 1: per (kv head, key chunk) simdgroup: online-softmax partials (m, l, o[128]) for the GQ q heads that
    share the kv head, over `ch` keys, `kb` keys' loads in flight per step (one pass over each K / V row for the
    whole GQA group). qs > 1: the group's queries are split over qs items (K / V read qs times, qs times the items): for few
    kv heads with many q heads each (e.g. 2 x 6), where one item per kv head and chunk leaves most simdgroups idle. Queries are
    independent, so the results do not depend on qs."""
    E = dh // 32
    VT, unk, unv = key_load(E)
    scale = {128: "0.08838834764831845f", 64: "0.125f"}[dh]
    bufs = [("q", "bf16", "r"), ("kc", "bf16", "r"), ("vc", "bf16", "r"), ("st", "i32", "r"),
            ("po", "f32", "w"), ("pm", "f32", "w"), ("pl", "f32", "w")]
    body = f"""
        constexpr uint HQ = {hq}, HKV = {hkv}, KB = {kb}, GQ = HQ / HKV, QS = {qs}, Q = (GQ + QS - 1) / QS;
        const uint pos = uint(st[0]), end_all = pos + 1;
        const uint CH = {chunk_len("end_all", ch, nsl)}, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < HKV * NS * QS; it += nsg) {{
            const uint kvh = (it / QS) / NS, c = (it / QS) % NS, q0 = (it % QS) * Q;
            float qv[Q][{E}], m[Q], l[Q], o[Q][{E}];
            for (uint g = 0; g < Q; g++) {{
                for (int e = 0; e < {E}; e++) {{ qv[g][e] = {scale} * float(q[(kvh * GQ + min(q0 + g, GQ - 1)) * {dh} + lane * {E} + e]); o[g][e] = 0.0f; }}
                m[g] = -INFINITY; l[g] = 0.0f;
            }}
            const uint j1 = min(c * CH + CH, end_all);
            const device bfloat16_t* kb_ = kc + size_t(kvh) * cap * {dh} + lane * {E};
            const device bfloat16_t* vb_ = vc + size_t(kvh) * cap * {dh} + lane * {E};
            for (uint j0 = c * CH; j0 < j1; j0 += KB) {{
                {VT} kr[KB], vr[KB];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);   // padding keys repeat the last one and are masked below
                    kr[b] = *(const device {VT}*)(kb_ + size_t(j) * {dh});
                    vr[b] = *(const device {VT}*)(vb_ + size_t(j) * {dh});
                }}
                float kf[KB][{E}], vf[KB][{E}];
                for (uint b = 0; b < KB; b++) {{
                    {unk}
                    {unv}
                }}
                for (uint g = 0; g < Q; g++) {{
                    float sc[KB];
                    for (uint b = 0; b < KB; b++) {{
                        float s = 0.0f;
                        for (int e = 0; e < {E}; e++) s += qv[g][e] * kf[b][e];
                        sc[b] = simd_sum(s);
                        if (j0 + b >= j1) sc[b] = -INFINITY;
                    }}
                    float mn = m[g];
                    for (uint b = 0; b < KB; b++) mn = max(mn, sc[b]);
                    const float f = metal::precise::exp(m[g] - mn);
                    float lsum = l[g] * f;
                    for (int e = 0; e < {E}; e++) o[g][e] *= f;
                    for (uint b = 0; b < KB; b++) {{
                        const float pe = metal::precise::exp(sc[b] - mn);
                        lsum += pe;
                        for (int e = 0; e < {E}; e++) o[g][e] += pe * vf[b][e];
                    }}
                    l[g] = lsum; m[g] = mn;
                }}
            }}
            for (uint g = 0; g < Q && q0 + g < GQ; g++) {{
                const uint h = kvh * GQ + q0 + g;
                for (int e = 0; e < {E}; e++) po[(size_t(h) * NSMAX + c) * {dh} + lane * {E} + e] = o[g][e];
                if (lane == 0) {{ pm[h * NSMAX + c] = m[g]; pl[h * NSMAX + c] = l[g]; }}
            }}
        }}"""
    return OpDef(f"attn_p1_{hq}_{hkv}_{ch}_{kb}" + (f"_n{nsl}" if nsl else "") + (f"_q{qs}" if qs > 1 else "") + (f"_d{dh}" if dh != 128 else ""), bufs, [("cap", "u"), ("NSMAX", "u")], body)


def attn_p2(hq, ch=64, nsl=0, dh=128):
    """Pass 2: merge the chunk partials of each q head -> bf16(o / l)."""
    E = dh // 32
    bufs = [("po", "f32", "r"), ("pm", "f32", "r"), ("pl", "f32", "r"), ("st", "i32", "r"), ("out", "bf16", "w")]
    body = f"""
        constexpr uint HQ = {hq};
        const uint end_all = uint(st[0]) + 1, CH = {chunk_len("end_all", ch, nsl)}, NS = (end_all + CH - 1) / CH;
        for (uint h = gsg; h < HQ; h += nsg) {{
            float mm = -INFINITY;
            for (uint i = 0; i < NS; i++) mm = max(mm, pm[h * NSMAX + i]);
            float ll = 0.0f, o[{E}] = {{}};
            for (uint i = 0; i < NS; i++) {{
                const float f = metal::precise::exp(pm[h * NSMAX + i] - mm);
                ll += pl[h * NSMAX + i] * f;
                for (int e = 0; e < {E}; e++) o[e] += po[(size_t(h) * NSMAX + i) * {dh} + lane * {E} + e] * f;
            }}
            for (int e = 0; e < {E}; e++) out[h * {dh} + lane * {E} + e] = bfloat16_t(o[e] / ll);
        }}"""
    return OpDef(f"attn_p2_{hq}_{ch}" + (f"_n{nsl}" if nsl else "") + (f"_d{dh}" if dh != 128 else ""), bufs, [("NSMAX", "u")], body)
