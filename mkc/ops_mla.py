"""Multi-head latent attention (DeepSeek-style, as in GLM-4.7-Flash) decode ops, batch 1. Per layer the cache holds one latent vector
(kv_lora_rank, rms-normed) and one rotated k_pe (rope dims) per position, shared by all heads. At decode the nope part of q is absorbed
into the latent space (embed_q), attention runs over the latent (keys = values = latent), and the latent output is expanded per head
(unembed_out):  score = scale * q_lat . latent + bf16(bf16(scale * q_pe) . k_pe)."""

from .core import OpDef
from . import ops_q4 as _q4
from .ops_q4 import DEVICE


def head_gemv_q4(H, K, N, xstride, gs=2):
    """Per-head quantized GEMV: y[h * N + n] = bf16(W[h, n] . x[h * xstride : + K]) with W affine 4-bit [H, N, K] (rows h * N + n).
    gs lanes cooperate on a row (K / 32 must be a multiple of gs)."""
    assert K % (32 * gs) == 0 and K % 64 == 0
    red = "".join(f"acc += simd_shuffle_xor(acc, ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    body = f"""
        constexpr uint H = {H}, K = {K}, N = {N}, XS = {xstride}, GS = {gs}, KW = K / 8, KG = K / 64, WPS = 32 / GS, ACT = {_q4.ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        if (sgi < ACT) for (uint row = worker; row < H * N; row += nwork) {{
            const device bfloat16_t* xh = x + (row / N) * XS;
            float acc = 0.0f;
            for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                float xv[32];
                load32(xh, kk, xv);
                float sx = 0.0f;
                for (int i = 0; i < 32; i++) sx += xv[i];
                const uint4 q = *(const device uint4*)(w + size_t(row) * KW + kk / 8);
                acc += float(sc[size_t(row) * KG + kk / 64]) * dotq(q, xv) + float(bi[size_t(row) * KG + kk / 64]) * sx;
            }}
            {red}
            if (sub == 0) y[row] = bfloat16_t(acc);
        }}"""
    return OpDef(f"head_gemv_q4_{H}_{K}_{N}_{xstride}_g{gs}{f'_a{_q4.ACT}' if _q4.ACT != 32 else ''}",
                 [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("x", "bf16", "r"), ("y", "bf16", "w")], [], body, DEVICE)


def rope_store(H=20, QS=256, NOPE=192, ROPE=64, LAT=512):
    """After the projections: rope (traditional: adjacent pairs, theta = pos * 2^(-(i / (ROPE/2)) * log2 base)) on every head's q_pe ->
    qpe[h, ROPE] (already times `scale`, rounded to bf16) and on k_pe -> pc[pos]; the normed latent -> lc[pos]. One simdgroup per vector."""
    assert ROPE == 64 and LAT % 32 == 0
    epl = LAT // 32
    bufs = [("q", "bf16", "r"), ("kva", "bf16", "r"), ("kw", "bf16", "r"), ("st", "i32", "r"),
            ("qpe", "bf16", "w"), ("lc", "bf16", "rw"), ("pc", "bf16", "rw")]
    body = f"""
        constexpr uint H = {H}, QS = {QS}, NOPE = {NOPE}, ROPE = {ROPE}, LAT = {LAT}, EPL = {epl};
        const uint it = gsg, pos = uint(st[0]);
        if (it <= H) {{
            const device bfloat16_t* src = it < H ? q + it * QS + NOPE : kva + LAT;
            const float a = float(src[2 * lane]), b = float(src[2 * lane + 1]);
            const float ang = float(pos) * metal::exp2(-(float(lane) / float(ROPE / 2)) * log2base);
            const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            const float r0 = rbf(a * c - b * s), r1 = rbf(a * s + b * c);
            if (it < H) {{ qpe[it * ROPE + 2 * lane] = bfloat16_t(rbf(r0 * scale)); qpe[it * ROPE + 2 * lane + 1] = bfloat16_t(rbf(r1 * scale)); }}
            else {{ pc[size_t(pos) * ROPE + 2 * lane] = bfloat16_t(r0); pc[size_t(pos) * ROPE + 2 * lane + 1] = bfloat16_t(r1); }}
        }} else if (it == H + 1) {{   // kv_a layernorm of the latent: bf16(w * bf16(x * rsqrt(mean(x^2) + eps))) straight into the cache
            float v[EPL], ss = 0.0f;
            for (int e = 0; e < EPL; e++) {{ v[e] = float(kva[lane * EPL + e]); ss += v[e] * v[e]; }}
            const float rn = metal::precise::rsqrt(simd_sum(ss) / float(LAT) + eps);
            for (int e = 0; e < EPL; e++) lc[size_t(pos) * LAT + lane * EPL + e] = bfloat16_t(float(kw[lane * EPL + e]) * rbf(v[e] * rn));
        }}"""
    return OpDef(f"mla_rope_store_{H}", bufs, [("log2base", "f"), ("scale", "f"), ("eps", "f")], body, DEVICE)


def mla_p1(H=20, LAT=512, ROPE=64, ch=16, kb=2, gq=4):
    """Pass 1 over key chunks of CH positions [0, pos]. Item = (head group of gq heads, chunk); each lane owns LAT / 32 contiguous latent
    elements and 2 rope elements. Partials po[h, chunk, LAT], pm, pl as in the other attention ops."""
    epl = LAT // 32
    assert H % gq == 0 and epl == 16
    bufs = [("ql", "bf16", "r"), ("qpe", "bf16", "r"), ("lc", "bf16", "r"), ("pc", "bf16", "r"), ("st", "i32", "r"),
            ("po", "f32", "w"), ("pm", "f32", "w"), ("pl", "f32", "w")]
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, ROPE = {ROPE}, EPL = {epl}, CH = {ch}, KB = {kb}, GQ = {gq}, NHG = H / GQ;
        const uint pos = uint(st[0]), end_all = pos + 1, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < NHG * NS; it += nsg) {{
            const uint hg = it / NS, c = it % NS;
            float qv[GQ][EPL], qp[GQ][2], m[GQ], l[GQ], o[GQ][EPL];
            for (uint g = 0; g < GQ; g++) {{
                const uint h = hg * GQ + g;
                for (int e = 0; e < EPL; e++) {{ qv[g][e] = scale * float(ql[h * LAT + lane * EPL + e]); o[g][e] = 0.0f; }}
                qp[g][0] = float(qpe[h * ROPE + 2 * lane]); qp[g][1] = float(qpe[h * ROPE + 2 * lane + 1]);
                m[g] = -INFINITY; l[g] = 0.0f;
            }}
            const uint ja = c * CH, j1 = min(c * CH + CH, end_all);
            for (uint j0 = ja; j0 < j1; j0 += KB) {{
                float kf[KB][EPL], pk[KB][2];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);   // padding keys repeat the last one and are masked below
                    const device uint4* kp = (const device uint4*)(lc + size_t(j) * LAT + lane * EPL);
                    const uint4 k0 = kp[0], k1 = kp[1];
                    kf[b][0] = bf_lo(k0.x); kf[b][1] = bf_hi(k0.x); kf[b][2] = bf_lo(k0.y); kf[b][3] = bf_hi(k0.y);
                    kf[b][4] = bf_lo(k0.z); kf[b][5] = bf_hi(k0.z); kf[b][6] = bf_lo(k0.w); kf[b][7] = bf_hi(k0.w);
                    kf[b][8] = bf_lo(k1.x); kf[b][9] = bf_hi(k1.x); kf[b][10] = bf_lo(k1.y); kf[b][11] = bf_hi(k1.y);
                    kf[b][12] = bf_lo(k1.z); kf[b][13] = bf_hi(k1.z); kf[b][14] = bf_lo(k1.w); kf[b][15] = bf_hi(k1.w);
                    const uint pw = *(const device uint*)(pc + size_t(j) * ROPE + 2 * lane);
                    pk[b][0] = bf_lo(pw); pk[b][1] = bf_hi(pw);
                }}
                for (uint g = 0; g < GQ; g++) {{
                    float sc[KB];
                    for (uint b = 0; b < KB; b++) {{
                        float s1 = 0.0f;
                        for (int e = 0; e < EPL; e++) s1 += qv[g][e] * kf[b][e];
                        const float pe = rbf(simd_sum(qp[g][0] * pk[b][0] + qp[g][1] * pk[b][1]));
                        sc[b] = simd_sum(s1) + pe;
                        if (j0 + b >= j1) sc[b] = -INFINITY;
                    }}
                    float mn = m[g];
                    for (uint b = 0; b < KB; b++) mn = max(mn, sc[b]);
                    const float f = metal::precise::exp(m[g] - mn);
                    float lsum = l[g] * f;
                    for (int e = 0; e < EPL; e++) o[g][e] *= f;
                    for (uint b = 0; b < KB; b++) {{
                        const float pe_ = metal::precise::exp(sc[b] - mn);
                        lsum += pe_;
                        for (int e = 0; e < EPL; e++) o[g][e] += pe_ * kf[b][e];
                    }}
                    l[g] = lsum; m[g] = mn;
                }}
            }}
            for (uint g = 0; g < GQ; g++) {{
                const uint h = hg * GQ + g;
                for (int e = 0; e < EPL; e++) po[(size_t(h) * NSMAX + c) * LAT + lane * EPL + e] = o[g][e];
                if (lane == 0) {{ pm[h * NSMAX + c] = m[g]; pl[h * NSMAX + c] = l[g]; }}
            }}
        }}"""
    return OpDef(f"mla_p1_{H}_{LAT}_{ch}_{kb}_{gq}", bufs, [("NSMAX", "u"), ("scale", "f")], body)


# ---------------------------------------------------------------- stock-faithful (unfused bf16) attention
# mlx_lm decodes MLA through the unfused path (head dim 512 has no fused kernel): scores = bf16(bf16(q * scale) @ latent^T) + pe in bf16,
# softmax rounded to bf16, then bf16(probs @ latent). These four ops reproduce those roundings (accumulation order aside).
def mla_scores(H=20, LAT=512, ROPE=64, ch=16, kb=2, gq=4):
    """sc[h, j] = bf16(bf16(sum_i bf16(ql * scale)[i] * latent[j, i]) + pe[h, j]) with pe = bf16(qpe . k_pe[j]). Item = (head group, chunk)."""
    epl = LAT // 32
    assert H % gq == 0 and epl == 16
    bufs = [("ql", "bf16", "r"), ("qpe", "bf16", "r"), ("lc", "bf16", "r"), ("pc", "bf16", "r"), ("st", "i32", "r"), ("sc", "f32", "w")]
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, ROPE = {ROPE}, EPL = {epl}, CH = {ch}, KB = {kb}, GQ = {gq}, NHG = H / GQ;
        const uint pos = uint(st[0]), end_all = pos + 1, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < NHG * NS; it += nsg) {{
            const uint hg = it / NS, c = it % NS;
            float qv[GQ][EPL], qp[GQ][2];
            for (uint g = 0; g < GQ; g++) {{
                const uint h = hg * GQ + g;
                for (int e = 0; e < EPL; e++) qv[g][e] = rbf(float(ql[h * LAT + lane * EPL + e]) * scale);
                qp[g][0] = float(qpe[h * ROPE + 2 * lane]); qp[g][1] = float(qpe[h * ROPE + 2 * lane + 1]);
            }}
            const uint ja = c * CH, j1 = min(c * CH + CH, end_all);
            for (uint j0 = ja; j0 < j1; j0 += KB) {{
                float kf[KB][EPL], pk[KB][2];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);
                    const device uint4* kp = (const device uint4*)(lc + size_t(j) * LAT + lane * EPL);
                    const uint4 k0 = kp[0], k1 = kp[1];
                    kf[b][0] = bf_lo(k0.x); kf[b][1] = bf_hi(k0.x); kf[b][2] = bf_lo(k0.y); kf[b][3] = bf_hi(k0.y);
                    kf[b][4] = bf_lo(k0.z); kf[b][5] = bf_hi(k0.z); kf[b][6] = bf_lo(k0.w); kf[b][7] = bf_hi(k0.w);
                    kf[b][8] = bf_lo(k1.x); kf[b][9] = bf_hi(k1.x); kf[b][10] = bf_lo(k1.y); kf[b][11] = bf_hi(k1.y);
                    kf[b][12] = bf_lo(k1.z); kf[b][13] = bf_hi(k1.z); kf[b][14] = bf_lo(k1.w); kf[b][15] = bf_hi(k1.w);
                    const uint pw = *(const device uint*)(pc + size_t(j) * ROPE + 2 * lane);
                    pk[b][0] = bf_lo(pw); pk[b][1] = bf_hi(pw);
                }}
                for (uint g = 0; g < GQ; g++) {{
                    for (uint b = 0; b < KB; b++) {{
                        float s1 = 0.0f;
                        for (int e = 0; e < EPL; e++) s1 += qv[g][e] * kf[b][e];
                        const float pe = rbf(simd_sum(qp[g][0] * pk[b][0] + qp[g][1] * pk[b][1]));
                        const float s = rbf(rbf(simd_sum(s1)) + pe);
                        if (lane == 0 && j0 + b < j1) sc[size_t(hg * GQ + g) * cap + j0 + b] = s;
                    }}
                }}
            }}
        }}"""
    return OpDef(f"mla_scores_{H}_{LAT}_{ch}_{kb}_{gq}", bufs, [("cap", "u"), ("scale", "f")], body)


def mla_stats(H=20):
    """Per head: m = max_j sc[h, j]; rl = 1 / sum_j exp(sc - m)  (MLX's softmax multiplies exp(x - max) by the reciprocal normalizer)."""
    body = f"""
        const uint end_all = uint(st[0]) + 1;
        for (uint h = gsg; h < {H}; h += nsg) {{
            float m = -INFINITY;
            for (uint j = lane; j < end_all; j += 32) m = max(m, sc[size_t(h) * cap + j]);
            m = simd_max(m);
            float l = 0.0f;
            for (uint j = lane; j < end_all; j += 32) l += metal::precise::exp(sc[size_t(h) * cap + j] - m);
            l = simd_sum(l);
            if (lane == 0) {{ ms[2 * h] = m; ms[2 * h + 1] = 1.0f / l; }}
        }}"""
    return OpDef(f"mla_stats_{H}", [("sc", "f32", "r"), ("st", "i32", "r"), ("ms", "f32", "w")], [("cap", "u")], body)


def mla_pv(H=20, LAT=512, ch=16, kb=2, gq=4):
    """Per (head group, chunk): po[h, c, :] = sum_{j in chunk} bf16(exp(sc[h, j] - m) * rl) * latent[j, :]  (fp32 accumulation), where
    m = max_j sc[h, j] and rl = 1 / sum_j exp(sc - m) are computed here from the scores (every item rescans its heads' scores; this
    replaces a separate stats pass and its barrier). MLX's softmax multiplies exp(x - max) by the reciprocal normalizer."""
    epl = LAT // 32
    assert H % gq == 0 and epl == 16
    bufs = [("sc", "f32", "r"), ("lc", "bf16", "r"), ("st", "i32", "r"), ("po", "f32", "w")]
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, EPL = {epl}, CH = {ch}, KB = {kb}, GQ = {gq}, NHG = H / GQ;
        const uint pos = uint(st[0]), end_all = pos + 1, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < NHG * NS; it += nsg) {{
            const uint hg = it / NS, c = it % NS;
            float o[GQ][EPL], mh[GQ], rlh[GQ];
            for (uint g = 0; g < GQ; g++) {{
                for (int e = 0; e < EPL; e++) o[g][e] = 0.0f;
                const device float* row = sc + size_t(hg * GQ + g) * cap;
                float m = -INFINITY;
                for (uint j = lane; j < end_all; j += 32) m = max(m, row[j]);
                m = simd_max(m);
                float l = 0.0f;
                for (uint j = lane; j < end_all; j += 32) l += metal::precise::exp(row[j] - m);
                mh[g] = m; rlh[g] = 1.0f / simd_sum(l);
            }}
            const uint ja = c * CH, j1 = min(c * CH + CH, end_all);
            for (uint j0 = ja; j0 < j1; j0 += KB) {{
                float kf[KB][EPL];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);
                    const device uint4* kp = (const device uint4*)(lc + size_t(j) * LAT + lane * EPL);
                    const uint4 k0 = kp[0], k1 = kp[1];
                    kf[b][0] = bf_lo(k0.x); kf[b][1] = bf_hi(k0.x); kf[b][2] = bf_lo(k0.y); kf[b][3] = bf_hi(k0.y);
                    kf[b][4] = bf_lo(k0.z); kf[b][5] = bf_hi(k0.z); kf[b][6] = bf_lo(k0.w); kf[b][7] = bf_hi(k0.w);
                    kf[b][8] = bf_lo(k1.x); kf[b][9] = bf_hi(k1.x); kf[b][10] = bf_lo(k1.y); kf[b][11] = bf_hi(k1.y);
                    kf[b][12] = bf_lo(k1.z); kf[b][13] = bf_hi(k1.z); kf[b][14] = bf_lo(k1.w); kf[b][15] = bf_hi(k1.w);
                }}
                for (uint g = 0; g < GQ; g++) {{
                    const uint h = hg * GQ + g;
                    for (uint b = 0; b < KB; b++) {{
                        if (j0 + b >= j1) continue;
                        const float p = rbf(metal::precise::exp(sc[size_t(h) * cap + j0 + b] - mh[g]) * rlh[g]);
                        for (int e = 0; e < EPL; e++) o[g][e] += p * kf[b][e];
                    }}
                }}
            }}
            for (uint g = 0; g < GQ; g++) {{
                const uint h = hg * GQ + g;
                for (int e = 0; e < EPL; e++) po[(size_t(h) * NSMAX + c) * LAT + lane * EPL + e] = o[g][e];
            }}
        }}"""
    return OpDef(f"mla_pv_{H}_{LAT}_{ch}_{kb}_{gq}", bufs, [("cap", "u"), ("NSMAX", "u")], body)


def mla_reduce(H=20, LAT=512, ch=16):
    """out[h, :] = bf16(sum_c po[h, c, :])."""
    epl = LAT // 32
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, EPL = {epl}, CH = {ch};
        const uint nc = (uint(st[0]) + 1 + CH - 1) / CH;
        for (uint h = gsg; h < H; h += nsg) {{
            float o[EPL];
            for (int e = 0; e < EPL; e++) o[e] = 0.0f;
            for (uint c = 0; c < nc; c++)
                for (int e = 0; e < EPL; e++) o[e] += po[(size_t(h) * NSMAX + c) * LAT + lane * EPL + e];
            for (int e = 0; e < EPL; e++) out[h * LAT + lane * EPL + e] = bfloat16_t(o[e]);
        }}"""
    return OpDef(f"mla_reduce_{H}_{LAT}_{ch}", [("po", "f32", "r"), ("st", "i32", "r"), ("out", "bf16", "w")], [("NSMAX", "u")], body)


# ---------------------------------------------------------------- v2: keys across lanes (no cross-lane reductions in the score dots)
# All four ops keep the unfused-bf16 rounding of the ops above. Ops that use threadgroup memory fence their own start and end: the
# interpreter issues no threadgroup barrier between instructions that need no grid barrier.
def mla_scores2(H=20, LAT=512, ROPE=64, nhg=5):
    """sc[h, j] = bf16(bf16(sum_d bf16(ql[h, d] * scale) * latent[j, d]) + bf16(qpe[h] . k_pe[j])). The grid is split into nhg head groups
    (G % nhg == 0): a threadgroup stages its heads' q in threadgroup memory (broadcast reads), and every lane owns one key of a block of 32
    and runs the full dot sequentially: no simd_sum, and each key load feeds all of the group's heads."""
    hpg = H // nhg
    assert H % nhg == 0 and LAT % 8 == 0 and ROPE % 8 == 0 and hpg * (LAT + ROPE) * 4 <= 30000
    bufs = [("ql", "bf16", "r"), ("qpe", "bf16", "r"), ("lc", "bf16", "r"), ("pc", "bf16", "r"), ("st", "i32", "r"), ("sc", "f32", "w")]
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, ROPE = {ROPE}, NHG = {nhg}, HPG = H / NHG;
        const uint TGR = G / NHG, hg = tg % NHG, rk = tg / NHG, end_all = uint(st[0]) + 1;
        threadgroup float* tq = (threadgroup float*)tgmem;
        threadgroup float* tp = tq + HPG * LAT;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < HPG * LAT; i += TPG) tq[i] = rbf(float(ql[size_t(hg * HPG) * LAT + i]) * scale);
        for (uint i = tid; i < HPG * ROPE; i += TPG) tp[i] = float(qpe[size_t(hg * HPG) * ROPE + i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nblk = (end_all + 31) / 32;
        for (uint b = rk * (TPG / 32) + sgi; b < nblk; b += TGR * (TPG / 32)) {{
            const uint j = b * 32 + lane, jc = min(j, end_all - 1);
            float acc[HPG], pac[HPG];
            for (uint g = 0; g < HPG; g++) {{ acc[g] = 0.0f; pac[g] = 0.0f; }}
            const device uint4* kp = (const device uint4*)(lc + size_t(jc) * LAT);
            for (uint d = 0; d < LAT / 8; d++) {{
                const uint4 kq = kp[d];
                const float kv[8] = {{bf_lo(kq.x), bf_hi(kq.x), bf_lo(kq.y), bf_hi(kq.y), bf_lo(kq.z), bf_hi(kq.z), bf_lo(kq.w), bf_hi(kq.w)}};
                for (uint g = 0; g < HPG; g++) {{
                    const threadgroup float4* q4 = (const threadgroup float4*)(tq + g * LAT + d * 8);
                    const float4 a = q4[0], c = q4[1];
                    acc[g] += a.x * kv[0]; acc[g] += a.y * kv[1]; acc[g] += a.z * kv[2]; acc[g] += a.w * kv[3];
                    acc[g] += c.x * kv[4]; acc[g] += c.y * kv[5]; acc[g] += c.z * kv[6]; acc[g] += c.w * kv[7];
                }}
            }}
            const device uint4* pp = (const device uint4*)(pc + size_t(jc) * ROPE);
            for (uint d = 0; d < ROPE / 8; d++) {{
                const uint4 kq = pp[d];
                const float kv[8] = {{bf_lo(kq.x), bf_hi(kq.x), bf_lo(kq.y), bf_hi(kq.y), bf_lo(kq.z), bf_hi(kq.z), bf_lo(kq.w), bf_hi(kq.w)}};
                for (uint g = 0; g < HPG; g++) {{
                    const threadgroup float4* q4 = (const threadgroup float4*)(tp + g * ROPE + d * 8);
                    const float4 a = q4[0], c = q4[1];
                    pac[g] += a.x * kv[0]; pac[g] += a.y * kv[1]; pac[g] += a.z * kv[2]; pac[g] += a.w * kv[3];
                    pac[g] += c.x * kv[4]; pac[g] += c.y * kv[5]; pac[g] += c.z * kv[6]; pac[g] += c.w * kv[7];
                }}
            }}
            if (j < end_all) for (uint g = 0; g < HPG; g++) sc[size_t(hg * HPG + g) * cap + j] = rbf(rbf(acc[g]) + rbf(pac[g]));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);"""
    return OpDef(f"mla_scores2_{H}_{LAT}_{nhg}", bufs, [("cap", "u"), ("scale", "f")], body, DEVICE)


def mla_probs(H=20):
    """In place: sc[h, j] <- bf16(exp(sc[h, j] - m) * (1 / sum_j exp(sc - m))). One head at a time per threadgroup (heads tg, tg + G, ...)
    with all of its threads cooperating on max and sum."""
    body = f"""
        const uint end_all = uint(st[0]) + 1;
        threadgroup float* red = (threadgroup float*)tgmem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = tg; h < {H}; h += G) {{
            device float* row = sc + size_t(h) * cap;
            float m = -INFINITY;
            for (uint j = tid; j < end_all; j += TPG) m = max(m, row[j]);
            m = simd_max(m);
            if (lane == 0) red[sgi] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mm = red[0];
            for (uint s = 1; s < TPG / 32; s++) mm = max(mm, red[s]);
            float l = 0.0f;
            for (uint j = tid; j < end_all; j += TPG) l += metal::precise::exp(row[j] - mm);
            l = simd_sum(l);
            if (lane == 0) red[32 + sgi] = l;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ll = 0.0f;
            for (uint s = 0; s < TPG / 32; s++) ll += red[32 + s];
            const float rl = 1.0f / ll;
            for (uint j = tid; j < end_all; j += TPG) row[j] = rbf(metal::precise::exp(row[j] - mm) * rl);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""
    return OpDef(f"mla_probs_{H}", [("st", "i32", "r"), ("sc", "f32", "rw")], [("cap", "u")], body, DEVICE)


def mla_pv2(H=20, LAT=512, ch=32, kb=4, gq=1):
    """po[h, c, :] = sum_{j in chunk c} p[h, j] * latent[j, :] (fp32 FMAs only; p precomputed by mla_probs). Item = (head group, chunk)."""
    epl = LAT // 32
    assert H % gq == 0 and epl == 16
    bufs = [("sc", "f32", "r"), ("lc", "bf16", "r"), ("st", "i32", "r"), ("po", "f32", "w")]
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, EPL = {epl}, CH = {ch}, KB = {kb}, GQ = {gq}, NHG = H / GQ;
        const uint end_all = uint(st[0]) + 1, NS = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < NHG * NS; it += nsg) {{
            const uint hg = it / NS, c = it % NS;
            float o[GQ][EPL];
            for (uint g = 0; g < GQ; g++) for (int e = 0; e < EPL; e++) o[g][e] = 0.0f;
            const uint ja = c * CH, j1 = min(c * CH + CH, end_all);
            for (uint j0 = ja; j0 < j1; j0 += KB) {{
                float kf[KB][EPL], pr[GQ][KB];
                for (uint b = 0; b < KB; b++) {{
                    const uint j = min(j0 + b, j1 - 1);
                    const device uint4* kp = (const device uint4*)(lc + size_t(j) * LAT + lane * EPL);
                    const uint4 k0 = kp[0], k1 = kp[1];
                    kf[b][0] = bf_lo(k0.x); kf[b][1] = bf_hi(k0.x); kf[b][2] = bf_lo(k0.y); kf[b][3] = bf_hi(k0.y);
                    kf[b][4] = bf_lo(k0.z); kf[b][5] = bf_hi(k0.z); kf[b][6] = bf_lo(k0.w); kf[b][7] = bf_hi(k0.w);
                    kf[b][8] = bf_lo(k1.x); kf[b][9] = bf_hi(k1.x); kf[b][10] = bf_lo(k1.y); kf[b][11] = bf_hi(k1.y);
                    kf[b][12] = bf_lo(k1.z); kf[b][13] = bf_hi(k1.z); kf[b][14] = bf_lo(k1.w); kf[b][15] = bf_hi(k1.w);
                    for (uint g = 0; g < GQ; g++) pr[g][b] = (j0 + b < j1) ? sc[size_t(hg * GQ + g) * cap + j] : 0.0f;
                }}
                for (uint g = 0; g < GQ; g++)
                    for (uint b = 0; b < KB; b++)
                        for (int e = 0; e < EPL; e++) o[g][e] += pr[g][b] * kf[b][e];
            }}
            for (uint g = 0; g < GQ; g++) {{
                const uint h = hg * GQ + g;
                for (int e = 0; e < EPL; e++) po[(size_t(h) * NSMAX + c) * LAT + lane * EPL + e] = o[g][e];
            }}
        }}"""
    return OpDef(f"mla_pv2_{H}_{LAT}_{ch}_{kb}_{gq}", bufs, [("cap", "u"), ("NSMAX", "u")], body)


def mla_reduce2(H=20, LAT=512, ch=32, hi_after=0):
    """out[h, :] = bf16(sum_c po[h, c, :]); item = (head, 128-dim slice), each lane a float4."""
    body = f"""
        constexpr uint H = {H}, LAT = {LAT}, SL = LAT / 128;
        const uint end_all = uint(st[0]) + 1;
        const uint CH = ({hi_after} > 0 && end_all > {hi_after}) ? {2 * ch} : {ch};
        const uint nc = (end_all + CH - 1) / CH;
        for (uint it = gsg; it < H * SL; it += nsg) {{
            const uint h = it / SL, s = it % SL;
            float4 o = float4(0.0f);
            for (uint c = 0; c < nc; c++) o += *(const device float4*)(po + (size_t(h) * NSMAX + c) * LAT + s * 128 + lane * 4);
            device bfloat16_t* dst = out + h * LAT + s * 128 + lane * 4;
            dst[0] = bfloat16_t(o.x); dst[1] = bfloat16_t(o.y); dst[2] = bfloat16_t(o.z); dst[3] = bfloat16_t(o.w);
        }}"""
    return OpDef(f"mla_reduce2_{H}_{LAT}_{ch}_{hi_after}", [("po", "f32", "r"), ("st", "i32", "r"), ("out", "bf16", "w")], [("NSMAX", "u")], body)


# ---------------------------------------------------------------- v3: simdgroup matrix (MMA) attention
# H is padded to HP = 24 rows (three 8-row tiles): ql / qpe / sc / pe / po must be allocated with 24 head rows; rows >= H hold garbage that stays
# in its own rows. Keys are processed in tiles of 8; positions in [end, round_up(end, 8)) are read (finite stale cache data) and masked by p = 0.
MMA_HDR = "#include <metal_simdgroup_matrix>\n"


def mla_scores3(H=20, LAT=512, ROPE=64, split_ht=False):
    """sc[h, j] = sum_d ql[h, d] * latent[j, d] (fp32, raw), pe[h, j] = sum_d qpe[h, d] * k_pe[j, d] for all key tiles. With enough key tiles
    (>= half the simdgroups) an item is a key tile and covers all head tiles (one key-tile load feeds NHT independent MMA chains); otherwise
    an item is (key tile, head tile) for parallelism. Both paths are statically unrolled (runtime-indexed matrix arrays spill).
    The scale (an exact power of two) and the bf16 roundings are applied by mla_probs3."""
    nht = -(-H // 8)
    bufs = [("ql", "bf16", "r"), ("qpe", "bf16", "r"), ("lc", "bf16", "r"), ("pc", "bf16", "r"), ("st", "i32", "r"), ("sc", "f32", "w"), ("pe", "f32", "w")]

    def block(per):
        return f"""
            for (uint it = gsg; it < njt * {nht // per}; it += nsg) {{
                const uint jt = it / {nht // per}, ht0 = (it % {nht // per}) * {per};
                simdgroup_matrix<float, 8, 8> c[{per}], c2[{per}];
                for (uint i = 0; i < {per}; i++) {{ c[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); c2[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }}
                simdgroup_matrix<bfloat, 8, 8> a, b;
                for (uint d = 0; d < LAT; d += 8) {{
                    simdgroup_load(b, lc + size_t(jt * 8) * LAT + d, LAT, ulong2(0, 0), true);
                    for (uint i = 0; i < {per}; i++) {{
                        simdgroup_load(a, ql + size_t((ht0 + i) * 8) * LAT + d, LAT);
                        simdgroup_multiply_accumulate(c[i], a, b, c[i]);
                    }}
                }}
                for (uint d = 0; d < ROPE; d += 8) {{
                    simdgroup_load(b, pc + size_t(jt * 8) * ROPE + d, ROPE, ulong2(0, 0), true);
                    for (uint i = 0; i < {per}; i++) {{
                        simdgroup_load(a, qpe + size_t((ht0 + i) * 8) * ROPE + d, ROPE);
                        simdgroup_multiply_accumulate(c2[i], a, b, c2[i]);
                    }}
                }}
                for (uint i = 0; i < {per}; i++) {{
                    simdgroup_store(c[i], sc + size_t((ht0 + i) * 8) * cap + jt * 8, cap);
                    simdgroup_store(c2[i], pe + size_t((ht0 + i) * 8) * cap + jt * 8, cap);
                }}
            }}"""
    if split_ht:
        sel = block(1)
    else:
        sel = f"if (njt >= nsg / 2) {{{block(nht)}\n        }} else {{{block(1)}\n        }}"
    body = f"""
        constexpr uint LAT = {LAT}, ROPE = {ROPE};
        const uint end_all = uint(st[0]) + 1, njt = (end_all + 7) / 8;
        {sel}"""
    return OpDef(f"mla_scores3_{H}_{LAT}_{'s' if split_ht else 'a'}", bufs, [("cap", "u")], body, DEVICE)


def mla_probs3(H=20):
    """In place on sc: s = bf16(bf16(raw * scale) + bf16(pe)); then p = bf16(exp(s - max) * (1 / sum exp(s - max))) for j < end and 0 up to the
    next multiple of 8. One head at a time per threadgroup (heads tg, tg + G, ...), all threads cooperating."""
    body = f"""
        const uint end_all = uint(st[0]) + 1, nend = (end_all + 7) & ~7u;
        threadgroup float* red = (threadgroup float*)tgmem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = tg; h < {H}; h += G) {{
            device float* row = sc + size_t(h) * cap;
            const device float* prow = pe + size_t(h) * cap;
            float m = -INFINITY;
            for (uint j = tid; j < end_all; j += TPG) m = max(m, rbf(rbf(row[j] * scale) + rbf(prow[j])));
            m = simd_max(m);
            if (lane == 0) red[sgi] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mm = red[0];
            for (uint s = 1; s < TPG / 32; s++) mm = max(mm, red[s]);
            float l = 0.0f;
            for (uint j = tid; j < end_all; j += TPG) l += metal::precise::exp(rbf(rbf(row[j] * scale) + rbf(prow[j])) - mm);
            l = simd_sum(l);
            if (lane == 0) red[32 + sgi] = l;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ll = 0.0f;
            for (uint s = 0; s < TPG / 32; s++) ll += red[32 + s];
            const float rl = 1.0f / ll;
            for (uint j = tid; j < nend; j += TPG)
                row[j] = j < end_all ? rbf(metal::precise::exp(rbf(rbf(row[j] * scale) + rbf(prow[j])) - mm) * rl) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""
    return OpDef(f"mla_probs3_{H}", [("st", "i32", "r"), ("pe", "f32", "r"), ("sc", "f32", "rw")], [("cap", "u"), ("scale", "f")], body, DEVICE)


def mla_pv3(H=20, LAT=512, ch=64, hi_after=1024):
    """po[h, c, :] = sum_{j in chunk c} p[h, j] * latent[j, :] with 8x8 MMA tiles; item = (head tile, 64-dim slice, chunk); eight accumulator tiles."""
    nht = -(-H // 8)
    bufs = [("sc", "f32", "r"), ("lc", "bf16", "r"), ("st", "i32", "r"), ("po", "f32", "w")]
    body = f"""
        constexpr uint LAT = {LAT}, NHT = {nht}, NSL = LAT / 64;
        const uint end_all = uint(st[0]) + 1, nend = (end_all + 7) & ~7u;
        const uint CH = end_all > {hi_after} ? {2 * ch} : {ch}, NS = (end_all + CH - 1) / CH;   // longer chunks (fewer partials) once there is plenty of parallelism
        for (uint it = gsg; it < NHT * NSL * NS; it += nsg) {{
            const uint c = it % NS, sl = (it / NS) % NSL, ht = it / (NS * NSL);
            simdgroup_matrix<float, 8, 8> acc[8];
            for (int t = 0; t < 8; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> a;
            simdgroup_matrix<bfloat, 8, 8> b;
            const uint ja = c * CH, j1 = min(c * CH + CH, nend);
            for (uint j0 = ja; j0 < j1; j0 += 8) {{
                simdgroup_load(a, sc + size_t(ht * 8) * cap + j0, cap);
                for (int t = 0; t < 8; t++) {{
                    simdgroup_load(b, lc + size_t(j0) * LAT + sl * 64 + t * 8, LAT);
                    simdgroup_multiply_accumulate(acc[t], a, b, acc[t]);
                }}
            }}
            for (int t = 0; t < 8; t++) simdgroup_store(acc[t], po + (size_t(ht * 8) * NSMAX + c) * LAT + sl * 64 + t * 8, size_t(NSMAX) * LAT);
        }}"""
    return OpDef(f"mla_pv3_{H}_{LAT}_{ch}_{hi_after}", bufs, [("cap", "u"), ("NSMAX", "u")], body, DEVICE)
