"""Ops for Nemotron-H (Nemotron-3-Nano-30B-A3B) decode, batch 1: Mamba2 mixers (in_proj, depthwise conv + bias + silu, SSM state step,
gated group rms-norm), attention without rope / norms, and a 128-expert top-6 MoE with sigmoid routing, ReLU^2 experts and a
shared expert. All projections affine 4-bit (see ops_q4); the router is a plain bf16 matrix. Rounding follows mlx_lm."""

from .core import OpDef
from . import ops_q4 as _q4
from .ops_q4 import DEVICE
from .ops_q35 import _items_head
from .passes import DEVICE_SEP

# ---------------------------------------------------------------- Mamba2
# depthwise causal conv (4 taps over [state(3), x]) + bias + silu; conv state [3, C] shifted in place. y = silu(bf16(bf16(conv) + bias))
CONV_SILU_B = OpDef(
    "conv_silu_b", [("x", "bf16", "r"), ("cw", "bf16", "r"), ("cb", "bf16", "r"), ("cs", "bf16", "rw"), ("y", "bf16", "w")], [("C", "u")],
    """
        for (uint c = tg * TPG + tid; c < C; c += G * TPG) {
            const float s0 = float(cs[c]), s1 = float(cs[C + c]), s2 = float(cs[2 * C + c]), xv = float(x[c]);
            const float acc = float(cw[c * 4]) * s0 + float(cw[c * 4 + 1]) * s1 + float(cw[c * 4 + 2]) * s2 + float(cw[c * 4 + 3]) * xv;
            y[c] = bfloat16_t(silu_bf(rbf(rbf(acc) + float(cb[c]))));
            cs[c] = bfloat16_t(s1); cs[C + c] = bfloat16_t(s2); cs[2 * C + c] = bfloat16_t(xv);
        }""", DEVICE)

SSM_DEVICE = DEVICE + DEVICE_SEP + """
// MLX's log1p and logaddexp(x, 0) = softplus
inline float mlx_log1p(float x) { const float xp1 = 1.0f + x; return xp1 == 1.0f ? x : x * metal::precise::log(xp1) / (xp1 - 1.0f); }
inline float softplus32(float x) { const float mx_ = metal::max(x, 0.0f), mn_ = metal::min(x, 0.0f); return mx_ + mlx_log1p(metal::precise::exp(mn_ - mx_)); }
"""


def ssm_step(H=64, DH=64, DS=128, NG=8):
    """One decode step of the Mamba2 selective state space, in place on the fp32 state S[H, DH, DS] (same arithmetic as mlx_lm's
    ssm_update kernel). cv = conv output [x (H*DH) | B (NG*DS) | C (NG*DS)] bf16; dt: raw bf16 [H]. One simdgroup per (head, row);
    a lane owns DS / 32 contiguous state columns."""
    assert DS == 128
    bufs = [("cv", "bf16", "r"), ("dt", "bf16", "r"), ("alog", "f32", "r"), ("dtb", "bf16", "r"), ("Dp", "bf16", "r"), ("S", "f32", "rw"), ("y", "bf16", "w")]
    body = f"""
        constexpr uint H = {H}, DH = {DH}, DS = {DS}, NG = {NG};
        for (uint it = gsg; it < H * DH; it += nsg) {{
            const uint h = it / DH, d = it % DH, g = h / (H / NG);
            const float dtv = metal::min(metal::max(softplus32(float(dt[h]) + float(dtb[h])), 0.0f), INFINITY);
            const float A = -metal::fast::exp(alog[h]);
            const float dA = metal::fast::exp(A * dtv);
            const float xv = float(cv[h * DH + d]);
            device float* sp = S + (size_t(h) * DH + d) * DS + lane * 4;
            const float4 si = *(device float4*)sp;
            const device bfloat16_t* Bp = cv + H * DH + g * DS + lane * 4;
            const device bfloat16_t* Cp = cv + H * DH + NG * DS + g * DS + lane * 4;
            float so[4], acc = 0.0f;
            const float sin_[4] = {{si.x, si.y, si.z, si.w}};
            for (int i = 0; i < 4; i++) {{
                const float dBx = xv * dtv * float(Bp[i]);
                const float state = dA * sin_[i] + dBx;
                so[i] = state;
                acc += state * float(Cp[i]);
            }}
            *(device float4*)sp = float4(so[0], so[1], so[2], so[3]);
            acc = simd_sum(acc);
            if (lane == 0) y[h * DH + d] = bfloat16_t(acc + xv * float(Dp[h]));
        }}"""
    return OpDef(f"ssm_step_{H}_{DH}_{DS}", bufs, [], body, SSM_DEVICE)


def gated_norm(NGRP=8, GSZ=512):
    """MambaRMSNormGated: out = bf16(w * bf16(rms_norm_group(swiglu(gate, y)))) with one rms group per GSZ values (one simdgroup each)."""
    assert GSZ % 32 == 0
    body = f"""
        constexpr uint NGRP = {NGRP}, GSZ = {GSZ}, PER = GSZ / 32;
        for (uint gp = gsg; gp < NGRP; gp += nsg) {{
            float v[PER], ss = 0.0f;
            for (uint e = 0; e < PER; e++) {{
                const uint i = gp * GSZ + e * 32 + lane;
                v[e] = swiglu_bf(float(gate[i]), float(y[i]));
                ss += v[e] * v[e];
            }}
            const float rn = metal::precise::rsqrt(simd_sum(ss) / float(GSZ) + eps);
            for (uint e = 0; e < PER; e++) {{
                const uint i = gp * GSZ + e * 32 + lane;
                out[i] = bfloat16_t(float(w[i]) * rbf(v[e] * rn));
            }}
        }}"""
    return OpDef(f"gated_norm_{NGRP}_{GSZ}", [("y", "bf16", "r"), ("gate", "bf16", "r"), ("w", "bf16", "r"), ("out", "bf16", "w")], [("eps", "f")], body, DEVICE)


# ---------------------------------------------------------------- attention (no rope, no q/k norm)
def kv_store(hkv, hd=128):
    """k, v of the current position into the caches [hkv, cap, hd] at st[0]; one simdgroup per head vector."""
    epl = hd // 32
    body = f"""
        constexpr uint HKV = {hkv}, HD = {hd}, EPL = {epl};
        const uint it = gsg;
        if (it < 2 * HKV) {{
            const uint pos = uint(st[0]);
            const device bfloat16_t* src = it < HKV ? kb + it * HD : vb + (it - HKV) * HD;
            device bfloat16_t* dst = (it < HKV ? kc + (size_t(it) * cap + pos) * HD : vc + (size_t(it - HKV) * cap + pos) * HD);
            for (int e = 0; e < EPL; e++) dst[lane * EPL + e] = src[lane * EPL + e];
        }}"""
    return OpDef(f"kv_store_{hkv}_{hd}", [("kb", "bf16", "r"), ("vb", "bf16", "r"), ("st", "i32", "r"), ("kc", "bf16", "rw"), ("vc", "bf16", "rw")],
                 [("cap", "u")], body)


# ---------------------------------------------------------------- MoE
def router_bf16(K, N):
    """lg[r] = bf16(W[r] . x) for a plain bf16 weight [N, K]; one simdgroup per row."""
    body = f"""
        constexpr uint K = {K}, N = {N};
        for (uint r = gsg; r < N; r += nsg) {{
            float acc = 0.0f;
            for (uint kk = lane * 8; kk < K; kk += 256) {{
                const uint4 wv = *(const device uint4*)(w + size_t(r) * K + kk);
                const uint4 xv = *(const device uint4*)(x + kk);
                acc += bf_lo(wv.x) * bf_lo(xv.x) + bf_hi(wv.x) * bf_hi(xv.x) + bf_lo(wv.y) * bf_lo(xv.y) + bf_hi(wv.y) * bf_hi(xv.y)
                     + bf_lo(wv.z) * bf_lo(xv.z) + bf_hi(wv.z) * bf_hi(xv.z) + bf_lo(wv.w) * bf_lo(xv.w) + bf_hi(wv.w) * bf_hi(xv.w);
            }}
            acc = simd_sum(acc);
            if (lane == 0) lg[r] = bfloat16_t(acc);
        }}"""
    return OpDef(f"router_bf16_k{K}_n{N}", [("w", "bf16", "r"), ("x", "bf16", "r"), ("lg", "bf16", "w")], [], body, DEVICE)


def route_sigmoid(E=128, k=6, scale=2.5):
    """group_expert_select (n_group = 1; Nemotron-H, GLM-4.x): s = sigmoid(logit) in fp32, experts = top-k of s + bias (ties to the lower
    index), weights = s[selected] / (sum + 1e-20) * scale. E a multiple of 32 (expert e = lane + 32 i)."""
    assert E % 32 == 0
    npl = E // 32
    body = f"""
        if (tg == 0 && sgi == 0) {{
            float sg[{npl}], bs[{npl}];
            for (int i = 0; i < {npl}; i++) {{ const uint e = lane + 32 * i; sg[i] = sigmoid32(float(lg[e])); bs[i] = sg[i] + eb[e]; }}
            float myw = 0.0f, tot = 0.0f; uint myi = 0;
            for (uint r = 0; r < {k}; r++) {{
                float best = -INFINITY; uint be = 0xFFFFFFFFu;
                for (int i = 0; i < {npl}; i++) if (bs[i] > best) {{ best = bs[i]; be = lane + 32 * i; }}
                const float tv = simd_max(best);
                const uint win = simd_min(best == tv ? be : 0xFFFFFFFFu);
                float v = 0.0f;
                for (int i = 0; i < {npl}; i++) if (lane + 32 * i == win) {{ v = sg[i]; bs[i] = -INFINITY; }}
                v = simd_sum(v);
                if (lane == r) {{ myw = v; myi = win; }}
                tot += v;
            }}
            const float den = tot + 1e-20f;
            if (lane < {k}) {{ idx[lane] = myi; wts[lane] = (myw / den) * {scale}f; }}
        }}"""
    return OpDef(f"route_sigmoid{E}_{k}", [("lg", "bf16", "r"), ("eb", "f32", "r"), ("idx", "u32", "w"), ("wts", "f32", "w")], [], body, DEVICE)


def moe_up_relu2(K, N, topk=6, gs=16, dyn=False):
    """act[j, r] = relu2(bf16(up_e[r] . x)) for the top-k experts e = idx[j] (one up matrix per expert, no gate)."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("x", "bf16", "r"), ("idx", "u32", "r")] + \
        ([("ctr", "u32", "rw"), ("st", "i32", "r")] if dyn else []) + [("act", "bf16", "w")]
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
                load32(x, kk, xv);
                float sx = 0.0f;
                for (int i = 0; i < 32; i++) sx += xv[i];
                const uint4 q = *(const device uint4*)(w + wrow * KW + kk / 8);
                acc += float(sc[wrow * KG + kk / 64]) * dotq(q, xv) + float(bi[wrow * KG + kk / 64]) * sx;
            }}
            {red}
            if (sub == 0) {{ const float t_ = metal::max(rbf(acc), 0.0f); act[j * N + row] = bfloat16_t(t_ * t_); }}
        }}""".replace("HEADMARK", _items_head(dyn))
    return OpDef(f"moe_up_r2_k{K}_g{gs}{'_dy' if dyn else ''}{f'_a{_q4.ACT}' if _q4.ACT != 32 else ''}", bufs, [], body, DEVICE)


# h += bf16( bf16(sum_j ys[j] * w_j) + shared )   (the routed sum is accumulated in fp32 over the unrounded products)
MOE_COMBINE3 = OpDef(
    "moe_combine3", [("ys", "bf16", "r"), ("wts", "f32", "r"), ("sh", "bf16", "r"), ("h", "bf16", "rw")], [("N", "u"), ("K", "u")],
    """
        for (uint c = tg * TPG + tid; c < N; c += G * TPG) {
            float m = 0.0f;
            for (uint j = 0; j < K; j++) m += float(ys[j * N + c]) * wts[j];
            h[c] = bfloat16_t(float(h[c]) + rbf(rbf(m) + float(sh[c])));
        }""", DEVICE)


def router_bf16_norm(K, N):
    """Router on the raw hidden state: every simdgroup normalizes x on the fly (bf16(w * bf16(x * rn)), as in the fused GEMVs), and
    simdgroup 0 also stores the normalized vector to xo for the expert ops. lg[r] = bf16(W[r] . xn)."""
    body = f"""
        constexpr uint K = {K}, N = {N};
        const float rn = rms_rn(x, K, eps, lane);
        if (gsg == 0) {{
            for (uint kk = lane * 8; kk < K; kk += 256)
                for (int i = 0; i < 8; i++) xo[kk + i] = bfloat16_t(float(nw[kk + i]) * rbf(float(x[kk + i]) * rn));
        }}
        for (uint r = gsg; r < N; r += nsg) {{
            float acc = 0.0f;
            for (uint kk = lane * 8; kk < K; kk += 256) {{
                const uint4 wv = *(const device uint4*)(w + size_t(r) * K + kk);
                const float wf[8] = {{bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y), bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w)}};
                for (int i = 0; i < 8; i++) acc += wf[i] * rbf(float(nw[kk + i]) * rbf(float(x[kk + i]) * rn));
            }}
            acc = simd_sum(acc);
            if (lane == 0) lg[r] = bfloat16_t(acc);
        }}"""
    return OpDef(f"router_bf16n_k{K}_n{N}", [("w", "bf16", "r"), ("x", "bf16", "r"), ("nw", "bf16", "r"), ("xo", "bf16", "w"), ("lg", "bf16", "w")],
                 [("eps", "f")], body, DEVICE)
