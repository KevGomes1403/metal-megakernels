"""DSpark speculative decoding fused into the Inkling megakernel: one launch runs whole rounds
draft -> verify -> accept -> commit -> inject on the GPU, no CPU in the loop.

Drafter (bench/dspark_mlx.DSparkDrafter, mtp.safetensors): 3 dense layers over a block of 8 rows
[anchor, mask x 7] at positions n..n+7, non-causal attention over its own context K/V (layers 0, 2:
the last 1024 positions) plus the block; final norm; base logits = target LM head of rows 1..K;
Markov chain (sequential over the K drafts): RNN over [state, w1[prev], hidden_j, f_rnn] -> bias
= w2 . m + b2 -> softcapped argmax. Inject: after verify, every verify row's target features
(inputs of visits 5, 23, 41 and the final norm output) are mixed per drafter layer and projected
to context K/V at that row's position; rows past the accepted prefix are overwritten next round,
and the draft only attends to positions < n. f_rnn of the next round = the mix of row `accepted`.

Drafts only steer acceptance: verify is exact, so the output is the target's greedy sequence
whatever the drafter computes. The drafter ops follow the MLX drafter's rounding closely (bf16
activations, f32 Markov head), so drafts match it up to accumulation order.
"""

import mlx.core as mx
import numpy as np

from .inkling_mk import Program
from .inkling_mk_model import D, G, HALF_SG, LMAX, TPG, MKModel, Ops, _pp, _vloop

B = 8          # drafter block rows
NH, NKV, HD = 24, 8, 128
FF = 9216
R = 256        # Markov rank
NSP = 8        # drafter attention key splits
TAPS = (5, 23, 41)
LOG2_THETA = float(np.log2(1e6))

DRAFT_SRC = r"""
// rms norm of one bf16 row of 2304 (mx.fast.rms_norm, bf16): out = bf16(w * bf16(x * rsqrt(mean x^2 + eps)))
inline void mk_rmsrow(const device bfloat16_t* x, const device bfloat16_t* w, device bfloat16_t* out,
                      uint tid, uint lane, uint sg, threadgroup float* buf) {
    constexpr int DD = 2304, TGN = TPGV, E = (DD + TGN - 1) / TGN;
    float xv[E], ss[1] = {0.0f};
    for (int j = 0; j < E; j++) { const int d = tid + j * TGN; xv[j] = d < DD ? float(x[d]) : 0.0f; ss[0] += xv[j] * xv[j]; }
    block_sums<TGN, 1>(ss, buf, lane, sg);
    const float rn = metal::precise::rsqrt(ss[0] / DD + 1e-6f);
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TGN;
        if (d < DD) out[d] = bfloat16_t(float(w[d]) * float(bfloat16_t(xv[j] * rn)));
    }
}

// one head of 128: rms norm (weight w) then rope (mx.fast.rope, non-traditional, pairs (i, i + 64)) at pos.
// lane holds dims lane * 4 .. + 3; the rope partner lives on lane ^ 16.
inline void mk_head_norm_rope(const device bfloat16_t* src, device bfloat16_t* dst, const device bfloat16_t* w,
                              int pos, uint lane) {
    float v[4], ss = 0.0f;
    for (int e = 0; e < 4; e++) { v[e] = float(src[lane * 4 + e]); ss += v[e] * v[e]; }
    ss = simd_sum(ss);
    const float rn = metal::precise::rsqrt(ss / 128.0f + 1e-6f);
    for (int e = 0; e < 4; e++) v[e] = float(bfloat16_t(float(w[lane * 4 + e]) * float(bfloat16_t(v[e] * rn))));
    float pv[4];
    for (int e = 0; e < 4; e++) pv[e] = simd_shuffle_xor(v[e], 16);
    for (int e = 0; e < 4; e++) {
        const uint i = (lane * 4 + e) & 63u;
        const float th = float(pos) * metal::exp2(-(float(i) / 64.0f) * LOG2_THETA_V);
        const float c = metal::fast::cos(th), s = metal::fast::sin(th);
        const float o = lane < 16 ? v[e] * c - pv[e] * s : pv[e] * s + v[e] * c;
        dst[lane * 4 + e] = bfloat16_t(o);
    }
}

// bf16 GEMV over NX = 8 rows, bf16 out (rounded), optionally y = bf16(y + bf16(W . x)) (residual)
template <int RPS, int NX>
inline void mk_dgemv(const device uint* W, const device bfloat16_t* x, device bfloat16_t* y, uint n, uint k,
                     bool res, uint xsl, uint ysl, uint gsg, uint nsg, uint lane) {
    const uint kw = k / 2;
    for (uint r0 = gsg * RPS; r0 < n; r0 += nsg * RPS) {
        float acc[RPS][NX];
        for (int r = 0; r < RPS; r++) for (int l = 0; l < NX; l++) acc[r][l] = 0.0f;
        for (uint kk = lane * 8; kk < k; kk += 256) {
            uint4 w[RPS];
            for (int r = 0; r < RPS; r++) w[r] = *(const device uint4*)(W + size_t(r0 + r) * kw + kk / 2);
            for (int l = 0; l < NX; l++) {
                float x8[8];
                load8(x + l * xsl, true, kk, x8);
                for (int r = 0; r < RPS; r++) acc[r][l] += dot8bf(w[r], x8);
            }
        }
        for (int r = 0; r < RPS; r++)
            for (int l = 0; l < NX; l++) {
                const float s = rbf(simd_sum(acc[r][l]));
                if (lane == 0) {
                    device bfloat16_t* yp = y + l * ysl + r0 + r;
                    *yp = bfloat16_t(res ? float(*yp) + s : s);
                }
            }
    }
}

// SwiGLU MLP up: act = bf16(bf16(g * bf16(sigmoid(g))) * u), g / u = bf16(gate / up rows . x), NX = 8 rows
template <int NX>
inline void mk_dglu(const device uint* Wg, const device uint* Wu, const device bfloat16_t* x, device bfloat16_t* act,
                    uint n, uint k, uint gsg, uint nsg, uint lane) {
    const uint kw = k / 2;
    for (uint r = gsg; r < n; r += nsg) {
        float ag[NX], au[NX];
        for (int l = 0; l < NX; l++) { ag[l] = 0.0f; au[l] = 0.0f; }
        for (uint kk = lane * 8; kk < k; kk += 256) {
            const uint4 wg = *(const device uint4*)(Wg + size_t(r) * kw + kk / 2);
            const uint4 wu = *(const device uint4*)(Wu + size_t(r) * kw + kk / 2);
            for (int l = 0; l < NX; l++) {
                float x8[8];
                load8(x + l * k, true, kk, x8);
                ag[l] += dot8bf(wg, x8);
                au[l] += dot8bf(wu, x8);
            }
        }
        for (int l = 0; l < NX; l++) {
            const float g = rbf(simd_sum(ag[l])), u = rbf(simd_sum(au[l]));
            if (lane == 0) {
                const float sg = rbf(1.0f / (1.0f + metal::precise::exp(-g)));
                act[l * n + r] = bfloat16_t(rbf(g * sg) * u);
            }
        }
    }
}

// drafter attention, pass 1: unit = (row r, head h, split s) per simdgroup; keys = context [lo, n) then the
// 8 block keys; online softmax (q pre-scaled, as mlx sdpa_vector). Partials po / pm / pl [(r * 24 + h) * NSP + s]
inline void mk_dattn_p1(const device bfloat16_t* q, const device bfloat16_t* kc, const device bfloat16_t* vc,
                        const device bfloat16_t* kb, const device bfloat16_t* vb, device float* po, device float* pm,
                        device float* pl, uint cap, int lo, int n, uint nsp, uint gsg, uint nsg, uint lane) {
    const int SC = n - lo, S = SC + 8;
    const int per = (S + int(nsp) - 1) / int(nsp);
    for (uint u = gsg; u < 192 * nsp; u += nsg) {
        const uint s = u % nsp, qh = u / nsp, r = qh / 24, h = qh % 24, kvh = h / 3;
        const float4 qv = float4(*(const device vec<bfloat16_t, 4>*)(q + r * 3072 + h * 128 + lane * 4)) * 0.08838834764831845f;
        float m = -INFINITY, l = 0.0f;
        float4 o = float4(0.0f);
        const int j0 = int(s) * per, j1 = min(S, j0 + per);
        for (int j = j0; j < j1; j++) {
            const device bfloat16_t* kp;
            const device bfloat16_t* vp;
            if (j < SC) { kp = kc + (size_t(kvh) * cap + lo + j) * 128; vp = vc + (size_t(kvh) * cap + lo + j) * 128; }
            else { kp = kb + (j - SC) * 1024 + kvh * 128; vp = vb + (j - SC) * 1024 + kvh * 128; }
            const float sc = simd_sum(dot(qv, float4(*(const device vec<bfloat16_t, 4>*)(kp + lane * 4))));
            const float mn = max(m, sc);
            const float f = fast::exp(m - mn), e = fast::exp(sc - mn);
            l = l * f + e;
            o = o * f + e * float4(*(const device vec<bfloat16_t, 4>*)(vp + lane * 4));
            m = mn;
        }
        *(device float4*)(po + size_t(u) * 128 + lane * 4) = o;
        if (lane == 0) { pm[u] = m; pl[u] = l; }
    }
}

// pass 2: out[r, h * 128 + d] = bf16(sum_s o_s exp(m_s - M) / sum_s l_s exp(m_s - M))
inline void mk_dattn_p2(const device float* po, const device float* pm, const device float* pl, device bfloat16_t* out,
                        uint nsp, uint gtid, uint gthreads) {
    for (uint i = gtid; i < 192 * 128; i += gthreads) {
        const uint qh = i / 128, d = i % 128;
        float M = -INFINITY;
        for (uint s = 0; s < nsp; s++) M = max(M, pm[qh * nsp + s]);
        float L = 0.0f, O = 0.0f;
        for (uint s = 0; s < nsp; s++) {
            const float mv = pm[qh * nsp + s];
            if (mv == -INFINITY) continue;
            const float f = fast::exp(mv - M);
            L += pl[qh * nsp + s] * f;
            O += po[size_t(qh * nsp + s) * 128 + d] * f;
        }
        out[(qh / 24) * 3072 + (qh % 24) * 128 + d] = bfloat16_t(O / L);
    }
}

// Markov RNN pre-activations: jo[r] = rnn_w[r] . [state, w1[prev], hrow, frow] + b[r] (768 rows, k = 5120)
inline void mk_rnn(const device uint* W, const device bfloat16_t* b, const device float* state,
                   const device bfloat16_t* w1, uint prev, const device bfloat16_t* hrow, const device float* frow,
                   device float* jo, uint gsg, uint nsg, uint lane) {
    constexpr uint KK = 5120, RR = 256, DD = 2304;
    for (uint r = gsg; r < 3 * RR; r += nsg) {
        float acc = 0.0f;
        for (uint kk = lane * 8; kk < KK; kk += 256) {
            float x8[8];
            if (kk < RR) load8(state, false, kk, x8);
            else if (kk < 2 * RR) load8(w1 + size_t(prev) * RR, true, kk - RR, x8);
            else if (kk < 2 * RR + DD) load8(hrow, true, kk - 2 * RR, x8);
            else load8(frow, false, kk - 2 * RR - DD, x8);
            acc += dot8bf(*(const device uint4*)(W + (size_t(r) * KK + kk) / 2), x8);
        }
        const float s = simd_sum(acc);
        if (lane == 0) jo[r] = s + float(b[r]);
    }
}

// Markov bias + base + softcap + argmax partials: col[v] = cap * tanh((base[v] + (bf16(w2[v] . m) + b2[v])) / cap),
// m = bf16(tanh(jo[512:])); simdgroup 0 also advances the RNN state (gate / candidate from jo[:512])
inline void mk_mbias(const device uint* W2, const device float* b2, const device float* jo, device float* state,
                     const device float* base, device float2* part, uint V, float cap, uint gsg, uint nsg, uint lane) {
    float m8[8];
    for (int e = 0; e < 8; e++) m8[e] = rbf(metal::precise::tanh(jo[512 + lane * 8 + e]));
    if (gsg == 0)
        for (int e = 0; e < 8; e++) {
            const uint i = lane * 8 + e;
            const float g = 1.0f / (1.0f + metal::precise::exp(-jo[i])), c = metal::precise::tanh(jo[256 + i]);
            state[i] = c + g * (state[i] - c);
        }
    constexpr uint RPS = 4;
    float best = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint r0 = gsg * RPS; r0 < V; r0 += nsg * RPS) {
        float a[RPS];
        for (uint r = 0; r < RPS; r++)
            a[r] = r0 + r < V ? dot8bf(*(const device uint4*)(W2 + size_t(r0 + r) * 128 + lane * 4), m8) : 0.0f;
        for (uint r = 0; r < RPS; r++) {
            const float s = rbf(simd_sum(a[r]));
            if (r0 + r < V) {
                const float col = metal::precise::tanh((base[r0 + r] + (s + b2[r0 + r])) / cap) * cap;
                if (col > best) { best = col; bi = r0 + r; }
            }
        }
    }
    if (lane == 0) part[gsg] = float2(best, as_type<float>(bi));
}

// inject mix: x = sum_k alpha[i, k] * F_k[row] (f32), rms norm (f32, weight w_i) -> bf16 (layers) / f32 (markov)
inline void mk_imix(const device bfloat16_t* hid, const device bfloat16_t* xf, const device float* alpha,
                    const device bfloat16_t* w, device bfloat16_t* xo, device float* fo, uint i, uint row, uint L,
                    uint tid, uint lane, uint sg, threadgroup float* buf) {
    constexpr int DD = 2304, TGN = TPGV, E = (DD + TGN - 1) / TGN;
    const device bfloat16_t* F[4] = {hid + (size_t(TAP0) * L + row) * DD, hid + (size_t(TAP1) * L + row) * DD,
                                     hid + (size_t(TAP2) * L + row) * DD, xf + size_t(row) * DD};
    float xv[E], ss[1] = {0.0f};
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TGN;
        float x = 0.0f;
        if (d < DD) for (int k = 0; k < 4; k++) x += float(F[k][d]) * alpha[i * 4 + k];
        xv[j] = x;
        ss[0] += x * x;
    }
    block_sums<TGN, 1>(ss, buf, lane, sg);
    const float rn = metal::precise::rsqrt(ss[0] / DD + 1e-6f);
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TGN;
        if (d >= DD) continue;
        const float o = float(w[i * DD + d]) * (xv[j] * rn);
        if (i < 3) xo[(size_t(i) * L + row) * DD + d] = bfloat16_t(o);
        else fo[size_t(row) * DD + d] = o;
    }
}
"""


class MKSpec(MKModel):
    """Greedy DSpark decode, K drafts per round, rounds looped in one launch.
    drafter: bench/dspark_mlx.DSparkDrafter after prefill (its context K/V, f_rnn at the same n)."""

    def __init__(self, model, cache, drafter, K=3, max_new=512, rps=2):
        assert K + 1 <= LMAX
        super().__init__(model, cache, max_new)
        self.K, self.dr, self.rps = K, drafter, rps
        assert drafter.n_ctx == self.offset, (drafter.n_ctx, self.offset)
        z = lambda *s, dt=mx.float32: mx.zeros(s, dt)
        bf = mx.bfloat16
        self.dx, self.dh, self.dhid = z(B, D, dt=bf), z(B, D, dt=bf), z(B, D, dt=bf)
        self.dq, self.dk, self.dv = z(B, NH * HD, dt=bf), z(B, NKV * HD, dt=bf), z(B, NKV * HD, dt=bf)
        self.dao, self.dact = z(B, NH * HD, dt=bf), z(B, FF, dt=bf)
        self.dpo, self.dpm, self.dpl = z(192 * NSP, HD), z(192 * NSP), z(192 * NSP)
        Vp = model.lm_head.weight.shape[0]
        self.Vp, self.V = Vp, drafter.w2.shape[0]
        self.dbase = z(K, Vp)
        self.jo, self.mstate = z(3 * R), z(R)
        self.dpart = z(B * G * TPG // 32, 2)   # dlmhead writes K rows of partials (unused: mbias overwrites row 0)
        L = K + 1
        self.ixin, self.ik, self.iv = z(3, L, D, dt=bf), z(3, L, NKV * HD, dt=bf), z(3, L, NKV * HD, dt=bf)
        self.frnn = z(LMAX, D)
        # drafter context K/V: (layer, k|v, kv head, cap, 128)
        n = drafter.n_ctx
        kvs = []
        for c in drafter.kv:
            for a in (c.keys, c.values):
                a = a[0, :, :n]
                kvs.append(mx.concatenate([a, mx.zeros((NKV, self.cap - n, HD), bf)], axis=1))
        self.dkv = mx.stack(kvs).reshape(3, 2, NKV, self.cap, HD)
        self.frnn[0] = drafter.f_rnn
        # weights
        W = drafter.L
        st = lambda key: mx.stack([w[key] for w in W])
        self.w_q = [w["self_attn.q_proj.weight"] for w in W]
        self.w_k = [w["self_attn.k_proj.weight"] for w in W]
        self.w_v = [w["self_attn.v_proj.weight"] for w in W]
        self.w_o = [w["self_attn.o_proj.weight"] for w in W]
        self.w_g = [w["mlp.gate_proj.weight"] for w in W]
        self.w_u = [w["mlp.up_proj.weight"] for w in W]
        self.w_d = [w["mlp.down_proj.weight"] for w in W]
        self.w_kc = [w["self_attn.k_proj_ctx.weight"] for w in W]
        self.w_vc = [w["self_attn.v_proj_ctx.weight"] for w in W]
        self.n_in, self.n_post = st("input_layernorm.weight"), st("post_attention_layernorm.weight")
        self.n_q, self.n_k, self.n_kc = st("self_attn.q_norm.weight"), st("self_attn.k_norm.weight"), st("self_attn.k_norm_ctx.weight")
        self.n_mix = mx.concatenate([st("dflare_norm.weight"), drafter.ctx_norm[None]])        # (4, D)
        self.alpha = drafter.alpha.reshape(-1).astype(mx.float32)
        self.rnn_w, self.rnn_b = drafter.rnn_w.astype(bf), drafter.rnn_b.astype(bf)
        self.b2 = drafter.b2.astype(mx.float32)
        mx.eval(self.dkv, self.frnn, self.n_in, self.n_post, self.n_q, self.n_k, self.n_kc, self.n_mix, self.alpha,
                self.rnn_w, self.rnn_b, self.b2)
        self.cap_logit = float(model.args.text.final_logit_softcapping)
        self.build_spec()

    # ------------------------------------------------------------ ops
    def _ext_src(self):
        return DRAFT_SRC.replace("TPGV", str(TPG)).replace("LOG2_THETA_V", f"{LOG2_THETA!r}f").replace("TAP0", str(TAPS[0])) \
            .replace("TAP1", str(TAPS[1])).replace("TAP2", str(TAPS[2]))

    def draft(self, prog):
        P, ops, lm, dr = self.P, self.ops, self.lm, self.dr
        src = self._ext_src()
        st0 = "((const device int*)(ptrs[p[IDX]]))[0]"
        buf = "(threadgroup float*)tgmem"
        # embed: row 0 = embed(anchor) (with the embed norm), rows 1..7 = mask_embed
        op = ops.add("dembed", src, _vloop("8", "if (v == 0) mk_embed(" + _pp("const bfloat16_t", 0) + ", " + _pp("const bfloat16_t", 1)
                                           + ", " + _pp("const uint", 2) + "[0], " + _pp("bfloat16_t", 3) + f", tid, lane, sgi, {buf}); "
                                           "else for (uint d = tid; d < 2304; d += TPG) " + _pp("bfloat16_t", 3) + "[v * 2304 + d] = "
                                           + _pp("const bfloat16_t", 4) + "[d]"))
        prog.raw(op, 0, 0, [P(lm.embed_tokens.weight), P(lm.embed_norm.weight), P(self.blk), P(self.dx), P(dr.mask_embed)])
        dnorm = ops.add("dnorm", None, _vloop("p[3]", "mk_rmsrow(" + _pp("const bfloat16_t", 0) + " + v * 2304, "
                                              + _pp("const bfloat16_t", 1) + " + p[4], " + _pp("bfloat16_t", 2)
                                              + f" + v * 2304, tid, lane, sgi, {buf})"))
        rps = self.rps
        dg = ops.add("dgemv", None, f"mk_dgemv<{rps}, 8>(" + _pp("const uint", 0) + ", " + _pp("const bfloat16_t", 1) + ", "
                     + _pp("bfloat16_t", 2) + ", n, k, p[3] != 0, p[4], p[5], gsg, nsg, lane);")
        glu = ops.add("dglu", None, "mk_dglu<8>(" + _pp("const uint", 0) + ", " + _pp("const uint", 1) + ", "
                      + _pp("const bfloat16_t", 2) + ", " + _pp("bfloat16_t", 3) + ", n, k, gsg, nsg, lane);")
        qk = ops.add("dqk", None, "{ const int pos0 = " + st0.replace("IDX", "4") + "; "
                     "for (uint u = gsg; u < 256; u += nsg) { const uint r = u / 32, h = u % 32; "
                     "device bfloat16_t* x = h < 24 ? " + _pp("bfloat16_t", 0) + " + r * 3072 + h * 128 : "
                     + _pp("bfloat16_t", 1) + " + r * 1024 + (h - 24) * 128; "
                     "mk_head_norm_rope(x, x, h < 24 ? " + _pp("const bfloat16_t", 2) + " + p[5] : "
                     + _pp("const bfloat16_t", 3) + " + p[5], pos0 + int(r), lane); } }")
        at1 = ops.add("dattn1", None, "{ const int n0 = " + st0.replace("IDX", "7") + "; const int lo = p[9] ? max(0, n0 - 1024) : 0; "
                      "const device bfloat16_t* kc = " + _pp("const bfloat16_t", 1) + " + size_t(p[11]) * 2 * 8 * p[8] * 128; "
                      "mk_dattn_p1(" + _pp("const bfloat16_t", 0) + ", kc, kc + size_t(p[8]) * 8 * 128, " + _pp("const bfloat16_t", 2) + ", "
                      + _pp("const bfloat16_t", 3) + ", " + _pp("float", 4) + ", " + _pp("float", 5) + ", " + _pp("float", 6)
                      + ", p[8], lo, n0, p[10], gsg, nsg, lane); }")
        at2 = ops.add("dattn2", None, "mk_dattn_p2(" + _pp("const float", 0) + ", " + _pp("const float", 1) + ", "
                      + _pp("const float", 2) + ", " + _pp("bfloat16_t", 3) + ", p[4], tg * TPG + tid, G * TPG);")
        for i in range(3):
            prog.raw(dnorm, 0, 0, [P(self.dx), P(self.n_in), P(self.dh), B, i * D])
            for j, (Wt, y) in enumerate(((self.w_q[i], self.dq), (self.w_k[i], self.dk), (self.w_v[i], self.dv))):
                prog.raw(dg, Wt.shape[0], D, [P(Wt), P(self.dh), P(y), 0, D, Wt.shape[0]], nobar=j < 2)
            prog.raw(qk, 0, 0, [P(self.dq), P(self.dk), P(self.n_q), P(self.n_k), P(self.stw), i * HD])
            prog.raw(at1, 0, 0, [P(self.dq), P(self.dkv), P(self.dk), P(self.dv), P(self.dpo), P(self.dpm), P(self.dpl),
                                 P(self.stw), self.cap, int(i in dr.local), NSP, i])
            prog.raw(at2, 0, 0, [P(self.dpo), P(self.dpm), P(self.dpl), P(self.dao), NSP])
            prog.raw(dg, D, NH * HD, [P(self.w_o[i]), P(self.dao), P(self.dx), 1, NH * HD, D])
            prog.raw(dnorm, 0, 0, [P(self.dx), P(self.n_post), P(self.dh), B, i * D])
            prog.raw(glu, FF, D, [P(self.w_g[i]), P(self.w_u[i]), P(self.dh), P(self.dact)])
            prog.raw(dg, D, FF, [P(self.w_d[i]), P(self.dact), P(self.dx), 1, FF, D])
        prog.raw(dnorm, 0, 0, [P(self.dx), P(dr.norm), P(self.dhid), B, 0])
        # base logits of rows 1..K (target LM head)
        K = self.K
        op = ops.add("dlmhead", None, f"if (sgi < TPG / 64) mk_lmhead<{K}>(" + _pp("const uint", 0) + ", " + _pp("const bfloat16_t", 1)
                     + " + 2304, " + _pp("float", 2) + ", " + _pp("float2", 3) + ", n, p[4], k, true, " + HALF_SG + ", lane);")
        head = self.model.lm_head.weight
        prog.raw(op, head.shape[0], D, [P(head), P(self.dhid), P(self.dbase), P(self.dpart), self.lm.args.unpadded_vocab_size])
        # Markov chain
        rnn = ops.add("rnn", None, "mk_rnn(" + _pp("const uint", 0) + ", " + _pp("const bfloat16_t", 1) + ", "
                      + _pp("const float", 2) + ", " + _pp("const bfloat16_t", 3) + ", " + _pp("const uint", 4) + "[p[8]], "
                      + _pp("const bfloat16_t", 5) + " + (p[8] + 1) * 2304, " + _pp("const float", 6) + " + "
                      + st0.replace("[0]", "[3]").replace("IDX", "7") + " * 2304, " + _pp("float", 9) + ", gsg, nsg, lane);")
        mb = ops.add("mbias", None, "mk_mbias(" + _pp("const uint", 0) + ", " + _pp("const float", 1) + ", "
                     + _pp("const float", 2) + ", " + _pp("float", 3) + ", " + _pp("const float", 4) + " + size_t(p[6]) * p[7], "
                     + _pp("float2", 5) + ", p[8], as_type<float>(p[9]), gsg, nsg, lane);")
        am = ops.add("dargmax", None, "if (vtg == 0 && sgi == 0) mk_argmax(" + _pp("const float2", 0) + ", n, "
                     + _pp("uint", 1) + " + p[2] + 1, lane);")
        from .inkling_mk import f2u
        for j in range(K):
            prog.raw(rnn, 0, 0, [P(self.rnn_w), P(self.rnn_b), P(self.mstate), P(dr.w1), P(self.blk), P(self.dhid),
                                 P(self.frnn), P(self.stw), j, P(self.jo)])
            prog.raw(mb, 0, 0, [P(dr.w2), P(self.b2), P(self.jo), P(self.mstate), P(self.dbase), P(self.dpart), j, self.Vp,
                                self.V, f2u(self.cap_logit)])
            prog.raw(am, G * TPG // 32, 0, [P(self.dpart), P(self.blk), j])

    def inject(self, prog, L):
        """Context K/V of the verify rows at positions st[0] + r, and f_rnn of every row."""
        P, ops = self.P, self.ops
        buf = "(threadgroup float*)tgmem"
        op = ops.add("imix", None, _vloop("4 * p[6]", "mk_imix(" + _pp("const bfloat16_t", 0) + ", " + _pp("const bfloat16_t", 1)
                                          + ", " + _pp("const float", 2) + ", " + _pp("const bfloat16_t", 3) + ", "
                                          + _pp("bfloat16_t", 4) + ", " + _pp("float", 5)
                                          + f", v / p[6], v % p[6], p[6], tid, lane, sgi, {buf})"))
        prog.raw(op, 0, 0, [P(self.hid), P(self.xf), P(self.alpha), P(self.n_mix), P(self.ixin), P(self.frnn), L])
        for i in range(3):
            self._gemv(prog, self.w_kc[i], self.ixin, self.ik, L, x_off=i * L * D, y_off=i * L * NKV * HD, xsl=D,
                       ysl=NKV * HD, nobar=True)
            self._gemv(prog, self.w_vc[i], self.ixin, self.iv, L, x_off=i * L * D, y_off=i * L * NKV * HD, xsl=D,
                       ysl=NKV * HD, nobar=i < 2)
        # store: unit (layer, row, kv head, k|v) per simdgroup; k gets norm + rope at its position
        op = ops.add("istore", None, "{ const int pos0 = ((const device int*)(ptrs[p[4]]))[0]; const uint LL = p[6], cap = p[5]; "
                     "for (uint u = gsg; u < 3 * LL * 16; u += nsg) { const uint i = u / (LL * 16), r = (u / 16) % LL, "
                     "h = (u / 2) % 8, isv = u % 2; "
                     "const device bfloat16_t* src = (isv ? " + _pp("const bfloat16_t", 1) + " : " + _pp("const bfloat16_t", 0)
                     + ") + (i * LL + r) * 1024 + h * 128; "
                     "device bfloat16_t* dst = " + _pp("bfloat16_t", 3) + " + (((size_t(i) * 2 + isv) * 8 + h) * cap + pos0 + r) * 128; "
                     "if (isv) { for (uint e = 0; e < 4; e++) dst[lane * 4 + e] = src[lane * 4 + e]; } "
                     "else mk_head_norm_rope(src, dst, " + _pp("const bfloat16_t", 2) + " + i * 128, pos0 + int(r), lane); } }")
        prog.raw(op, 0, 0, [P(self.ik), P(self.iv), P(self.n_kc), P(self.dkv), P(self.stw), self.cap, L])

    def build_spec(self):
        L = self.K + 1
        self.ops, self.nxmax = Ops(), L
        prog = Program()
        self.draft(prog)
        self.forward(prog, L)
        self.inject(prog, L)
        self.accept(prog, L)
        self.commit(prog, L)
        loop_pc = prog.raw(15, 0, 0, [1, 0, 1 + self.P(self.stw), 2, 1 << 30])
        self.progs["spec"] = (prog, loop_pc, self.ops.ext(f"ink_mk_spec_{L}_{self.rps}_{len(self.ops.ids)}"))
        self.op_ids = getattr(self, "op_ids", {})
        self.op_ids["spec"] = self.ops.ids
        # a draft-only program (tests)
        self.ops = Ops()
        dprog = Program()
        self.draft(dprog)
        self.progs["draft"] = (dprog, dprog.raw(15, 0, 0, [1, 0]), self.ops.ext(f"ink_mk_draft_{self.K}_{self.rps}_{len(self.ops.ids)}"))
        self.op_ids["draft"] = self.ops.ids

    def run(self, anchor, max_tokens, rounds=None):
        """Speculative decode from `anchor` (the next input, at position self.offset) until >= max_tokens are
        emitted. Returns (tokens, per-round [accepted, drafts...])."""
        st = np.array(self.stw, copy=False)
        st[0], st[1], st[2], st[3], st[4] = self.offset, anchor, 0, 0, 0
        np.array(self.blk, copy=False)[0] = anchor
        rounds = rounds or max_tokens
        assert max_tokens + LMAX <= self.max_new
        self.launch("spec", rounds, max_tokens)
        n, nr = int(st[2]), int(st[4])
        L = self.K + 1
        self.offset = int(st[0])
        return np.array(self.outtok)[:n].tolist(), np.array(self.hist)[: nr * L].reshape(nr, L).tolist()
