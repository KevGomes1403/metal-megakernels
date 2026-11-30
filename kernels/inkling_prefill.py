"""Fused prefill path for Inkling-2-Mini decoder layers (mlx-lm PR #2086).

The stock layer launches ~134 kernels per visit for a 2048-token chunk, most of them
fp32 casts and elementwise passes over the activations. This path keeps the same math
(same fp32 intermediates, same bf16 rounding points) but does each run of row-local
ops in one kernel, and merges projections that share an input into one GEMM:

  attn_in    rms(x) -> depth attention -> input norms (or message-gate inputs)
  [gates]    message gates: batched down GEMM, batched fp32 up GEMM, gate_out kernel
  GEMM       q|r|gate|sink (+k|v when they share the input), k (+dyn conv w), v
  qkv_post   k/v short convs, q/k/r L2 clips, v RMS, log-scaling tau (global)
  attention  NAX flash attention (kernels/inkling_attention.py), bias computed from r in-kernel
  o_proj     sigmoid gate fused into its input
  post_attn  post-attention conv, residual, rms, depth attention, post-attn norm
  MoE        router, sort, gather_qmm x2 (stock), combine kernel
  layer_out  post-MLP conv and residual

    from kernels.inkling_prefill import patch; patch(model)
"""

from types import SimpleNamespace

import mlx.core as mx
from mlx import nn

from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.inkling2 import layers as Lm

from .inkling_attention import pad_rel_proj, relative_attention_nax

TG = 256
MIN_L = 32
NAX_MIN_L = 256  # below this the stock kernel's smaller query blocks win
EPS = 1e-6

HEADER = """
template <int TG, int N>
inline void block_sums(thread float* v, threadgroup float* buf, uint lane, uint sg) {
    constexpr int W = TG / 32;
    for (int i = 0; i < N; i++) {
        float s = simd_sum(v[i]);
        if (lane == 0) buf[i * W + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N; i++) {
        float s = 0.0f;
        for (int k = 0; k < W; k++) s += buf[i * W + k];
        v[i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

# One threadgroup per token row; thread tid owns elements tid + j * TG.
ROW_PRELUDE = """
    const uint row = threadgroup_position_in_grid.x;
    const uint L = threadgroups_per_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr int E = (D + TG - 1) / TG;
    threadgroup float buf[16 * (TG / 32)];
"""

# Depth attention over K blocks + the partial (rows src[K]), query rows dq[Q].
DEPTH = """
    float att[Q][E];
    {
        float lg[(K + 1) * Q];
        for (int i = 0; i < (K + 1) * Q; i++) lg[i] = 0.0f;
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d >= D) break;
            for (int qq = 0; qq < Q; qq++) {
                const float qv = DQ[qq * D + d];
                for (int i = 0; i < K; i++) lg[i * Q + qq] += BLK(i, d) * qv;
                lg[K * Q + qq] += PART[j] * qv;
            }
        }
        block_sums<TG, (K + 1) * Q>(lg, buf, lane, sg);
        for (int qq = 0; qq < Q; qq++) {
            float m = -INFINITY;
            for (int i = 0; i <= K; i++) m = max(m, lg[i * Q + qq] * DSCALE);
            float z = 0.0f;
            for (int i = 0; i <= K; i++) { lg[i * Q + qq] = metal::exp(lg[i * Q + qq] * DSCALE - m); z += lg[i * Q + qq]; }
            for (int i = 0; i <= K; i++) lg[i * Q + qq] /= z;
        }
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            for (int qq = 0; qq < Q; qq++) {
                float o = 0.0f;
                if (d < D) {
                    for (int i = 0; i < K; i++) o += lg[i * Q + qq] * BLK(i, d);
                    o += lg[K * Q + qq] * PART[j];
                }
                att[qq][j] = o;
            }
        }
    }
"""

# rms-normalize rows v[N][E] (unweighted) in place
RMS_N = """
    {
        float ss[NR];
        for (int i = 0; i < NR; i++) {
            ss[i] = 0.0f;
            for (int j = 0; j < E; j++) ss[i] += RV[i][j] * RV[i][j];
        }
        block_sums<TG, NR>(ss, buf, lane, sg);
        for (int i = 0; i < NR; i++) {
            const float rn = metal::precise::rsqrt(ss[i] / D + EPS_);
            for (int j = 0; j < E; j++) RV[i][j] *= rn;
        }
    }
"""


def _rms(var, n):
    return RMS_N.replace("NR", str(n)).replace("RV", var)


def _src(body, D, extra=""):
    return (f"constexpr int D = {D};\nconstexpr float EPS_ = {EPS}f;\n"
            f"constexpr float DSCALE = {D ** -0.5!r}f;\n" + extra + ROW_PRELUDE + body)


# ---------------------------------------------------------------- attn_in
# x (L, D) bf16, blocks (K, L, D) f32, dq (Q, D) f32, lnw (Q, D) bf16, msgs (L, 4, D) f32
# MSG=0: out s (Q, L, D) bf16 = ln_q(depth_q)      [SWA: Q = 1]
# MSG=1: out ai (Q, L, D) f32, gin (3, L, 2D) bf16 = [rms(h_g), rms(m_g)], h_g = ai[Q == 1 ? 0 : g]
_ATTN_IN = """
    float xr[E];
    {
        float ss[1] = {0.0f};
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            xr[j] = d < D ? float(x[row * D + d]) : 0.0f;
            ss[0] += xr[j] * xr[j];
        }
        block_sums<TG, 1>(ss, buf, lane, sg);
        const float rn = metal::precise::rsqrt(ss[0] / D + EPS_);
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            xr[j] *= rn;
            if (d < D) nr[row * D + d] = xr[j];
        }
    }
#define BLK(i, d) blocks[(size_t(i) * L + row) * D + (d)]
#define PART xr
#define DQ dq
""" + DEPTH + """
#if MSG == 0
""" + _rms("att", "Q") + """
    for (int qq = 0; qq < Q; qq++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) s[(size_t(qq) * L + row) * D + d] = bfloat16_t(att[qq][j] * float(lnw[qq * D + d]));
        }
#else
    for (int qq = 0; qq < Q; qq++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) ai[(size_t(qq) * L + row) * D + d] = att[qq][j];
        }
    float mr[3][E];
    for (int g = 0; g < 3; g++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            mr[g][j] = d < D ? msgs[(size_t(row) * 4 + g) * D + d] : 0.0f;
        }
""" + _rms("att", "Q") + _rms("mr", 3) + """
    for (int g = 0; g < 3; g++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) {
                device bfloat16_t* o = gin + (size_t(g) * L + row) * 2 * D;
                o[d] = bfloat16_t(att[Q == 1 ? 0 : g][j]);
                o[D + d] = bfloat16_t(mr[g][j]);
            }
        }
#endif
"""


def _kernel(name, inputs, outputs, body, D=2304, extra=""):
    return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs,
                                source=_src(body, D, extra), header=HEADER)


_K = {}


def _get(name, key, make):
    k = (name, key)
    if k not in _K:
        _K[k] = make()
    return _K[k]


def attn_in(x, blocks, dq, lnw, msgs):
    L, D = x.shape
    K, Q, msg = blocks.shape[0], dq.shape[0], msgs is not None
    ker = _get("attn_in", msg, lambda: _kernel(
        f"ink_attn_in_{int(msg)}", ["x", "blocks", "dq", "lnw", "msgs"],
        ["nr", "ai", "gin"] if msg else ["nr", "s"], _ATTN_IN, D, f"#define MSG {int(msg)}\n"))
    if msg:
        shapes, dts = [(L, D), (Q, L, D), (3, L, 2 * D)], [mx.float32, mx.float32, mx.bfloat16]
    else:
        shapes, dts = [(L, D), (Q, L, D)], [mx.float32, mx.bfloat16]
    return ker(inputs=[x, blocks, dq, lnw, msgs if msg else dq],
               template=[("K", K), ("Q", Q), ("TG", TG)],
               grid=(L * TG, 1, 1), threadgroup=(TG, 1, 1), output_shapes=shapes, output_dtypes=dts)


# ---------------------------------------------------------------- gate_out
# h (HN, L, D) f32 (HN = 1: shared), msgs (L, 4, D) f32, fm (G, L, 2D) f32 pre-tanh
# [forget | message], lnw (G, D) bf16.  s (G, L, D) bf16 = ln_g((1 - tanh f) h + tanh(m) msg)
_GATE_OUT = """
    float o[G][E];
    for (int g = 0; g < G; g++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            float v = 0.0f;
            if (d < D) {
                const float hv = h[(size_t(HN == 1 ? 0 : g) * L + row) * D + d];
                const float mv = msgs[(size_t(row) * 4 + MOFF + g) * D + d];
                const device float* f = fm + (size_t(g) * L + row) * 2 * D;
                v = (1.0f - metal::tanh(f[d])) * hv + metal::tanh(f[D + d]) * mv;
            }
            o[g][j] = v;
        }
""" + _rms("o", "G") + """
    for (int g = 0; g < G; g++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) s[(size_t(g) * L + row) * D + d] = bfloat16_t(o[g][j] * float(lnw[g * D + d]));
        }
"""


def gate_out(h, msgs, fm, lnw, moff):
    G, L, D2 = fm.shape
    D = D2 // 2
    ker = _get("gate_out", None, lambda: _kernel("ink_gate_out", ["h", "msgs", "fm", "lnw"], ["s"], _GATE_OUT, D))
    return ker(inputs=[h, msgs, fm, lnw], template=[("G", G), ("HN", h.shape[0]), ("MOFF", moff), ("TG", TG)],
               grid=(L * TG, 1, 1), threadgroup=(TG, 1, 1),
               output_shapes=[(G, L, D)], output_dtypes=[mx.bfloat16])[0]


# ---------------------------------------------------------------- qkv_post
# pq (L, LDQ) holds q | r | gate | sink at OQ, ORR; pk (L, LDK) holds k at OK (+ dyn conv
# weights at ODK, global); pv likewise.  sk/sv (3, 1024) conv states.  SWA: wk/wv (1024, 4)
# conv1d weights.  Global: wk/wv (4, 1024) static weights.  off (1,) int32 cache offset.
_QKV_POST = """
    const uint t = threadgroup_position_in_grid.x;
    const uint L = threadgroups_per_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr int HQ = 24, HKV = 8, DH = 128, DR = 16, KC = HKV * DH;
    float tau = 1.0f;
    if (!SWA) {
        const float pos = float(off[0] + int(t));
        tau = 1.0f + 0.1f * metal::log(max((pos + 1.0f) / 8192.0f, 1.0f));
    }
    for (int job = sg; job < HQ + 2 * HKV + HQ / 4; job += TG / 32) {
        if (job < HQ) {                                   // q head: scaled L2 clip
            const int h = job;
            float v[4], ss = 0.0f;
            for (int e = 0; e < 4; e++) {
                const int c = h * DH + lane * 4 + e;
                v[e] = float(pq[size_t(t) * LDQ + OQ + c]) * float(qs[c]);
                ss += v[e] * v[e];
            }
            ss = simd_sum(ss);
            const float f = min(22.627416997969522f / (metal::sqrt(ss) + 1e-6f), 1.0f);
            for (int e = 0; e < 4; e++) {
                float o = float(bfloat16_t(v[e] * f));
                if (!SWA) o = o * tau;
                q[size_t(t) * HQ * DH + h * DH + lane * 4 + e] = bfloat16_t(o);
            }
        } else if (job < HQ + 2 * HKV) {                  // k / v head: short conv
            const bool isk = job < HQ + HKV;
            const int h = isk ? job - HQ : job - HQ - HKV;
            const device bfloat16_t* P = isk ? pk : pv;
            const int LD = isk ? LDK : LDV, O = isk ? OK : OV, OD = isk ? ODK : ODV;
            const device bfloat16_t* st = isk ? sk : sv;
            const device bfloat16_t* w = isk ? wk : wv;
            float y[4], ss = 0.0f;
            for (int e = 0; e < 4; e++) {
                const int c = h * DH + lane * 4 + e;
                float xin[4];                              // xin[i] = input at t - 3 + i
                for (int i = 0; i < 4; i++) {
                    const int tt = int(t) - 3 + i;
                    xin[i] = tt >= 0 ? float(P[size_t(tt) * LD + O + c]) : float(st[(3 + tt) * KC + c]);
                }
                float out;
                if (SWA) {
                    float acc = 0.0f;
                    for (int i = 0; i < 4; i++) acc += xin[i] * float(w[c * 4 + i]);
                    out = (float(bfloat16_t(acc)) + xin[3]) / 2.23606797749979f;
                } else {
                    float acc = 0.0f;
                    for (int l = 0; l < 4; l++) {
                        const float wt = float(w[l * KC + c]) + float(P[size_t(t) * LD + OD + h * 4 + l]);
                        acc += xin[3 - l] * wt;
                    }
                    out = (acc + xin[3]) / 3.0f;
                }
                y[e] = float(bfloat16_t(out));
                ss += y[e] * y[e];
            }
            ss = simd_sum(ss);
            float f;
            if (isk) f = min(22.627416997969522f / (metal::sqrt(ss) + 1e-6f), 1.0f);
            else f = metal::precise::rsqrt(ss / DH + 1e-6f);
            device bfloat16_t* dst = isk ? k : v;
            for (int e = 0; e < 4; e++) dst[size_t(t) * KC + h * DH + lane * 4 + e] = bfloat16_t(y[e] * f);
        } else {                                           // 4 r heads: scaled L2 clip
            const int h = (job - HQ - 2 * HKV) * 4 + lane / 8;
            float v[2], ss = 0.0f;
            for (int e = 0; e < 2; e++) {
                const int c = h * DR + (lane % 8) * 2 + e;
                v[e] = float(pq[size_t(t) * LDQ + ORR + c]) * float(rs[c]);
                ss += v[e] * v[e];
            }
            ss += simd_shuffle_xor(ss, 1);
            ss += simd_shuffle_xor(ss, 2);
            ss += simd_shuffle_xor(ss, 4);
            const float f = min(8.0f / (metal::sqrt(ss) + 1e-6f), 1.0f);
            for (int e = 0; e < 2; e++) {
                float o = float(bfloat16_t(v[e] * f));
                if (!SWA) o = o * tau;
                r[size_t(t) * HQ * DR + h * DR + (lane % 8) * 2 + e] = bfloat16_t(o);
            }
        }
    }
"""


def qkv_post(pq, oq, orr, pk, ok, odk, pv, ov, odv, sk, sv, wk, wv, qs, rs, off, swa):
    L = pq.shape[0]
    ker = _get("qkv_post", None, lambda: mx.fast.metal_kernel(
        name="ink_qkv_post", input_names=["pq", "pk", "pv", "sk", "sv", "wk", "wv", "qs", "rs", "off"],
        output_names=["q", "k", "v", "r"], source=_QKV_POST))
    return ker(inputs=[pq, pk, pv, sk, sv, wk, wv, qs, rs, off],
               template=[("SWA", swa), ("LDQ", pq.shape[1]), ("OQ", oq), ("ORR", orr),
                         ("LDK", pk.shape[1]), ("OK", ok), ("ODK", odk),
                         ("LDV", pv.shape[1]), ("OV", ov), ("ODV", odv), ("TG", TG)],
               grid=(L * TG, 1, 1), threadgroup=(TG, 1, 1),
               output_shapes=[(L, 24, 128), (L, 8, 128), (L, 8, 128), (L, 24, 16)],
               output_dtypes=[mx.bfloat16] * 4)


# ---------------------------------------------------------------- post_attn
# y (L, D) o_proj out, sc (3, D) conv state, wc (D, 4), x (L, D) layer input, blocks
# (K, L, D) f32 (after the boundary append), mq (D,) f32, lnw (D,) bf16, msgs (L, 4, D).
# out res (L, D) f32 and MSG=0: h2 (L, D) bf16; MSG=1: h (L, D) f32, gin (1, L, 2D) bf16
_POST_ATTN = """
    float res[E];
    {
        float ss[1] = {0.0f};
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            float rv = 0.0f;
            if (d < D) {
                float acc = 0.0f;
                for (int i = 0; i < 4; i++) {
                    const int tt = int(row) - 3 + i;
                    const float xin = tt >= 0 ? float(y[size_t(tt) * D + d]) : float(sc[(3 + tt) * D + d]);
                    acc += xin * float(wc[d * 4 + i]);
                }
                const float hs = float(bfloat16_t((float(bfloat16_t(acc)) + float(y[size_t(row) * D + d])) / 2.23606797749979f));
                rv = BOUND ? hs : float(x[size_t(row) * D + d]) + hs;
                res_out[size_t(row) * D + d] = rv;
            }
            res[j] = rv;
            ss[0] += rv * rv;
        }
        block_sums<TG, 1>(ss, buf, lane, sg);
        const float rn = metal::precise::rsqrt(ss[0] / D + EPS_);
        for (int j = 0; j < E; j++) res[j] *= rn;
    }
#define BLK(i, d) blocks[(size_t(i) * L + row) * D + (d)]
#define PART res
#define DQ mq
""" + DEPTH + """
#if MSG == 0
""" + _rms("att", 1) + """
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TG;
        if (d < D) h2[size_t(row) * D + d] = bfloat16_t(att[0][j] * float(lnw[d]));
    }
#else
    float mr[1][E];
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TG;
        if (d < D) h[size_t(row) * D + d] = att[0][j];
        mr[0][j] = d < D ? msgs[(size_t(row) * 4 + 3) * D + d] : 0.0f;
    }
""" + _rms("att", 1) + _rms("mr", 1) + """
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TG;
        if (d < D) {
            gin[size_t(row) * 2 * D + d] = bfloat16_t(att[0][j]);
            gin[size_t(row) * 2 * D + D + d] = bfloat16_t(mr[0][j]);
        }
    }
#endif
"""


def post_attn(y, sc, wc, x, blocks, mq, lnw, msgs, bound):
    L, D = y.shape
    msg = msgs is not None
    ker = _get("post_attn", msg, lambda: _kernel(
        f"ink_post_attn_{int(msg)}", ["y", "sc", "wc", "x", "blocks", "mq", "lnw", "msgs"],
        ["res_out", "h", "gin"] if msg else ["res_out", "h2"], _POST_ATTN, D, f"#define MSG {int(msg)}\n"))
    if msg:
        shapes, dts = [(L, D), (L, D), (1, L, 2 * D)], [mx.float32, mx.float32, mx.bfloat16]
    else:
        shapes, dts = [(L, D), (L, D)], [mx.float32, mx.bfloat16]
    return ker(inputs=[y, sc, wc, x, blocks, mq, lnw, msgs if msg else mq],
               template=[("K", blocks.shape[0]), ("Q", 1), ("BOUND", bound), ("TG", TG)],
               grid=(L * TG, 1, 1), threadgroup=(TG, 1, 1), output_shapes=shapes, output_dtypes=dts)


# ---------------------------------------------------------------- MoE combine + layer out
_INVERT = """
    const uint i = thread_position_in_grid.x;
    inv[order[i]] = i;
"""

_COMBINE = """
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    uint src[8];
    float w[8];
    for (int k = 0; k < 8; k++) { src[k] = inv[row * 8 + k]; w[k] = wts[row * 8 + k]; }
    for (int d = tid; d < D; d += TG) {
        float acc = 0.0f;
        for (int k = 0; k < 8; k++) acc += float(ys[size_t(src[k]) * D + d]) * w[k];
        mo[size_t(row) * D + d] = bfloat16_t(acc);
    }
"""

_LAYER_OUT = """
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    for (int d = tid; d < D; d += TG) {
        float acc = 0.0f;
        for (int i = 0; i < 4; i++) {
            const int tt = int(row) - 3 + i;
            const float xin = tt >= 0 ? float(mo[size_t(tt) * D + d]) : float(sc[(3 + tt) * D + d]);
            acc += xin * float(wc[d * 4 + i]);
        }
        const float hs = float(bfloat16_t((float(bfloat16_t(acc)) + float(mo[size_t(row) * D + d])) / 2.23606797749979f));
        out[size_t(row) * D + d] = bfloat16_t(res[size_t(row) * D + d] + hs);
    }
"""


def invert(order):
    ker = _get("invert", None, lambda: mx.fast.metal_kernel(
        name="ink_invert", input_names=["order"], output_names=["inv"], source=_INVERT))
    n = order.size
    return ker(inputs=[order], grid=(n, 1, 1), threadgroup=(256, 1, 1),
               output_shapes=[(n,)], output_dtypes=[mx.uint32])[0]


def combine(ys, inv, wts):
    D = ys.shape[-1]
    L = wts.shape[0]
    ker = _get("combine", None, lambda: mx.fast.metal_kernel(
        name="ink_combine", input_names=["ys", "inv", "wts"], output_names=["mo"], source=_COMBINE))
    return ker(inputs=[ys, inv, wts], template=[("D", D), ("TG", TG)],
               grid=(L * TG, 1, 1), threadgroup=(TG, 1, 1), output_shapes=[(L, D)], output_dtypes=[mx.bfloat16])[0]


def layer_out(mo, sc, wc, res):
    L, D = mo.shape
    ker = _get("layer_out", None, lambda: mx.fast.metal_kernel(
        name="ink_layer_out", input_names=["mo", "sc", "wc", "res"], output_names=["out"], source=_LAYER_OUT))
    return ker(inputs=[mo, sc, wc, res], template=[("D", D), ("TG", TG)],
               grid=(L * TG, 1, 1), threadgroup=(TG, 1, 1), output_shapes=[(L, D)], output_dtypes=[mx.bfloat16])[0]


@mx.compile
def _gate_mul(a, g):
    return (a.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))).astype(mx.bfloat16)


# ---------------------------------------------------------------- weights
def _prep(layer):
    """Concatenate projections that can share a GEMM; the modules keep views of the result."""
    a = layer.self_attn
    for n in ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj", "o_proj"):
        m = getattr(a, n)
        assert type(m) is nn.Linear and m.weight.dtype == mx.bfloat16, n
    swa = isinstance(layer, Lm.SlidingDecoderLayer)
    parts = [("q_proj", a.q_proj), ("r_proj", a.r_proj), ("gate_proj", a.gate_proj), ("sink_proj", a.sink_proj),
             ("k_proj", a.k_proj)]
    if not swa:
        parts.append(("k_wp", a.k_sconv.weight_proj))
    parts.append(("v_proj", a.v_proj))
    if not swa:
        parts.append(("v_wp", a.v_sconv.weight_proj))
    W = mx.concatenate([m.weight for _, m in parts])
    offs, o = {}, 0
    for n, m in parts:
        offs[n] = (o, o + m.weight.shape[0])
        o += m.weight.shape[0]
    mx.eval(W)
    for n, m in parts:
        lo, hi = offs[n]
        m.weight = W[lo:hi]
    p = {"W": W, "offs": offs, "swa": swa,
         "qg": (0, offs["sink_proj"][1]), "kg": (offs["k_proj"][0], offs["v_proj"][0]),
         "vg": (offs["v_proj"][0], o)}
    if swa:
        p["wk"] = a.k_sconv.conv1d.weight.reshape(-1)
        p["wv"] = a.v_sconv.conv1d.weight.reshape(-1)
    else:
        p["wk"] = a.k_sconv.static_weight.reshape(-1)
        p["wv"] = a.v_sconv.static_weight.reshape(-1)
    p["pp"] = pad_rel_proj(a.rel_logits_proj.proj)
    p["qs"] = a.q_l2_clip.scale.reshape(-1)
    p["rs"] = a.rel_l2_clip.scale.reshape(-1)
    p["wpa"] = layer.post_attention_convolution.conv1d.weight.reshape(-1)
    p["wpm"] = layer.post_mlp_convolution.conv1d.weight.reshape(-1)
    if swa:
        p["lnw"] = layer.input_layernorm.weight[None]
    else:
        p["lnw"] = mx.stack([layer.q_input_layernorm.weight, layer.k_input_layernorm.weight,
                             layer.v_input_layernorm.weight])
    if hasattr(layer, "q_message_gate"):
        gates = [layer.q_message_gate, layer.k_message_gate, layer.v_message_gate]
        p["gd"] = mx.stack([g.down_proj.weight for g in gates]).swapaxes(1, 2)          # (3, 2D, 64)
        p["gu"] = mx.stack([mx.concatenate([g.forget_gate_proj.weight, g.message_gate_proj.weight])
                            for g in gates]).swapaxes(1, 2)                                # (3, 64, 2D)
        g = layer.mlp_message_gate
        p["md"] = g.down_proj.weight.T[None]
        p["mu"] = mx.concatenate([g.forget_gate_proj.weight, g.message_gate_proj.weight]).T[None]
        p["lnw3"] = mx.concatenate([p["lnw"]] * 3) if swa else p["lnw"]
    mx.eval([v for v in p.values() if isinstance(v, mx.array)])
    # A plain object, not a dict: nn.Module would register a dict's arrays as parameters.
    return SimpleNamespace(**p)


def _gates(gin, wd, wu):
    """Message gate GEMMs: (G, L, 2D) bf16 -> (G, L, 2D) f32 pre-tanh [forget | message]."""
    return (gin @ wd).astype(mx.float32) @ wu


def _conv_tail(xs, state):
    """New conv state: the last 3 conv inputs."""
    if xs.shape[0] >= 3:
        return mx.contiguous(xs[-3:])[None]
    return mx.concatenate([state[0], xs])[-3:][None]


def fast_layer(self, hidden_states, block_states, cache, messages):
    p = self._ink
    B, L, D = hidden_states.shape
    kv_cache, conv = cache[0], cache[1]
    st = [c[0] if c is not None else mx.zeros((3, c_dim), mx.bfloat16)
          for c, c_dim in zip(conv.cache, (1024, 1024, D, D))]
    x = hidden_states[0]
    msgs = messages[0] if messages is not None else None
    a = self.self_attn
    W, swa = p.W, p.swa
    dq = self.attention_input.query.reshape(-1, D)

    # attention inputs; base[g] = first W row of the GEMM that produced group g
    if msgs is None:
        nr, s = attn_in(x, block_states[:, 0], dq, p.lnw, None)
    else:
        nr, ai, gin = attn_in(x, block_states[:, 0], dq, p.lnw, msgs)
        s = gate_out(ai, msgs, _gates(gin, p.gd, p.gu), p.lnw3, 0)
    if s.shape[0] == 1:
        pq = pk = pv = s[0] @ W.T
        base = {"qg": 0, "kg": 0, "vg": 0}
    else:
        pq, pk, pv = (s[i] @ W[slice(*getattr(p, g))].T for i, g in enumerate(("qg", "kg", "vg")))
        base = {g: getattr(p, g)[0] for g in ("qg", "kg", "vg")}
    offs = p.offs
    oq, orr, og, osk = (offs[n][0] - base["qg"] for n in ("q_proj", "r_proj", "gate_proj", "sink_proj"))
    ok, ov = offs["k_proj"][0] - base["kg"], offs["v_proj"][0] - base["vg"]
    odk = 0 if swa else offs["k_wp"][0] - base["kg"]
    odv = 0 if swa else offs["v_wp"][0] - base["vg"]
    off = mx.array([kv_cache.offset], mx.int32)
    q, k, v, r = qkv_post(pq, oq, orr, pk, ok, odk, pv, ov, odv, st[0], st[1], p.wk, p.wv,
                          p.qs, p.rs, off, swa)
    conv[0] = _conv_tail(pk[:, ok:ok + 1024], st[0][None])
    conv[1] = _conv_tail(pv[:, ov:ov + 1024], st[1][None])

    # attention
    keys, values = kv_cache.update_and_fetch(k[None].transpose(0, 2, 1, 3), v[None].transpose(0, 2, 1, 3))
    sinks = pq[None, :, osk:osk + 24]
    qt = q[None].transpose(0, 2, 1, 3)
    if L >= NAX_MIN_L:
        S = keys.shape[2]
        attn = relative_attention_nax(qt, keys, values, r[None], p.pp, sinks, scale=a.scaling,
                                      window=a.sliding_window, key_start=mx.array([S - kv_cache.offset]))
    else:
        attn = a._attention(qt, keys, values, a.rel_logits_proj(r[None]), sinks, kv_cache)
    y = a.o_proj(_gate_mul(attn.reshape(L, -1), pq[:, og:og + 3072]))
    conv[2] = _conv_tail(y, st[2][None])

    # post attention
    if self.is_block_boundary:
        block_states = mx.concatenate([block_states, nr[None, None]])
    mq = self.mlp_input.query.reshape(-1, D)
    lnw = self.post_attention_layernorm.weight
    if msgs is None:
        res, h2 = post_attn(y, st[2], p.wpa, x, block_states[:, 0], mq, lnw, None, self.is_block_boundary)
    else:
        res, h, gin = post_attn(y, st[2], p.wpa, x, block_states[:, 0], mq, lnw, msgs, self.is_block_boundary)
        h2 = gate_out(h[None], msgs, _gates(gin, p.md, p.mu), lnw[None], 3)[0]

    # MoE
    mlp = self.mlp
    logits = h2.astype(mx.float32) @ mlp.gate.weight.T
    idx, wts = expert_routing(logits, mlp.gate.e_score_correction_bias, top_k=mlp.gate.top_k, multiplier=1.0,
                              score_eps=Lm._ROUTER_SCORE_EPS, route_scale=mlp.gate.routed_scaling_factor)
    ex = mlp.experts
    flat = idx.flatten()
    order = mx.argsort(flat)
    xs = h2[order // idx.shape[-1]][:, None, :]
    sidx = flat[order]
    gu = ex.gate_up_proj(xs, sidx, sorted_indices=True)
    ys = ex.down_proj(ex.act_fn(gu[..., 0::2], gu[..., 1::2]), sidx, sorted_indices=True)
    mo = combine(ys.reshape(-1, D), invert(order.astype(mx.uint32)), wts.astype(mx.float32))
    conv[3] = _conv_tail(mo, st[3][None])
    out = layer_out(mo, st[3], p.wpm, res)
    conv.advance(L)
    return out[None], block_states


_orig_call = Lm.DecoderLayer.__call__


def _call(self, hidden_states, block_states, *, cache=None, conv_mask=None, messages=None):
    B, L, _ = hidden_states.shape
    ok = (getattr(self, "_ink", None) is not None and B == 1 and L >= MIN_L and cache is not None
          and conv_mask is None and block_states is not None and self.attention_input is not None
          and self.mlp.sharding_group is None and cache[1].lengths is None
          and type(cache[0]) in (KVCache, RotatingKVCache))
    if not ok:
        return _orig_call(self, hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages)
    return fast_layer(self, hidden_states, block_states, cache, messages)


def patch(model):
    for layer in model.model.language_model.layers:
        if layer.attention_input is not None:
            layer._ink = _prep(layer)
    patch_call()


def patch_call():
    Lm.DecoderLayer.__call__ = _call


def unpatch():
    Lm.DecoderLayer.__call__ = _orig_call
