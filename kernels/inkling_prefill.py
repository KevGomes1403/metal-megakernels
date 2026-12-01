"""Fused prefill path for Inkling-2-Mini decoder layers (mlx-lm PR #2086).

The stock layer launches ~134 kernels per visit for a 2048-token chunk, most of them
fp32 casts and elementwise passes over the activations. This path keeps the same math
(same fp32 intermediates, same bf16 rounding points) but does each run of row-local
ops in one kernel, and merges projections that share an input into one GEMM:

  attn_in    rms(x) -> depth attention -> input norms (or message-gate inputs)
  [gates]    message gates: batched down GEMM, batched fp32 up GEMM, gate_out kernel
  GEMM       q|r|gate|sink (+k|v when they share the input), k (+dyn conv w), v
  qkv_post   k/v short convs, q/k/r L2 clips, v RMS, log-scaling tau (global)
  attention  L >= 256: NAX flash attention (kernels/inkling_attention.py), bias from r in-kernel;
             L == 1: split-K decode kernel with the output gate (kernels/inkling_decode_attn.py)
  o_proj     sigmoid gate fused into its input
  post_attn  post-attention conv, residual, rms, depth attention, post-attn norm
  MoE        L <= 16 (NVFP4): moe_up (GEMV + SwiGLU), moe_down (GEMV + combine + conv + residual);
             else router, sort, gather_qmm x2 (stock), combine kernel, layer_out (conv + residual)

    from kernels.inkling_prefill import patch; patch(model)
"""

from types import SimpleNamespace

import mlx.core as mx
from mlx import nn

from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.inkling2 import layers as Lm

from .inkling_attention import pad_rel_proj, relative_attention_nax
from .inkling_decode_attn import MAXS as DEC_1P_MAXS, decode_attention, decode_attention_1p
from .inkling_decode_moe import moe_decode, moe_small
from .inkling_kvq import Q8KVCache
from .inkling_moe_prefill import gate_up_swiglu

TG = 256


def _tg(L):
    """Row-kernel threadgroup size: a few rows (decode) get 1024 threads, so one row's
    serial work and reductions are short; long chunks use 256 for occupancy."""
    return 1024 if L <= 8 else TG
MIN_L = 1
KV_FAKEQ = None        # quality study only: callable applied to K and V before the cache
KV_FAKEQ_SWA = False   # also for sliding-window layers (else global layers only)
ASYNC_EACH_LAYER = False   # set by kernels/inkling_offload.ExpertCache.install
ABLATE = set()   # profiling only: parts of fast_layer to skip (see bench)
NAX_MIN_L = 256
DECODE_MOE_MAX_L = 16
SMALL_L = 8   # decode-shaped message path (gate_small, depth_attn)   # GEMV MoE kernels (kernels/inkling_decode_moe.py) up to this many tokens  # below this the stock kernel's smaller query blocks win
EPS = 1e-6

HEADER = """
// Sum N values over the threadgroup: simdgroup partials, then simdgroup 0 reduces
// each value with one simd_sum (W <= 32), and every thread reads the N results.
template <int TG, int N>
inline void block_sums(thread float* v, threadgroup float* buf, uint lane, uint sg) {
    constexpr int W = TG / 32;
    for (int i = 0; i < N; i++) {
        float s = simd_sum(v[i]);
        if (lane == 0) buf[i * W + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int i = 0; i < N; i++) {
            const float t = simd_sum(int(lane) < W ? buf[i * W + lane] : 0.0f);
            if (lane == 0) buf[i * W] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N; i++) v[i] = buf[i * W];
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
#if NOATT
    float att[1][E];
#endif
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
#if NOATT
            att[0][j] = xr[j];             // no depth attention: the layer input itself
#endif
            xr[j] *= rn;
            if (WRITE_NR && d < D) nr[row * D + d] = xr[j];
        }
    }
#if !NOATT
#define BLK(i, d) blocks[(size_t(i) * L + row) * D + (d)]
#define PART xr
#define DQ dq
""" + DEPTH + """
#endif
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


def attn_in(x, blocks, dq, lnw, msgs, write_nr=True):
    """blocks None: the layer has no depth-attention input (layer 0), s = ln(x)."""
    L, D = x.shape
    noatt = blocks is None
    if noatt:
        blocks, dq = x, lnw
    K, Q, msg = (0 if noatt else blocks.shape[0]), dq.shape[0], msgs is not None
    ker = _get("attn_in", (msg, noatt), lambda: _kernel(
        f"ink_attn_in_{int(msg)}{int(noatt)}", ["x", "blocks", "dq", "lnw", "msgs"],
        ["nr", "ai", "gin"] if msg else ["nr", "s"], _ATTN_IN, D,
        f"#define MSG {int(msg)}\n#define NOATT {int(noatt)}\n"))
    nrs = (L, D) if write_nr else (1, 1)
    if msg:
        shapes, dts = [nrs, (Q, L, D), (3, L, 2 * D)], [mx.float32, mx.float32, mx.bfloat16]
    else:
        shapes, dts = [nrs, (Q, L, D)], [mx.float32, mx.bfloat16]
    return ker(inputs=[x, blocks, dq, lnw, msgs if msg else dq],
               template=[("K", K), ("Q", Q), ("TG", _tg(L)), ("WRITE_NR", write_nr)],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1), output_shapes=shapes, output_dtypes=dts)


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
                v = (1.0f - metal::precise::tanh(f[d])) * hv + metal::precise::tanh(f[D + d]) * mv;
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
    return ker(inputs=[h, msgs, fm, lnw], template=[("G", G), ("HN", h.shape[0]), ("MOFF", moff), ("TG", _tg(L))],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1),
               output_shapes=[(G, L, D)], output_dtypes=[mx.bfloat16])[0]


# ---------------------------------------------------------------- small-L message path
# depth attention of Q learned queries over K blocks + partial, one row per threadgroup.
_DEPTH_ATTN = """
    float pr[E];
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TG;
        pr[j] = d < D ? partial[row * D + d] : 0.0f;
    }
#define BLK(i, d) blocks[(size_t(i) * L + row) * D + (d)]
#define PART pr
#define DQ dq
""" + DEPTH + """
    for (int qq = 0; qq < Q; qq++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) out[(size_t(row) * Q + qq) * D + d] = att[qq][j];
        }
"""


def depth_attn(blocks, partial, dq):
    """blocks (K, L, D) f32, partial (L, D) f32, dq (Q, D) f32 -> (L, Q, D) f32."""
    L, D = partial.shape
    ker = _get("depth_attn", None, lambda: _kernel("ink_depth_attn", ["blocks", "partial", "dq"], ["out"],
                                                    _DEPTH_ATTN, D))
    return ker(inputs=[blocks, partial, dq], template=[("K", blocks.shape[0]), ("Q", dq.shape[0]), ("TG", _tg(L))],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1),
               output_shapes=[(L, dq.shape[0], D)], output_dtypes=[mx.float32])[0]


# gate up-projection + gate output: o[g, t, d] = (1 - tanh f) h + tanh(m) msg with
# [f | m] = dn[g, t] @ wr[g].T (fp32, rank 64). A simdgroup takes OPS outputs d of one (g, t);
# lanes split the rank, so each weight row (256 B) is one coalesced load.
_GATE_UP = """
    constexpr int OPS = 4, RK = 64;
    const uint gt = threadgroup_position_in_grid.y;           // g * L + t
    const uint g = gt / L, t = gt % L;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int d0 = (threadgroup_position_in_grid.x * (TGS / 32) + sg) * OPS;
    const float a0 = float(dn[size_t(gt) * RK + lane * 2]), a1 = float(dn[size_t(gt) * RK + lane * 2 + 1]);
    for (int i = 0; i < OPS; i++) {
        const int d = d0 + i;
        if (d >= D) break;
        const device float* wf = wr + (size_t(g) * 2 * D + d) * RK + lane * 2;
        const device float* wm = wf + size_t(D) * RK;
        const float f = simd_sum(a0 * wf[0] + a1 * wf[1]);
        const float m = simd_sum(a0 * wm[0] + a1 * wm[1]);
        if (lane == 0) {
            const float hv = h[(size_t(HN == 1 ? 0 : g) * L + t) * D + d];
            const float mv = msgs[(size_t(t) * 4 + MOFF + g) * D + d];
            o[size_t(gt) * D + d] = (1.0f - metal::precise::tanh(f)) * hv + metal::precise::tanh(m) * mv;
        }
    }
"""

# s[r] = bf16(rms(o[r]) * lnw[r / L])
_RMS_LN = """
    float v[1][E];
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TG;
        v[0][j] = d < D ? o[size_t(row) * D + d] : 0.0f;
    }
""" + _rms("v", 1) + """
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TG;
        if (d < D) s[size_t(row) * D + d] = bfloat16_t(v[0][j] * float(lnw[(row / LL) * D + d]));
    }
"""


def gate_small(dn, wr, h, msgs, lnw, moff):
    """dn (G, L, 64) bf16 gate down-proj outputs, wr (G, 2D, 64) f32 [forget; message]
    up-proj rows, h (HN, L, D) f32, msgs (L, 4, D) f32, lnw (G, D). Returns the normed gate
    outputs (G, L, D) bf16, as gate_out."""
    G, L, _ = dn.shape
    D = h.shape[-1]
    ku = _get("gate_up", None, lambda: mx.fast.metal_kernel(
        name="ink_gate_up", input_names=["dn", "wr", "h", "msgs"], output_names=["o"], source=_GATE_UP))
    tgs = 256
    o = ku(inputs=[dn, wr, h, msgs], template=[("D", D), ("L", L), ("HN", h.shape[0]), ("MOFF", moff), ("TGS", tgs)],
           grid=((D + tgs // 32 * 4 - 1) // (tgs // 32 * 4) * tgs, G * L, 1), threadgroup=(tgs, 1, 1),
           output_shapes=[(G, L, D)], output_dtypes=[mx.float32])[0]
    kn = _get("rms_ln", None, lambda: _kernel("ink_rms_ln", ["o", "lnw"], ["s"], _RMS_LN, D))
    return kn(inputs=[o, lnw], template=[("LL", L), ("TG", _tg(L))],
              grid=(G * L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1),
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
        tau = 1.0f + 0.1f * metal::precise::log(max((pos + 1.0f) / 8192.0f, 1.0f));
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
            const float f = min(22.627416997969522f / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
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
            if (isk) f = min(22.627416997969522f / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
            else f = metal::precise::rsqrt(ss / DH + 1e-6f);
            device bfloat16_t* dst = isk ? k : v;
            for (int e = 0; e < 4; e++) dst[size_t(t) * KC + h * DH + lane * 4 + e] = bfloat16_t(y[e] * f);
            // next conv state: inputs at window positions L .. L+2 (state rows, then rows of P)
            device bfloat16_t* ns = isk ? nsk : nsv;
            for (int e = 0; e < 4; e++) {
                const int c = h * DH + lane * 4 + e;
                if (int(t) >= int(L) - 3) ns[(int(t) - (int(L) - 3)) * KC + c] = P[size_t(t) * LD + O + c];
                if (t == 0)
                    for (int i = 0; i < 3; i++)
                        if (int(L) + i < 3) ns[i * KC + c] = st[(int(L) + i) * KC + c];
            }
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
            const float f = min(8.0f / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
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
        output_names=["q", "k", "v", "r", "nsk", "nsv"], source=_QKV_POST))
    return ker(inputs=[pq, pk, pv, sk, sv, wk, wv, qs, rs, off],
               template=[("SWA", swa), ("LDQ", pq.shape[1]), ("OQ", oq), ("ORR", orr),
                         ("LDK", pk.shape[1]), ("OK", ok), ("ODK", odk),
                         ("LDV", pv.shape[1]), ("OV", ov), ("ODV", odv), ("TG", _tg(L))],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1),
               output_shapes=[(L, 24, 128), (L, 8, 128), (L, 8, 128), (L, 24, 16), (3, 1024), (3, 1024)],
               output_dtypes=[mx.bfloat16] * 6)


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
                if (int(row) >= int(L) - 3) nsa[(int(row) - (int(L) - 3)) * D + d] = y[size_t(row) * D + d];
                if (row == 0)
                    for (int i = 0; i < 3; i++)
                        if (int(L) + i < 3) nsa[i * D + d] = sc[(int(L) + i) * D + d];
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
        ["res_out", "h", "gin", "nsa"] if msg else ["res_out", "h2", "nsa"], _POST_ATTN, D, f"#define MSG {int(msg)}\n"))
    if msg:
        shapes, dts = [(L, D), (L, D), (1, L, 2 * D), (3, D)], [mx.float32, mx.float32, mx.bfloat16, mx.bfloat16]
    else:
        shapes, dts = [(L, D), (L, D), (3, D)], [mx.float32, mx.bfloat16, mx.bfloat16]
    return ker(inputs=[y, sc, wc, x, blocks, mq, lnw, msgs if msg else mq],
               template=[("K", blocks.shape[0]), ("Q", 1), ("BOUND", bound), ("TG", _tg(L))],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1), output_shapes=shapes, output_dtypes=dts)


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
    return ker(inputs=[ys, inv, wts], template=[("D", D), ("TG", _tg(L))],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1), output_shapes=[(L, D)], output_dtypes=[mx.bfloat16])[0]


def layer_out(mo, sc, wc, res):
    L, D = mo.shape
    ker = _get("layer_out", None, lambda: mx.fast.metal_kernel(
        name="ink_layer_out", input_names=["mo", "sc", "wc", "res"], output_names=["out"], source=_LAYER_OUT))
    return ker(inputs=[mo, sc, wc, res], template=[("D", D), ("TG", _tg(L))],
               grid=(L * _tg(L), 1, 1), threadgroup=(_tg(L), 1, 1), output_shapes=[(L, D)], output_dtypes=[mx.bfloat16])[0]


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


def _row(a, i=0):
    """a[i] along axis 0 as a view. Integer indexing in MLX is a Gather (a copy kernel)."""
    return a[i:i + 1].reshape(a.shape[1:])


_ORIG_CONV_STATE = Lm._conv_state


def _conv_tail(xs, state):
    """New conv state: the last 3 conv inputs. If Lm._conv_state is hooked (the DSpark
    rollback records conv windows), give it the full window as the stock layer does."""
    if Lm._conv_state is not _ORIG_CONV_STATE:
        return Lm._conv_state(mx.concatenate([state, xs[None]], axis=1), None, 3)
    if xs.shape[0] >= 3:
        return mx.contiguous(xs[-3:])[None]
    return mx.concatenate([_row(state), xs])[-3:][None]


def fast_layer(self, hidden_states, block_states, cache, messages):
    p = self._ink
    B, L, D = hidden_states.shape
    kv_cache, conv = cache[0], cache[1]
    st = [c.reshape(3, c_dim) if c is not None else mx.zeros((3, c_dim), mx.bfloat16)
          for c, c_dim in zip(conv.cache, (1024, 1024, D, D))]
    x = _row(hidden_states)
    msgs = _row(messages) if messages is not None else None
    blocks = block_states.reshape(block_states.shape[0], L, D) if block_states is not None else None
    a = self.self_attn
    W, swa = p.W, p.swa
    dq = self.attention_input.query.reshape(-1, D) if self.attention_input is not None else None
    bnd = self.is_block_boundary

    # attention inputs; base[g] = first W row of the GEMM that produced group g
    if msgs is None:
        nr, s = attn_in(x, blocks, dq, p.lnw, None, bnd)
    else:
        nr, ai, gin = attn_in(x, blocks, dq, p.lnw, msgs, bnd)
        if L <= SMALL_L:
            s = gate_small(gin @ p.gd, p.gu.swapaxes(1, 2), ai, msgs, p.lnw3, 0)
        else:
            s = gate_out(ai, msgs, _gates(gin, p.gd, p.gu), p.lnw3, 0)
    if "proj" in ABLATE:
        pq = pk = pv = mx.zeros((L, W.shape[0]), mx.bfloat16)
        base = {"qg": 0, "kg": 0, "vg": 0}
    elif s.shape[0] == 1:
        pq = pk = pv = _row(s) @ W.T
        base = {"qg": 0, "kg": 0, "vg": 0}
    else:
        pq, pk, pv = (_row(s, i) @ W[slice(*getattr(p, g))].T for i, g in enumerate(("qg", "kg", "vg")))
        base = {g: getattr(p, g)[0] for g in ("qg", "kg", "vg")}
    offs = p.offs
    oq, orr, og, osk = (offs[n][0] - base["qg"] for n in ("q_proj", "r_proj", "gate_proj", "sink_proj"))
    ok, ov = offs["k_proj"][0] - base["kg"], offs["v_proj"][0] - base["vg"]
    odk = 0 if swa else offs["k_wp"][0] - base["kg"]
    odv = 0 if swa else offs["v_wp"][0] - base["vg"]
    off = mx.array([kv_cache.offset], mx.int32)
    q, k, v, r, nsk, nsv = qkv_post(pq, oq, orr, pk, ok, odk, pv, ov, odv, st[0], st[1], p.wk, p.wv,
                                    p.qs, p.rs, off, swa)
    if KV_FAKEQ is not None and (not swa or KV_FAKEQ_SWA):   # quality study: quantize-dequantize K/V
        k, v = KV_FAKEQ(k), KV_FAKEQ(v)
    hooked = Lm._conv_state is not _ORIG_CONV_STATE
    conv[0] = _conv_tail(pk[:, ok:ok + 1024], st[0][None]) if hooked else nsk[None]
    conv[1] = _conv_tail(pv[:, ov:ov + 1024], st[1][None]) if hooked else nsv[None]

    # attention
    keys, values = kv_cache.update_and_fetch(k[None].transpose(0, 2, 1, 3), v[None].transpose(0, 2, 1, 3))
    sinks = pq[None, :, osk:osk + 24]
    qt = q[None].transpose(0, 2, 1, 3)
    q8 = isinstance(keys, tuple)          # Q8KVCache (kernels/inkling_kvq.py): ((kq, ks), (vq, vs))
    S_kv = (keys[0] if q8 else keys).shape[2]
    if L == 1 and "attn" not in ABLATE and "dec_attn" not in ABLATE:
        rot = kv_cache._idx if isinstance(kv_cache, RotatingKVCache) else 0
        sinks1 = pq[:, osk:osk + 24].reshape(24)
        if S_kv <= DEC_1P_MAXS:
            y = decode_attention_1p(_row(q), keys, values, _row(r), a.rel_logits_proj.proj, sinks1, pq, og,
                                    scale=a.scaling, window=a.sliding_window, end=kv_cache.offset, rot=rot)
        else:
            bias = a.rel_logits_proj(r[None]).reshape(24, -1)
            y = decode_attention(_row(q), keys, values, bias, sinks1, pq, og, scale=a.scaling,
                                 window=a.sliding_window, end=kv_cache.offset, rot=rot)
    elif "attn" in ABLATE:
        attn = mx.zeros((1, L, 24, 128), mx.bfloat16)
    elif L >= NAX_MIN_L or q8:
        attn = relative_attention_nax(qt, keys, values, r[None], p.pp, sinks, scale=a.scaling,
                                      window=a.sliding_window, key_start=mx.array([S_kv - kv_cache.offset]))
    else:
        attn = a._attention(qt, keys, values, a.rel_logits_proj(r[None]), sinks, kv_cache)
    if L > 1 or "attn" in ABLATE or "dec_attn" in ABLATE:
        y = _gate_mul(attn.reshape(L, -1), pq[:, og:og + 3072])
    y = mx.zeros((L, D), mx.bfloat16) + y[:, :1] if "proj" in ABLATE else a.o_proj(y)
    if hooked:
        conv[2] = _conv_tail(y, st[2][None])

    # post attention
    if self.is_block_boundary:
        block_states = nr[None, None] if block_states is None else mx.concatenate([block_states, nr[None, None]])
        blocks = block_states.reshape(block_states.shape[0], L, D) if block_states is not None else None
    mq = self.mlp_input.query.reshape(-1, D)
    lnw = self.post_attention_layernorm.weight
    if msgs is None:
        res, h2, nsa = post_attn(y, st[2], p.wpa, x, blocks, mq, lnw, None, self.is_block_boundary)
    else:
        res, h, gin, nsa = post_attn(y, st[2], p.wpa, x, blocks, mq, lnw, msgs, self.is_block_boundary)
    if not hooked:
        conv[2] = nsa[None]
    if msgs is not None:
        if L <= SMALL_L:
            h2 = _row(gate_small(gin @ p.md, p.mu.swapaxes(1, 2), h[None], msgs, lnw[None], 3))
        else:
            h2 = _row(gate_out(h[None], msgs, _gates(gin, p.md, p.mu), lnw[None], 3))

    # MoE
    mlp = self.mlp
    logits = h2.astype(mx.float32) @ mlp.gate.weight.T
    idx, wts = expert_routing(logits, mlp.gate.e_score_correction_bias, top_k=mlp.gate.top_k, multiplier=1.0,
                              score_eps=Lm._ROUTER_SCORE_EPS, route_scale=mlp.gate.routed_scaling_factor)
    ex = mlp.experts
    ofl = getattr(self, "_ofl", None)
    if ofl is not None:   # SSD offload (kernels/inkling_offload.py): pool experts, slot ids
        ex, idx = ofl[0].experts(ofl[1], idx)
    if L <= DECODE_MOE_MAX_L and ex.gate_up_proj.mode == "nvfp4" and "experts" not in ABLATE:
        if L == 1:
            out, mo, nsm = moe_decode(h2, idx, wts.astype(mx.float32), ex, res, st[3], p.wpm,
                                      ex.act_fn.gate_softcap, ex.act_fn.up_softcap)
            conv[3] = _conv_tail(mo, st[3][None]) if hooked else nsm[None]
        else:
            out, nsm, mo = moe_small(h2, idx, wts.astype(mx.float32), ex, res, st[3], p.wpm,
                                     ex.act_fn.gate_softcap, ex.act_fn.up_softcap)
            conv[3] = _conv_tail(mo, st[3][None]) if hooked else nsm[None]
        conv.advance(L)
        return out[None], block_states
    fused_gu = False
    if idx.size >= 64:   # sorted gather_qmm, as the stock Experts
        flat = idx.flatten()
        order = mx.argsort(flat).astype(mx.uint32)
        sidx = flat[order]
        inv = invert(order)
        srt = True
        fused_gu = ex.gate_up_proj.mode == "nvfp4" and "experts" not in ABLATE
        if not fused_gu:
            xs = h2[order // idx.shape[-1]][:, None, :]
    else:
        xs, sidx, srt = h2[:, None, None, :], idx, False
        inv = mx.arange(idx.size, dtype=mx.uint32)
    if "experts" in ABLATE:
        ys = mx.zeros((idx.size, D), mx.bfloat16)
    elif fused_gu:   # row gather + gate_up + SwiGLU in one NAX kernel, then stock down
        act = gate_up_swiglu(h2, order, sidx, ex.gate_up_proj, ex.act_fn.gate_softcap, ex.act_fn.up_softcap)
        ys = ex.down_proj(act[:, None, :], sidx, sorted_indices=True)
    else:
        gu = ex.gate_up_proj(xs, sidx, sorted_indices=srt)
        ys = ex.down_proj(ex.act_fn(gu[..., 0::2], gu[..., 1::2]), sidx, sorted_indices=srt)
    mo = combine(ys.reshape(-1, D), inv, wts.astype(mx.float32))
    conv[3] = _conv_tail(mo, st[3][None])
    out = layer_out(mo, st[3], p.wpm, res)
    conv.advance(L)
    return out[None], block_states


_orig_call = Lm.DecoderLayer.__call__


def _call(self, hidden_states, block_states, *, cache=None, conv_mask=None, messages=None):
    B, L, _ = hidden_states.shape
    ok = (getattr(self, "_ink", None) is not None and B == 1 and L >= MIN_L and cache is not None
          and conv_mask is None and (block_states is None) == (self.attention_input is None)
          and self.mlp.sharding_group is None and cache[1].lengths is None
          and type(cache[0]) in (KVCache, RotatingKVCache, Q8KVCache))
    if not ok:
        return _orig_call(self, hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages)
    out = fast_layer(self, hidden_states, block_states, cache, messages)
    if ASYNC_EACH_LAYER:   # keep the GPU busy while Python builds the next layer (offload syncs)
        mx.async_eval(out[0])
    return out


def patch(model):
    for layer in model.model.language_model.layers:
        layer._ink = _prep(layer)
    patch_call()


def _message_input(self, bank, loop_layer_idx):
    blocks, partial = bank
    q = _row(self.query, loop_layer_idx)
    if partial.ndim == 3 and partial.shape[0] == 1 and partial.shape[1] <= SMALL_L:
        L, D = partial.shape[1], partial.shape[2]
        return depth_attn(blocks.reshape(blocks.shape[0], L, D), _row(partial), q)[None]
    return Lm._depth_attention(blocks, partial, q)


_orig_message_input = Lm.MessageInput.__call__


def patch_call():
    Lm.DecoderLayer.__call__ = _call
    Lm.MessageInput.__call__ = _message_input


def unpatch():
    Lm.DecoderLayer.__call__ = _orig_call
    Lm.MessageInput.__call__ = _orig_message_input
