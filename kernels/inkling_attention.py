"""Inkling relative attention on the M5 matrix units (NAX).

Same contract as mlx_lm.models.inkling2.kernels.relative_attention:
causal flash attention, queries at the last L of S keys, a relative bias
r[b, q, h] . proj[:, dist] added at distances below R, a sink logit per (query, head),
an optional sliding window, and key_start[b] as the first valid key.

The body is MLX v0.32.5's attention_nax (steel_attention_nax.h, BQ=64, BK=32,
4 simdgroups of 16 query rows, Q/K/V loaded from device memory straight into
NAX fragments, fp32 scores and P). The stock Inkling kernel uses 8x8
simdgroup_matrix tiles in fp16 and runs at ~2.7 TFLOP/s; MLX's NAX SDPA runs at
12-14 TFLOP/s on the same shapes. The changes from attention_nax are the mask
stage (relative bias, causal / window / key_start visibility) and per-row sinks.

The bias is not read from a (L, Hq, R) table (100 MB per call at L=2048): each simdgroup
multiplies its 16 rows of r (d_rel = 16) by the 64 columns of proj that a key block can
reach, on NAX, and reads the result from threadgroup memory.

The NAX tile headers are inlined from third_party/mlx (the installed MLX ships
only the compiled metallib).
"""

import re
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
MLX_KERNELS = ROOT / "third_party/mlx/mlx/backend/metal/kernels"
BQ, BK, WM = 64, 32, 4


def _header():
    parts = []
    for rel in ("steel/defines.h", "steel/utils/type_traits.h", "steel/utils/integral_constant.h",
                "steel/attn/nax.h"):
        src = (MLX_KERNELS / rel).read_text()
        src = re.sub(r'^#include "mlx/.*$', "", src, flags=re.M)
        src = src.replace("#pragma once", "")
        parts.append(f"// ---- {rel}\n{src}")
    return "\n".join(parts) + "\nusing namespace mlx::steel;\n"


_SOURCE = """
    constexpr short kU = 16;
    constexpr int BQ = __BQ__, BK = __BK__, BD = 128, BV = 128;
    constexpr int TD = BD / kU, TV = BV / kU, TK = BK / kU;
    constexpr float LOG2E = 1.44269504089f;
    constexpr float neg_inf = Limits<float>::finite_min;

    const uint3 tid3 = threadgroup_position_in_grid;
    const uint tid = thread_position_in_threadgroup.x;
    constexpr int TGT = 128;
#if Q8
    using KT = int8_t;
#else
    using KT = T;
#endif
    const short sgid = simdgroup_index_in_threadgroup;
    const int L = sizes[0];
    const int S = sizes[1];
    const int head = tid3.y;
    const int b = tid3.z;
    const int kvh = head / (HQ / HKV);
    const int q0 = int(tid3.x) * BQ;
    const float qscale = scale * LOG2E;
    const int start = max(key_start[b], 0);

    const short tm = kU * sgid;
    const device T* Q = q + b * q_strides[0] + head * q_strides[1] + (q0 + tm) * q_strides[2];
#if Q8
    const device int8_t* K = k + b * k_strides[0] + kvh * k_strides[1];
    const device int8_t* V = v + b * v_strides[0] + kvh * v_strides[1];
    const int lks = int(ks_strides[2]), lvs = int(vs_strides[2]);
    const device float* KS = ks + b * ks_strides[0] + kvh * ks_strides[1];
    const device float* VS = vs + b * vs_strides[0] + kvh * vs_strides[1];
#else
    const device T* K = k + b * k_strides[0] + kvh * k_strides[1];
    const device T* V = v + b * v_strides[0] + kvh * v_strides[1];
#endif
    const int ldq = int(q_strides[2]), ldk = int(k_strides[2]), ldv = int(v_strides[2]);

    using otile_t = NAXTile<float, 1, TV>;
    otile_t Otile;
    Otile.clear();
    const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
    const short sm = simd_coord.y;
    const short sn = simd_coord.x;
    constexpr short kRowsPT = otile_t::kRowsPerThread;

    const int lim_rows_q = L - (q0 + tm);         // valid query rows of this simdgroup
    metal::vec<float, kRowsPT> max_score;
    metal::vec<float, kRowsPT> sum_score;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
        const int r = min(q0 + tm + i * otile_t::kFragRowsJump + sm, L - 1);
        max_score[i] = LOG2E * float(sinks[(b * L + r) * HQ + head]);
        sum_score[i] = 1.0f;
    }

    // query rows q0 .. q0+BQ-1 sit at key positions S - L + q
    const int qpos_min = S - L + q0;
    const int qpos_max = S - L + min(q0 + BQ, L) - 1;
    int k_lo = start;
    if (WINDOW > 0) k_lo = max(k_lo, qpos_min - WINDOW + 1);
    const int kb_start = k_lo / BK;
    const int kb_lim = qpos_max / BK + 1;
    // relative bias: G = r_rows (16 x 16) @ P[:, dmin : dmin + 64] per key block, staged in
    // threadgroup memory; a score (row ri, key c) takes G[ri][ri - (c - k0) + BK - 1]
    threadgroup float Gs[4][16 * 64];
    threadgroup float* G = Gs[sgid];
    NAXTile<T, 1, 1> Rt;
    {
        const device T* rp = rr + ((size_t(b) * L + q0 + tm) * HQ + head) * 16;
        if (!ALIGN_Q && lim_rows_q < kU) Rt.load_rows(rp, HQ * 16, max(lim_rows_q, 0));
        else Rt.load(rp, HQ * 16);
    }

    for (int kb = kb_start; kb < kb_lim; kb++) {
        const int k0 = kb * BK;
        const int lim_rows_k = S - k0;
        const bool last_k = !ALIGN_K && lim_rows_k < BK;

        using stile_t = NAXTile<float, 1, TK>;
        stile_t Stile;
        Stile.clear();
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
            for (short id = 0; id < TD; id++) {
                NAXTile<T, 1, 1> Qtile;
                NAXTile<KT, 2, 1> Ktile;                 // Q8: int8 K straight into the MMA (exact)
                if (!ALIGN_Q && lim_rows_q < kU) Qtile.load_rows(Q + id * kU, ldq, lim_rows_q);
                else Qtile.load(Q + id * kU, ldq);
                const device KT* Kp = K + (k0 + ik * kU) * ldk + id * kU;
                if (last_k) Ktile.load_rows(Kp, ldk, lim_rows_k - ik * kU);
                else Ktile.load(Kp, ldk);
                stile_t::NAXFrag_t::mma(Stile.frag_at(0, ik), Stile.frag_at(0, ik + 1), Qtile.frag_at(0, 0),
                                        metal::false_type{}, Ktile.frag_at(0, 0), Ktile.frag_at(1, 0),
                                        metal::true_type{});
            }
        }

#if Q8
        float ksc[TK][4];                     // K scale of this lane's key columns
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++)
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 4; jj++) {
                const int c = k0 + ik * kU + sn + jj;
                ksc[ik][jj] = c < S ? KS[c * lks] : 0.0f;
            }
#define KSC(ik, jj) ksc[ik][jj]
#else
#define KSC(ik, jj) 1.0f
#endif
        // block needs per-element work if it touches the diagonal, the lower key edge,
        // or holds keys closer than R to some query (bias)
        const bool edge = (k0 + BK - 1 > qpos_min) || (k0 < k_lo) || last_k;
        const bool biased = qpos_max - k0 >= 0 && qpos_min - (k0 + BK - 1) < R;
        if (biased) {
            using gtile_t = NAXTile<float, 1, 4>;
            NAXTile<T, 1, 4> Pt;
            gtile_t Gt;
            Gt.clear();
            const int dmin = S - L + q0 + tm - (k0 + BK - 1);
            Pt.load(pp + PADL + dmin, PADL + R + 2 * PADL);
            gtile_t::NAXFrag_t::mma(Gt.frag_at(0, 0), Gt.frag_at(0, 1), Rt.frag_at(0, 0), metal::false_type{},
                              Pt.frag_at(0, 0), Pt.frag_at(0, 1), metal::false_type{});
            gtile_t::NAXFrag_t::mma(Gt.frag_at(0, 2), Gt.frag_at(0, 3), Rt.frag_at(0, 0), metal::false_type{},
                              Pt.frag_at(0, 2), Pt.frag_at(0, 3), metal::false_type{});
            simdgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 4; f++) {
                STEEL_PRAGMA_UNROLL
                for (short ii = 0; ii < 2; ii++) {
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < 4; jj++)  // bf16, as the reference's (r @ proj) table
                        G[(sm + 8 * ii) * 64 + 16 * f + sn + jj] = float(bfloat16_t(Gt.frag_at(0, f)[ii * 4 + jj]));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (edge || biased) {
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ik++) {
                thread auto& fg = Stile.frag_at(0, ik);
                STEEL_PRAGMA_UNROLL
                for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
                    const int r = q0 + tm + ii * stile_t::kFragRowsJump + sm;
                    const int qpos = S - L + r;
                    const short ri = ii * stile_t::kFragRowsJump + sm;
                    STEEL_PRAGMA_UNROLL
                    for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
                        const int c = k0 + ik * kU + jj + sn;
                        const int d = qpos - c;
                        const bool vis = (ALIGN_Q || r < L) && d >= 0 && c >= start && (WINDOW == 0 || d < WINDOW);
                        const short loc = ii * stile_t::kFragThrCols + jj;
                        float s = fg[loc] * (qscale * KSC(ik, jj));
                        if (biased) s += LOG2E * G[ri * 64 + ri - (ik * kU + jj + sn) + BK - 1];
                        fg[loc] = vis ? s : neg_inf;
                    }
                }
            }
        } else {
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ik++)
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 8; i++) Stile.frag_at(0, ik)[i] *= qscale * KSC(ik, i & 3);
        }

        metal::vec<float, kRowsPT> new_max;
        metal::vec<float, kRowsPT> factor;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
        Stile.template row_reduce<MaxOp>(new_max);
        Stile.template row_bin_op<ExpSubOp>(new_max);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; ++i) {
            factor[i] = fast::exp2(max_score[i] - new_max[i]);
            max_score[i] = new_max[i];
            sum_score[i] = sum_score[i] * factor[i];
        }
        Stile.template row_reduce<SumOp>(sum_score);
        Otile.template row_bin_op<MulOp>(factor);
        simdgroup_barrier(mem_flags::mem_none);

        // P in fp16 for P @ V (fp16 P x bf16 V): an fp32 P operand is rounded below fp16 on NAX;
        // fp16 P matches the stock kernel's precision at full speed (fp16 V would cost ~35%)
#if Q8
        // int8 V straight into the MMA: P' = P * vs[key] / vmax stays <= P (no fp16 underflow
        // beyond P's own); each output frag pair accumulates P' @ Vq then adds vmax * that
        float vsc[TK][4], vmax = 0.0f;
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++)
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < 4; jj++) {
                const int c = k0 + ik * kU + sn + jj;
                vsc[ik][jj] = c < S ? VS[c * lvs] : 0.0f;
                vmax = max(vmax, vsc[ik][jj]);
            }
        vmax = simd_max(vmax);
        const float vinv = vmax > 0.0f ? 1.0f / vmax : 0.0f;
#define PSC(ik, i) (vsc[ik][(i) & 3] * vinv)
#else
#define PSC(ik, i) 1.0f
#endif
        metal::vec<half, 8> Ph[TK];
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 8; i++) Ph[ik][i] = half(Stile.frag_at(0, ik)[i] * PSC(ik, i));
        }
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TV; id += 2) {
            if (id == 4) threadgroup_barrier(mem_flags::mem_none);
#if Q8
            NAXTile<float, 1, 2> Tmp;
            Tmp.clear();
#endif
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < TK; ik++) {
                NAXTile<KT, 1, 2> Vtile;
                const device KT* Vp = V + (k0 + ik * kU) * ldv + id * kU;
                if (last_k) Vtile.load_rows(Vp, ldv, lim_rows_k - ik * kU);
                else Vtile.load(Vp, ldv);
#if Q8
                otile_t::NAXFrag_t::mma(Tmp.frag_at(0, 0), Tmp.frag_at(0, 1), Ph[ik],
                                        metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1),
                                        metal::false_type{});
#else
                otile_t::NAXFrag_t::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ph[ik],
                                        metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1),
                                        metal::false_type{});
#endif
            }
#if Q8
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 8; i++) {
                Otile.frag_at(0, id)[i] += vmax * Tmp.frag_at(0, 0)[i];
                Otile.frag_at(0, id + 1)[i] += vmax * Tmp.frag_at(0, 1)[i];
            }
#endif
        }
    }

    threadgroup_barrier(mem_flags::mem_none);
    metal::vec<float, kRowsPT> rcp;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.0f / sum_score[i];
    Otile.template row_bin_op<MulOp>(rcp);

    // out (B, L, HQ, D)
    device T* O = out + ((size_t(b) * L + q0 + tm) * HQ + head) * BD;
    if (!ALIGN_Q && lim_rows_q <= 0) return;
    if (!ALIGN_Q && lim_rows_q < kU) Otile.store_rows(O, HQ * BD, lim_rows_q);
    else Otile.store(O, HQ * BD);
"""

_Q8_LOAD = """
// one 16x16 NAX fragment of int8 rows (row r = key, scale per key), dequantized to bf16
// as the cache's quality study did; rows >= n are zero
template <typename U, typename F>
METAL_FUNC void load_q8(thread F& fr, const device char* p, const device float* sc, int ld, int lds,
                        int r0, int c0, int n, short sm, short sn) {
    for (short h = 0; h < 2; h++) {
        const int r = r0 + sm + 8 * h;
        if (r < n) {
            const char4 c = *(const device char4*)(p + r * ld + c0 + sn);
            const float s = sc[r * lds];
            fr[4 * h + 0] = U(float(c.x) * s); fr[4 * h + 1] = U(float(c.y) * s);
            fr[4 * h + 2] = U(float(c.z) * s); fr[4 * h + 3] = U(float(c.w) * s);
        } else {
            for (short e = 0; e < 4; e++) fr[4 * h + e] = U(0);
        }
    }
}
"""

_OPS = """
struct MaxOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return metal::max(x, y); } };
struct SumOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return x + y; } };
struct MulOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return x * y; } };
struct ExpSubOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return fast::exp2(x - y); } };
"""

_kernel = {}


def _get(q8=False):
    if q8 not in _kernel:
        names = ["q", "k", "v", "ks", "vs"] if q8 else ["q", "k", "v"]
        _kernel[q8] = mx.fast.metal_kernel(
            name=f"ink_relative_attention_nax_{int(q8)}",
            input_names=names + ["rr", "pp", "sinks", "key_start", "sizes", "scale"],
            output_names=["out"],
            source=_SOURCE.replace("__BQ__", str(BQ)).replace("__BK__", str(BK)),
            header=f"#define Q8 {int(q8)}\n" + _header() + _OPS + _Q8_LOAD,
            ensure_row_contiguous=False,
        )
    return _kernel[q8]


PADL = 64


def pad_rel_proj(proj):
    """(16, R) relative projection -> (16, PADL + R + 2 PADL), zero on both sides. A key
    block reads 64 columns from dmin >= -47; a simdgroup can start up to 48 past R."""
    z = mx.zeros((proj.shape[0], PADL), proj.dtype)
    return mx.concatenate([z, proj, z, z], axis=1)


def relative_attention_nax(q, k, v, r, pp, sinks, *, scale, window, key_start):
    """q (B, Hq, L, D), k/v (B, Hkv, S, D) bf16; r (B, L, Hq, 16) relative states and
    pp = pad_rel_proj(proj): the bias at distance d < R is r . proj[:, d], computed here.
    sinks (B, L, Hq). Returns (B, L, Hq, D)."""
    B, Hq, L, D = q.shape
    q8 = isinstance(k, tuple)     # Q8KVCache: ((kq, ks), (vq, vs))
    kv = [k[0], v[0], k[1], v[1]] if q8 else [k, v]
    Hkv, S = kv[0].shape[1], kv[0].shape[2]
    assert D == 128 and q.dtype == mx.bfloat16
    return _get(q8)(
        inputs=[q, *kv, mx.contiguous(r), pp, mx.contiguous(sinks.astype(mx.float32)),
                mx.contiguous(key_start.astype(mx.int32)), mx.array([L, S], dtype=mx.int32),
                mx.array(scale, dtype=mx.float32)],
        template=[("T", q.dtype), ("HQ", Hq), ("HKV", Hkv), ("R", pp.shape[-1] - 3 * PADL), ("PADL", PADL),
                  ("WINDOW", window),
                  ("ALIGN_Q", L % BQ == 0), ("ALIGN_K", S % BK == 0)],
        grid=((L + BQ - 1) // BQ * WM * 32, Hq, B),
        threadgroup=(WM * 32, 1, 1),
        output_shapes=[(B, L, Hq, D)],
        output_dtypes=[q.dtype],
    )[0]
