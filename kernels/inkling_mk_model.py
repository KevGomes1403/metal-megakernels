"""Inkling-2-Mini as persistent megakernel programs (kernels/inkling_mk.py): decode and verify.

A forward over a block of L tokens (L = 1 decode, L = K + 1 speculative verify) is a list of
instructions: embed -> 48 layer visits (6 prelude, 12 core x 3 passes, 6 coda) -> final depth
attention + norm -> LM head with per-row argmax. One launch loops rounds on the GPU:
forward -> accept (compare drafts with the argmaxes) -> commit (conv states and position at
the accepted prefix) -> next round. The ops reuse the fused-path kernel bodies
(kernels/inkling_prefill.py, inkling_decode_attn.py), so math and rounding are the fused path's.

State is owned by the megakernel, copied once from MLX caches after a prefill and at least one
fused decode step (so rotating caches are in decode layout):
  * KV: sliding-window visits keep a ring of RS = 1040 slots (slot = position % RS: 16 slots of
    slack, so a rejected draft's writes never clobber keys the next round still sees); global
    visits a linear buffer (bf16, or int8 + fp32 scale per head vector, kernels/inkling_kvq.py)
  * conv states (4 per visit): ops only read them and keep their block inputs; commit rebuilds
    each state at the accepted prefix
  * words st[0] position of block row 0, [1] next input token, [2] tokens emitted, [3] accepted
"""

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.inkling2 import layers as Lm

from . import inkling_decode_attn as DA
from . import inkling_prefill as F
from .inkling_kvq import Q8KVCache
from .inkling_mk import Program, Ptrs, f2u, megakernel

D = 2304
# Grid: G threadgroups x TPG threads, 1024 threads per core (the expert GEMVs need the occupancy: MoE 83 -> 115
# GB/s vs 512). MK_GRID=10x1024 runs one threadgroup per core: with two per core the GPU issues mostly from
# one of them (bench/tg_placement_probe.py: 1.0 vs 0.12 relative speed), so half the simdgroups hide latency.
import os as _os
G, TPG = (int(v) for v in _os.environ.get("MK_GRID", "10x1024").split("x"))
# dense streaming ops (big GEMVs, LM heads) run on half of each threadgroup's simdgroups, one row per step
HALF_SG = "tg * (TPG / 64) + sgi, G * (TPG / 64)"
HEAD_PARTS = G * TPG // 64   # LM head argmax partials per row
HPT = TPG // 128           # attention pass-2 heads per threadgroup
NSGT = min(TPG // 32, 16)   # attention merge slots in threadgroup memory (larger groups merge in two steps)
TGMEM = 31744
CORE = range(6, 18)
RS = 1040      # sliding-window ring slots
LMAX = 4       # block rows (DSpark K <= 3): wider blocks raise the whole kernel's register allocation
LDP = 8704     # row stride of the per-visit projection buffer (>= W rows)

# ------------------------------------------------------------------ device functions
BUILTINS = ("uint3 threadgroup_position_in_grid, uint3 threadgroups_per_grid, uint3 thread_position_in_threadgroup, "
            "uint thread_index_in_simdgroup, uint simdgroup_index_in_threadgroup, threadgroup char* tgmem")
BUF_DECL = "threadgroup float buf[16 * (TG / 32)];"
BUF_PTR = "threadgroup float* buf = (threadgroup float*)tgmem;"


def _fn(name, params, body, consts=(), macros=(), pre=""):
    head = "".join(f"#define {k} {v}\n" for k, v in macros)
    tail = "".join(f"#undef {k}\n" for k, _ in macros)
    cs = "".join(f"    constexpr {t} {k} = {v};\n" for t, k, v in consts)
    return f"{head}inline void {name}({', '.join(params)}, {BUILTINS}) {{\n{cs}{pre}{body}\n}}\n{tail}"


def _row_body(body):
    return F._src(body, D).replace(BUF_DECL, BUF_PTR) + "\n#undef BLK\n#undef PART\n#undef DQ\n"


def gen_attn_in(msg, noatt, K, Q):
    outs = ["device float* ai", "device bfloat16_t* gin"] if msg else ["device bfloat16_t* s"]
    params = ["const device bfloat16_t* x", "const device float* blocks", "const device float* dq",
              "const device bfloat16_t* lnw", "const device float* msgs", "device float* nr"] + outs
    return _fn(f"mk_attn_in_{int(msg)}{int(noatt)}_{K}_{Q}", params, _row_body(F._ATTN_IN),
               consts=[("int", "K", K), ("int", "Q", Q), ("int", "TG", TPG), ("bool", "WRITE_NR", "true")],
               macros=[("MSG", int(msg)), ("NOATT", int(noatt))])


def gen_post_attn(msg, K, bound):
    outs = ["device float* h", "device bfloat16_t* gin"] if msg else ["device bfloat16_t* h2"]
    params = ["const device bfloat16_t* y", "const device bfloat16_t* sc", "const device bfloat16_t* wc",
              "const device bfloat16_t* x", "const device float* blocks", "const device float* mq",
              "const device bfloat16_t* lnw", "const device float* msgs", "device float* res_out"] + outs + \
             ["device bfloat16_t* nsa"]
    return _fn(f"mk_post_attn_{int(msg)}_{K}_{int(bound)}", params, _row_body(F._POST_ATTN),
               consts=[("int", "K", K), ("int", "Q", 1), ("bool", "BOUND", "true" if bound else "false"),
                       ("int", "TG", TPG)], macros=[("MSG", int(msg))])


def gen_rms_ln():
    params = ["const device float* o", "const device bfloat16_t* lnw", "device bfloat16_t* s", "uint LL"]
    return _fn("mk_rms_ln", params, _row_body(F._RMS_LN), consts=[("int", "TG", TPG)])


def gen_qkv_post(swa, q8):
    kt = "int8_t" if q8 else "bfloat16_t"
    params = ["const device bfloat16_t* pq", "const device bfloat16_t* pk", "const device bfloat16_t* pv",
              "const device bfloat16_t* sk", "const device bfloat16_t* sv", "const device bfloat16_t* wk",
              "const device bfloat16_t* wv", "const device bfloat16_t* qs", "const device bfloat16_t* rs",
              "const device int* off", "device bfloat16_t* q", "device bfloat16_t* r",
              f"device {kt}* kc", f"device {kt}* vc", "device float* ksc", "device float* vsc", "uint cap",
              "uint OQ", "uint ORR", "uint OK", "uint ODK", "uint OV", "uint ODV",
              "device bfloat16_t* nsk", "device bfloat16_t* nsv"]
    body = F._QKV_POST
    old_st = """            device bfloat16_t* dst = isk ? k : v;
            for (int e = 0; e < 4; e++) dst[size_t(t) * KC + h * DH + lane * 4 + e] = bfloat16_t(y[e] * f);"""
    if q8:
        new_st = """            {   // int8 cache: symmetric per head vector, scale = max|x| / 127 (kernels/inkling_kvq.py)
                float vq[4], am = 0.0f;
                for (int e = 0; e < 4; e++) { vq[e] = float(bfloat16_t(y[e] * f)); am = max(am, metal::abs(vq[e])); }
                am = simd_max(am);
                const float s_ = am > 0.0f ? am / 127.0f : 1.0f;
                device int8_t* dst = (isk ? kc : vc) + (size_t(h) * cap + slot) * DH;
                for (int e = 0; e < 4; e++) dst[lane * 4 + e] = int8_t(metal::clamp(metal::rint(vq[e] / s_), -127.0f, 127.0f));
                if (lane == 0) (isk ? ksc : vsc)[size_t(h) * cap + slot] = s_;
            }"""
    else:
        new_st = """            {
                device bfloat16_t* dst = (isk ? kc : vc) + (size_t(h) * cap + slot) * DH;
                for (int e = 0; e < 4; e++) dst[lane * 4 + e] = bfloat16_t(y[e] * f);
            }"""
    assert old_st in body
    body = body.replace(old_st, new_st)
    pre = (f"    const uint LDQ = {LDP}, LDK = {LDP}, LDV = {LDP};\n"
           f"    const uint slot = SWA ? uint(off[0] + int(threadgroup_position_in_grid.x)) % {RS}u : "
           "uint(off[0] + int(threadgroup_position_in_grid.x));\n")
    return _fn(f"mk_qkv_post_{int(swa)}{int(q8)}", params, body,
               consts=[("bool", "SWA", "true" if swa else "false"), ("int", "TG", TPG)], pre=pre)


KV_BF16 = """
#define KV_SETUP const device T* kh = k + kvh * k_strides[1]; const device T* vh = v + kvh * v_strides[1];
#define KLOAD(j) float4(*(const device vec<T, 4>*)(kh + (j) * k_strides[2] + lane * 4))
#define VLOAD(j) float4(*(const device vec<T, 4>*)(vh + (j) * v_strides[2] + lane * 4))
"""
KV_Q8 = """
#define KV_SETUP const device int8_t* kh = k + kvh * k_strides[1]; const device int8_t* vh = v + kvh * v_strides[1]; \\
    const device float* ksh = ks + kvh * ks_strides[1]; const device float* vsh = vs + kvh * vs_strides[1];
#define KLOAD(j) deq8(*(const device char4*)(kh + (j) * k_strides[2] + lane * 4), ksh[(j) * ks_strides[2]])
#define VLOAD(j) deq8(*(const device char4*)(vh + (j) * v_strides[2] + lane * 4), vsh[(j) * vs_strides[2]])
"""
KV_UNDEF = "#undef KV_SETUP\n#undef KLOAD\n#undef VLOAD\n"
DEQ8 = """inline float4 deq8(char4 c, float s) {
    return float4(float(bfloat16_t(float(c.x) * s)), float(bfloat16_t(float(c.y) * s)),
                  float(bfloat16_t(float(c.z) * s)), float(bfloat16_t(float(c.w) * s)));
}
"""


def _att_pre(window):
    """sizes for query row `row` (block row): end = position + 1; ring of RS slots for sliding layers."""
    return f"""    typedef bfloat16_t T;
    const int end_ = off[0] + int(row) + 1;
    int sizes[4];
    sizes[0] = {f"min(end_, {RS})" if window else "end_"}; sizes[1] = end_;
    sizes[2] = {f"end_ > {RS} ? end_ % {RS} : 0" if window else "0"}; sizes[3] = 0;
    const float scale[1] = {{0.08838834764831845f}};
    const uint k_strides[3] = {{0u, cap * 128u, 128u}}, v_strides[3] = {{0u, cap * 128u, 128u}};
    const uint ks_strides[3] = {{0u, cap, 1u}}, vs_strides[3] = {{0u, cap, 1u}};
"""


MERGE_OLD = '    for (int g = 0; g < G; g++) {\n        if (lane == 0) { tm[sg][g] = m[g]; tl[sg][g] = l[g]; }\n        for (int e = 0; e < 4; e++) to[sg][g][lane * 4 + e] = o[g][e];\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);'
MERGE_NEW = '    if (NSGX > NSGT) {   // two-step merge: simdgroups NSGT.. fold into 0..NSGT-1 (NSGT slots of threadgroup memory)\n        if (sg >= uint(NSGT))\n            for (int g = 0; g < G; g++) {\n                if (lane == 0) { tm[sg - NSGT][g] = m[g]; tl[sg - NSGT][g] = l[g]; }\n                for (int e = 0; e < 4; e++) to[sg - NSGT][g][lane * 4 + e] = o[g][e];\n            }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        if (sg < uint(NSGT))\n            for (int g = 0; g < G; g++) {\n                const float m2 = tm[sg][g];\n                if (m2 == -INFINITY) continue;\n                const float mn = max(m[g], m2), f1 = fast::exp2(m[g] - mn), f2 = fast::exp2(m2 - mn);\n                l[g] = l[g] * f1 + tl[sg][g] * f2;\n                for (int e = 0; e < 4; e++) o[g][e] = o[g][e] * f1 + to[sg][g][lane * 4 + e] * f2;\n                m[g] = mn;\n            }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (sg < uint(NSGT))\n        for (int g = 0; g < G; g++) {\n            if (lane == 0) { tm[sg][g] = m[g]; tl[sg][g] = l[g]; }\n            for (int e = 0; e < 4; e++) to[sg][g][lane * 4 + e] = o[g][e];\n        }\n    threadgroup_barrier(mem_flags::mem_threadgroup);'


def gen_att1p(window, q8):
    kt = "int8_t" if q8 else "bfloat16_t"
    params = ["const device bfloat16_t* q", f"const device {kt}* k", f"const device {kt}* v",
              "const device float* ks", "const device float* vs", "const device bfloat16_t* r",
              "const device bfloat16_t* pp", "const device bfloat16_t* sinks", "const device bfloat16_t* gate",
              "device bfloat16_t* out", "const device int* off", "uint cap", "uint row"]
    body = DA._ONE
    old1 = "    threadgroup bfloat16_t tb[G][MAXS];        // bias by slot"
    old2 = "    threadgroup float tm[NSG1][G], tl[NSG1][G], to[NSG1][G][D];"
    assert old1 in body and old2 in body
    body = body.replace(old1, "    threadgroup bfloat16_t (*tb)[MAXS] = (threadgroup bfloat16_t (*)[MAXS])(tgmem);").replace(
        old2, """    threadgroup float (*tm)[G] = (threadgroup float (*)[G])(tgmem + G * MAXS * 2);
    threadgroup float (*tl)[G] = (threadgroup float (*)[G])(tgmem + G * MAXS * 2 + NSGT * G * 4);
    threadgroup float (*to)[G][D] = (threadgroup float (*)[G][D])(tgmem + G * MAXS * 2 + 2 * NSGT * G * 4);""")
    assert MERGE_OLD in body
    body = body.replace(MERGE_OLD, MERGE_NEW.replace("NSGX", "NSG1"))
    body = body.replace("for (int i = 0; i < NSG1; i++)", "for (int i = 0; i < NSGT; i++)")
    pre = _att_pre(window) + "    if (sizes[0] > MAXS) return;\n"
    return (KV_Q8 if q8 else KV_BF16) + _fn(
        f"mk_att1p_{int(bool(window))}{int(q8)}", params, body,
        consts=[("int", "HQ", 24), ("int", "HKV", 8), ("int", "R", 1024), ("int", "WINDOW", window),
                ("int", "MAXS", RS), ("int", "NSG1", TPG // 32), ("int", "NSGT", NSGT), ("int", "GOFF", 0)], pre=pre) + KV_UNDEF


CH = 512


def gen_att_p1(q8):
    kt = "int8_t" if q8 else "bfloat16_t"
    params = ["const device bfloat16_t* q", f"const device {kt}* k", f"const device {kt}* v",
              "const device float* ks", "const device float* vs", "const device bfloat16_t* r",
              "const device bfloat16_t* pp", "device float* po", "device float* pm", "device float* pl",
              "const device int* off", "uint cap", "uint row", "int NS"]
    body = DA._PASS1
    old_b = "            if (d < R) s[g] += LOG2E * float(bias[(kvh * G + g) * R + d]);"
    new_b = """            if (d < R) {
                const device bfloat16_t* rr = r + (kvh * G + g) * 16;
                float b = 0.0f;
                for (int i = 0; i < 16; i++) b += float(rr[i]) * float(pp[i * R + d]);
                s[g] += LOG2E * float(bfloat16_t(b));
            }"""
    old_t = "    threadgroup float tm[NSG][G], tl[NSG][G], to[NSG][G][D];"
    assert old_b in body and old_t in body
    body = body.replace(old_b, new_b).replace(old_t, """    threadgroup float (*tm)[G] = (threadgroup float (*)[G])(tgmem);
    threadgroup float (*tl)[G] = (threadgroup float (*)[G])(tgmem + NSGT * G * 4);
    threadgroup float (*to)[G][D] = (threadgroup float (*)[G][D])(tgmem + 2 * NSGT * G * 4);""")
    assert MERGE_OLD in body
    body = body.replace(MERGE_OLD, MERGE_NEW.replace("NSGX", "NSG"))
    body = body.replace("for (int i = 0; i < NSG; i++)", "for (int i = 0; i < NSGT; i++)")
    pre = _att_pre(0) + f"    if (sizes[0] <= {RS}) return;\n"
    return (KV_Q8 if q8 else KV_BF16) + _fn(
        f"mk_att_p1_{int(q8)}", params, body,
        consts=[("int", "HQ", 24), ("int", "HKV", 8), ("int", "R", 1024), ("int", "WINDOW", 0),
                ("int", "CH", CH), ("int", "NSG", TPG // 32), ("int", "NSGT", NSGT)], pre=pre) + KV_UNDEF


CUSTOM = r"""
inline float dot8bf(uint4 w, thread const float* x) {
    return bf_lo(w.x) * x[0] + bf_hi(w.x) * x[1] + bf_lo(w.y) * x[2] + bf_hi(w.y) * x[3]
         + bf_lo(w.z) * x[4] + bf_hi(w.z) * x[5] + bf_lo(w.w) * x[6] + bf_hi(w.w) * x[7];
}
inline void load8(const device void* xv, bool xbf, uint i, thread float* x) {
    if (xbf) {
        const uint4 xw = *(const device uint4*)((const device bfloat16_t*)xv + i);
        x[0] = bf_lo(xw.x); x[1] = bf_hi(xw.x); x[2] = bf_lo(xw.y); x[3] = bf_hi(xw.y);
        x[4] = bf_lo(xw.z); x[5] = bf_hi(xw.z); x[6] = bf_lo(xw.w); x[7] = bf_hi(xw.w);
    } else {
        const device float* xf = (const device float*)xv + i;
        const float4 a = *(const device float4*)xf, b = *(const device float4*)(xf + 4);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
}


// ---- big bf16 GEMV, bf16 in / bf16 out, no row groups: mk_gemv with the dtype flags and strides fixed at
//      compile time where they matter. Same per-row arithmetic (lane k-slices in order, then simd_sum).
//      Runtime flags inside the k loop cost ~12% bandwidth (bench/mk_gemv_micro.py); RPS = 1 on half the
//      simdgroups streams best.
template <int RPS, int NX>
inline void mk_gemv_bb(const device uint* W, const device bfloat16_t* x, device bfloat16_t* y, uint n, uint k,
                       uint xsl, uint ysl, uint gsg, uint nsg, uint lane) {
    const uint kw = k / 2;
    for (uint r0 = gsg * RPS; r0 < n; r0 += nsg * RPS) {
        float acc[RPS][NX];
        for (int r = 0; r < RPS; r++) for (int l = 0; l < NX; l++) acc[r][l] = 0.0f;
        for (uint kk = lane * 8; kk < k; kk += 256) {
            uint4 w[RPS];
            for (int r = 0; r < RPS; r++) w[r] = r0 + r < n ? *(const device uint4*)(W + size_t(r0 + r) * kw + kk / 2) : uint4(0);
            for (int l = 0; l < NX; l++) {
                float x8[8];
                load8(x + l * xsl, true, kk, x8);
                for (int r = 0; r < RPS; r++) acc[r][l] += dot8bf(w[r], x8);
            }
        }
        for (int r = 0; r < RPS; r++)
            for (int l = 0; l < NX; l++) {
                const float sm = simd_sum(acc[r][l]);
                if (lane == 0 && r0 + r < n) y[l * ysl + r0 + r] = bfloat16_t(sm);
            }
    }
}

// ---- small bf16 GEMV (<= 256 rows, k = KS): one row per simdgroup; a lane's weight loads issue in batches
//      of NB steps (KS / 256 / NB DRAM round trips, not KS / 256); same per-lane order as mk_gemv.
//      Row groups: x_l = x + (r / xg) * xs + l * xsl.
template <int NX, uint KS, uint NB>
inline void mk_gemv_small(const device uint* W, const device bfloat16_t* x, device bfloat16_t* y, uint n,
                          uint xg, uint xs, uint xsl, uint ysl, uint gsg, uint nsg, uint lane) {
    constexpr uint NS = KS / 256, kw = KS / 2;
    for (uint r = gsg; r < n; r += nsg) {
        const device bfloat16_t* xg0 = x + (r / xg) * xs;
        float acc[NX];
        for (int l = 0; l < NX; l++) acc[l] = 0.0f;
        for (uint i0 = 0; i0 < NS; i0 += NB) {
            uint4 w[NB];
            for (uint i = 0; i < NB; i++) w[i] = *(const device uint4*)(W + size_t(r) * kw + (lane * 8 + 256 * (i0 + i)) / 2);
            for (int l = 0; l < NX; l++)
                for (uint i = 0; i < NB; i++) {
                    float x8[8];
                    load8(xg0 + l * xsl, true, lane * 8 + 256 * (i0 + i), x8);
                    acc[l] += dot8bf(w[i], x8);
                }
        }
        for (int l = 0; l < NX; l++) {
            const float sm = simd_sum(acc[l]);
            if (lane == 0) y[l * ysl + r] = bfloat16_t(sm);
        }
    }
}

// ---- router: logits[l, r] = W[r] (f32) . float(x_l bf16), x_l = x + l * D
inline void mk_router(const device float* W, const device bfloat16_t* x, device float* y, uint n, uint k, uint L,
                      uint gsg, uint nsg, uint lane) {
    constexpr uint LM = LMAXV;
    for (uint r = gsg; r < n; r += nsg) {   // row r's weights read once for all L rows of x
        float acc[LM];
        for (uint l = 0; l < LM; l++) acc[l] = 0.0f;
        for (uint kk = lane * 4; kk < k; kk += 128) {
            const float4 w = *(const device float4*)(W + size_t(r) * k + kk);
            for (uint l = 0; l < LM; l++) {
                if (l >= L) break;
                const device bfloat16_t* xl = x + l * k;
                acc[l] += w.x * float(xl[kk]) + w.y * float(xl[kk + 1]) + w.z * float(xl[kk + 2]) + w.w * float(xl[kk + 3]);
            }
        }
        for (uint l = 0; l < LM; l++) {
            if (l >= L) break;
            const float s = simd_sum(acc[l]);
            if (lane == 0) y[l * n + r] = s;
        }
    }
}

// ---- expert routing (mlx_lm.kernels.expert_routing), one simdgroup per token, E = 128, K = 8
inline void mk_routing(const device float* logits, const device float* bias, device uint* inds, device float* weights,
                       float eps, float scale, uint lane) {
    constexpr int E = 128, K = 8, R = 4;
    float score[R], biased[R];
    for (int i = 0; i < R; i++) {
        const int e = lane + 32 * i;
        const float x = logits[e];
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        score[i] = x < 0 ? y : 1.0f - y;
        biased[i] = score[i] + bias[e];
    }
    float w[K];
    for (int kk = 0; kk < K; kk++) {
        float best = -INFINITY;
        int best_e = E;
        for (int i = 0; i < R; i++) {
            const int e = lane + 32 * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) { best = biased[i]; best_e = e; }
        }
        const float top = simd_max(best);
        const int winner = simd_min(best == top ? best_e : E);
        float s = 0.0f;
        for (int i = 0; i < R; i++)
            if (int(lane) + 32 * i == winner) { s = score[i]; biased[i] = -INFINITY; }
        w[kk] = simd_sum(s);
        if (lane == 0) inds[kk] = winner;
    }
    float total = 0.0f;
    for (int kk = 0; kk < K; kk++) total = w[kk] + total;
    if (lane == 0)
        for (int kk = 0; kk < K; kk++) weights[kk] = w[kk] / (total + eps) * scale;
}

// ---- experts. NVFP4: nibble -> fp16 bits (sign << 12 | magnitude << 9) = value / 2^14, two per integer op
//      (a per-lane constant-table lookup serializes). MXFP8: byte -> fp16 bits (sign << 8 | magnitude << 7)
//      = value / 2^8. 8 values (NVFP4 one uint, MXFP8 one uint2) per lane per step of 256.
// one-token NVFP4 fast paths (v1): 8 values per lane for gate_up, (row, chunk) pairs for down
inline float dot16_fast(uint2 q, thread const float* x) {
    float a = 0.0f;
    for (int s = 0; s < 4; s++) {
        uint t = (q.x >> (4 * s)) & 0x000F000Fu;
        half2 h = as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9));
        a += float(h.x) * x[s] + float(h.y) * x[4 + s];
        t = (q.y >> (4 * s)) & 0x000F000Fu;
        h = as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9));
        a += float(h.x) * x[8 + s] + float(h.y) * x[12 + s];
    }
    return a * 16384.0f;
}

// NVFP4 rows, (row, 16-value chunk) pairs spread evenly over the lanes (K / 16 need not be a multiple of 32)
template <int RPS>
inline void moe_dot_flat(const device uint8_t* w, const device uint8_t* sc, uint e, uint N, uint K, uint row0,
                         const device float* xf, uint lane, thread float* acc, const device bfloat16_t* xb = nullptr) {
    const uint chunks = K / 16, pairs = RPS * chunks;
    for (int r = 0; r < RPS; r++) acc[r] = 0.0f;
    for (uint pi = lane; pi < pairs; pi += 32) {
        const uint r = pi / chunks, kk = (pi % chunks) * 16;
        float xv[16];
        if (xb) {
            const uint4 a = *(const device uint4*)(xb + kk), b = *(const device uint4*)(xb + kk + 8);
            const uint ws[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            for (int i = 0; i < 8; i++) { xv[2 * i] = bf_lo(ws[i]); xv[2 * i + 1] = bf_hi(ws[i]); }
        } else {
            for (int i = 0; i < 16; i++) xv[i] = xf[kk + i];
        }
        const size_t row = size_t(e) * N + row0 + r;
        const uint2 q = *(const device uint2*)(w + row * (K / 2) + kk / 2);
        const float v = e4m3(sc[row * (K / 16) + kk / 16]) * dot16_fast(q, xv);
        for (int rr = 0; rr < RPS; rr++) acc[rr] += (uint(rr) == r) ? v : 0.0f;
    }
}

// NVFP4 rows, 8 values (one uint) per lane per step: K = 2304 is exactly 9 steps of 256
template <int RPS>
inline void moe_dot8(const device uint8_t* w, const device uint8_t* sc, uint e, uint N, uint K, uint row0,
                     const device bfloat16_t* xb, uint lane, thread float* acc) {
    for (int r = 0; r < RPS; r++) acc[r] = 0.0f;
    for (uint kk = lane * 8; kk < K; kk += 256) {
        const uint4 xw = *(const device uint4*)(xb + kk);
        const float xv[8] = {bf_lo(xw.x), bf_hi(xw.x), bf_lo(xw.y), bf_hi(xw.y), bf_lo(xw.z), bf_hi(xw.z), bf_lo(xw.w), bf_hi(xw.w)};
        for (int r = 0; r < RPS; r++) {
            const size_t row = size_t(e) * N + row0 + r;
            const uint q = *(const device uint*)(w + row * (K / 2) + kk / 2);
            float a = 0.0f;
            for (int s2 = 0; s2 < 4; s2++) {
                const uint t = (q >> (4 * s2)) & 0x000F000Fu;
                const half2 h = as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9));
                a += float(h.x) * xv[s2] + float(h.y) * xv[4 + s2];
            }
            acc[r] += e4m3(sc[row * (K / 16) + kk / 16]) * a * 16384.0f;
        }
    }
}


// multi-token NVFP4 (verify): each weight word is loaded and decoded once, then applied to the expert's cnt
// tokens (slots[j] / 8 = token). Same per-step rounding as moe_dot8 / moe_dot_flat.
// Multi-token expert dot products. C = this expert's token count (uniform over the simdgroup: the caller
// dispatches on it), so the token loop has no data-dependent exit: all C activation loads issue together
// and the C x RPS FMA chains interleave. With a runtime `if (j >= cnt) break` the loads and chains ran one
// token at a time (exposed latency; ~15% slower compute at the megakernel's 32 simdgroups per core).
// Software-pipelined: step kk + step's weight words / scales load before step kk's arithmetic.
template <int RPS, int MAXC, int C>
inline void moe_dot8m(const device uint8_t* w, const device uint8_t* sc, uint e, uint N, uint K, uint row0,
                      const device bfloat16_t* x, const device uint* slots, uint lane, thread float (&acc)[RPS][MAXC]) {
    const device uint* wr = (const device uint*)(w + (size_t(e) * N + row0) * (K / 2));
    const device uint8_t* sr = sc + (size_t(e) * N + row0) * (K / 16);
    const uint kw = K / 8, ks = K / 16;
    const device bfloat16_t* xr[C];
    for (int j = 0; j < C; j++) xr[j] = x + (slots[j] / 8) * K;
    uint qn[RPS], sn[RPS];
    uint kk = lane * 8;
    for (int r = 0; r < RPS; r++) { qn[r] = wr[r * kw + kk / 8]; sn[r] = sr[r * ks + kk / 16]; }
    for (; kk < K; kk += 256) {
        uint4 xw[C];
        for (int j = 0; j < C; j++) xw[j] = *(const device uint4*)(xr[j] + kk);
        float wf[RPS][8];
        float s[RPS];
        for (int r = 0; r < RPS; r++) {
            const uint q = qn[r];
            s[r] = e4m3(uint8_t(sn[r]));
            for (int s2 = 0; s2 < 4; s2++) {
                const uint t = (q >> (4 * s2)) & 0x000F000Fu;
                const half2 h = as_type<half2>(((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9));
                wf[r][s2] = float(h.x);
                wf[r][4 + s2] = float(h.y);
            }
        }
        if (kk + 256 < K)
            for (int r = 0; r < RPS; r++) { qn[r] = wr[r * kw + (kk + 256) / 8]; sn[r] = sr[r * ks + (kk + 256) / 16]; }
        for (int j = 0; j < C; j++) {
            const float xv[8] = {bf_lo(xw[j].x), bf_hi(xw[j].x), bf_lo(xw[j].y), bf_hi(xw[j].y),
                                 bf_lo(xw[j].z), bf_hi(xw[j].z), bf_lo(xw[j].w), bf_hi(xw[j].w)};
            for (int r = 0; r < RPS; r++) {
                float a = 0.0f;
                for (int s2 = 0; s2 < 4; s2++) a += wf[r][s2] * xv[s2] + wf[r][4 + s2] * xv[4 + s2];
                acc[r][j] += s[r] * a * 16384.0f;
            }
        }
    }
}

// down: chunk-major, lane owns 16-value chunks c = lane + 32 i (kk = 16 c); C tokens as moe_dot8m.
// (Spreading the K = 1152 tail chunks, owned by lanes 0..7 only, over all lanes was measured: no gain.)
template <int RPS, int MAXC, int C>
inline void moe_down16m(const device uint8_t* w, const device uint8_t* sc, uint e, uint N, uint K, uint row0,
                        const device bfloat16_t* act, const device uint* slots, uint lane, thread float (&acc)[RPS][MAXC]) {
    const device uint2* wr = (const device uint2*)(w + (size_t(e) * N + row0) * (K / 2));
    const device uint8_t* sr = sc + (size_t(e) * N + row0) * (K / 16);
    const uint kw = K / 16, ks = K / 16;
    const uint nch = K / 16, steps = nch / 32 + (lane < nch % 32 ? 1u : 0u);   // this lane's chunks: lane + 32 i
    const device bfloat16_t* xr[C];
    for (int j = 0; j < C; j++) xr[j] = act + slots[j] * K;
    uint2 qn[RPS];
    uint sn[RPS];
    if (steps > 0)
        for (int r = 0; r < RPS; r++) { qn[r] = wr[r * kw + lane]; sn[r] = sr[r * ks + lane]; }
    for (uint i = 0; i < steps; i++) {
        const uint kk = (lane + 32 * i) * 16;
        uint4 xa[C], xb[C];
        for (int j = 0; j < C; j++) { xa[j] = *(const device uint4*)(xr[j] + kk); xb[j] = *(const device uint4*)(xr[j] + kk + 8); }
        uint2 q[RPS];
        float sv[RPS];
        for (int r = 0; r < RPS; r++) { q[r] = qn[r]; sv[r] = e4m3(uint8_t(sn[r])); }
        if (i + 1 < steps)
            for (int r = 0; r < RPS; r++) { qn[r] = wr[r * kw + lane + 32 * (i + 1)]; sn[r] = sr[r * ks + lane + 32 * (i + 1)]; }
        // rows outer: a row's 16 values are decoded once (transient registers) for all C tokens;
        // per token the sum is dot16_fast's (same order, same bits)
        for (int r = 0; r < RPS; r++) {
            half2 hx[4], hy[4];
            for (int s2 = 0; s2 < 4; s2++) {
                const uint tx = (q[r].x >> (4 * s2)) & 0x000F000Fu, ty = (q[r].y >> (4 * s2)) & 0x000F000Fu;
                hx[s2] = as_type<half2>(((tx & 0x00080008u) << 12) | ((tx & 0x00070007u) << 9));
                hy[s2] = as_type<half2>(((ty & 0x00080008u) << 12) | ((ty & 0x00070007u) << 9));
            }
            for (int j = 0; j < C; j++) {
                const uint4 a4 = xa[j], b4 = xb[j];
                const float xv[16] = {bf_lo(a4.x), bf_hi(a4.x), bf_lo(a4.y), bf_hi(a4.y), bf_lo(a4.z), bf_hi(a4.z), bf_lo(a4.w), bf_hi(a4.w),
                                      bf_lo(b4.x), bf_hi(b4.x), bf_lo(b4.y), bf_hi(b4.y), bf_lo(b4.z), bf_hi(b4.z), bf_lo(b4.w), bf_hi(b4.w)};
                float a = 0.0f;
                for (int s2 = 0; s2 < 4; s2++) {
                    a += float(hx[s2].x) * xv[s2] + float(hx[s2].y) * xv[4 + s2];
                    a += float(hy[s2].x) * xv[8 + s2] + float(hy[s2].y) * xv[12 + s2];
                }
                acc[r][j] += sv[r] * (a * 16384.0f);
            }
        }
    }
}

// MXFP8 rows (4 visits), C tokens: each step's 8 weights per row are loaded and decoded once (not per token),
// then all C tokens. Token row j: x + (slots[j] / xdiv) * K.
template <int RPS, int MAXC, int C>
inline void moe_dot8x(const device uint8_t* w, const device uint8_t* sc, uint e, uint N, uint K, uint row0,
                      const device bfloat16_t* x, uint xdiv, const device uint* slots, uint lane, thread float (&acc)[RPS][MAXC]) {
    const device uint8_t* wr = w + (size_t(e) * N + row0) * K;
    const device uint8_t* sr = sc + (size_t(e) * N + row0) * (K / 32);
    const device bfloat16_t* xr[C];
    for (int j = 0; j < C; j++) xr[j] = x + (slots[j] / xdiv) * K;
    for (uint kk = lane * 8; kk < K; kk += 256) {
        uint4 xw[C];
        for (int j = 0; j < C; j++) xw[j] = *(const device uint4*)(xr[j] + kk);
        float wf[RPS][8], s[RPS];
        for (int r = 0; r < RPS; r++) {
            const uint2 q = *(const device uint2*)(wr + r * K + kk);
            s[r] = as_type<float>(uint(sr[r * (K / 32) + kk / 32]) << 23);
            const uint qw[2] = {q.x, q.y};
            for (int i = 0; i < 2; i++)
                for (int b = 0; b < 2; b++) {
                    const uint t = (qw[i] >> (8 * b)) & 0x00FF00FFu;
                    const half2 h = as_type<half2>(((t & 0x00800080u) << 8) | ((t & 0x007F007Fu) << 7));
                    wf[r][i * 4 + b] = float(h.x);
                    wf[r][i * 4 + b + 2] = float(h.y);
                }
        }
        for (int j = 0; j < C; j++) {
            const float xv[8] = {bf_lo(xw[j].x), bf_hi(xw[j].x), bf_lo(xw[j].y), bf_hi(xw[j].y),
                                 bf_lo(xw[j].z), bf_hi(xw[j].z), bf_lo(xw[j].w), bf_hi(xw[j].w)};
            for (int r = 0; r < RPS; r++) {
                float a = 0.0f;
                for (int i = 0; i < 2; i++)
                    for (int b = 0; b < 2; b++) a += wf[r][i * 4 + b] * xv[i * 4 + b] + wf[r][i * 4 + b + 2] * xv[i * 4 + b + 2];
                acc[r][j] += a * 256.0f * s[r];
            }
        }
    }
}

// dispatch on an item's token count: C = 1 .. MAXC (larger counts are capped at MAXC, as before)
#define MOE_BY_COUNT(F, ...) switch (min(cnt, uint(MAXC))) { \
    case 1: F<RPS, MAXC, 1>(__VA_ARGS__); break; \
    case 2: F<RPS, MAXC, (MAXC < 2 ? MAXC : 2)>(__VA_ARGS__); break; \
    case 3: F<RPS, MAXC, (MAXC < 3 ? MAXC : 3)>(__VA_ARGS__); break; \
    default: F<RPS, MAXC, MAXC>(__VA_ARGS__); break; }


// plan: unique experts of the block's L x 8 slots (slot = token * 8 + k), on one simdgroup (nslots <= 32, one
// slot per lane). Layout (uint): [0] nu, [1 + u] expert, [65 + u] count, [129 + u * 8 + j] slot. Uniques in
// order of first occurrence; a unique's slots in increasing order (bench/mk_moe_micro.cpu_moe_plan).
inline void mk_moe_plan_sg(const device uint* idx, uint nslots, device uint* plan, uint lane) {
    const bool live = lane < nslots;
    const uint e = live ? idx[lane] : 0xffffffffu;
    uint first = lane, rank = 0, count = 0;
    for (uint j = 0; j < 32; j++) {
        const uint ej = simd_shuffle(e, ushort(j));
        if (live && ej == e) {
            first = min(first, j);
            rank += j < lane ? 1u : 0u;
            count++;
        }
    }
    const bool is_first = live && first == lane;
    const uint u_mine = simd_prefix_exclusive_sum(is_first ? 1u : 0u);   // unique index if this lane is first
    const uint u = simd_shuffle(u_mine, ushort(first));
    const uint nu = simd_sum(is_first ? 1u : 0u);
    if (lane == 0) plan[0] = nu;
    if (is_first) { plan[1 + u] = e; plan[65 + u] = count; }
    if (live) plan[129 + u * 8 + rank] = lane;
}

// act[slot, N/2] = softcapped SwiGLU(gate_up[e] . x_token): each expert's rows read once for all its slots
template <int MAXC, int RPS = 4>
inline void mk_moe_up(bool mx8, const device uint8_t* w, const device uint8_t* sc, const device float* gs,
                      const device uint* plan, const device bfloat16_t* x, device bfloat16_t* act, uint N, uint K,
                      float gcap, float ucap, uint gsg, uint nsg, uint lane) {
    const uint blocks = N / RPS, nu = plan[0];
    for (uint it = gsg; it < nu * blocks; it += nsg) {
        const uint u = it / blocks, row0 = (it % blocks) * RPS, e = plan[1 + u], cnt = plan[65 + u];
        float acc[RPS][MAXC];
        for (int r = 0; r < RPS; r++) for (int j = 0; j < MAXC; j++) acc[r][j] = 0.0f;
        if (MAXC == 1 && !mx8) {   // decode: the v1 inner loop
            float a1[RPS];
            moe_dot8<RPS>(w, sc, e, N, K, row0, x + (plan[129 + u * 8] / 8) * K, lane, a1);
            for (int r = 0; r < RPS; r++) acc[r][0] = a1[r];
        } else if (!mx8) {
            MOE_BY_COUNT(moe_dot8m, w, sc, e, N, K, row0, x, plan + 129 + u * 8, lane, acc)
        } else {
            MOE_BY_COUNT(moe_dot8x, w, sc, e, N, K, row0, x, 8u, plan + 129 + u * 8, lane, acc)
        }
        const float inv = mx8 ? 1.0f : gs[e] / 2688.0f;
        // epilogue: the (token, row pair) results go to lanes j * RPS / 2 + r / 2, which run the softcapped
        // SwiGLU in parallel (on lane 0 alone it serialized MAXC * RPS / 2 tanh / tanh / exp sequences per item)
        float eg = 0.0f, eu = 0.0f;
        uint eo = 0xffffffffu;
        for (int j = 0; j < MAXC; j++) {
            if (uint(j) >= cnt) break;
            const uint s = plan[129 + u * 8 + j];
            for (int r = 0; r < RPS; r += 2) {
                const float g = rbf(simd_sum(acc[r][j]) * inv), uu = rbf(simd_sum(acc[r + 1][j]) * inv);
                if (lane == uint(j * (RPS / 2) + r / 2)) { eg = g; eu = uu; eo = s * (N / 2) + (row0 + r) / 2; }
            }
        }
        if (eo != 0xffffffffu) {
            const float gc = metal::precise::tanh(eg / gcap) * gcap, uc = metal::precise::tanh(eu / ucap) * ucap;
            const float sgm = 1.0f / (1.0f + metal::precise::exp(-eg));
            act[eo] = bfloat16_t(gc * sgm * uc);
        }
    }
}

// ys[slot, N] = bf16(down[e] . act[slot]) for each slot of each unique expert
template <int MAXC, int RPS = 4>
inline void mk_moe_down_a(bool mx8, const device uint8_t* w, const device uint8_t* sc, const device float* gs,
                          const device uint* plan, const device bfloat16_t* act, device float* ys, uint N, uint K,
                          uint gsg, uint nsg, uint lane) {
    const uint blocks = N / RPS, nu = plan[0];
    for (uint it = gsg; it < nu * blocks; it += nsg) {
        const uint u = it / blocks, row0 = (it % blocks) * RPS, e = plan[1 + u], cnt = plan[65 + u];
        float acc[RPS][MAXC];
        for (int r = 0; r < RPS; r++) for (int j = 0; j < MAXC; j++) acc[r][j] = 0.0f;
        if (MAXC == 1 && !mx8) {
            float a1[RPS];
            moe_dot_flat<RPS>(w, sc, e, N, K, row0, nullptr, lane, a1, act + plan[129 + u * 8] * K);
            for (int r = 0; r < RPS; r++) acc[r][0] = a1[r];
        } else if (!mx8) {
            MOE_BY_COUNT(moe_down16m, w, sc, e, N, K, row0, act, plan + 129 + u * 8, lane, acc)
        } else {
            MOE_BY_COUNT(moe_dot8x, w, sc, e, N, K, row0, act, 1u, plan + 129 + u * 8, lane, acc)
        }
        const float inv = mx8 ? 1.0f : gs[e] / 2688.0f;
        for (int j = 0; j < MAXC; j++) {
            if (uint(j) >= cnt) break;
            const uint s = plan[129 + u * 8 + j];
            for (int r = 0; r < RPS; r++) {
                const float v = rbf(simd_sum(acc[r][j]) * inv);
                if (lane == 0) ys[s * N + row0 + r] = v;
            }
        }
    }
}

// per channel c, tokens in order: mo_t = bf16(sum_k ys[t, k] * w[t, k]); out_t = res_t + conv(mo); keeps mo rows
inline void mk_moe_down_b(const device float* ys, const device float* wts, const device float* res,
                          const device bfloat16_t* st, const device bfloat16_t* wc, device bfloat16_t* out,
                          device bfloat16_t* mo_rows, uint N, uint L, uint gtid, uint gthreads) {
    for (uint c = gtid; c < N; c += gthreads) {
        float win[3 + 8];
        for (int i = 0; i < 3; i++) win[i] = float(st[i * N + c]);
        for (uint t = 0; t < L; t++) {
            float m = 0.0f;
            for (uint j = 0; j < 8; j++) m += ys[(t * 8 + j) * N + c] * wts[t * 8 + j];
            const float mo = rbf(m);
            win[3 + t] = mo;
            mo_rows[t * N + c] = bfloat16_t(mo);
            float cv = 0.0f;
            for (int i = 0; i < 3; i++) cv += win[t + i] * float(wc[c * 4 + i]);
            cv += mo * float(wc[c * 4 + 3]);
            const float hs = rbf((rbf(cv) + mo) / 2.23606797749979f);
            out[t * N + c] = bfloat16_t(res[t * N + c] + hs);
        }
    }
}

// message gate up-projection (kernels/inkling_prefill._GATE_UP), rows gt = g * L + t, grid-stride;
// dn layout (L, GG, 64)
inline void mk_gate_up(const device bfloat16_t* dn, const device float* wr, const device float* h,
                       const device float* msgs, device float* o, uint GG, uint HN, uint MOFF, uint L,
                       uint gsg, uint nsg, uint lane) {
    constexpr int OPS = 4, RK = 64, DD = 2304;
    const uint per = DD / OPS;
    for (uint it = gsg; it < GG * per; it += nsg) {   // weights of (g, d0 .. d0 + OPS) read once, all L tokens
        const uint g = it / per;
        const int d0 = (it % per) * OPS;
        float2 wfv[OPS], wmv[OPS];
        for (int i = 0; i < OPS; i++) {
            const device float* wf = wr + (size_t(g) * 2 * DD + d0 + i) * RK + lane * 2;
            wfv[i] = float2(wf[0], wf[1]);
            wmv[i] = float2(wf[size_t(DD) * RK], wf[size_t(DD) * RK + 1]);
        }
        // the (token, dim) results go to lanes t * OPS + i, which run the tanh gating in parallel
        float ef = 0.0f, em = 0.0f;
        uint et = 0xffffffffu, ed = 0;
        for (uint t = 0; t < L; t++) {
            const float a0 = float(dn[(t * GG + g) * RK + lane * 2]), a1 = float(dn[(t * GG + g) * RK + lane * 2 + 1]);
            for (int i = 0; i < OPS; i++) {
                const float f = simd_sum(a0 * wfv[i].x + a1 * wfv[i].y);
                const float m = simd_sum(a0 * wmv[i].x + a1 * wmv[i].y);
                if (lane == t * OPS + i) { ef = f; em = m; et = t; ed = d0 + i; }
            }
        }
        if (et != 0xffffffffu) {
            const float hv = h[((HN == 1 ? 0 : g) * L + et) * DD + ed];
            const float mv = msgs[(et * 4 + MOFF + g) * DD + ed];
            o[(size_t(g) * L + et) * DD + ed] = (1.0f - metal::precise::tanh(ef)) * hv + metal::precise::tanh(em) * mv;
        }
    }
}

// attention pass 2 (kernels/inkling_decode_attn._PASS2), TPG / 128 heads per threadgroup
inline void mk_att_p2(const device float* po, const device float* pm, const device float* pl,
                      const device bfloat16_t* sinks, const device bfloat16_t* gate, device bfloat16_t* out,
                      int NS, uint h, uint dd) {
    constexpr float LOG2E = 1.44269504089f;
    constexpr int DH = 128;
    float mm = LOG2E * float(sinks[h]);
    for (int i = 0; i < NS; i++) mm = max(mm, pm[h * NS + i]);
    float ll = fast::exp2(LOG2E * float(sinks[h]) - mm), oo = 0.0f;
    for (int i = 0; i < NS; i++) {
        const float m = pm[h * NS + i];
        if (m == -INFINITY) continue;
        const float f = fast::exp2(m - mm);
        ll += pl[h * NS + i] * f;
        oo += po[(h * NS + i) * DH + dd] * f;
    }
    const float a = float(bfloat16_t(oo / ll));
    const float gt = float(gate[h * DH + dd]);
    out[h * DH + dd] = bfloat16_t(a * (1.0f / (1.0f + metal::precise::exp(-gt))));
}

// embed + rms norm with weight (mx.fast.rms_norm, bf16): out = bf16(w * bf16(x * rsqrt(mean x^2 + eps)))
inline void mk_embed(const device bfloat16_t* emb, const device bfloat16_t* nw, uint token,
                     device bfloat16_t* out, uint tid, uint lane, uint sg, threadgroup float* buf) {
    constexpr int DD = 2304, TGN = TPGV, E = (DD + TGN - 1) / TGN;
    const device bfloat16_t* row = emb + size_t(token) * DD;
    float xv[E], ss[1] = {0.0f};
    for (int j = 0; j < E; j++) { const int d = tid + j * TGN; xv[j] = d < DD ? float(row[d]) : 0.0f; ss[0] += xv[j] * xv[j]; }
    block_sums<TGN, 1>(ss, buf, lane, sg);
    const float rn = metal::precise::rsqrt(ss[0] / DD + 1e-6f);
    for (int j = 0; j < E; j++) {
        const int d = tid + j * TGN;
        if (d < DD) out[d] = bfloat16_t(float(nw[d]) * float(bfloat16_t(xv[j] * rn)));
    }
}

// LM head GEMV over NX rows fused with argmax: per (row, simdgroup) best bf16 logit, lowest index
template <int NX, int RPS = 1>
inline void mk_lmhead(const device uint* W, const device bfloat16_t* x, device float* logits, device float2* part,
                      uint n, uint nvalid, uint k, bool write_logits, uint gsg, uint nsg, uint lane) {
    const uint kw = k / 2;
    float best[NX];
    uint best_i[NX];
    for (int l = 0; l < NX; l++) { best[l] = -INFINITY; best_i[l] = 0xffffffffu; }
    for (uint r0 = gsg * RPS; r0 < n; r0 += nsg * RPS) {
        float acc[RPS][NX];
        for (uint r = 0; r < RPS; r++) for (int l = 0; l < NX; l++) acc[r][l] = 0.0f;
        for (uint kk = lane * 8; kk < k; kk += 256) {
            uint4 w[RPS];
            for (uint r = 0; r < RPS; r++) w[r] = *(const device uint4*)(W + size_t(r0 + r) * kw + kk / 2);
            for (int l = 0; l < NX; l++) {
                float x8[8];
                load8(x + l * k, true, kk, x8);
                for (uint r = 0; r < RPS; r++) acc[r][l] += dot8bf(w[r], x8);
            }
        }
        for (uint r = 0; r < RPS; r++)
            for (int l = 0; l < NX; l++) {
                const float s = rbf(simd_sum(acc[r][l]));
                if (write_logits && lane == 0) logits[l * n + r0 + r] = s;
                if (r0 + r < nvalid && s > best[l]) { best[l] = s; best_i[l] = r0 + r; }
            }
    }
    if (lane == 0)
        for (int l = 0; l < NX; l++) part[l * nsg + gsg] = float2(best[l], as_type<float>(best_i[l]));
}

// argmax over one row's partials -> preds[l]
inline void mk_argmax(const device float2* part, uint np, device uint* pred, uint lane) {
    float best = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = lane; i < np; i += 32) {
        const float v = part[i].x;
        const uint ix = as_type<uint>(part[i].y);
        if (v > best || (v == best && ix < bi)) { best = v; bi = ix; }
    }
    const float top = simd_max(best);
    const uint win = simd_min(best == top ? bi : 0xffffffffu);
    if (lane == 0) pred[0] = win;
}

// accept: blk[1..L-1] are the drafts, preds[0..L-1] the verify argmaxes. a = leading matches;
// emit drafts[0..a-1] + preds[a]; next block row 0 = preds[a]
inline void mk_accept(device uint* blk, const device uint* preds, device int* stw, device uint* outtok, uint L,
                      device uint* hist) {
    uint a = 0;
    while (a + 1 < L && blk[a + 1] == preds[a]) a++;
    {   // per-round history: [accepted, drafts...] (L words), round counter stw[4]
        const uint rd = uint(stw[4]);
        hist[rd * L] = a;
        for (uint i = 1; i < L; i++) hist[rd * L + i] = blk[i];
        stw[4] = int(rd + 1);
    }
    uint n = uint(stw[2]);
    for (uint i = 0; i < a; i++) outtok[n + i] = blk[i + 1];
    outtok[n + a] = preds[a];
    stw[2] = int(n + a + 1);
    stw[3] = int(a);
    stw[1] = int(preds[a]);
    blk[0] = preds[a];
}

// commit conv states at the accepted prefix: new rows i = 0..2 are rows a + 1 + i of [state (3) ; inputs (L)].
// tab entries (6 words): state ptr, input ptr, input row stride, input col offset, dim, first global column
inline void mk_commit(const device ulong* ptrs, const device uint* tab, uint nent, uint total, device int* stw,
                      uint gtid, uint gthreads) {
    const uint a = uint(stw[3]);
    for (uint gc = gtid; gc < total; gc += gthreads) {
        uint lo = 0, hi = nent - 1;
        while (lo < hi) { const uint mid = (lo + hi + 1) / 2; if (tab[mid * 6 + 5] <= gc) lo = mid; else hi = mid - 1; }
        const device uint* e = tab + lo * 6;
        device bfloat16_t* st = (device bfloat16_t*)(ptrs[e[0]]);
        const device bfloat16_t* in = (const device bfloat16_t*)(ptrs[e[1]]);
        const uint ld = e[2], off = e[3], dim = e[4], c = gc - e[5];
        bfloat16_t v[3];
        for (uint i = 0; i < 3; i++) {
            const uint r = a + 1 + i;
            v[i] = r < 3 ? st[r * dim + c] : in[(r - 3) * ld + off + c];
        }
        for (uint i = 0; i < 3; i++) st[i * dim + c] = v[i];
    }
}
"""
CUSTOM = CUSTOM.replace("LMAXV", str(LMAX))


def _depth_row_body(head, body_tail, K, Q):
    return F._src(head + F.DEPTH + body_tail, D).replace(BUF_DECL, BUF_PTR) + "\n#undef BLK\n#undef PART\n#undef DQ\n"


_RMS_HID = """
    float pr[E];
    {
        float ss[1] = {0.0f};
        for (int j = 0; j < E; j++) { const int d = tid + j * TG; pr[j] = d < D ? float(hid[size_t(row) * D + d]) : 0.0f; ss[0] += pr[j] * pr[j]; }
        block_sums<TG, 1>(ss, buf, lane, sg);
        const float rn = metal::precise::rsqrt(ss[0] / D + EPS_);
        for (int j = 0; j < E; j++) pr[j] *= rn;
    }
"""


def gen_msgbank():
    """Messages of one core layer for the next pass: depth attention of its 4 queries over
    [b12 of the previous pass, rms(hidden at its end)] (kernels/inkling_prefill.depth_attn), per row."""
    body = _depth_row_body(_RMS_HID + """
#define BLK(i, d) blk[size_t(row) * D + (d)]
#define PART pr
#define DQ dq
""", """
    for (int qq = 0; qq < Q; qq++)
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) out[(size_t(row) * 4 + qq) * D + d] = att[qq][j];
        }
""", 1, 4)
    params = ["const device bfloat16_t* hid", "const device float* blk", "const device float* dq", "device float* out"]
    return _fn("mk_msgbank", params, body, consts=[("int", "K", 1), ("int", "Q", 4), ("int", "TG", TPG)])


def gen_final():
    body = _depth_row_body(_RMS_HID + """
#define BLK(i, d) blocks[(size_t(i) * L + row) * D + (d)]
#define PART pr
#define DQ fq
""", """
    {
        float ss[1] = {0.0f};
        for (int j = 0; j < E; j++) ss[0] += att[0][j] * att[0][j];
        block_sums<TG, 1>(ss, buf, lane, sg);
        const float rn = metal::precise::rsqrt(ss[0] / D + EPS_);
        for (int j = 0; j < E; j++) {
            const int d = tid + j * TG;
            if (d < D) xo[size_t(row) * D + d] = bfloat16_t(float(nw[d]) * (att[0][j] * rn));
        }
    }
""", 4, 1)
    params = ["const device bfloat16_t* hid", "const device float* blocks", "const device float* fq",
              "const device bfloat16_t* nw", "device bfloat16_t* xo"]
    return _fn("mk_final", params, body, consts=[("int", "K", 4), ("int", "Q", 1), ("int", "TG", TPG)])


MUP_ARGS = ", ".join(["((device const uint8_t*)(ptrs[p[0]]))", "((device const uint8_t*)(ptrs[p[1]]))",
                      "((device const float*)(ptrs[p[2]]))", "((device const uint*)(ptrs[p[3]]))",
                      "((device const bfloat16_t*)(ptrs[p[4]]))", "((device bfloat16_t*)(ptrs[p[5]]))"]) + \
    ", n, k, as_type<float>(p[6]), as_type<float>(p[7]), gsg, nsg, lane)"

# ------------------------------------------------------------------ op table
class Ops:
    """Collects device functions and switch cases; op ids from 16."""

    def __init__(self):
        self.src, self.cases, self.ids = [], [], {}

    def add(self, key, src, case):
        if key not in self.ids:
            self.ids[key] = 16 + len(self.ids)
            if src:
                self.src.append(src)
            self.cases.append(f"        case {self.ids[key]}: {{ {case} }} break;")
        return self.ids[key]

    def ext(self, name):
        header = F.HEADER + DEQ8 + CUSTOM.replace("TPGV", str(TPG)) + "\n".join(self.src)
        return (name, header, "\n".join(self.cases))


def _pp(T, i):
    return f"((device {T}*)(ptrs[p[{i}]]))"


def _vloop(nv, call):
    return f"for (uint v = vtg; v < {nv}; v += G) {{ {call}; threadgroup_barrier(mem_flags::mem_threadgroup); }}"


def _rowargs(nrows):
    return f"uint3(v, 0, 0), uint3({nrows}, 1, 1), uint3(tid, 0, 0), lane, sgi, tgmem"


def _nx_switch(call, nmax):
    """call with NX template placeholder, dispatched on the runtime row count -> NX in 1..nmax. Each program
    is its own kernel and instantiates only up to its block size: one kernel gets one register allocation,
    so wide variants would slow every op of a narrower program."""
    return "switch (NXV) { " + " ".join(f"case {i}: {call.replace('NX', str(i))}; break;" for i in range(1, nmax + 1)) + " default: break; }"


class MKModel:
    """Megakernel programs for one Inkling model + decode state. model: patched with
    kernels/inkling_prefill.patch; cache: its MLX prompt cache after prefill and >= 1 fused decode step."""

    def __init__(self, model, cache, max_new=256):
        mx.set_wired_limit(24 << 30)
        self.model, self.lm = model, model.model.language_model
        self.P = Ptrs()
        self.ops = Ops()
        self.visits = [(l, 0) for l in range(6)] + [(l, p) for p in range(3) for l in CORE] + \
                      [(l, 0) for l in range(18, 24)]
        self.offset = cache[0][0].offset
        self.cap = -(-(self.offset + max_new + 2 * LMAX) // 512) * 512
        self.max_new = max_new
        nv = len(self.visits)
        z = lambda *s, dt=mx.float32: mx.zeros(s, dt)
        L = LMAX
        self.stw = z(8, dt=mx.int32)
        self.blk = z(LMAX, dt=mx.uint32)
        self.preds = z(LMAX, dt=mx.uint32)
        self.outtok = z(max_new + 2 * LMAX, dt=mx.uint32)
        self.hist = z((max_new + 2) * LMAX, dt=mx.uint32)
        self.nu_stats = z(64, dt=mx.uint32)     # per visit: sum of unique experts over rounds (profiling)
        self.hid = z(nv + 1, L, D, dt=mx.bfloat16)
        self.blocks = z(5, L, D)
        self.bank = z(2, 12, L, 4, D)
        self.s3, self.ai, self.gin = z(3, L, D, dt=mx.bfloat16), z(3, L, D), z(3, L, 2 * D, dt=mx.bfloat16)
        self.dn, self.og = z(L, 3, 64, dt=mx.bfloat16), z(3, L, D)
        self.projv = z(nv, L, LDP, dt=mx.bfloat16)        # per visit: conv inputs for commit
        self.oprojv = z(nv, L, D, dt=mx.bfloat16)
        self.mov = z(nv, L, D, dt=mx.bfloat16)
        self.q, self.r = z(L, 3072, dt=mx.bfloat16), z(L, 384, dt=mx.bfloat16)
        self.yat = z(L, 3072, dt=mx.bfloat16)
        self.res, self.h2, self.h, self.gin2 = z(L, D), z(L, D, dt=mx.bfloat16), z(L, D), z(L, 2 * D, dt=mx.bfloat16)
        self.dn2, self.o2 = z(L, 64, dt=mx.bfloat16), z(L, D)
        self.rlog, self.idx, self.wts = z(L, 128), z(L * 8, dt=mx.uint32), z(L * 8)
        self.plan = z(129 + 64 * 8, dt=mx.uint32)
        self.act = z(L * 8, 1152, dt=mx.bfloat16)
        self.ys = z(L * 8, D)
        self.ns_dummy = z(3, D, dt=mx.bfloat16)
        self.nr_dummy = z(L, D)
        self.ns_max = self.cap // CH + 1
        self.po, self.pm, self.pl = z(L, 24, self.ns_max, 128), z(L, 24, self.ns_max), z(L, 24, self.ns_max)
        self.xf = z(L, D, dt=mx.bfloat16)
        self.logits = z(L, 201024)
        self.part = z(L, G * TPG // 32, 2)
        self.dummy = z(16)
        self._state_from_cache(cache)
        self._weights()
        self.progs = {}

    # ---------------------------------------------------------------- state
    def _state_from_cache(self, cache):
        self.kv, self.conv = [], []
        for v, c in enumerate(cache):
            kvc, cv = c[0], c[1]
            self.conv.append([mx.array(a.reshape(3, -1)) for a in cv.cache])
            end = kvc.offset
            assert end == self.offset, "all caches at the same offset"
            if isinstance(kvc, RotatingKVCache):
                S = min(end, kvc.keys.shape[2])
                rot = kvc._idx if end >= kvc.max_size else 0
                j = np.arange(S)
                pos = ((j - rot) % S) + end - S
                keep = pos >= end - RS     # a prefill-layout buffer can hold more than the ring
                dst = mx.array((pos[keep] % RS).astype(np.int32))
                src = mx.array(j[keep].astype(np.int32))
                ring = []
                for a in (kvc.keys, kvc.values):
                    t = mx.zeros((RS, a.shape[1], 128), a.dtype)
                    t[dst] = mx.take(a[0], src, axis=1).transpose(1, 0, 2)
                    ring.append(mx.contiguous(t.transpose(1, 0, 2)))
                self.kv.append({"q8": False, "swa": True, "k": ring[0], "v": ring[1], "ks": self.dummy,
                                "vs": self.dummy, "cap": RS})
            elif isinstance(kvc, Q8KVCache):
                pad = lambda a: mx.concatenate([a[0, :, :end], mx.zeros((a.shape[1], self.cap - end) + a.shape[3:], a.dtype)],
                                               axis=1)
                self.kv.append({"q8": True, "swa": False, "k": pad(kvc.kq), "v": pad(kvc.vq),
                                "ks": pad(kvc.ks), "vs": pad(kvc.vs), "cap": self.cap})
            else:
                assert type(kvc) is KVCache
                pad = lambda a: mx.concatenate([a[0, :, :end], mx.zeros((a.shape[1], self.cap - end, 128), a.dtype)], axis=1)
                self.kv.append({"q8": False, "swa": False, "k": pad(kvc.keys), "v": pad(kvc.values),
                                "ks": self.dummy, "vs": self.dummy, "cap": self.cap})
        mx.eval([[d["k"], d["v"], d["ks"], d["vs"]] for d in self.kv], self.conv)

    def _weights(self):
        """Contiguous copies of strided weight views the fused path passes (gate up-projections)."""
        self.wr, self.gd_cat = {}, {}
        for l in CORE:
            layer = self.lm.layers[l]
            p = layer._ink
            self.wr[l] = (mx.contiguous(p.gu.swapaxes(1, 2)), mx.contiguous(p.mu.swapaxes(1, 2)))
            self.gd_cat[l] = mx.concatenate([g.down_proj.weight for g in (layer.q_message_gate, layer.k_message_gate,
                                                                          layer.v_message_gate)])
        mx.eval(list(self.wr.values()), list(self.gd_cat.values()))

    # ---------------------------------------------------------------- program pieces
    def _gemv(self, prog, W, x, y, L, rows=None, w_row_off=0, x_off=0, y_off=None, xbf=True, ybf=True, nobar=False,
              xg=1 << 30, xs=0, xsl=0, ysl=0):
        """y[l * ysl + y_off + r] = W[w_row_off + r] . x[x_off + (r / xg) * xs + l * xsl:], r < rows, l < L.
        Big GEMVs (mk_gemv_bb): one row per step on half the simdgroups of each threadgroup (streams best);
        small (<= 256 rows, mk_gemv_small): one row per simdgroup over the whole grid. Both bf16 in / out."""
        rows = W.shape[0] - w_row_off if rows is None else rows
        y_off = w_row_off if y_off is None else y_off
        sargs = ("((const device uint*)(ptrs[p[0]])) + size_t(p[3]) * (k / 2), ((const device bfloat16_t*)(ptrs[p[1]])) + p[4], "
                 "((device bfloat16_t*)(ptrs[p[2]])) + p[5], n, p[8], p[9], p[10], p[11]")
        ks = W.shape[1]
        assert rows > 256 or (ks % (256 * 6) == 0 and xbf and ybf), "small GEMV path: k a multiple of 1536, bf16 in / out"
        small = _nx_switch(f"mk_gemv_small<NX, {ks}u, 6u>(" + sargs + ", gsg, nsg, lane)", self.nxmax).replace("NXV", "p[12]")
        bargs = ("((const device uint*)(ptrs[p[0]])) + size_t(p[3]) * (k / 2), ((const device bfloat16_t*)(ptrs[p[1]])) + p[4], "
                 "((device bfloat16_t*)(ptrs[p[2]])) + p[5], n, k, p[10], p[11]")
        big = _nx_switch("mk_gemv_bb<1, NX>(" + bargs + ", " + HALF_SG + ", lane)", self.nxmax).replace("NXV", "p[12]")
        assert rows <= 256 or (xbf and ybf and xg >= rows), "big GEMV path: bf16 in / out, no row groups"
        op = (self.ops.add(("gemv", ks), None, small) if rows <= 256 else
              self.ops.add(("gemv", 0), None, f"if (sgi < TPG / 64) {{ {big} }}"))
        prog.raw(op, rows, W.shape[1], [self.P(W), self.P(x), self.P(y), w_row_off, x_off, y_off, int(ybf), int(xbf),
                                        xg, xs, xsl, ysl, L], nobar)

    def forward(self, prog, L):
        """Instructions for one forward over block rows blk[0..L-1] at positions st[0]..st[0]+L-1, ending with
        preds[0..L-1] = per-row argmax."""
        P, ops, lm = self.P, self.ops, self.lm
        op = ops.add("embed", None, _vloop("p[4]", "mk_embed(" + _pp("const bfloat16_t", 0) + ", " + _pp("const bfloat16_t", 1)
                                          + ", " + _pp("const uint", 2) + "[v], " + _pp("bfloat16_t", 3)
                                          + " + v * 2304, tid, lane, sgi, (threadgroup float*)tgmem)"))
        prog.raw(op, 0, 0, [P(lm.embed_tokens.weight), P(lm.embed_norm.weight), P(self.blk), P(self.hid), L])
        for vi, (li, ps) in enumerate(self.visits):
            x_row = 6 if (li == 6 and ps > 0) else vi
            if li == 6 and ps > 0:   # message bank for this pass: per (layer, row)
                ops.add("msgbank", gen_msgbank(), "const uint LL = p[6]; " + _vloop(
                    "12 * LL", "mk_msgbank(" + _pp("const bfloat16_t", 0) + " + p[4], " + _pp("const float", 1) + " + 2 * LL * 2304, "
                    + _pp("const float", 2) + " + (v / LL) * 4 * 2304, " + _pp("float", 3) + " + p[5] + (v / LL) * LL * 4 * 2304, "
                    + "uint3(v % LL, 0, 0), uint3(LL, 1, 1), uint3(tid, 0, 0), lane, sgi, tgmem)"))
                prog.raw(ops.ids["msgbank"], 0, 0, [P(self.hid), P(self.blocks), P(lm.message_input.query), P(self.bank),
                                                    vi * L * D, (ps - 1) * 12 * L * 4 * D, L])
            self._visit(prog, L, vi, li, ps, x_row)
        ops.add("final", gen_final(), _vloop("p[6]", "mk_final(" + ", ".join(
            [_pp("const bfloat16_t", 0) + " + p[5]", _pp("const float", 1), _pp("const float", 2), _pp("const bfloat16_t", 3),
             _pp("bfloat16_t", 4)]) + ", " + _rowargs("p[6]") + ")"))
        prog.raw(ops.ids["final"], 0, 0, [P(self.hid), P(self.blocks), P(lm.final_input.query), P(lm.norm.weight),
                                          P(self.xf), len(self.visits) * L * D, L])
        head = self.model.lm_head.weight
        ops.add("lmhead", None, "if (sgi < TPG / 64) { " + _nx_switch(
            "mk_lmhead<NX>(" + _pp("const uint", 0) + ", " + _pp("const bfloat16_t", 1) + ", " + _pp("float", 2) + ", "
            + _pp("float2", 3) + ", n, p[4], k, p[5] != 0, " + HALF_SG + ", lane)", self.nxmax).replace("NXV", "p[6]") + " }")
        prog.raw(ops.ids["lmhead"], head.shape[0], D, [P(head), P(self.xf), P(self.logits), P(self.part),
                                                         lm.args.unpadded_vocab_size, 0, L])
        ops.add("argmax", None, "if (vtg == 0 && sgi < p[3]) mk_argmax(" + _pp("const float2", 0) + " + sgi * n, n, "
                + _pp("uint", 1) + " + sgi, lane);")
        prog.raw(ops.ids["argmax"], HEAD_PARTS, 0, [P(self.part), P(self.preds), 0, L])

    def _visit(self, prog, L, vi, li, ps, x_row):
        P, ops, lm = self.P, self.ops, self.lm
        layer = lm.layers[li]
        p = layer._ink
        swa, bnd = p.swa, layer.is_block_boundary
        noatt = layer.attention_input is None
        msg = li in CORE and ps > 0
        Q = 1 if swa else 3
        # depth-attention blocks before this layer: [b0] .. [b0, b6, b12, b18] (slot = boundary layer // 6)
        K_in = 0 if li == 0 else 1 if li < 7 else 2 if li < 13 else 3 if li < 19 else 4
        K_post = K_in + int(bnd)
        kv, cv = self.kv[vi], self.conv[vi]
        LD2 = L * D
        x_off = x_row * LD2
        msgs_off = ((ps - 1) * 12 + (li - 6)) * L * 4 * D if msg else 0
        dq = layer.attention_input.query if not noatt else self.dummy
        nr = self.blocks if bnd else self.nr_dummy
        nr_off = (li // 6) * LD2 if bnd else 0
        rows = _rowargs("p[11]")
        # 1. attention inputs
        key = ("attn_in", msg, noatt, K_in, Q)
        fn = f"mk_attn_in_{int(msg)}{int(noatt)}_{K_in}_{Q}"
        args = [_pp("const bfloat16_t", 0) + " + p[1]", _pp("const float", 2), _pp("const float", 3),
                _pp("const bfloat16_t", 4), _pp("const float", 5) + " + p[6]", _pp("float", 7) + " + p[8]"]
        args += [_pp("float", 9), _pp("bfloat16_t", 10)] if msg else [_pp("bfloat16_t", 9)]
        ops.add(key, gen_attn_in(msg, noatt, K_in, Q), _vloop("p[11]", f"{fn}({', '.join(args)}, {rows})"))
        words = [P(self.hid), x_off, P(self.blocks), P(dq), P(p.lnw), P(self.bank), msgs_off, P(nr), nr_off]
        words += [P(self.ai), P(self.gin)] if msg else [P(self.s3), 0]
        prog.raw(ops.ids[key], 0, 0, words + [L])
        # 2. message gates for q / k / v: one 192-row GEMV (row group g reads gin[g]), up-projection, norm
        if msg:
            self._gemv(prog, self.gd_cat[li], self.gin, self.dn, L, xg=64, xs=L * 2 * D, xsl=2 * D, ysl=3 * 64)
            ops.add("gate_up", None, "mk_gate_up(" + ", ".join([_pp("const bfloat16_t", 0), _pp("const float", 1),
                                                                 _pp("const float", 2), _pp("const float", 3) + " + p[7]",
                                                                 _pp("float", 4)]) + ", p[5], p[6], p[8], p[9], gsg, nsg, lane);")
            prog.raw(ops.ids["gate_up"], 0, 0, [P(self.dn), P(self.wr[li][0]), P(self.ai), P(self.bank), P(self.og), 3, Q,
                                                msgs_off, 0, L])
            ops.add("rms_ln", gen_rms_ln(), _vloop("p[3]", "mk_rms_ln(" + ", ".join(
                [_pp("const float", 0), _pp("const bfloat16_t", 1), _pp("bfloat16_t", 2)]) + ", p[4], " + _rowargs("p[3]") + ")"))
            prog.raw(ops.ids["rms_ln"], 0, 0, [P(self.og), P(p.lnw3), P(self.s3), 3 * L, L])
            rows_s = 3
        else:
            rows_s = Q
        # 3. projections into projv[vi] (L rows of LDP, absolute W rows)
        W = p.W
        pv_off = vi * L * LDP
        if rows_s == 1:
            self._gemv(prog, W, self.s3, self.projv, L, y_off=pv_off, xsl=D, ysl=LDP)
        else:
            for gi, g in enumerate(("qg", "kg", "vg")):
                lo, hi = getattr(p, g)
                self._gemv(prog, W, self.s3, self.projv, L, rows=hi - lo, w_row_off=lo, x_off=gi * LD2, y_off=pv_off + lo,
                           xsl=D, ysl=LDP, nobar=gi < 2)
        # 4. q / k / v post + KV write (rows)
        offs = p.offs
        q8 = kv["q8"]
        kt = "int8_t" if q8 else "bfloat16_t"
        key = ("qkv", swa, q8)
        fn = f"mk_qkv_post_{int(swa)}{int(q8)}"
        args = [_pp("const bfloat16_t", 0) + " + p[22]"] * 3 + [
            _pp("const bfloat16_t", 1), _pp("const bfloat16_t", 2), _pp("const bfloat16_t", 3), _pp("const bfloat16_t", 4),
            _pp("const bfloat16_t", 5), _pp("const bfloat16_t", 6), _pp("const int", 7), _pp("bfloat16_t", 8),
            _pp("bfloat16_t", 9), _pp(kt, 10), _pp(kt, 11), _pp("float", 12), _pp("float", 13)] + \
            [f"p[{i}]" for i in range(14, 21)] + [_pp("bfloat16_t", 21), _pp("bfloat16_t", 21)]
        ops.add(key, gen_qkv_post(swa, q8), _vloop("p[23]", f"{fn}({', '.join(args)}, {_rowargs('p[23]')})"))
        prog.raw(ops.ids[key], 0, 0, [P(self.projv), P(cv[0]), P(cv[1]), P(p.wk), P(p.wv), P(p.qs), P(p.rs), P(self.stw),
                                      P(self.q), P(self.r), P(kv["k"]), P(kv["v"]), P(kv["ks"]), P(kv["vs"]), kv["cap"],
                                      offs["q_proj"][0], offs["r_proj"][0], offs["k_proj"][0], offs.get("k_wp", (0,))[0],
                                      offs["v_proj"][0], offs.get("v_wp", (0,))[0], P(self.ns_dummy), pv_off, L])
        # 5. attention -> yat (gated), per (row, kv head)
        proj_rel = layer.self_attn.rel_logits_proj.proj
        osk, og = offs["sink_proj"][0], offs["gate_proj"][0]
        window = 1024 if swa else 0
        key = ("att1p", window, q8)
        fn = f"mk_att1p_{int(bool(window))}{int(q8)}"
        a1 = [_pp("const bfloat16_t", 0) + " + rr * 3072", _pp(f"const {kt}", 1), _pp(f"const {kt}", 2), _pp("const float", 3),
              _pp("const float", 4), _pp("const bfloat16_t", 5) + " + rr * 384", _pp("const bfloat16_t", 6),
              _pp("const bfloat16_t", 7) + f" + p[13] + rr * {LDP} + p[11]", _pp("const bfloat16_t", 7) + f" + p[13] + rr * {LDP} + p[12]",
              _pp("bfloat16_t", 8) + " + rr * 3072", _pp("const int", 9), "p[10]", "rr"]
        ops.add(key, gen_att1p(window, q8), _vloop("8 * p[14]", f"const uint rr = v / 8; {fn}({', '.join(a1)}, "
                                                    "uint3(v % 8, 0, 0), uint3(8, 1, 1), uint3(tid, 0, 0), lane, sgi, tgmem)"))
        prog.raw(ops.ids[key], 0, 0, [P(self.q), P(kv["k"]), P(kv["v"]), P(kv["ks"]), P(kv["vs"]), P(self.r), P(proj_rel),
                                      P(self.projv), P(self.yat), P(self.stw), kv["cap"], osk, og, pv_off, L],
                 nobar=not swa)
        if not swa:
            key = ("attp1", q8)
            fn = f"mk_att_p1_{int(q8)}"
            ap = [_pp("const bfloat16_t", 0) + " + rr * 3072", _pp(f"const {kt}", 1), _pp(f"const {kt}", 2),
                  _pp("const float", 3), _pp("const float", 4), _pp("const bfloat16_t", 5) + " + rr * 384",
                  _pp("const bfloat16_t", 6), _pp("float", 7) + " + rr * 24 * NSq * 128", _pp("float", 8) + " + rr * 24 * NSq",
                  _pp("float", 9) + " + rr * 24 * NSq", _pp("const int", 10), "p[11]", "rr", "int(NSq)"]
            pos = "((const device int*)(ptrs[p[10]]))[0]"
            ops.add(key, gen_att_p1(q8), f"const uint NSq = uint(({pos} + p[12] + {CH - 1}) / {CH}); "
                    f"const uint NV = ({pos} + p[12] > {RS}) ? NSq * 8u * p[12] : 0u; "
                    + _vloop("NV", f"const uint rr = v / (NSq * 8); const uint vv = v % (NSq * 8); {fn}({', '.join(ap)}, "
                             "uint3(vv % NSq, vv / NSq, 0), uint3(NSq, 8, 1), uint3(tid, 0, 0), lane, sgi, tgmem)"))
            prog.raw(ops.ids[key], 0, 0, [P(self.q), P(kv["k"]), P(kv["v"]), P(kv["ks"]), P(kv["vs"]), P(self.r),
                                          P(proj_rel), P(self.po), P(self.pm), P(self.pl), P(self.stw), kv["cap"], L])
            ops.add("attp2", None, f"const int pos0 = ((const device int*)(ptrs[p[6]]))[0]; const uint LL = p[10]; "
                    f"const uint NSq = uint((pos0 + int(LL) + {CH - 1}) / {CH}); "
                    + _vloop(f"{24 // HPT} * LL", f"const uint rr = v / {24 // HPT}; if (pos0 + int(rr) + 1 > {RS}) mk_att_p2("
                             + ", ".join([_pp("const float", 0) + " + rr * 24 * NSq * 128", _pp("const float", 1) + " + rr * 24 * NSq",
                                          _pp("const float", 2) + " + rr * 24 * NSq",
                                          _pp("const bfloat16_t", 3) + f" + p[9] + rr * {LDP} + p[7]",
                                          _pp("const bfloat16_t", 3) + f" + p[9] + rr * {LDP} + p[8]",
                                          _pp("bfloat16_t", 5) + " + rr * 3072"])
                             + f", int(NSq), (v % {24 // HPT}) * {HPT} + tid / 128, tid % 128)"))
            prog.raw(ops.ids["attp2"], 0, 0, [P(self.po), P(self.pm), P(self.pl), P(self.projv), 0, P(self.yat), P(self.stw),
                                              osk, og, pv_off, L])
        # 6. o_proj -> oprojv[vi]
        self._gemv(prog, layer.self_attn.o_proj.weight, self.yat, self.oprojv, L, y_off=vi * LD2, xsl=3072, ysl=D)
        # 7. post attention
        key = ("post", msg, K_post, bnd)
        fn = f"mk_post_attn_{int(msg)}_{K_post}_{int(bnd)}"
        args = [_pp("const bfloat16_t", 0) + " + p[13]", _pp("const bfloat16_t", 1), _pp("const bfloat16_t", 2),
                _pp("const bfloat16_t", 3) + " + p[4]", _pp("const float", 5), _pp("const float", 6),
                _pp("const bfloat16_t", 7), _pp("const float", 8) + " + p[9]", _pp("float", 10)]
        args += [_pp("float", 11), _pp("bfloat16_t", 12)] if msg else [_pp("bfloat16_t", 11)]
        args += [_pp("bfloat16_t", 14)]
        ops.add(key, gen_post_attn(msg, K_post, bnd), _vloop("p[15]", f"{fn}({', '.join(args)}, {_rowargs('p[15]')})"))
        words = [P(self.oprojv), P(cv[2]), P(p.wpa), P(self.hid), x_off, P(self.blocks), P(layer.mlp_input.query),
                 P(layer.post_attention_layernorm.weight), P(self.bank), msgs_off, P(self.res)]
        words += [P(self.h), P(self.gin2)] if msg else [P(self.h2), 0]
        prog.raw(ops.ids[key], 0, 0, words + [vi * LD2, P(self.ns_dummy), L])
        # 8. MLP message gate
        if msg:
            g = layer.mlp_message_gate
            self._gemv(prog, g.down_proj.weight, self.gin2, self.dn2, L, xsl=2 * D, ysl=64)
            prog.raw(ops.ids["gate_up"], 0, 0, [P(self.dn2), P(self.wr[li][1]), P(self.h), P(self.bank), P(self.o2), 1, 1,
                                                msgs_off, 3, L])
            prog.raw(ops.ids["rms_ln"], 0, 0, [P(self.o2), P(layer.post_attention_layernorm.weight), P(self.h2), L, L])
        # 9. router + routing
        mlp = layer.mlp
        ops.add("router", None, "mk_router(" + _pp("const float", 0) + ", " + _pp("const bfloat16_t", 1) + ", "
                + _pp("float", 2) + ", n, k, p[3], gsg, nsg, lane);")
        prog.raw(ops.ids["router"], 128, D, [P(mlp.gate.weight), P(self.h2), P(self.rlog), L])
        ops.add("routing", None, "if (vtg == 0 && sgi < p[6]) mk_routing(" + _pp("const float", 0) + " + sgi * 128, "
                + _pp("const float", 1) + ", " + _pp("uint", 2) + " + sgi * 8, " + _pp("float", 3)
                + " + sgi * 8, as_type<float>(p[4]), as_type<float>(p[5]), lane);")
        prog.raw(ops.ids["routing"], 0, 0, [P(self.rlog), P(mlp.gate.e_score_correction_bias), P(self.idx), P(self.wts),
                                            f2u(Lm._ROUTER_SCORE_EPS), f2u(mlp.gate.routed_scaling_factor), L])
        assert 8 * L <= 32, "mk_moe_plan_sg: one slot per lane"
        ops.add("plan", None, "if (tg == 0 && sgi == 0) { mk_moe_plan_sg(" + _pp("const uint", 0) + ", p[2], " + _pp("uint", 1) + ", lane); "
                "simdgroup_barrier(mem_flags::mem_device); "
                "if (lane == 0) ((device uint*)(ptrs[p[3]]))[p[4]] += ((device uint*)(ptrs[p[1]]))[0]; }")
        prog.raw(ops.ids["plan"], 0, 0, [P(self.idx), P(self.plan), 8 * L, P(self.nu_stats), vi])
        # 10. experts
        ex = mlp.experts
        gu, dn = ex.gate_up_proj, ex.down_proj
        mx8 = gu.mode == "mxfp8"
        gsu = gu.global_scale if not mx8 else self.dummy
        gsd = dn.global_scale if not mx8 else self.dummy
        ops.add("moe_up", None, f"mk_moe_up<{min(self.nxmax, 4)}>(p[8] != 0, " + MUP_ARGS + ";")
        prog.raw(ops.ids["moe_up"], 2304, D, [P(gu.weight), P(gu.scales), P(gsu), P(self.plan), P(self.h2), P(self.act),
                                              f2u(ex.act_fn.gate_softcap), f2u(ex.act_fn.up_softcap), int(mx8), L])
        dargs = ", ".join([_pp("const uint8_t", 0), _pp("const uint8_t", 1), _pp("const float", 2), _pp("const uint", 3),
                           _pp("const bfloat16_t", 4), _pp("float", 5)]) + ", n, k, gsg, nsg, lane)"
        ops.add("moe_down_a", None, f"mk_moe_down_a<{min(self.nxmax, 4)}>(p[6] != 0, {dargs};")
        prog.raw(ops.ids["moe_down_a"], D, 1152, [P(dn.weight), P(dn.scales), P(gsd), P(self.plan), P(self.act), P(self.ys),
                                                  int(mx8), L])
        ops.add("moe_down_b", None, "mk_moe_down_b(" + ", ".join(
            [_pp("const float", 0), _pp("const float", 1), _pp("const float", 2), _pp("const bfloat16_t", 3),
             _pp("const bfloat16_t", 4), _pp("bfloat16_t", 5) + " + p[6]", _pp("bfloat16_t", 7) + " + p[8]"])
            + ", n, p[9], tg * TPG + tid, G * TPG);")
        prog.raw(ops.ids["moe_down_b"], D, 0, [P(self.ys), P(self.wts), P(self.res), P(cv[3]), P(p.wpm), P(self.hid),
                                               (vi + 1) * LD2, P(self.mov), vi * LD2, L])

    def commit(self, prog, L):
        """Conv states at the accepted prefix (st[3] = accepted drafts), then position += accepted + 1."""
        ents, col = [], 0
        for vi in range(len(self.visits)):
            p = self.lm.layers[self.visits[vi][0]]._ink
            cv = self.conv[vi]
            for st, inp, ld, off, dim in ((cv[0], self.projv, LDP, vi * L * LDP + p.offs["k_proj"][0], 1024),
                                          (cv[1], self.projv, LDP, vi * L * LDP + p.offs["v_proj"][0], 1024),
                                          (cv[2], self.oprojv, D, vi * L * D, D),
                                          (cv[3], self.mov, D, vi * L * D, D)):
                ents.append([self.P(st), self.P(inp), ld, off, dim, col])
                col += dim
        tab = mx.array(np.array(ents, np.uint32).reshape(-1))
        if not hasattr(self, "_tabs"):
            self._tabs = []
        self._tabs.append(tab)
        op = self.ops.add("commit", None, "mk_commit(ptrs, " + _pp("const uint", 0) + ", p[1], p[2], " + _pp("int", 3)
                          + ", tg * TPG + tid, G * TPG);")
        prog.raw(op, 0, 0, [self.P(tab), len(ents), col, self.P(self.stw)])
        op = self.ops.add("advance", None, "if (tg == 0 && tid == 0) { device int* s = " + _pp("int", 0)
                          + "; s[0] += s[3] + 1; }")
        prog.raw(op, 0, 0, [self.P(self.stw)])

    def accept(self, prog, L):
        op = self.ops.add("accept", None, "if (tg == 0 && tid == 0) mk_accept(" + _pp("uint", 0) + ", " + _pp("const uint", 1)
                          + ", " + _pp("int", 2) + ", " + _pp("uint", 3) + ", p[4], " + _pp("uint", 5) + ");")
        prog.raw(op, 0, 0, [self.P(self.blk), self.P(self.preds), self.P(self.stw), self.P(self.outtok), L, self.P(self.hist)])

    def build(self, name, L, rounds_loop=True):
        """A program of rounds: forward over L rows, accept, commit; looped on the GPU. Its own kernel."""
        self.ops, self.nxmax = Ops(), L
        prog = Program()
        self.forward(prog, L)
        self.accept(prog, L)
        self.commit(prog, L)
        loop_pc = prog.raw(15, 0, 0, [1, 0, 1 + self.P(self.stw), 2, 1 << 30])
        self.progs[name] = (prog, loop_pc, self.ops.ext(f"ink_mk_{name}_{L}_{len(self.ops.ids)}"))
        self.op_ids = getattr(self, "op_ids", {})
        self.op_ids[name] = self.ops.ids
        return prog

    def launch(self, name, rounds, max_tokens=1 << 30):
        """Up to `rounds` rounds; stops early once st[2] (tokens emitted) >= max_tokens."""
        prog, loop_pc, ext = self.progs[name]
        self.ext = ext
        if getattr(self, "_table_n", -1) != len(self.P.arrays):
            self.table = self.P.table()
            self._table_n = len(self.P.arrays)
        arr = np.array(prog.array()).reshape(-1, 32)
        arr[loop_pc, 4] = rounds
        arr[loop_pc, 8] = max_tokens
        if rounds == 0:
            arr[0, 0] = 0   # compile only: the program ends at its first instruction
        out = megakernel(mx.array(arr.reshape(-1)), self.table, G, TPG, ext=ext, tgmem=TGMEM)
        mx.eval(out)
        assert out[1].item() == 0, "megakernel aborted (grid barrier timeout)"


class MKDecoder(MKModel):
    """Greedy decode, one token per round (L = 1), N rounds per launch."""

    def __init__(self, model, cache, max_new=256, debug=False):
        super().__init__(model, cache, max_new)
        self.build("decode", 1)

    def run(self, token, n):
        """Decode n tokens starting from `token` (the next input); returns the n generated ids."""
        assert n <= self.max_new
        st = np.array(self.stw, copy=False)   # in place: the pointer table holds these buffers
        st[0], st[1], st[2], st[3], st[4] = self.offset, token, 0, 0, 0
        np.array(self.blk, copy=False)[0] = token
        self.launch("decode", n)
        self.offset += n
        return np.array(self.outtok)[:n].tolist()
