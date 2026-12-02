"""Inkling NVFP4 MoE for a few tokens (decode, DSpark verify): two kernels per layer.

  moe_up    gate_up GEMV for each (token, expert) + softcapped SwiGLU in registers.
            Checkpoint rows alternate gate / up, so a simdgroup's rows 2j, 2j+1 give
            act[j]. Out: act (L*8, 1152) bf16.
  moe_down  down GEMV for all 8 experts of a token + routing-weighted combine + post-MLP
            short conv + residual, per output channel. Out: the layer output and the
            combined MoE output (for the conv state).

Stock MLX runs gather_qmv (the generic path: K = 2304 is not a multiple of 512),
the SwiGLU, the combine, and the conv/residual as separate kernels.

NVFP4 (MLX): value = fp4_e2m1(q) * e4m3(scale per 16) * global_scale[e] / (448 * 6);
nibble j of a uint32 holds value j. Rounding as the reference: each GEMV output to
bf16, SwiGLU in fp32 to bf16, combine in fp32 to bf16.
"""

import mlx.core as mx

HEADER = """
constant float FP4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e4m3(uint8_t b) {
    const uint e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? float(m) * 0.001953125f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (b & 128) ? -v : v;
}
// dot of 16 fp4 values (q) with x[0..15]. A nibble's bits placed in fp16 (sign << 12 | magnitude << 9)
// give value / 2^14, two nibbles per integer op; a per-lane FP4[] constant-table lookup serializes
// (MoE decode GEMVs 108 -> 118 GB/s in the megakernel bench).
inline float dot16(uint2 q, thread const float* x) {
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
"""

# K = input dim, N = output rows of one expert. 16 values per lane per step.
_UP = """
    constexpr int VPT = 16, STEP = 32 * VPT;
    // slots on grid x (dispatched fastest), in expert-sorted order: slots that share an
    // expert stream the same rows at the same time, so duplicates hit in cache
    const uint tk = order[threadgroup_position_in_grid.x];   // token * 8 + k
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint t = tk / 8;
    const uint e = idx[tk];
    const int row0 = (threadgroup_position_in_grid.y * NSG + sg) * RPS;
    const device uint8_t* W = (const device uint8_t*)w + (size_t(e) * N + row0) * (K / 2);
    const device uint8_t* Sc = sc + (size_t(e) * N + row0) * (K / 16);
    float acc[RPS];
    for (int r = 0; r < RPS; r++) acc[r] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += STEP) {
        const int kk = k0 + lane * VPT;
        if (kk < K) {
            float xv[VPT];
            for (int i = 0; i < VPT; i++) xv[i] = float(x[t * K + kk + i]);
            for (int r = 0; r < RPS; r++) {
                const uint2 q = *(const device uint2*)(W + r * (K / 2) + kk / 2);
                acc[r] += e4m3(Sc[r * (K / 16) + kk / 16]) * dot16(q, xv);
            }
        }
    }
    const float inv = gs[e] / 2688.0f;
    for (int r = 0; r < RPS; r += 2) {
        const float g = float(bfloat16_t(simd_sum(acc[r]) * inv));
        const float u = float(bfloat16_t(simd_sum(acc[r + 1]) * inv));
        if (lane == 0) {
            // precise: custom kernels build with fast math, MLX's elementwise ops do not
            const float gc = metal::precise::tanh(g / GCAP) * GCAP, uc = metal::precise::tanh(u / UCAP) * UCAP;
            const float sgm = 1.0f / (1.0f + metal::precise::exp(-g));
            act[size_t(tk) * (N / 2) + (row0 + r) / 2] = bfloat16_t(gc * sgm * uc);
        }
    }
"""

_DOWN = """
    constexpr int VPT = 16, STEP = 32 * VPT;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    float hist[RPS][3];                          // mo at t-3, t-2, t-1 for each row
    for (int r = 0; r < RPS; r++)
        for (int i = 0; i < 3; i++) hist[r][i] = float(st[i * N + row0 + r]);
    for (int t = 0; t < LT; t++) {
        float mo[RPS];
        for (int r = 0; r < RPS; r++) mo[r] = 0.0f;
        for (int k = 0; k < 8; k++) {
            const uint e = idx[t * 8 + k];
            const device uint8_t* W = (const device uint8_t*)w + (size_t(e) * N + row0) * (K / 2);
            const device uint8_t* Sc = sc + (size_t(e) * N + row0) * (K / 16);
            const device bfloat16_t* a = act + size_t(t * 8 + k) * K;
            float acc[RPS];
            for (int r = 0; r < RPS; r++) acc[r] = 0.0f;
            for (int k0 = 0; k0 < K; k0 += STEP) {
                const int kk = k0 + lane * VPT;
                if (kk < K) {
                    float xv[VPT];
                    for (int i = 0; i < VPT; i++) xv[i] = float(a[kk + i]);
                    for (int r = 0; r < RPS; r++) {
                        const uint2 q = *(const device uint2*)(W + r * (K / 2) + kk / 2);
                        acc[r] += e4m3(Sc[r * (K / 16) + kk / 16]) * dot16(q, xv);
                    }
                }
            }
            const float inv = gs[e] / 2688.0f, wk = wts[t * 8 + k];
            for (int r = 0; r < RPS; r++) mo[r] += float(bfloat16_t(simd_sum(acc[r]) * inv)) * wk;
        }
        for (int r = 0; r < RPS; r++) {
            const int c = row0 + r;
            const float m = float(bfloat16_t(mo[r]));
            float cv = 0.0f;
            for (int i = 0; i < 3; i++) cv += hist[r][i] * float(wc[c * 4 + i]);
            cv += m * float(wc[c * 4 + 3]);
            const float hs = float(bfloat16_t((float(bfloat16_t(cv)) + m) / 2.23606797749979f));
            if (lane == 0) {
                out[size_t(t) * N + c] = bfloat16_t(res[size_t(t) * N + c] + hs);
                mo_out[size_t(t) * N + c] = bfloat16_t(m);
            }
            hist[r][0] = hist[r][1]; hist[r][1] = hist[r][2]; hist[r][2] = m;
        }
    }
    if (lane == 0)                               // next conv state: the last 3 MoE outputs
        for (int r = 0; r < RPS; r++)
            for (int i = 0; i < 3; i++) ns[i * N + row0 + r] = bfloat16_t(hist[r][i]);
"""

NSG, RPS = 2, 4
GROUPED_UP = True   # L > 1: expert-grouped gate_up (moe_up_grouped)
_ku = _kd = None


def _kernels(gate_cap, up_cap):
    global _ku, _kd
    if _ku is None:
        src = _UP.replace("GCAP", f"{float(gate_cap)!r}f").replace("UCAP", f"{float(up_cap)!r}f")
        _ku = mx.fast.metal_kernel(name="ink_moe_up", input_names=["x", "idx", "order", "w", "sc", "gs"],
                                   output_names=["act"], source=src, header=HEADER)
        _kd = mx.fast.metal_kernel(name="ink_moe_down",
                                   input_names=["act", "idx", "wts", "w", "sc", "gs", "res", "st", "wc"],
                                   output_names=["out", "mo_out", "ns"], source=_DOWN, header=HEADER)
    return _ku, _kd


def moe_decode(h2, idx, wts, experts, res, st, wc, gate_cap, up_cap):
    """h2 (L, D) bf16, idx (L, 8) uint32, wts (L, 8) f32, res (L, D) f32 residual,
    st (3, D) bf16 post-MLP conv state, wc (D*4,) conv weights. Returns (layer out
    (L, D) bf16, MoE out (L, D) bf16, next post-MLP conv state (3, D) bf16)."""
    ku, kd = _kernels(gate_cap, up_cap)
    gu, dn = experts.gate_up_proj, experts.down_proj
    L, D = h2.shape
    N1, K1 = gu.weight.shape[1], gu.weight.shape[2] * 8
    N2, K2 = dn.weight.shape[1], dn.weight.shape[2] * 8
    idx = idx.astype(mx.uint32)
    if L > 1 and GROUPED_UP:
        act = moe_up_grouped(h2, idx, gu, gate_cap, up_cap)
    else:
        order = mx.argsort(idx.flatten()).astype(mx.uint32) if L > 1 else mx.arange(8, dtype=mx.uint32)
        act = ku(inputs=[h2, idx, order, gu.weight, gu.scales, gu.global_scale],
                 template=[("K", K1), ("N", N1), ("NSG", NSG), ("RPS", RPS)],
                 grid=(L * 8 * NSG * 32, N1 // (NSG * RPS), 1), threadgroup=(NSG * 32, 1, 1),
                 output_shapes=[(L * 8, N1 // 2)], output_dtypes=[mx.bfloat16])[0]
    out, mo, ns = kd(inputs=[act, idx, wts, dn.weight, dn.scales, dn.global_scale, res, st, wc],
                 template=[("K", K2), ("N", N2), ("NSG", NSG), ("RPS", RPS), ("LT", L)],
                 grid=(N2 // (NSG * RPS) * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1),
                 output_shapes=[(L, N2), (L, N2), (3, N2)], output_dtypes=[mx.bfloat16] * 3)
    return out, mo, ns



# ---- expert-grouped gate_up for a few tokens (DSpark verify) ------------------------------
# At L = 8, real text routes the 64 (token, k) slots to ~24 experts per layer; the per-slot
# _UP reads a shared expert once per slot. Here a threadgroup takes one expert run (the
# sorted slots of one expert) and a row block, dequantizes each weight chunk once, and
# applies it to the run's slots, CB at a time (registers).

# runs[0] = number of runs; then (expert, first sorted slot, end slot) per run
_RUNS = """
    if (thread_position_in_grid.x != 0) return;
    int n = 0;
    for (int p = 0; p < M; p++) {
        const uint e = idx[order[p]];
        if (p == 0 || e != idx[order[p - 1]]) {
            if (n > 0) runs[3 * n] = p;
            runs[1 + 3 * n] = int(e);
            runs[2 + 3 * n] = p;
            n++;
        }
    }
    runs[3 * n] = M;
    runs[0] = n;
"""

_GUP = """
    constexpr int VPT = 16, STEP = 32 * VPT;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    const int nr = runs[0];
    const float inv0 = 1.0f / 2688.0f;
    for (int ru = threadgroup_position_in_grid.y; ru < nr; ru += GY) {
        const uint e = runs[1 + 3 * ru];
        const int p0 = runs[2 + 3 * ru], p1 = runs[3 + 3 * ru];
        const device uint8_t* W = (const device uint8_t*)w + (size_t(e) * N + row0) * (K / 2);
        const device uint8_t* Sc = sc + (size_t(e) * N + row0) * (K / 16);
        const float inv = gs[e] * inv0;
        for (int c0 = p0; c0 < p1; c0 += CB) {
            const int nc = min(p1 - c0, CB);
            float acc[RPS][CB];
            for (int r = 0; r < RPS; r++) for (int c = 0; c < CB; c++) acc[r][c] = 0.0f;
            for (int k0 = 0; k0 < K; k0 += STEP) {
                const int kk = k0 + lane * VPT;
                if (kk >= K) continue;
                float wv[RPS][VPT], sv[RPS];   // fp4 values and group scale: the order of dot16
                for (int r = 0; r < RPS; r++) {
                    const uint2 q = *(const device uint2*)(W + r * (K / 2) + kk / 2);
                    sv[r] = e4m3(Sc[r * (K / 16) + kk / 16]);
                    for (int i = 0; i < 8; i++) { wv[r][i] = FP4[(q.x >> (4 * i)) & 15]; wv[r][8 + i] = FP4[(q.y >> (4 * i)) & 15]; }
                }
                for (int c = 0; c < nc; c++) {
                    const device bfloat16_t* xr = x + size_t(order[c0 + c] / 8) * K + kk;
                    const vec<bfloat16_t, 8> xa = *(const device vec<bfloat16_t, 8>*)xr;
                    const vec<bfloat16_t, 8> xb = *(const device vec<bfloat16_t, 8>*)(xr + 8);
                    for (int r = 0; r < RPS; r++) {
                        float a = 0.0f;
                        for (int i = 0; i < 8; i++) a += float(xa[i]) * wv[r][i];
                        for (int i = 0; i < 8; i++) a += float(xb[i]) * wv[r][8 + i];
                        acc[r][c] += sv[r] * a;
                    }
                }
            }
            for (int c = 0; c < nc; c++)
                for (int r = 0; r < RPS; r += 2) {
                    const float g = float(bfloat16_t(simd_sum(acc[r][c]) * inv));
                    const float u = float(bfloat16_t(simd_sum(acc[r + 1][c]) * inv));
                    if (lane == 0) {
                        const float gc = metal::precise::tanh(g / GCAP) * GCAP, uc = metal::precise::tanh(u / UCAP) * UCAP;
                        const float sgm = 1.0f / (1.0f + metal::precise::exp(-g));
                        act[size_t(order[c0 + c]) * (N / 2) + (row0 + r) / 2] = bfloat16_t(gc * sgm * uc);
                    }
                }
        }
    }
"""

GNSG, GRPS, GY, CB = 2, 4, 32, 4   # swept on real L=8 routing
_kg = {}


def moe_up_grouped(h2, idx, gate_up, gate_cap, up_cap):
    """act (L*8, N/2) bf16 indexed by (token * 8 + k), as _UP, for L > 1."""
    if "up" not in _kg:
        src = _GUP.replace("GCAP", f"{float(gate_cap)!r}f").replace("UCAP", f"{float(up_cap)!r}f")
        _kg["runs"] = mx.fast.metal_kernel(name="ink_moe_runs", input_names=["idx", "order"], output_names=["runs"],
                                           source=_RUNS)
        _kg["up"] = mx.fast.metal_kernel(name="ink_moe_gup", input_names=["x", "order", "runs", "w", "sc", "gs"],
                                         output_names=["act"], source=src, header=HEADER)
    L = h2.shape[0]
    N1, K1 = gate_up.weight.shape[1], gate_up.weight.shape[2] * 8
    flat = idx.flatten().astype(mx.uint32)
    M = flat.size
    order = mx.argsort(flat).astype(mx.uint32)
    runs = _kg["runs"](inputs=[flat, order], template=[("M", M)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                       output_shapes=[(3 * M + 2,)], output_dtypes=[mx.int32])[0]
    return _kg["up"](inputs=[h2, order, runs, gate_up.weight, gate_up.scales, gate_up.global_scale],
                     template=[("K", K1), ("N", N1), ("NSG", GNSG), ("RPS", GRPS), ("GY", GY), ("CB", CB)],
                     grid=(N1 // (GNSG * GRPS) * GNSG * 32, GY, 1), threadgroup=(GNSG * 32, 1, 1),
                     output_shapes=[(M, N1 // 2)], output_dtypes=[mx.bfloat16])[0]


# ---- expert-grouped down (L > 1) + combine/conv/residual per channel ----------------------
_GDOWN = """
    constexpr int VPT = 16, STEP = 32 * VPT;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    const int nr = runs[0];
    for (int ru = threadgroup_position_in_grid.y; ru < nr; ru += GY) {
        const uint e = runs[1 + 3 * ru];
        const int p0 = runs[2 + 3 * ru], p1 = runs[3 + 3 * ru];
        const device uint8_t* W = (const device uint8_t*)w + (size_t(e) * N + row0) * (K / 2);
        const device uint8_t* Sc = sc + (size_t(e) * N + row0) * (K / 16);
        const float inv = gs[e] / 2688.0f;
        for (int c0 = p0; c0 < p1; c0 += CB) {
            const int nc = min(p1 - c0, CB);
            float acc[RPS][CB];
            for (int r = 0; r < RPS; r++) for (int c = 0; c < CB; c++) acc[r][c] = 0.0f;
            for (int k0 = 0; k0 < K; k0 += STEP) {
                const int kk = k0 + lane * VPT;
                if (kk >= K) continue;
                float wv[RPS][VPT], sv[RPS];
                for (int r = 0; r < RPS; r++) {
                    const uint2 q = *(const device uint2*)(W + r * (K / 2) + kk / 2);
                    sv[r] = e4m3(Sc[r * (K / 16) + kk / 16]);
                    for (int i = 0; i < 8; i++) { wv[r][i] = FP4[(q.x >> (4 * i)) & 15]; wv[r][8 + i] = FP4[(q.y >> (4 * i)) & 15]; }
                }
                for (int c = 0; c < nc; c++) {
                    const device bfloat16_t* ar = act + size_t(order[c0 + c]) * K + kk;
                    const vec<bfloat16_t, 8> xa = *(const device vec<bfloat16_t, 8>*)ar;
                    const vec<bfloat16_t, 8> xb = *(const device vec<bfloat16_t, 8>*)(ar + 8);
                    for (int r = 0; r < RPS; r++) {
                        float a = 0.0f;
                        for (int i = 0; i < 8; i++) a += float(xa[i]) * wv[r][i];
                        for (int i = 0; i < 8; i++) a += float(xb[i]) * wv[r][8 + i];
                        acc[r][c] += sv[r] * a;
                    }
                }
            }
            for (int c = 0; c < nc; c++)
                for (int r = 0; r < RPS; r++) {
                    const float y = simd_sum(acc[r][c]);
                    if (lane == 0) ys[size_t(order[c0 + c]) * N + row0 + r] = bfloat16_t(y * inv);
                }
        }
    }
"""

# per channel: mo_t = bf16(sum_k w * ys[t*8+k]); post-MLP conv over t; residual; next state
_COUT = """
    const uint ch = thread_position_in_grid.x;
    if (ch >= N) return;
    float h0 = float(st[ch]), h1 = float(st[N + ch]), h2 = float(st[2 * N + ch]);
    for (int t = 0; t < LT; t++) {
        float acc = 0.0f;
        for (int k = 0; k < 8; k++) acc += float(ys[size_t(t * 8 + k) * N + ch]) * wts[t * 8 + k];
        const float m = float(bfloat16_t(acc));
        float cv = h0 * float(wc[ch * 4]);
        cv += h1 * float(wc[ch * 4 + 1]);
        cv += h2 * float(wc[ch * 4 + 2]);
        cv += m * float(wc[ch * 4 + 3]);
        const float hs = float(bfloat16_t((float(bfloat16_t(cv)) + m) / 2.23606797749979f));
        out[size_t(t) * N + ch] = bfloat16_t(res[size_t(t) * N + ch] + hs);
        mo[size_t(t) * N + ch] = bfloat16_t(m);
        h0 = h1; h1 = h2; h2 = m;
    }
    ns[ch] = bfloat16_t(h0); ns[N + ch] = bfloat16_t(h1); ns[2 * N + ch] = bfloat16_t(h2);
"""


def moe_small(h2, idx, wts, experts, res, st, wc, gate_cap, up_cap):
    """1 < L <= 16, expert-grouped gate_up and down; returns (layer out, next conv state, MoE out)."""
    if "gdown" not in _kg:
        moe_up_grouped(h2[:1], idx[:1], experts.gate_up_proj, gate_cap, up_cap)   # builds runs/up kernels
        _kg["gdown"] = mx.fast.metal_kernel(name="ink_moe_gdown", input_names=["act", "order", "runs", "w", "sc", "gs"],
                                            output_names=["ys"], source=_GDOWN, header=HEADER)
        _kg["cout"] = mx.fast.metal_kernel(name="ink_moe_cout", input_names=["ys", "wts", "res", "st", "wc"],
                                           output_names=["out", "ns", "mo"], source=_COUT)
    gu, dn = experts.gate_up_proj, experts.down_proj
    L = h2.shape[0]
    flat = idx.flatten().astype(mx.uint32)
    M = flat.size
    order = mx.argsort(flat).astype(mx.uint32)
    runs = _kg["runs"](inputs=[flat, order], template=[("M", M)], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                       output_shapes=[(3 * M + 2,)], output_dtypes=[mx.int32])[0]
    N1, K1 = gu.weight.shape[1], gu.weight.shape[2] * 8
    N2, K2 = dn.weight.shape[1], dn.weight.shape[2] * 8
    tm = [("NSG", GNSG), ("RPS", GRPS), ("GY", GY), ("CB", CB)]
    act = _kg["up"](inputs=[h2, order, runs, gu.weight, gu.scales, gu.global_scale],
                    template=[("K", K1), ("N", N1)] + tm,
                    grid=(N1 // (GNSG * GRPS) * GNSG * 32, GY, 1), threadgroup=(GNSG * 32, 1, 1),
                    output_shapes=[(M, N1 // 2)], output_dtypes=[mx.bfloat16])[0]
    ys = _kg["gdown"](inputs=[act, order, runs, dn.weight, dn.scales, dn.global_scale],
                      template=[("K", K2), ("N", N2)] + tm,
                      grid=(N2 // (GNSG * GRPS) * GNSG * 32, GY, 1), threadgroup=(GNSG * 32, 1, 1),
                      output_shapes=[(M, N2)], output_dtypes=[mx.bfloat16])[0]
    return _kg["cout"](inputs=[ys, wts, res, st, wc], template=[("N", N2), ("LT", L)],
                       grid=(N2, 1, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(L, N2), (3, N2), (L, N2)], output_dtypes=[mx.bfloat16] * 3)
