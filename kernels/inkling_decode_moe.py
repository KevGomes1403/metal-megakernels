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
// dot of 16 fp4 values (q) with x[0..15]
inline float dot16(uint2 q, thread const float* x) {
    float a = 0.0f;
    for (int i = 0; i < 8; i++) a += x[i] * FP4[(q.x >> (4 * i)) & 15];
    for (int i = 0; i < 8; i++) a += x[8 + i] * FP4[(q.y >> (4 * i)) & 15];
    return a;
}
"""

# K = input dim, N = output rows of one expert. 16 values per lane per step.
_UP = """
    constexpr int VPT = 16, STEP = 32 * VPT;
    const uint tk = threadgroup_position_in_grid.y;         // token * 8 + k
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint t = tk / 8;
    const uint e = idx[tk];
    const int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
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
_ku = _kd = None


def _kernels(gate_cap, up_cap):
    global _ku, _kd
    if _ku is None:
        src = _UP.replace("GCAP", f"{float(gate_cap)!r}f").replace("UCAP", f"{float(up_cap)!r}f")
        _ku = mx.fast.metal_kernel(name="ink_moe_up", input_names=["x", "idx", "w", "sc", "gs"],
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
    act = ku(inputs=[h2, idx, gu.weight, gu.scales, gu.global_scale],
             template=[("K", K1), ("N", N1), ("NSG", NSG), ("RPS", RPS)],
             grid=(N1 // (NSG * RPS) * NSG * 32, L * 8, 1), threadgroup=(NSG * 32, 1, 1),
             output_shapes=[(L * 8, N1 // 2)], output_dtypes=[mx.bfloat16])[0]
    out, mo, ns = kd(inputs=[act, idx, wts, dn.weight, dn.scales, dn.global_scale, res, st, wc],
                 template=[("K", K2), ("N", N2), ("NSG", NSG), ("RPS", RPS), ("LT", L)],
                 grid=(N2 // (NSG * RPS) * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1),
                 output_shapes=[(L, N2), (L, N2), (3, N2)], output_dtypes=[mx.bfloat16] * 3)
    return out, mo, ns
