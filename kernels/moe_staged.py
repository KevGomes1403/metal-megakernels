"""B-stationary MoE kernels for the compute-bound end of midfill (S >= 64).

NEGATIVE RESULT, kept for reference: correct, but 5-10% slower than
kernels.moe_midfill on real routing and ~30% slower compute-bound (7.8-8.4 vs
10.9-11.7 TFLOPS on a padding-free probe). Barriers, threadgroup round trips and
lower occupancy cost more than the shared dequant saves.

Same three-launch structure, fragment layout, x/act pre-permutation and epilogues
as kernels.moe_midfill (v1), but the weight tile is shared through threadgroup
memory instead of being private to one simdgroup:

  threadgroup = NSG(=4) simdgroups owning one (expert, 32 B-rows) slice
              (gate_up: 16 gate + 16 up rows; down: 32 output cols)
  per 128-wide K step:
    * 128 threads each load one uint4 (32 nibbles of one B row) + its scale/bias,
      one step ahead in registers;
    * dequantize once and store in per-lane fragment-slot order into a
      double-buffered threadgroup tile (8 KB/buffer), one barrier per step;
    * each simdgroup runs the MMAs of its own 16-row chunks (chunk sg + c*NSG,
      c < MC), reading its B slots with two 16-byte threadgroup loads.

So the weights are read once per pass of NSG*MC*16 rows and dequantized once per
threadgroup, and padding is per 16-row chunk. A simdgroup with no rows in a chunk
skips that chunk's MMAs (a uniform branch around the whole chunk).
"""

import mlx.core as mx

from . import moe_midfill as V1

TOPK = 8


def _lane_of(fm_expr, fq_expr):
    # inverse of fm = (b4<<2)|(b2<<1)|b1, fq = (b3<<1)|b0 for lane = b4..b0
    return (f"((({fm_expr}) >> 2) << 4) | (((({fq_expr}) >> 1) & 1) << 3) | (((({fm_expr}) >> 1) & 1) << 2) "
            f"| ((({fm_expr}) & 1) << 1) | (({fq_expr}) & 1)")


def _source(kind, mc, nsg=4, opk=16):
    gu = kind == "gate_up"
    K, N, cols = (2048, 768, 16) if gu else (768, 2048, 32)
    asrc = "x" if gu else "act"
    L = []
    L.append(f"""
    constexpr int K = {K}, N = {N}, KW = K / 8, KG = K / 64, KS = K / 128;
    constexpr uint PASS = {nsg * mc * 16};
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint e = threadgroup_position_in_grid.y;
    const uint2 rr = *(const device uint2*)(offs + 2 * e);
    const uint r0 = rr.x, r1 = rr.y;
    if (r0 == r1) return;
    const uint rp = threadgroup_position_in_grid.x % RP;
    const uint n0 = (threadgroup_position_in_grid.x / RP) * {cols};
    if (r0 + rp * PASS >= r1) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fq = (qid & 2) | (lane & 1);

    // loader role: B row lr (0..31), k quarter lq of each 128-k step
    const short lr = tid >> 2, lq = tid & 3;
    const ushort dl = {_lane_of("lr & 7", "lq")};                // lane that consumes these values
    const ushort ds = (lr >> 4) * 8 + ((lr >> 3) & 1) * 4;       // its first slot
""")
    if gu:
        L.append("""
    const size_t wrow = size_t(e) * N + n0 + (lr & 15);
    const device uint4* W = (const device uint4*)((lr < 16 ? wg : wu) + wrow * KW);
    const device bfloat16_t* Sp = (lr < 16 ? sg_ : su_) + wrow * KG + (lq >> 1);
    const device bfloat16_t* Bp = (lr < 16 ? bg_ : bu_) + wrow * KG + (lq >> 1);
""")
    else:
        L.append("""
    const size_t wrow = size_t(e) * N + n0 + lr;
    const device uint4* W = (const device uint4*)(wd + wrow * KW);
    const device bfloat16_t* Sp = sd + wrow * KG + (lq >> 1);
    const device bfloat16_t* Bp = bd + wrow * KG + (lq >> 1);
""")
    L.append(f"""
    // tile[buf][word i][hf][lane][16 slots] (half)
    threadgroup half tile[2 * 4 * 2 * 32 * 16];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, {opk}, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();

    for (uint rb = r0 + rp * PASS; rb < r1; rb += RP * PASS) {{
""")
    for c in range(mc):
        L.append(f"""
        auto acc{c} = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
        for (short i = 0; i < 16; i++) acc{c}[i] = 0.0f;
        const uint cb{c} = rb + (sg + {c * nsg}) * 16;            // first row of this simdgroup's chunk
        const bool act{c} = cb{c} < r1;
        const uint p{c}0 = cb{c} + fm, p{c}1 = p{c}0 + 8;
        const bool ok{c}0 = p{c}0 < r1, ok{c}1 = p{c}1 < r1;""")
        if gu:
            L.append(f"""
        const uint ao{c}0 = (ok{c}0 ? order[p{c}0] / TOPK : 0) * K + fq * 32;
        const uint ao{c}1 = (ok{c}1 ? order[p{c}1] / TOPK : 0) * K + fq * 32;""")
        else:
            L.append(f"""
        const uint ao{c}0 = (ok{c}0 ? p{c}0 : 0) * K + fq * 32;
        const uint ao{c}1 = (ok{c}1 ? p{c}1 : 0) * K + fq * 32;""")
    L.append("""
        uint4 wn = W[lq];
        float sn = Sp[0], bn = Bp[0];
        for (int ks = 0; ks < KS; ks++) {
            const uint4 w = wn;
            const half2 hs = half2(half(sn)), hb = half2(half(bn));
            if (ks + 1 < KS) { wn = W[(ks + 1) * 4 + lq]; sn = Sp[(ks + 1) * 2]; bn = Bp[(ks + 1) * 2]; }
            threadgroup half* tb = tile + (ks & 1) * (4 * 2 * 32 * 16);
            #pragma unroll
            for (short i = 0; i < 4; i++) {
                #pragma unroll
                for (short hf = 0; hf < 2; hf++) {
                    const uint sh = 8 * hf;
                    half2 lo = as_type<half2>(((w[i] >> sh) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    half2 hi = as_type<half2>(((w[i] >> (sh + 4)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    lo = fma(lo, hs, hb); hi = fma(hi, hs, hb);
                    *(threadgroup half4*)(tb + ((i * 2 + hf) * 32 + dl) * 16 + ds) = half4(lo[0], lo[1], hi[0], hi[1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup half* tr = tb + lane * 16;
""")
    for c in range(mc):
        L.append(f"""
            if (act{c}) {{
                #pragma unroll
                for (short i = 0; i < 4; i++) {{
                    const vec<bfloat, 8> X0 = ok{c}0 ? *(const device vec<bfloat, 8>*)({asrc} + ao{c}0 + ks * 128 + i * 8) : vec<bfloat, 8>(0);
                    const vec<bfloat, 8> X1 = ok{c}1 ? *(const device vec<bfloat, 8>*)({asrc} + ao{c}1 + ks * 128 + i * 8) : vec<bfloat, 8>(0);""")
        if opk == 16:
            L.append(f"""
                    #pragma unroll
                    for (short hf = 0; hf < 2; hf++) {{
                        const vec<half, 8> b0 = *(const threadgroup vec<half, 8>*)(tr + (i * 2 + hf) * 32 * 16);
                        const vec<half, 8> b1 = *(const threadgroup vec<half, 8>*)(tr + (i * 2 + hf) * 32 * 16 + 8);
                        for (short j = 0; j < 8; j++) {{ cb[j] = b0[j]; cb[8 + j] = b1[j]; }}
                        x_slots_p(ca, 0, X0, hf); x_slots_p(ca, 4, X1, hf);
                        op.run(ca, cb, acc{c});
                    }}
                }}
            }}""")
        else:
            L.append(f"""
                    #pragma unroll
                    for (short hf = 0; hf < 2; hf++) {{
                        const vec<half, 8> b0 = *(const threadgroup vec<half, 8>*)(tr + (i * 2 + hf) * 32 * 16);
                        const vec<half, 8> b1 = *(const threadgroup vec<half, 8>*)(tr + (i * 2 + hf) * 32 * 16 + 8);
                        for (short j = 0; j < 8; j++) {{ cb[16 * hf + j] = b0[j]; cb[16 * hf + 8 + j] = b1[j]; }}
                    }}
                    x_slots_p(ca, 0, X0, 0); x_slots_p(ca, 4, X1, 0); x_slots_p(ca, 8, X0, 1); x_slots_p(ca, 12, X1, 1);
                    op.run(ca, cb, acc{c});
                }}
            }}""")
    L.append("""
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // tile reuse by the next pass
""")
    # epilogues (same as v1 with xperm=1)
    for c in range(mc):
        if gu:
            L.append(f"""
        {{
            float a0[4], a1[4], snd[4], rcv[4];
            for (short j = 0; j < 4; j++) {{
                float g = acc{c}[j], u = acc{c}[8 + j];
                a0[j] = g / (1.0f + metal::exp(-g)) * u;
                g = acc{c}[4 + j]; u = acc{c}[12 + j];
                a1[j] = g / (1.0f + metal::exp(-g)) * u;
            }}
            const bool hi = fq & 1;
            for (short j = 0; j < 4; j++) {{ snd[j] = hi ? a0[j] : a1[j]; rcv[j] = simd_shuffle_xor(snd[j], 1); }}
            vec<bfloat, 8> v;
            for (short j = 0; j < 4; j++) {{
                v[2 * j] = bfloat(hi ? rcv[j] : a0[j]);
                v[2 * j + 1] = bfloat(hi ? a1[j] : rcv[j]);
            }}
            const bool okr = hi ? ok{c}1 : ok{c}0;
            const uint pr = hi ? p{c}1 : p{c}0;
            if (okr) *(device vec<bfloat, 8>*)(act_out + size_t(pr) * N + n0 + (fq >> 1) * 8) = v;
        }}""")
        else:
            for h in range(2):
                L.append(f"""
        if (ok{c}{h}) {{
            const uint slot = order[p{c}{h}];
            const float s = float(scores[slot]);
            vec<bfloat, 4> v0, v1;
            for (short j = 0; j < 4; j++) {{ v0[j] = bfloat(acc{c}[{h * 4} + j] * s); v1[j] = bfloat(acc{c}[{8 + h * 4} + j] * s); }}
            device bfloat* yr = (device bfloat*)ybuf + size_t(slot) * N + n0 + fq * 4;
            *(device vec<bfloat, 4>*)(yr) = v0;
            *(device vec<bfloat, 4>*)(yr + 16) = v1;
        }}""")
    L.append("""
    }
""")
    return "".join(L)


_k = {}


def _kernel(kind, mc, nsg=4, opk=16):
    key = (kind, mc, nsg, opk)
    if key not in _k:
        tag = f"mc{mc}_n{nsg}_k{opk}"
        if kind == "gate_up":
            _k[key] = mx.fast.metal_kernel(
                name=f"moes_gate_up_{tag}", input_names=["x", "order", "offs", "wg", "sg_", "bg_", "wu", "su_", "bu_"],
                output_names=["act_out"], source=_source(kind, mc, nsg, opk), header=V1.HEADER)
        else:
            _k[key] = mx.fast.metal_kernel(
                name=f"moes_down_{tag}", input_names=["act", "order", "offs", "scores", "wd", "sd", "bd"],
                output_names=["ybuf"], source=_source(kind, mc, nsg, opk), header=V1.HEADER)
    return _k[key]


def moe(sw, x, inds, scores, *, mc=2, mc_dn=None, rp=1, rp_dn=None, opk=16, nsg=4):
    """Routed-expert part of one Qwen3 MoE layer. x [S, 2048] bf16, inds [S, 8]."""
    assert nsg == 4, "loader maps 128 threads onto 32 rows x 4 k-quarters"
    S = x.shape[0]
    mc_dn, rp_dn = mc_dn or mc, rp_dn or rp
    flat = inds.reshape(-1).astype(mx.uint32)
    order = mx.argsort(flat).astype(mx.uint32)
    sorted_e = flat[order]
    B = flat.size
    g, u, d = sw.gate_proj, sw.up_proj, sw.down_proj
    E = g.weight.shape[0]
    (offs,) = V1._kernel("offsets", 0)(
        inputs=[sorted_e], template=[("NE", E)], grid=(E, 1, 1), threadgroup=(E, 1, 1),
        output_shapes=[(2 * E,)], output_dtypes=[mx.uint32])
    xp = x.reshape(S, -1, 2, 4).swapaxes(-1, -2).reshape(S, -1)
    tg = 32 * nsg
    (act,) = _kernel("gate_up", mc, nsg, opk)(
        inputs=[xp, order, offs, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases],
        template=[("TOPK", TOPK), ("RP", rp)],
        grid=(tg * (768 // 16) * rp, E, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(B, 768)], output_dtypes=[mx.bfloat16])
    (ybuf,) = _kernel("down", mc_dn, nsg, opk)(
        inputs=[act, order, offs, scores.reshape(-1), d.weight, d.scales, d.biases],
        template=[("TOPK", TOPK), ("RP", rp_dn)],
        grid=(tg * (2048 // 32) * rp_dn, E, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(B, 2048)], output_dtypes=[mx.bfloat16])
    (out,) = V1._kernel("combine", 0)(
        inputs=[ybuf], template=[("TOPK", TOPK), ("InT", mx.bfloat16)],
        grid=(S * 2048 // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(S, 2048)], output_dtypes=[mx.bfloat16])
    return out
