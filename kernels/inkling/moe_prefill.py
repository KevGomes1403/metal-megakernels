"""Inkling NVFP4 MoE gate_up for prefill: MLX's gather_qmm_rhs NAX kernel with the row
gather and the SwiGLU fused.

Stock: xs = x[order // 8] (a 75 MB copy at L=2048), gather_qmm_rhs (gate_up, 75 MB out),
then the softcapped SwiGLU (reads 75 MB, writes 38 MB). Here the A-tile loader reads
token rows through `order`, and the epilogue applies SwiGLU to the interleaved gate/up
column pairs (a lane holds 4 adjacent columns), writing act (M, N/2) directly.

The body is fp_gather_qmm_rhs_nax (MLX v0.32.5, fp_quantized_nax.h) with BM = BN = BK = 64,
WM = WN = 2, transpose, group 16, 4 bits, global scale (as MLX dispatches for this shape).
"""

import mlx.core as mx

from ..mlx_headers import inline

_HEADER = None

_SRC = """
    constexpr int group_size = 16, bits = 4;
    constexpr bool has_global_scale = true, transpose = true;
    constexpr int BK = 64;
    using Wtype = bfloat;
    using T = bfloat16_t;
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const uint simd_lane_id = thread_index_in_simdgroup;

    constexpr int pack_factor = get_pack_factor<8, bits>();
    constexpr int bytes_per_pack = get_bytes_per_pack();
    constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
    using loader_w_t = QuantizedBlockLoader<Wtype, BN, BK, BK_padded, transpose, WM * WN * SIMD_SIZE,
                                            group_size, bits, has_global_scale>;
    threadgroup Wtype Ws[BN * BK_padded];

    const int K_w = K * bytes_per_pack / pack_factor;
    const int K_g = K / group_size;
    const int K_it = K / BK;
    const size_t stride_w = size_t(N) * K_w;
    const size_t stride_s = size_t(N) * K_g;
    int y_row;
    int group;
    short tgp_bm;
    if (!schedule_row_tile<BM>(offsets, E, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
        return;
    }
    const int y_col = tid.x * BN;

    auto wl = (const device uint8_t*)w + size_t(y_col) * K_w;
    const device uint8_t* sc = scales + size_t(y_col) * K_g;

    constexpr short SM = BM / WM, SN = BN / WN, SK = 32;
    constexpr short TM = SM / 16, TN = SN / 16, TK = SK / 16;
    const short tm = SM * (simd_group_id / WN);
    const short tn = SN * (simd_group_id % WN);
    const short sgp_sm = short(clamp(int(tgp_bm) - tm, 0, int(SM)));
    const bool sg_active = sgp_sm > 0;

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    // gathered A rows: this lane's fragment rows are sm and sm + 8 of each 16-row frag
    const short2 sc2 = NAXTile<float, TM, TN>::NAXFrag_t::get_coord();
    const short sm = sc2.y, sn = sc2.x;
    const device T* rA[TM][2];
    for (short i = 0; i < TM; i++)
        for (short h = 0; h < 2; h++) {
            const int rr = min(int(tm + i * 16 + sm + 8 * h), int(tgp_bm) - 1);
            rA[i][h] = x + size_t(order[y_row + max(rr, 0)] / TOPK) * K + sn;
        }

    thread loader_w_t loader_w(wl + group * stride_w, sc + group * stride_s, K, Ws, simd_group_id,
                               simd_lane_id, gs + group);

    for (int k = 0; k < K_it; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
            if (sg_active) {
                NAXTile<T, TM, TK> Atile;
                NAXTile<Wtype, TN, TK> Btile;
                volatile int compiler_barrier;
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < TM; i++) {
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        thread auto& fr = Atile.frag_at(i, j);
                        const int kc = k * BK + kk1 + j * 16;
                        const vec<T, 4> a0 = *(const device vec<T, 4>*)(rA[i][0] + kc);
                        const vec<T, 4> a1 = *(const device vec<T, 4>*)(rA[i][1] + kc);
                        fr[0] = a0[0]; fr[1] = a0[1]; fr[2] = a0[2]; fr[3] = a0[3];
                        fr[4] = a1[0]; fr[5] = a1[1]; fr[6] = a1[2]; fr[7] = a1[3];
                    }
                }
                Btile.template load<Wtype, BK_padded, 1>(Ws + tn * BK_padded + kk1);
                tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
                (void)compiler_barrier;
            }
        }
        loader_w.next();
    }

    // epilogue: (gate, up) = columns (2c, 2c + 1) -> act column c
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < TM; i++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < TN; j++) {
            thread auto& fr = Dtile.frag_at(i, j);
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; h++) {
                const int r = tm + i * 16 + sm + 8 * h;
                if (r >= tgp_bm) continue;
                STEEL_PRAGMA_UNROLL
                for (short e = 0; e < 4; e += 2) {
                    const float g = float(T(fr[4 * h + e])), u = float(T(fr[4 * h + e + 1]));
                    const float gc = metal::precise::tanh(g / GCAP) * GCAP, uc = metal::precise::tanh(u / UCAP) * UCAP;
                    const float sgm = 1.0f / (1.0f + metal::precise::exp(-g));
                    const int c = (y_col + tn + j * 16 + sn + e) / 2;
                    act[size_t(y_row + r) * (N / 2) + c] = T(gc * sgm * uc);
                }
            }
        }
    }
"""

_kernels = {}


def _kernel(gate_cap, up_cap):
    global _HEADER
    key = (gate_cap, up_cap)
    if key not in _kernels:
        if _HEADER is None:
            _HEADER = "#define ALIGN_M true\n#define ALIGN_N true\n#define ALIGN_K true\n" + inline(
                "mlx/backend/metal/kernels/steel/gemm/gemm.h", "mlx/backend/metal/kernels/quantized_utils.h",
                "mlx/backend/metal/kernels/steel/gemm/nax.h", "mlx/backend/metal/kernels/fp_quantized_nax.h",
                fc_macros={"align_M": "ALIGN_M", "align_N": "ALIGN_N", "align_K": "ALIGN_K"})
        src = _SRC.replace("GCAP", f"{float(gate_cap)!r}f").replace("UCAP", f"{float(up_cap)!r}f")
        _kernels[key] = mx.fast.metal_kernel(
            name="ink_moe_gate_up_swiglu", input_names=["x", "order", "w", "scales", "gs", "offsets"],
            output_names=["act"], source=src, header=_HEADER)
    return _kernels[key]


def expert_offsets(sidx, E):
    """Start row of each expert in the sorted (row, expert) list: (E,) int32."""
    counts = mx.zeros((E,), mx.int32).at[sidx].add(1)
    return (mx.cumsum(counts) - counts).astype(mx.int32)


TILE = (64, 64, 2, 2)   # BM, BN, WM, WN


def gate_up_swiglu(x, order, sidx, gate_up, gate_cap, up_cap, topk=8):
    """x (L, K) bf16 tokens; order (M,) uint32 sort permutation of the flat (token, k)
    list; sidx (M,) sorted expert ids. Returns act (M, N/2) bf16 in sorted order."""
    E, N, Kw = gate_up.weight.shape
    K = Kw * 8
    M = order.size
    BM, BN, WM, WN = TILE
    assert N % BN == 0 and K % 64 == 0 and gate_up.mode == "nvfp4"
    offsets = expert_offsets(sidx, E)
    tiles_y = min(M, (M + BM - 1) // BM + E - 1)
    return _kernel(gate_cap, up_cap)(
        inputs=[x, order, gate_up.weight, gate_up.scales, gate_up.global_scale, offsets],
        template=[("M", M), ("N", N), ("K", K), ("E", E), ("TOPK", topk), ("BM", BM), ("BN", BN), ("WM", WM),
                  ("WN", WN)],
        grid=(N // BN * WM * WN * 32, tiles_y, 1), threadgroup=(WM * WN * 32, 1, 1),
        output_shapes=[(M, N // 2)], output_dtypes=[mx.bfloat16])[0]
