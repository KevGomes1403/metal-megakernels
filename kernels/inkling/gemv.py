"""bf16 GEMV for a few tokens with a row-grouped input: y[m, n] = W[n] . x[g(n), m].

Inkling's attention projections are one concatenated weight (q | r | gate | sink | k
(| k_wp) | v (| v_wp)). When the q, k and v groups take different inputs (message-gate
passes, global layers), stock runs three GEMVs; this runs one launch, each row picking
its input from the group bounds b1, b2. Accumulates in fp32, rounds to bf16, as MLX gemv.
"""

import mlx.core as mx

_SRC = """
    constexpr int VPT = 8;                  // bf16 per lane per load (16 bytes)
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    float acc[RPS][M];
    for (int r = 0; r < RPS; r++) for (int m = 0; m < M; m++) acc[r][m] = 0.0f;
    const device bfloat16_t* xr[RPS];
    for (int r = 0; r < RPS; r++) {
        const int n = min(row0 + r, N - 1);
        const int g = G == 1 ? 0 : (n < B1 ? 0 : (n < B2 ? 1 : 2));
        xr[r] = x + size_t(g) * M * K;
    }
    for (int k0 = lane * VPT; k0 < K; k0 += 32 * VPT) {
        for (int r = 0; r < RPS; r++) {
            const int n = min(row0 + r, N - 1);
            const vec<bfloat16_t, VPT> wv = *(const device vec<bfloat16_t, VPT>*)(w + size_t(n) * K + k0);
            for (int m = 0; m < M; m++) {
                const vec<bfloat16_t, VPT> xv = *(const device vec<bfloat16_t, VPT>*)(xr[r] + m * K + k0);
                float a = 0.0f;
                for (int i = 0; i < VPT; i++) a += float(wv[i]) * float(xv[i]);
                acc[r][m] += a;
            }
        }
    }
    for (int r = 0; r < RPS; r++)
        for (int m = 0; m < M; m++) {
            const float v = simd_sum(acc[r][m]);
            if (lane == 0 && row0 + r < N) y[size_t(m) * N + row0 + r] = bfloat16_t(v);
        }
"""

NSG, RPS = 4, 4
_k = None


def gemv_grouped(x, w, b1=None, b2=None):
    """x (G, M, K) bf16 with G in {1, 3}; w (N, K) bf16. Rows [0, b1) use x[0], [b1, b2)
    x[1], [b2, N) x[2]. Returns (M, N) bf16."""
    global _k
    if _k is None:
        _k = mx.fast.metal_kernel(name="ink_gemv_grouped", input_names=["x", "w"], output_names=["y"], source=_SRC)
    G, M, K = x.shape
    N = w.shape[0]
    rows = NSG * RPS
    return _k(inputs=[x, w],
              template=[("G", G), ("M", M), ("K", K), ("N", N), ("B1", b1 or N), ("B2", b2 or N),
                        ("NSG", NSG), ("RPS", RPS)],
              grid=((N + rows - 1) // rows * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1),
              output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
