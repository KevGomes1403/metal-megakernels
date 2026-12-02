"""How fast can the MoE kernels' weight-access pattern stream from DRAM, with no math?

Same grid, offsets and per-lane access pattern as kernels.moe.midfill gate_up/down:
each simdgroup streams 2 x 16 weight rows (plus scales/biases) of one active expert,
16 bytes per lane per row per 128-k step. All loaded words are XOR-folded into one
output per lane so the compiler keeps every load. Variants change the bytes in
flight per lane (STEPS of 128 k loaded per iteration) to separate the access
pattern from latency hiding.

    uv run python -m bench.stream_probe
"""

import statistics
import time

import mlx.core as mx
from mlx_lm import load

import kernels.moe.midfill as K

from .model_bytes import MODEL, account
from .moe_kernel_bench import BW, load_fixture

SRC = """
    constexpr int KW = K / 8, KG = K / 64, KS = K / 128;
    const uint lane = thread_index_in_simdgroup;
    const uint e = threadgroup_position_in_grid.y;
    const uint2 rr = *(const device uint2*)(offs + 2 * e);
    if (rr.x == rr.y) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fq = (qid & 2) | (lane & 1);
    const uint n0 = (threadgroup_position_in_grid.x * WN + simdgroup_index_in_threadgroup) * COLS;
    const size_t ra = size_t(e) * N + n0 + fm, rb_ = ra + RB_OFF;
    const device uint4* Wa0 = (const device uint4*)(wa + ra * KW);
    const device uint4* Wa1 = Wa0 + 8 * KW / 4;
    const device uint4* Wb0 = (const device uint4*)(wb + rb_ * KW);
    const device uint4* Wb1 = Wb0 + 8 * KW / 4;
    const device ushort* Sa = (const device ushort*)sa + ra * KG + (fq >> 1);
    const device ushort* Sb = (const device ushort*)sb + rb_ * KG + (fq >> 1);
    uint4 acc = 0;
    uint sacc = 0;
    for (int ks = 0; ks < KS; ks += STEPS) {
        uint4 v[4 * STEPS];
        ushort sv[4 * STEPS];
        #pragma unroll
        for (int j = 0; j < STEPS; j++) {
            const int o = (ks + j) * 4 + fq, go = (ks + j) * 2;
            v[4 * j] = Wa0[o]; v[4 * j + 1] = Wa1[o]; v[4 * j + 2] = Wb0[o]; v[4 * j + 3] = Wb1[o];
            sv[4 * j] = Sa[go]; sv[4 * j + 1] = Sa[8 * KG + go]; sv[4 * j + 2] = Sb[go]; sv[4 * j + 3] = Sb[8 * KG + go];
        }
        #pragma unroll
        for (int j = 0; j < 4 * STEPS; j++) { acc ^= v[j]; sacc ^= sv[j]; }
    }
    out[(threadgroup_position_in_grid.y * threadgroups_per_grid.x + threadgroup_position_in_grid.x) * 32 * WN
        + simdgroup_index_in_threadgroup * 32 + lane] = acc.x ^ acc.y ^ acc.z ^ acc.w ^ sacc;
"""


def main():
    model, _ = load(str(MODEL))
    sws = [L.mlp.switch_mlp for L in model.model.layers]
    e_bytes = account()["categories"]["experts"]["bytes"] / len(sws) / 128
    kern = mx.fast.metal_kernel(name="stream_probe", input_names=["offs", "wa", "sa", "wb", "sb"],
                                output_names=["out"], source=SRC)
    for S in (16, 64, 256):
        fx = load_fixture(8192, S)
        uniq = sum(len(set(f[1].reshape(-1).tolist())) for f in fx)
        floor = uniq * e_bytes / BW
        offs = []
        for x, inds, sc, _ in fx:
            flat = inds.reshape(-1).astype(mx.uint32)
            se = flat[mx.argsort(flat)]
            offs.append(K._kernel("offsets", 0)(inputs=[se], template=[("NE", 128)], grid=(128, 1, 1),
                                                threadgroup=(128, 1, 1), output_shapes=[(256,)], output_dtypes=[mx.uint32])[0])
        mx.eval(offs)
        for kind in ("gate_up", "down"):
            for wn in (1, 2, 4, 8):
                for steps in (1, 2, 4):
                    gu = kind == "gate_up"
                    Kd, N, cols = (2048, 768, 16) if gu else (768, 2048, 32)
                    if (Kd // 128) % steps:
                        continue
                    ntg = N // (cols * wn)

                    def one(sw, o, prev):
                        a_, b_ = (sw.gate_proj, sw.up_proj) if gu else (sw.down_proj, sw.down_proj)
                        o = o if prev is None else mx.depends(o, prev)
                        return kern(inputs=[o, a_.weight, a_.scales, b_.weight, b_.scales],
                                    template=[("K", Kd), ("N", N), ("COLS", cols), ("RB_OFF", 0 if gu else 16),
                                              ("WN", wn), ("STEPS", steps)],
                                    grid=(32 * wn * ntg, 128, 1), threadgroup=(32 * wn, 1, 1),
                                    output_shapes=[(128 * ntg * 32 * wn,)], output_dtypes=[mx.uint32])[0]

                    def run():
                        prev = None
                        for sw, o in zip(sws, offs):
                            prev = one(sw, o, prev)
                        mx.eval(prev)

                    run(); run()
                    ts = []
                    for _ in range(5):
                        t0 = time.perf_counter(); run(); ts.append(time.perf_counter() - t0)
                    t = statistics.median(ts)
                    fl = floor * (2 / 3 if gu else 1 / 3)
                    print(f"S={S:3d} {kind:>7} WN={wn} STEPS={steps}: {t*1e3:6.1f} ms  {t/fl:.2f}x floor ({fl*1e3:.1f})", flush=True)


if __name__ == "__main__":
    main()
