"""Peak math throughput reachable from mx.fast.metal_kernel on this GPU.

Decides where a weight-streaming MoE kernel stops being able to keep up with DRAM
using plain ALU math and needs matrix units:
  scalar   independent fp32 / fp16 FMA chains per thread
  sgmat    simdgroup_matrix 8x8 multiply_accumulate (half in, float acc)
  mpp      MetalPerformancePrimitives matmul2d 16x32x16 per simdgroup (the M5
           "NAX" path MLX's *_nax kernels use)

    uv run python -m bench.alu_peak
"""

import time

import mlx.core as mx

ITERS = 4096
TG = 256
NTG = 1024


def run(kernel, flops_per_thread, name, inp=None, **kw):
    inp = mx.array([1.0], dtype=mx.float32) if inp is None else inp

    def go():
        return kernel(inputs=[inp], grid=(TG * NTG, 1, 1), threadgroup=(TG, 1, 1),
                      output_shapes=[(TG * NTG,)], output_dtypes=[mx.float32], **kw)[0]
    for _ in range(3):
        mx.eval(go())
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        mx.eval(go())
        ts.append(time.perf_counter() - t0)
    t = min(ts)
    tf = flops_per_thread * TG * NTG / t / 1e12
    print(f"{name:>28}: {tf:6.2f} TFLOPS  ({t*1e3:.2f} ms)")
    return tf


SCALAR = """
    uint gid = thread_position_in_grid.x;
    int n = int(prm[0]);  // runtime trip count: with a constant one, fast-math folds the loop
    T c = T(prm[1]) + T(gid & 7) * T(1e-3);
    T a0 = T(0.1) + T(gid & 15) * T(1e-3), a1 = a0 + T(.01), a2 = a0 + T(.02), a3 = a0 + T(.03);
    T a4 = a0 + T(.04), a5 = a0 + T(.05), a6 = a0 + T(.06), a7 = a0 + T(.07);
    for (int i = 0; i < n; i++) {
        a0 = fma(a0, a0, c); a1 = fma(a1, a1, c); a2 = fma(a2, a2, c); a3 = fma(a3, a3, c);
        a4 = fma(a4, a4, c); a5 = fma(a5, a5, c); a6 = fma(a6, a6, c); a7 = fma(a7, a7, c);
    }
    out[gid] = float(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
"""

SGMAT = """
    simdgroup_half8x8 A = make_filled_simdgroup_matrix<half, 8, 8>(half(inp[0]));
    simdgroup_half8x8 B = make_filled_simdgroup_matrix<half, 8, 8>(half(0.5));
    simdgroup_float8x8 C0(0), C1(0), C2(0), C3(0), C4(0), C5(0), C6(0), C7(0);
    for (int i = 0; i < ITERS / 8; i++) {
        simdgroup_multiply_accumulate(C0, A, B, C0);
        simdgroup_multiply_accumulate(C1, A, B, C1);
        simdgroup_multiply_accumulate(C2, A, B, C2);
        simdgroup_multiply_accumulate(C3, A, B, C3);
        simdgroup_multiply_accumulate(C4, A, B, C4);
        simdgroup_multiply_accumulate(C5, A, B, C5);
        simdgroup_multiply_accumulate(C6, A, B, C6);
        simdgroup_multiply_accumulate(C7, A, B, C7);
    }
    threadgroup float tmp[64 * 8];
    simdgroup_store(C0, tmp + 64 * (thread_position_in_threadgroup.x / 32), 8);
    out[thread_position_in_grid.x] = tmp[thread_position_in_threadgroup.x % 64] + float(C1.thread_elements()[0])
        + float(C2.thread_elements()[0]) + float(C3.thread_elements()[0])
        + float(C4.thread_elements()[0]) + float(C5.thread_elements()[0]) + float(C6.thread_elements()[0]) + float(C7.thread_elements()[0]);
"""

MPP_HEADER = """
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""

MPP = """
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto c0 = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    for (short i = 0; i < ca.get_capacity(); i++) ca[i] = half(inp[0]);
    for (short i = 0; i < cb.get_capacity(); i++) cb[i] = half(0.5);
    for (short i = 0; i < c0.get_capacity(); i++) { c0[i] = 0; c1[i] = 0; c2[i] = 0; c3[i] = 0; }
    for (int i = 0; i < ITERS / 32; i++) { op.run(ca, cb, c0); op.run(ca, cb, c1); op.run(ca, cb, c2); op.run(ca, cb, c3); }
    out[thread_position_in_grid.x] = c0[0] + c1[0] + c2[0] + c3[0];
"""


def main():
    for T, name in ((mx.float32, "scalar fp32 fma"), (mx.float16, "scalar fp16 fma")):
        k = mx.fast.metal_kernel(name="peak_scalar", input_names=["prm"], output_names=["out"], source=SCALAR)
        run(k, 2 * 8 * 4 * ITERS, name, inp=mx.array([4.0 * ITERS, -0.5]), template=[("T", T)])
    k = mx.fast.metal_kernel(name="peak_sgmat", input_names=["inp"], output_names=["out"], source=SGMAT,
                             header="#include <metal_simdgroup_matrix>\n")
    # per simdgroup: 8 mma of 8x8x8 per iter -> 4*2*512 flops / 32 threads
    run(k, (ITERS // 8) * 8 * 2 * 512 / 32, "simdgroup_matrix 8x8 f16->f32", template=[("ITERS", ITERS)])
    try:
        k = mx.fast.metal_kernel(name="peak_mpp", input_names=["inp"], output_names=["out"], source=MPP, header=MPP_HEADER)
        run(k, (ITERS // 32) * 4 * 2 * 16 * 32 * 16 / 32, "mpp matmul2d 16x32x16 f16", template=[("ITERS", ITERS)])
    except Exception as e:
        print("mpp failed:", str(e)[:2000])


if __name__ == "__main__":
    main()
