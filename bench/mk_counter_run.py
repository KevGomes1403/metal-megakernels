"""Workload for GPU counter recording (xctrace Metal System Trace + Metal GPU Counters): phases separated by
idle gaps, each ~1 s of GPU work on the MoE up op of 4-token verify (L = 4, share 0.5), all 44 NVFP4 visits:
  A  megakernel (plan + moe_up ops; mk_moe_up<4>)
  B  same function standalone (20 x 512 grid looping, layers chained)
  C  megakernel, 1-token decode path (mk_moe_up<1>, L = 1) for reference

    xcrun xctrace record --template "Metal System Trace" --instrument "Metal GPU Counters" \
        --output traces/moe_counters.trace --launch -- third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_counter_run
"""

import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.megakernel import mk as K
from kernels.megakernel import model as M
from kernels.inkling import prefill as F

from . import mk_moe_micro as B
from .inkling_prefill_profile import MODEL


def mk_phase(model, L, reps):
    prog, loop, ext, P, nbytes, nus, ops = B.build(model, L, 0.5, 4, cpu_plan=True, skip=("down",))
    table = P.table()
    arr = prog.array()
    out = K.megakernel(arr, table, M.G, M.TPG, ext=ext, tgmem=M.TGMEM)
    mx.eval(out)
    time.sleep(1.0)
    t = time.perf_counter()
    for _ in range(reps):
        out = K.megakernel(arr, table, M.G, M.TPG, ext=ext, tgmem=M.TGMEM)
        mx.eval(out)
    dt = time.perf_counter() - t
    return dt / reps / 4 * 1e3


def sa_phase(model, reps):
    lm = model.model.language_model
    rng = np.random.default_rng(0)
    work = []
    for li in list(range(6)) + [l for _ in range(3) for l in range(6, 18)] + list(range(18, 24)):
        ex = lm.layers[li].mlp.experts
        if ex.gate_up_proj.mode == "mxfp8":
            continue
        work.append((ex.gate_up_proj, B.cpu_moe_plan(B.routing(4, 0.5, rng)), ex.act_fn))
    h2 = (mx.random.normal((M.LMAX, M.D)) * 0.5).astype(mx.bfloat16)
    src = """
    const uint lane = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.x * (TPG / 32) + simdgroup_index_in_threadgroup;
    const uint nsg = threadgroups_per_grid.x * (TPG / 32);
    mk_moe_up<4>(false, (const device uint8_t*)w, (const device uint8_t*)sc, gs, plan, x, act, 2304u, 2304u, gcap[0], ucap[0],
                 gsg, nsg, lane);
"""
    sa = mx.fast.metal_kernel(name="ctr_standalone_up", input_names=["w", "sc", "gs", "plan", "x", "gcap", "ucap"],
                              output_names=["act"], header=K.HEADER + F.HEADER + M.DEQ8 + M.CUSTOM.replace("TPGV", str(M.TPG)),
                              source=src)
    caps = [(mx.array([af.gate_softcap]), mx.array([af.up_softcap])) for _, _, af in work]

    def run():
        x = h2
        for (gu, plan, _), (gc, uc) in zip(work, caps):
            o = sa(inputs=[gu.weight, gu.scales, gu.global_scale, plan, x, gc, uc], template=[("TPG", M.TPG)],
                   grid=(M.G * M.TPG, 1, 1), threadgroup=(M.TPG, 1, 1), output_shapes=[(32, 1152)], output_dtypes=[mx.bfloat16])[0]
            x = x + 0 * o[:M.LMAX, :1].astype(mx.bfloat16)
        mx.eval(x)

    run()
    time.sleep(1.0)
    t = time.perf_counter()
    for _ in range(reps):
        run()
    return (time.perf_counter() - t) / reps * 1e3


def main():
    mx.set_wired_limit(24 << 30)
    model, _ = load(str(MODEL))
    for name, fn in (("A megakernel L=4", lambda: mk_phase(model, 4, 8)),
                     ("B standalone L=4", lambda: sa_phase(model, 32)),
                     ("C megakernel L=1", lambda: mk_phase(model, 1, 24))):
        t0 = time.time()
        ms = fn()
        print(f"{name}: {ms:.2f} ms per 44-layer pass (phase started {t0:.3f}, ended {time.time():.3f})", flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
