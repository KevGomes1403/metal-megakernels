"""GPU frame captures (.gputrace, open in Xcode) of the MoE up op for 4-token verify:
  mk  - inside the megakernel (bench/mk_moe_micro program, only plan + moe_up ops)
  sa  - the same mk_moe_up<4> function as a standalone kernel (buffers bound, 20 x 512 grid looping)
Both on the same layers / routing (L = 4, share 0.5). Every buffer the megakernel reaches through its
address table is also bound as a dummy input, so the capture contains it and Xcode can replay.

    MTL_CAPTURE_ENABLED=1 third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_capture [--layers 3]
"""

import argparse
import os

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.megakernel import mk as K
from kernels.megakernel import model as M
from kernels.inkling import prefill as F

from . import mk_moe_micro as B
from .inkling_prefill_profile import MODEL, ROOT

OUT = ROOT / "traces"


def mk_kernel(ext, n_extra):
    names = [f"b{i}" for i in range(n_extra)]
    src = K.SOURCE.replace("EXT_CASES", ext[2]) + "".join(f"    (void){n};\n" for n in names)
    return mx.fast.metal_kernel(name="cap_" + ext[0], input_names=["prog", "ptrs"] + names, output_names=["sync"],
                                source=src, header=K.HEADER + ext[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=3)
    a = ap.parse_args()
    assert os.environ.get("MTL_CAPTURE_ENABLED") == "1", "run with MTL_CAPTURE_ENABLED=1"
    OUT.mkdir(exist_ok=True)
    mx.set_wired_limit(24 << 30)
    model, _ = load(str(MODEL))
    lm = model.model.language_model
    keep = [li for li in range(24) if lm.layers[li].mlp.experts.gate_up_proj.mode != "mxfp8"][: a.layers]
    # ---- megakernel: plan + moe_up per layer (down not compiled), 2 iterations
    sub = [lm.layers[i] for i in keep]
    prog, loop, ext, P, nbytes, nus, ops = B.build(model, 4, 0.5, 2, cpu_plan=True, skip=("down",), max_layers=a.layers)
    print("megakernel buffers bound for capture:", len(P.arrays), flush=True)
    table = P.table()
    k = mk_kernel(ext, len(P.arrays))
    arr = prog.array()
    mx.eval(arr, P.arrays)

    def run_mk():
        return k(inputs=[arr, table] + P.arrays, template=[("TPG", M.TPG), ("NINS", arr.size // K.IW), ("BAR_EXTRA", 0),
                                                         ("TGMEM", M.TGMEM)],
                 grid=(M.G * M.TPG, 1, 1), threadgroup=(M.TPG, 1, 1), output_shapes=[(16,)], output_dtypes=[mx.uint32],
                 init_value=0)[0]

    out = run_mk()
    mx.eval(out)
    assert out[1].item() == 0
    path = OUT / "moe_up_megakernel.gputrace"
    mx.metal.start_capture(str(path))
    out = run_mk()
    mx.eval(out)
    mx.metal.stop_capture()
    print("wrote", path, "(unique experts per layer:", nus, ")", flush=True)
    # ---- standalone: same function, same routing / plans
    rng = np.random.default_rng(0)
    work = []
    for layer in sub:
        ex = layer.mlp.experts
        idx = B.routing(4, 0.5, rng)
        work.append((ex.gate_up_proj, B.cpu_moe_plan(idx), ex.act_fn))
    h2 = (mx.random.normal((M.LMAX, M.D)) * 0.5).astype(mx.bfloat16)
    src = """
    const uint lane = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.x * (TPG / 32) + simdgroup_index_in_threadgroup;
    const uint nsg = threadgroups_per_grid.x * (TPG / 32);
    mk_moe_up<4>(false, (const device uint8_t*)w, (const device uint8_t*)sc, gs, plan, x, act, 2304u, 2304u, gcap[0], ucap[0],
                 gsg, nsg, lane);
"""
    sa = mx.fast.metal_kernel(name="cap_standalone_up", input_names=["w", "sc", "gs", "plan", "x", "gcap", "ucap"],
                              output_names=["act"], header=K.HEADER + F.HEADER + M.DEQ8 + M.CUSTOM.replace("TPGV", str(M.TPG)),
                              source=src)

    def run_sa():
        outs, x = [], h2
        for gu, plan, af in work:
            o = sa(inputs=[gu.weight, gu.scales, gu.global_scale, plan, x, mx.array([af.gate_softcap]), mx.array([af.up_softcap])],
                   template=[("TPG", M.TPG)], grid=(M.G * M.TPG, 1, 1), threadgroup=(M.TPG, 1, 1),
                   output_shapes=[(32, 1152)], output_dtypes=[mx.bfloat16])[0]
            outs.append(o)
            x = x + 0 * o[:M.LMAX, :1].astype(mx.bfloat16)   # chain layers (a real forward is sequential)
        return outs

    mx.eval(run_sa())
    path = OUT / "moe_up_standalone.gputrace"
    mx.metal.start_capture(str(path))
    mx.eval(run_sa())
    mx.metal.stop_capture()
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
