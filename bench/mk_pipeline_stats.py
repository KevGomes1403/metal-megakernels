"""Emit standalone .metal files for megakernel variants and report the compiler's per-pipeline decisions
(bench/pipeline_stats.swift): max threads per threadgroup (register pressure), threadgroup memory.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_pipeline_stats [--spec]
"""

import argparse
import subprocess

import mlx.core as mx
from mlx_lm import load

from kernels.megakernel import mk as K
from kernels.megakernel import model as M
from kernels.inkling import prefill as F

from . import mk_moe_micro as B
from .inkling_prefill_profile import MODEL, ROOT

OUT = ROOT / "traces" / "metal"

PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"


def mk_source(ext, nins, tgmem=M.TGMEM, tpg=M.TPG):
    """The megakernel as MLX would build it (kernels/megakernel/mk.megakernel), as a plain kernel named k."""
    body = K.SOURCE.replace("EXT_CASES", ext[2])
    consts = (f"constant constexpr int TPG = {tpg};\nconstant constexpr uint NINS = {nins};\n"
              f"constant constexpr uint BAR_EXTRA = 0;\nconstant constexpr int TGMEM = {tgmem};\n")
    sig = ("[[kernel]] void k(const device uint32_t* prog [[buffer(0)]], const device uint64_t* ptrs [[buffer(1)]],\n"
           "    device uint32_t* sync [[buffer(2)]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
           "    uint3 threadgroups_per_grid [[threadgroups_per_grid]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
           "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {\n")
    return PRELUDE + _mlx_utils() + K.HEADER + ext[1] + consts + sig + body + "\n}\n"


def standalone_up_source():
    sig = ("[[kernel]] void k(const device uint8_t* w [[buffer(0)]], const device uint8_t* sc [[buffer(1)]],\n"
           "    const device float* gs [[buffer(2)]], const device uint* plan [[buffer(3)]], const device bfloat16_t* x [[buffer(4)]],\n"
           "    device bfloat16_t* act [[buffer(5)]], uint3 tgp [[threadgroup_position_in_grid]], uint3 tpg [[threadgroups_per_grid]],\n"
           "    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
           "    const uint gsg = tgp.x * 16 + sgi, nsg = tpg.x * 16;\n"
           "    mk_moe_up<4>(false, w, sc, gs, plan, x, act, 2304u, 2304u, 30.0f, 30.0f, gsg, nsg, lane);\n}\n")
    return PRELUDE + _mlx_utils() + K.HEADER + F.HEADER + M.DEQ8 + M.CUSTOM.replace("TPGV", str(M.TPG)) + sig


def _mlx_utils():
    # bfloat16_t: MLX's kernels use the Metal bfloat type under this name
    return "typedef bfloat bfloat16_t;\n"


def report(files):
    out = subprocess.run(["swift", str(ROOT / "bench" / "pipeline_stats.swift")] + [str(f) for f in files],
                         capture_output=True, text=True)
    print(out.stdout + out.stderr[-3000:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="store_true", help="also the full spec / decode programs (loads a prompt)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mx.set_wired_limit(24 << 30)
    model, _ = load(str(MODEL))
    files = []
    for L, skip, tag in ((4, ("down",), "mk_up_L4"), (1, ("down",), "mk_up_L1"), (4, (), "mk_updown_L4")):
        prog, loop, ext, P, nbytes, nus, ops = B.build(model, L, 0.5, 2, cpu_plan=True, skip=skip, max_layers=2)
        f = OUT / f"{tag}.metal"
        f.write_text(mk_source(ext, len(prog.ins) + 1))
        files.append(f)
    f = OUT / "standalone_up_L4.metal"
    f.write_text(standalone_up_source())
    files.append(f)
    report(files)


if __name__ == "__main__":
    main()
