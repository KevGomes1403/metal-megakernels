"""Safety check: a megakernel whose barriers can never complete must abort within ~1 s.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_abort_check
"""

import time

import mlx.core as mx

from kernels.megakernel.mk import Program, Ptrs, megakernel

from .gpu_health import check


def main():
    P = Ptrs()
    x = mx.ones((4096,), mx.float32)
    W = mx.ones((64 * 4096,), mx.float32)
    y = mx.zeros((64,), mx.float32)
    prog = Program()
    for _ in range(200):
        prog.add("gemv_f32", 64, 4096, [P(W), P(x), P(y)])
    table = P.table()
    for unreachable in (False, True):
        t = time.perf_counter()
        s = megakernel(prog.array(), table, 10, 512, _test_unreachable=unreachable)
        mx.eval(s)
        print(f"unreachable={unreachable}: {time.perf_counter() - t:.2f} s, aborted={s[1].item() != 0}", flush=True)
    check()


if __name__ == "__main__":
    main()
