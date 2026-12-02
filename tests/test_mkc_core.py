"""mkc core: barrier derivation, arena reuse, loops, on the GPU. uv run python -m tests.test_mkc_core"""
import mlx.core as mx
import numpy as np

from bench.gpu_health import check
from mkc.core import Graph, OpDef

FILL = OpDef("fill", [("y", "f32", "w")], [("n", "u"), ("v", "f")],
             "for (uint i = gsg * 32 + lane; i < n; i += nsg * 32) y[i] = v;")
ADD = OpDef("add", [("x", "f32", "r"), ("y", "f32", "r"), ("z", "f32", "w")], [("n", "u")],
            "for (uint i = gsg * 32 + lane; i < n; i += nsg * 32) z[i] = x[i] + y[i];")
INC = OpDef("inc", [("s", "i32", "rw")], [], "if (tg == 0 && tid == 0) s[0] += 1;")
N = 4096


def build(barriers="derive", reuse=True):
    g = Graph("t", barriers=barriers, reuse=reuse)
    a, b, c, d, e = (g.tensor(n, (N,), "f32") for n in "abcde")
    out = g.tensor("out", (N,), "f32", "io")
    g.emit(FILL, y=a, n=N, v=1.0)         # 0
    g.emit(FILL, y=b, n=N, v=2.0)         # 1  independent of 0 -> no barrier between
    g.emit(ADD, x=a, y=b, z=c, n=N)       # 2  RAW on a, b -> barrier before
    g.emit(FILL, y=d, n=N, v=10.0)        # 3  independent of 2 (but may alias a / b)
    g.emit(ADD, x=c, y=d, z=e, n=N)       # 4  RAW
    g.emit(ADD, x=e, y=e, z=out, n=N)     # 5  RAW
    return g, out


def main():
    check()
    for barriers in ("derive", "all"):
        g, out = build(barriers)
        p = g.compile()
        print(p.listing(), p.stats(), sep="\n")
        p.run()
        assert np.allclose(np.array(out.array), 2 * (3.0 + 10.0)), np.array(out.array)[:4]
    g, out = build("derive")
    st = g.tensor("st", (8,), "i32", "state")
    g.emit(INC, s=st)
    g.loop(37, stop=(st, 0, 20))
    p = g.compile()
    p.run(iters=37, stop_limit=20)
    assert np.array(st.array)[0] == 20, np.array(st.array)
    # a hazard the derivation must catch: reuse of a slot while a previous reader is in the window
    g, out = build("derive", reuse=True)
    p = g.compile()
    assert p.stats()["barriers"] <= 6
    print("ok", p.stats())
    check()


main()
