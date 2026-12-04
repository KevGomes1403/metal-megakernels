"""The smallest mkc program: two ops of your own, compiled into one persistent Metal kernel.

    PYTHONPATH=. uv run python examples/hello_op.py
"""
import mlx.core as mx

from mkc.core import Graph, OpDef

# A body is Metal run by every thread of the grid. gsg / nsg: this simdgroup and the simdgroup count, over the whole grid.
SCALE = OpDef("scale", bufs=[("x", "f32", "r"), ("y", "f32", "w")], scalars=[("n", "u"), ("a", "f")], body="""
    for (uint i = gsg * 32 + lane; i < n; i += nsg * 32) y[i] = a * x[i];""")

ADD = OpDef("add", bufs=[("x", "f32", "r"), ("y", "f32", "r"), ("z", "f32", "w")], scalars=[("n", "u")], body="""
    for (uint i = gsg * 32 + lane; i < n; i += nsg * 32) z[i] = x[i] + y[i];""")

n = 1 << 16
g = Graph("hello")
x = g.external("x", mx.arange(n, dtype=mx.float32))   # an existing MLX array
y = g.tensor("y", n, "f32")                           # an activation: the compiler places it in the arena
z = g.tensor("z", n, "f32", kind="state")             # state: its own buffer, readable from the host
g.emit(SCALE, x=x, y=y, n=n, a=2.0)
g.emit(ADD, x=x, y=y, z=z, n=n)                       # reads y: the compiler derives a barrier before this

prog = g.compile()
prog.run()
print(prog.listing())
assert mx.array_equal(z.array, 3 * x.array).item()
print("ok: z == 3 x")
