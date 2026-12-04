"""mkc core: typed op definitions, a program graph, passes (memory plan, barrier derivation), codegen, runtime.

A program is a list of instructions run by one persistent Metal kernel (an interpreter; see the
"How it works" section of README.md). Every instruction names its buffers and scalar arguments by
the op's signature; the compiler lays the words out, derives the grid barriers from read/write
footprints, plans activation memory in one arena, and launches the kernel with the safety words.

    g = Graph()
    x = g.tensor("x", (1024,), "bf16")                # activation: planned into the arena
    g.emit(OP_X, x=x, w=w, y=y, n=1024)                # typed arguments by name
    prog = g.compile()                                 # passes + codegen
    prog.run(iters=1)
"""

import hashlib
import os
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

DT = {  # name -> (metal type, bytes, mlx dtype)
    "bf16": ("bfloat16_t", 2, mx.bfloat16), "f32": ("float", 4, mx.float32), "u32": ("uint", 4, mx.uint32),
    "i32": ("int", 4, mx.int32), "u8": ("uint8_t", 1, mx.uint8), "i8": ("int8_t", 1, mx.int8),
    "f16": ("half", 2, mx.float16),
}
IW = 32            # instruction words: [op, 0, 0, flags, w0..w27]
NOBAR = 1
OP_LOOP = 15
FIRST_OP = 16
BAR_LIMIT = int(os.environ.get("MKC_BAR_LIMIT", 1 << 20))   # spins before the grid aborts (~1 s)


# ------------------------------------------------------------------ ops
@dataclass
class OpDef:
    """A device operation. `body` is Metal statements run by every threadgroup; it sees the buffers
    (`const device T* name` for modes 'r', `device T*` otherwise) and scalars by name, plus the work
    distribution: G, tg, tid, lane, sgi, gsg / nsg (global simdgroup / count), hgsg / hnsg (the same
    over the first half of each threadgroup's simdgroups: guard with `sgi < TPG / 64`), tgmem
    (threadgroup scratch). It must not `return`, and must synchronize its own threadgroups' threads.
    `device` holds helper functions. Instances of one OpDef share one `case`."""
    name: str
    bufs: list           # [(name, dtype, 'r' | 'w' | 'rw')]
    scalars: list = field(default_factory=list)   # [(name, 'u' | 'i' | 'f')]
    body: str = ""
    device: str = ""
    doc: str = ""

    def __post_init__(self):
        assert len(self.bufs) + len(self.scalars) <= IW - 4, self.name
        self.id = None   # assigned per program


@dataclass
class Tensor:
    name: str
    shape: tuple
    dtype: str
    kind: str            # 'act' (arena, may alias), 'state' (persistent, own buffer), 'weight', 'io'
    array: object = None
    id: int = 0

    @property
    def numel(self):
        return int(np.prod(self.shape))

    @property
    def esize(self):
        return DT[self.dtype][1]

    def view(self, off=0, n=None):
        """Region of `n` elements from element `off` (contiguous)."""
        return Region(self, off, self.numel - off if n is None else n)


@dataclass
class Region:
    t: Tensor
    off: int
    n: int


def _region(v):
    return v if isinstance(v, Region) else Region(v, 0, v.numel)


@dataclass
class Inst:
    op: OpDef | None
    bufs: dict           # name -> Region
    scalars: dict
    kind: str = "op"     # 'op' | 'loop'
    loop: tuple = None   # (iters, target pc, stop tensor, word, limit)
    barrier_after: bool = True
    note: str = ""


# ------------------------------------------------------------------ graph
class Graph:
    def __init__(self, name="prog", G=10, TPG=1024, tgmem=31744, barriers="derive", reuse=True, knockout=(), dup=(), schedule="none", fp16=False):
        # fp16: the model's 16-bit format is float16, not bfloat16 (stock MLX keeps weights AND activations in the checkpoint's format).
        # Ops are written once against "bf16": tensors declared bf16 are stored as f16 and codegen specializes the whole kernel.
        self.fp16 = fp16
        self.schedule = schedule   # "levels": reorder independent instructions by dependency depth (passes.schedule_levels)
        self.name, self.G, self.TPG, self.tgmem = name, G, TPG, tgmem
        self.knockout = tuple(knockout)   # op-name prefixes whose bodies are emptied (profiling: knock out one op class at a time)
        self.dup = tuple(dup)   # profiling: emit instructions of these (idempotent!) op classes twice; the marginal time is the op's true cost
        assert G * TPG <= 10 * 1024, "keep <= 1024 threads per GPU core: larger grids may not be co-resident"
        self.barriers, self.reuse = barriers, reuse   # 'derive' | 'all' (conservative oracle) | 'none' (timing only: wrong results)
        self.tensors, self.insts = [], []
        self.tickets, self.n_tickets = None, 0   # work-ticket counters of dynamically distributed ops (one word per instruction)

    def tensor(self, name, shape, dtype, kind="act", array=None, init=None):
        shape = tuple(shape) if not isinstance(shape, int) else (shape,)
        if self.fp16 and dtype == "bf16":
            assert array is None or array.dtype == mx.float16, (name, array.dtype, "a bf16 array in an fp16 graph")
            dtype = "f16"
        if kind != "act" and array is None:
            array = mx.zeros(shape, DT[dtype][2]) if init is None else init
        t = Tensor(name, shape, dtype, kind, array, len(self.tensors))
        if array is not None:
            assert tuple(array.shape) == shape or array.size == t.numel, (name, array.shape, shape)
        self.tensors.append(t)
        return t

    def external(self, name, array, kind="weight"):
        """Register an existing MLX array (a weight or state buffer) as a tensor. dtype inferred."""
        dt = {v[2]: k for k, v in DT.items()}[array.dtype] if array.dtype in {v[2] for v in DT.values()} else None
        assert dt, (name, array.dtype)
        return self.tensor(name, array.shape, dt, kind, array)

    def ticket(self):
        """A fresh ticket counter (u32, zeroed before every launch). Ops number tickets from the interpreter's loop counter `loop_i`."""
        if self.tickets is None:
            self.tickets = self.tensor("tickets", (8192,), "u32", "state")
        assert self.n_tickets < 8192
        self.n_tickets += 1
        return self.tickets.view(self.n_tickets - 1, 1)

    def emit(self, op, note="", **kw):
        bufs, scalars = {}, {}
        names = {b[0] for b in op.bufs}
        if "ctr" in names and "ctr" not in kw:   # compiler-supplied ticket counter
            kw["ctr"] = self.ticket()
        for k, v in kw.items():
            if k in names:
                bufs[k] = _region(v)
            else:
                assert k in {s[0] for s in op.scalars}, f"{op.name}: unknown argument {k}"
                scalars[k] = v
        assert set(bufs) == names, f"{op.name}: missing buffers {names - set(bufs)}"
        assert set(scalars) == {s[0] for s in op.scalars}, f"{op.name}: missing scalars {set(s[0] for s in op.scalars) - set(scalars)}"
        for b in op.bufs:
            want = "f16" if self.fp16 and b[1] == "bf16" else b[1]
            assert DT[bufs[b[0]].t.dtype][0] == DT[want][0], f"{op.name}.{b[0]}: {bufs[b[0]].t.name} is {bufs[b[0]].t.dtype}, op wants {want}"
        self.insts.append(Inst(op, bufs, scalars, note=note))
        if any(op.name.startswith(d) for d in self.dup):
            self.insts.append(Inst(op, bufs, scalars, note=note + " (dup)"))
        return len(self.insts) - 1

    def loop(self, iters, stop=None):
        """End of the program body: repeat from instruction 0 `iters` times (a GPU-side loop). stop =
        (state tensor int32, word index, limit): also exit once state[word] >= limit."""
        self.insts.append(Inst(None, {}, {}, kind="loop", loop=(iters, 0, stop)))
        return len(self.insts) - 1

    def compile(self):
        from .passes import compile_graph
        return compile_graph(self)
