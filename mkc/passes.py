"""mkc passes: memory plan, barrier derivation, encode, codegen, and the compiled-program runtime."""

import hashlib

import mlx.core as mx
import numpy as np

from .core import BAR_LIMIT, DT, FIRST_OP, IW, NOBAR, OP_LOOP, Graph, Inst

ALIGN = 256

DEVICE_SEP = "\n//--\n"   # an OpDef.device string may hold several chunks; identical chunks across ops are emitted once
HEADER = """
#include <metal_simdgroup_matrix>
#define PTR(T, i) ((device T*)(ptrs[i]))
constant uint BAR_LIMIT = %d;   // spins before the whole grid aborts
inline float bf_lo(uint w) { return as_type<float>(w << 16); }
inline float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }
inline float rbf(float v) { return float(bfloat16_t(v)); }

// Grid barrier: a monotonic atomic counter. Returns false if the grid must abort (a peer timed out).
inline bool grid_sync(device atomic_uint* bar, uint target, uint tid, device atomic_uint* abort_flag,
                      threadgroup uint* tg_ok) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(bar, 1u, memory_order_relaxed);
        uint n = 0, ok = 1;
        while (atomic_load_explicit(bar, memory_order_relaxed) < target) {
            if ((++n & 255u) == 0 && atomic_load_explicit(abort_flag, memory_order_relaxed) != 0) { ok = 0; break; }
            if (n >= BAR_LIMIT) { atomic_store_explicit(abort_flag, 1u, memory_order_relaxed); ok = 0; break; }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        tg_ok[0] = ok;
    }
    threadgroup_barrier(mem_flags::mem_device);
    return tg_ok[0] != 0;
}
""" % BAR_LIMIT

SOURCE = """
    const uint G = threadgroups_per_grid.x, tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint nsg = G * (TPG / 32), gsg = tg * (TPG / 32) + sgi;
    const uint hnsg = G * (TPG / 64), hgsg = tg * (TPG / 64) + sgi;
    device atomic_uint* bar = (device atomic_uint*)(sync);
    device atomic_uint* abort_flag = (device atomic_uint*)(sync + 1);
    threadgroup uint tg_ok[1];
    threadgroup char tgmem[TGMEM] __attribute__((aligned(16)));
    uint epoch = 0, loop_i = 0;
    for (uint pc = 0; pc < NINS; pc++) {
        const device uint* in = prog + pc * 32;
        const uint op = in[0], flags = in[3];
        const device uint* p = in + 4;
        if (op == 0) break;
        switch (op) {
        case 15: {   // loop: p[0] iterations, p[1] target pc, optional stop: p[2] = 1 + table index of an int array, p[3] word, p[4] limit
            bool more = ++loop_i < p[0];
            if (more && p[2] != 0) more = ((const device int*)(ptrs[p[2] - 1]))[p[3]] < int(p[4]);
            if (more) pc = p[1] - 1; else loop_i = 0;
        } break;
CASES
        default: break;
        }
        if (!(flags & 1u) && !grid_sync(bar, (++epoch) * G, tid, abort_flag, tg_ok)) return;
    }
"""


# the 16-bit helpers every op builds on, and their float16 forms (see Graph.fp16)
FP16_HELPERS = (("return as_type<float>(w << 16);", "return float(as_type<half2>(w).x);"),
                ("return as_type<float>(w & 0xffff0000u);", "return float(as_type<half2>(w).y);"))


def to_fp16(src):
    """Specialize kernel text written against bfloat16 for float16: the type name (so rbf rounds to half) and the two packed-word unpackers."""
    for a, b in FP16_HELPERS:
        src = src.replace(a, b)
    assert "<< 16);" not in src or "bf_lo" not in src, "an op unpacks bfloat16 words by hand: use bf_lo / bf_hi"
    return src.replace("bfloat16_t", "half")


# ------------------------------------------------------------------ passes
def plan_memory(g):
    """Assign arena offsets to 'act' tensors. A tensor first *read* before it is written (loop-carried)
    is persistent: it gets its own slot for the whole program. Others share space after their last use."""
    first, last, first_is_read = {}, {}, {}
    for i, ins in enumerate(g.insts):
        for nm, r in ins.bufs.items():
            mode = next(b[2] for b in ins.op.bufs if b[0] == nm)
            t = r.t
            if t.kind != "act":
                continue
            if t.id not in first:
                first[t.id] = i
                first_is_read[t.id] = mode == "r"
            last[t.id] = i
    n = len(g.insts)
    placed = []   # (off, size, first, last)
    offs = {}
    gap = 2
    for t in sorted((t for t in g.tensors if t.id in first), key=lambda t: first[t.id]):
        size = -(-t.numel * t.esize // ALIGN) * ALIGN
        lo, hi = (0, n) if (first_is_read[t.id] or not g.reuse) else (first[t.id], last[t.id])
        off = 0
        for po, ps, pl, ph in sorted(placed):
            if lo - gap <= ph and pl - gap <= hi and off < po + ps and po < off + size:   # live together, overlapping
                off = po + ps
        placed.append((off, size, lo, hi))
        offs[t.id] = off
    g.arena_bytes = max([o + -(-g.tensors[i].numel * g.tensors[i].esize // ALIGN) * ALIGN for i, o in offs.items()], default=0)
    g.arena_off = offs


def footprint(g, ins):
    """(reads, writes): lists of (physical id, byte lo, byte hi). Physical id 0 = the arena."""
    rd, wr = [], []
    for nm, r in ins.bufs.items():
        mode = next(b[2] for b in ins.op.bufs if b[0] == nm)
        t = r.t
        base = g.arena_off[t.id] if t.kind == "act" else 0
        pid = 0 if t.kind == "act" else t.id + 1
        iv = (pid, base + r.off * t.esize, base + (r.off + r.n) * t.esize)
        if "r" in mode:
            rd.append(iv)
        if "w" in mode:
            wr.append(iv)
    return rd, wr


def _overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def derive_barriers(g):
    """A barrier is needed before instruction i iff it conflicts (RAW, WAR, WAW on overlapping bytes) with an
    instruction since the last barrier. Loops are full fences. Conservative default: whole-region footprints."""
    n = len(g.insts)
    fps = [footprint(g, ins) if ins.kind == "op" else None for ins in g.insts]
    win_r, win_w = [], []
    for i, ins in enumerate(g.insts):
        ins.barrier_after = True
        if ins.kind == "loop":
            win_r, win_w = [], []
            continue
        if g.barriers == "all":
            continue
        if g.barriers == "none":
            ins.barrier_after = False
            continue
        rd, wr = fps[i]
        conflict = (any(_overlap(a, b) for a in rd for b in win_w) or      # RAW
                    any(_overlap(a, b) for a in wr for b in win_r) or      # WAR
                    any(_overlap(a, b) for a in wr for b in win_w))        # WAW
        if conflict:
            win_r, win_w = [], []   # barrier after instruction i - 1 (already True)
        elif i > 0 and g.insts[i - 1].kind == "op":
            g.insts[i - 1].barrier_after = False   # i joins the previous window
        win_r += rd
        win_w += wr
    # the instruction before a loop (and the last instruction) always ends with a barrier
    for i, ins in enumerate(g.insts):
        if ins.kind == "op" and (i + 1 == n or g.insts[i + 1].kind == "loop"):
            ins.barrier_after = True


# ------------------------------------------------------------------ codegen
def op_case(op, knockout=()):
    lines = []
    for i, (nm, dt, mode) in enumerate(op.bufs):
        ct = DT[dt][0]
        q = "const " if mode == "r" else ""
        lines.append(f"{q}device {ct}* {nm} = ({q}device {ct}*)(ptrs[p[{i}]]);")
    base = len(op.bufs)
    for j, (nm, kind) in enumerate(op.scalars):
        w = f"p[{base + j}]"
        lines.append({"u": f"const uint {nm} = {w};", "i": f"const int {nm} = int({w});",
                      "f": f"const float {nm} = as_type<float>({w});"}[kind])
    body = "" if any(op.name.startswith(k) for k in knockout) else op.body
    return f"        case {op.id}: {{\n" + "\n".join("            " + l for l in lines) + f"\n{body}\n        }} break;"


def f2u(x):
    return int(np.float32(x).view(np.uint32))


class Compiled:
    def __init__(self, g, ops, words, entries, loop_pc, source, header, stop_entry):
        self.g, self.ops, self.words, self.entries = g, ops, words, entries
        self.loop_pc, self.source, self.header, self.stop_entry = loop_pc, source, header, stop_entry
        self.key = hashlib.sha1((source + header).encode()).hexdigest()[:12]
        self.table = None
        self.arena = None
        self._kernel = None

    # -- buffers
    def _bases(self):
        if self.arena is None:
            self.arena = mx.zeros((max(self.g.arena_bytes, ALIGN),), mx.uint8)
            mx.eval(self.arena)
        return self.arena

    def tap(self, t):
        """The tensor's current contents as an MLX array (an arena tensor holds its last value only when
        it is not aliased: compile with reuse=False for stage diffs)."""
        if t.kind == "act":
            off = self.g.arena_off[t.id]
            raw = self._bases()[off: off + t.numel * t.esize]
            return raw.view(DT[t.dtype][2]).reshape(t.shape)
        return t.array

    def build_table(self):
        # buffers reached only through the pointer table are not bound to the dispatch: they must be resident through MLX's residency
        # set, which needs a wired limit. Without it a program can silently read garbage, so the runtime guarantees it.
        global _wired
        if not _wired:
            mx.set_wired_limit(min(26 << 30, mx.device_info()["max_recommended_working_set_size"]))
            _wired = True
        arena = self._bases()
        bases = {}
        for key, _ in self.entries:
            if key[0] not in bases:
                bases[key[0]] = arena if key[0] == 0 else self.g.tensors[key[0] - 1].array
        for a in bases.values():
            mx.eval(a)
        keys = list(bases)
        addr = _addresses([bases[k] for k in keys])
        base_addr = dict(zip(keys, addr))
        table = np.array([base_addr[k[0]] + k[1] for k, _ in self.entries], np.uint64)
        self.table = mx.array(table)
        mx.eval(self.table)

    # -- launch
    def kernel(self):
        if self._kernel is None:
            self._kernel = mx.fast.metal_kernel(
                name=f"mkc_{self.g.name}_{self.key}", input_names=["prog", "ptrs"], output_names=["sync"],
                source=self.source, header=self.header)
        return self._kernel

    def run(self, iters=1, stop_limit=1 << 30, compile_only=False):
        """Launch. Returns the sync words (out[1] != 0: the grid aborted, results invalid)."""
        if self.table is None:
            self.build_table()
        w = self.words.copy()
        if self.loop_pc is not None:
            w[self.loop_pc, 4] = iters
            if self.stop_entry is not None:
                w[self.loop_pc, 6], w[self.loop_pc, 7] = 1 + self.stop_entry[0], self.stop_entry[1]
                w[self.loop_pc, 8] = stop_limit
        if compile_only:
            w[0, 0] = 0
        nins = w.shape[0]
        if self.g.tickets is not None:
            np.array(self.g.tickets.array, copy=False)[:] = 0
        out = self.kernel()(inputs=[mx.array(w.reshape(-1)), self.table],
                            template=[("TPG", self.g.TPG), ("NINS", nins), ("TGMEM", self.g.tgmem)],
                            grid=(self.g.G * self.g.TPG, 1, 1), threadgroup=(self.g.TPG, 1, 1),
                            output_shapes=[(16,)], output_dtypes=[mx.uint32], init_value=0)[0]
        mx.eval(out)
        assert out[1].item() == 0, "megakernel aborted (grid barrier timeout)"
        return out

    # -- inspection
    def listing(self):
        """Text dump of the program: one line per instruction with regions and the barrier after it."""
        g, rows = self.g, []
        for i, ins in enumerate(g.insts):
            if ins.kind == "loop":
                rows.append(f"{i:4d}  loop x{ins.loop[0]}  ||")
                continue
            regs = " ".join(f"{k}={r.t.name}[{r.off}:{r.off + r.n}]" for k, r in ins.bufs.items())
            sc = " ".join(f"{k}={v}" for k, v in ins.scalars.items())
            rows.append(f"{i:4d}  {ins.op.name:<14} {regs} {sc} {'||' if ins.barrier_after else '  '} {ins.note}")
        return "\n".join(rows)

    def stats(self):
        ins = [i for i in self.g.insts if i.kind == "op"]
        return {"instructions": len(ins), "barriers": sum(i.barrier_after for i in ins),
                "table_entries": len(self.entries), "arena_bytes": self.g.arena_bytes}


_getaddr = None
_wired = False


def _addresses(arrays):
    global _getaddr
    if _getaddr is None:
        _getaddr = mx.fast.metal_kernel(name="mkc_getaddr", input_names=["x"], output_names=["a"],
                                        source="if (thread_position_in_grid.x == 0) a[0] = (ulong)(&x[0]);")
    outs = [_getaddr(inputs=[a], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)],
                     output_dtypes=[mx.uint64])[0] for a in arrays]
    t = mx.concatenate(outs)
    mx.eval(t)
    return np.array(t).tolist()


def schedule_levels(g):
    """Reorder instructions by dependency depth (ASAP levels) so independent chains share barrier windows.
    Dependencies are RAW / WAR / WAW on overlapping element ranges of the same tensor (logical, before memory planning, so arena aliasing
    cannot create false ones: the planner runs afterwards on the final order). Stable within a level; loop instructions are fences (only
    instructions between two loops are reordered). A level holds mutually independent instructions, which derive_barriers then merges into
    one window. Example: the draft net's KV-fill step and the target's verify pass of one speculation round advance in lockstep."""
    out, seg = [], []

    def flush():
        acc = {}   # tensor id -> [(lo, hi, level, is_write)]
        lv = []
        for ins in seg:
            regs = []
            for nm, r in ins.bufs.items():
                mode = next(b[2] for b in ins.op.bufs if b[0] == nm)
                regs.append((r.t.id, r.off, r.off + r.n, "w" in mode, "r" in mode))
            level = 0
            for tid, lo, hi, w, rd in regs:
                for plo, phi, plv, pw in acc.get(tid, ()):
                    if plo < hi and lo < phi and (pw or w):   # RAW (we read a write), WAR / WAW (we write)
                        level = max(level, plv + 1)
            for tid, lo, hi, w, rd in regs:
                acc.setdefault(tid, []).append((lo, hi, level, w))
            lv.append(level)
        order = sorted(range(len(seg)), key=lambda i: (lv[i], i))
        out.extend(seg[i] for i in order)
        seg.clear()

    for ins in g.insts:
        if ins.kind == "loop":
            flush()
            out.append(ins)
        else:
            seg.append(ins)
    flush()
    g.insts = out


def compile_graph(g: Graph):
    if g.schedule == "levels":
        schedule_levels(g)
    plan_memory(g)
    derive_barriers(g)
    # op ids
    ops, seen = [], {}
    for ins in g.insts:
        if ins.kind == "op" and ins.op.name not in seen:
            assert ins.op.id is None or True
            seen[ins.op.name] = len(ops)
            ops.append(ins.op)
    ids = {op.name: FIRST_OP + i for i, op in enumerate(ops)}
    # pointer-table entries: (physical base id, byte offset)
    entries, eidx = [], {}

    def entry(t, elem_off):
        if t.kind == "act":
            key = (0, g.arena_off[t.id] + elem_off * t.esize)
        else:
            key = (t.id + 1, elem_off * t.esize)
        if key not in eidx:
            eidx[key] = len(entries)
            entries.append((key, t))
        return eidx[key]

    words, loop_pc, stop_entry = [], None, None
    for pc, ins in enumerate(g.insts):
        if ins.kind == "loop":
            iters, stop = ins.loop[0], ins.loop[2]
            row = [OP_LOOP, 0, 0, 0, iters, 0, 0, 0, 0]
            if stop is not None:
                t, word, limit = stop
                stop_entry = (entry(t, 0), word)
            row += [0] * (IW - len(row))
            words.append(row)
            loop_pc = pc
            continue
        row = [ids[ins.op.name], 0, 0, 0 if ins.barrier_after else NOBAR]
        for nm, _, _ in ins.op.bufs:
            r = ins.bufs[nm]
            row.append(entry(r.t, r.off))
        for nm, kind in ins.op.scalars:
            v = ins.scalars[nm]
            row.append({"u": int(v), "i": int(v) & 0xFFFFFFFF, "f": f2u(v)}[kind])
        row += [0] * (IW - len(row))
        words.append(row)
    words.append([0] * IW)
    for op in ops:
        op.id = ids[op.name]
    source = SOURCE.replace("CASES", "\n".join(op_case(op, g.knockout) for op in ops))
    header = HEADER + "\n".join(dict.fromkeys(c for op in ops if op.device for c in op.device.split(DEVICE_SEP)))
    if g.fp16:
        header, source = to_fp16(header), to_fp16(source)
    return Compiled(g, ops, np.array(words, np.uint32), entries, loop_pc, source, header, stop_entry)
