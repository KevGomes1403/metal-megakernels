"""Persistent decode megakernel for Inkling on Apple GPUs (Metal, via MLX).

One dispatch runs a program: a list of instructions (16 x uint32 each). All threadgroups
of a co-resident grid (G x TPG threads; M5 limit ~2048 threads per core) execute each
instruction cooperatively, then meet at a grid barrier (monotonic atomic counter, ~1 us).
Buffers are reached through a table of GPU addresses (uint64), so the program can touch
any MLX array without binding it; this needs mx.set_wired_limit() to cover them.

Instruction: 32 x uint32 = [op, n, k, flags, w0..w27]. Built-in ops read w0..w5 as pointer-table
indices and w6..w11 as args; model ops (kernels/megakernel/model.py) define their own words.
flags bit 0: no barrier after this instruction (the next one does not depend on it).
flags bits 8..15: threadgroup rotation: virtual threadgroup v of the op runs on threadgroup
(v + rot) % G, so independent single-threadgroup ops can run on different cores.
Op 15 (loop): w0 = iterations, w1 = target pc; every threadgroup keeps its own counter. Optional early
exit: w2 = 1 + table index of an int array, w3 = word index, w4 = limit (stop when the word >= limit).
"""

import mlx.core as mx
import numpy as np

from ..inkling.decode_moe import HEADER as MOE_HEADER

NOBAR = 1
OP = {"end": 0, "gemv_bf16": 1, "gemv_f32": 2, "moe_up_nvfp4": 3, "moe_down_nvfp4": 4, "loop": 15}
IW = 32   # instruction width (uint32 words)

HEADER = MOE_HEADER + """
#define PTR(T, i) ((device T*)(ptrs[i]))
constant uint BAR_LIMIT = 1u << 20;   // ~1 s of spinning: then the whole grid aborts

inline float bf_lo(uint w) { return as_type<float>(w << 16); }
inline float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }
inline float rbf(float v) { return float(bfloat16_t(v)); }

// Grid barrier. Returns false if the grid must abort: a peer timed out (or this threadgroup
// did, e.g. the grid is not co-resident). Every threadgroup checks the shared abort word
// while spinning, so a stuck launch ends within one timeout instead of running for hours.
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

// y[n] = W[n, k] (bf16 rows) . x[k] (f32); RPS rows per simdgroup step, 8 values per lane per step
inline void op_gemv_bf16(const device uint* W, const device float* x, device float* y, uint n, uint k,
                         bool round_out, uint gsg, uint nsg, uint lane) {
    constexpr uint RPS = 4;
    const uint kw = k / 2;   // uint words per row
    for (uint r0 = gsg * RPS; r0 < n; r0 += nsg * RPS) {
        float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint kk = lane * 8; kk < k; kk += 256) {
            const float4 xa = *(const device float4*)(x + kk), xb = *(const device float4*)(x + kk + 4);
            for (uint r = 0; r < RPS; r++) {
                if (r0 + r < n) {
                    const uint4 w = *(const device uint4*)(W + size_t(r0 + r) * kw + kk / 2);
                    acc[r] += bf_lo(w.x) * xa.x + bf_hi(w.x) * xa.y + bf_lo(w.y) * xa.z + bf_hi(w.y) * xa.w
                            + bf_lo(w.z) * xb.x + bf_hi(w.z) * xb.y + bf_lo(w.w) * xb.z + bf_hi(w.w) * xb.w;
                }
            }
        }
        for (uint r = 0; r < RPS; r++) {
            const float s = simd_sum(acc[r]);
            if (lane == 0 && r0 + r < n) y[r0 + r] = round_out ? rbf(s) : s;
        }
    }
}

// y[n] = W[n, k] (f32 rows) . x[k] (f32), one row per simdgroup step
inline void op_gemv_f32(const device float* W, const device float* x, device float* y, uint n, uint k,
                        uint gsg, uint nsg, uint lane) {
    for (uint r = gsg; r < n; r += nsg) {
        float acc = 0.0f;
        for (uint kk = lane * 4; kk < k; kk += 128) {
            const float4 w = *(const device float4*)(W + size_t(r) * k + kk);
            const float4 xv = *(const device float4*)(x + kk);
            acc += dot(w, xv);
        }
        const float s = simd_sum(acc);
        if (lane == 0) y[r] = s;
    }
}

// act[j, N/2] = softcapped SwiGLU(gate_up[e_j] . x) for the TOPK routed experts (NVFP4)
inline void op_moe_up_nvfp4(const device uint8_t* w, const device uint8_t* sc, const device float* gs,
                            const device uint* idx, const device float* x, device float* act,
                            uint N, uint K, float gcap, float ucap, uint topk, uint gsg, uint nsg, uint lane) {
    constexpr uint RPS = 4, VPT = 16, STEP = 32 * VPT;
    const uint blocks = N / RPS;
    for (uint it = gsg; it < topk * blocks; it += nsg) {
        const uint j = it / blocks, row0 = (it % blocks) * RPS;
        const uint e = idx[j];
        const device uint8_t* W = w + (size_t(e) * N + row0) * (K / 2);
        const device uint8_t* Sc = sc + (size_t(e) * N + row0) * (K / 16);
        float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k0 = 0; k0 < K; k0 += STEP) {
            const uint kk = k0 + lane * VPT;
            if (kk < K) {
                float xv[VPT];
                for (uint i = 0; i < VPT; i++) xv[i] = rbf(x[kk + i]);
                for (uint r = 0; r < RPS; r++) {
                    const uint2 q = *(const device uint2*)(W + r * (K / 2) + kk / 2);
                    acc[r] += e4m3(Sc[r * (K / 16) + kk / 16]) * dot16(q, xv);
                }
            }
        }
        const float inv = gs[e] / 2688.0f;
        for (uint r = 0; r < RPS; r += 2) {
            const float g = rbf(simd_sum(acc[r]) * inv), u = rbf(simd_sum(acc[r + 1]) * inv);
            if (lane == 0) {
                const float gc = metal::precise::tanh(g / gcap) * gcap, uc = metal::precise::tanh(u / ucap) * ucap;
                const float sgm = 1.0f / (1.0f + metal::precise::exp(-g));
                act[j * (N / 2) + (row0 + r) / 2] = rbf(gc * sgm * uc);
            }
        }
    }
}

// mo[N] = sum_j wts[j] * bf16(down[e_j] . act[j]) (NVFP4), mo rounded to bf16
inline void op_moe_down_nvfp4(const device uint8_t* w, const device uint8_t* sc, const device float* gs,
                              const device uint* idx, const device float* wts, const device float* act,
                              device float* mo, uint N, uint K, uint topk, uint gsg, uint nsg, uint lane) {
    constexpr uint RPS = 4, VPT = 16, STEP = 32 * VPT;
    for (uint row0 = gsg * RPS; row0 < N; row0 += nsg * RPS) {
        float m[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = 0; j < topk; j++) {
            const uint e = idx[j];
            const device uint8_t* W = w + (size_t(e) * N + row0) * (K / 2);
            const device uint8_t* Sc = sc + (size_t(e) * N + row0) * (K / 16);
            const device float* a = act + j * K;
            float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint k0 = 0; k0 < K; k0 += STEP) {
                const uint kk = k0 + lane * VPT;
                if (kk < K) {
                    float xv[VPT];
                    for (uint i = 0; i < VPT; i++) xv[i] = a[kk + i];
                    for (uint r = 0; r < RPS; r++) {
                        const uint2 q = *(const device uint2*)(W + r * (K / 2) + kk / 2);
                        acc[r] += e4m3(Sc[r * (K / 16) + kk / 16]) * dot16(q, xv);
                    }
                }
            }
            const float inv = gs[e] / 2688.0f, wk = wts[j];
            for (uint r = 0; r < RPS; r++) m[r] += rbf(simd_sum(acc[r]) * inv) * wk;
        }
        if (lane == 0)
            for (uint r = 0; r < RPS; r++) mo[row0 + r] = rbf(m[r]);
    }
}
"""

SOURCE = """
    const uint G = threadgroups_per_grid.x, tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
    const uint nsg = G * (TPG / 32), gsg = tg * (TPG / 32) + simdgroup_index_in_threadgroup;
    device atomic_uint* bar = (device atomic_uint*)(sync);
    device atomic_uint* abort_flag = (device atomic_uint*)(sync + 1);
    threadgroup uint tg_ok[1];
    threadgroup char tgmem[TGMEM] __attribute__((aligned(16)));
    const uint sgi = simdgroup_index_in_threadgroup;
    uint epoch = 0, loop_i = 0;
    for (uint pc = 0; pc < NINS; pc++) {
        const device uint* in = prog + pc * 32;
        const uint op = in[0], n = in[1], k = in[2], flags = in[3];
        const device uint* p = in + 4;
        const device uint* a = in + 10;
        const uint vtg = (tg + G - ((flags >> 8) & 255u) % G) % G;   // this threadgroup's first virtual tg
        if (op == 0) break;
        switch (op) {
        case 15: {   // loop; optional stop: w2 = 1 + table index of an int array, w3 = word, w4 = limit (stop when >=)
            bool more = ++loop_i < p[0];
            if (more && p[2] != 0) more = ((const device int*)(ptrs[p[2] - 1]))[p[3]] < int(p[4]);
            if (more) pc = p[1] - 1; else loop_i = 0;
        } break;
EXT_CASES
        case 1: op_gemv_bf16(PTR(uint, p[0]), PTR(float, p[1]), PTR(float, p[2]), n, k, a[0] != 0, gsg, nsg, lane); break;
        case 2: op_gemv_f32(PTR(float, p[0]), PTR(float, p[1]), PTR(float, p[2]), n, k, gsg, nsg, lane); break;
        case 3: op_moe_up_nvfp4(PTR(uint8_t, p[0]), PTR(uint8_t, p[1]), PTR(float, p[2]), PTR(uint, p[3]),
                                PTR(float, p[4]), PTR(float, p[5]), n, k, as_type<float>(a[0]), as_type<float>(a[1]),
                                a[2], gsg, nsg, lane); break;
        case 4: op_moe_down_nvfp4(PTR(uint8_t, p[0]), PTR(uint8_t, p[1]), PTR(float, p[2]), PTR(uint, p[3]),
                                  PTR(float, a[3]), PTR(float, p[4]), PTR(float, p[5]), n, k, a[2], gsg, nsg, lane); break;
        default: break;
        }
        if (!(flags & 1u) && !grid_sync(bar, (++epoch) * G + BAR_EXTRA, tid, abort_flag, tg_ok)) return;
    }
"""

_getaddr = None


def address(x):
    """GPU virtual address of an evaluated MLX array's data."""
    global _getaddr
    if _getaddr is None:
        _getaddr = mx.fast.metal_kernel(name="mk_getaddr", input_names=["x"], output_names=["a"],
                                        source="if (thread_position_in_grid.x == 0) a[0] = (ulong)(&x[0]);")
    return _getaddr(inputs=[x], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)],
                    output_dtypes=[mx.uint64])[0]


class Ptrs:
    """Pointer table: register arrays (kept alive here), get their table index."""

    def __init__(self):
        self.arrays, self.index = [], {}

    def __call__(self, a):
        key = id(a)
        if key not in self.index:
            self.index[key] = len(self.arrays)
            self.arrays.append(a)
        return self.index[key]

    def table(self):
        mx.eval(self.arrays)
        t = mx.concatenate([address(a) for a in self.arrays])
        mx.eval(t)
        return t


def f2u(x):
    return int(np.float32(x).view(np.uint32))


class Program:
    def __init__(self):
        self.ins = []

    def add(self, op, n=0, k=0, ptrs=(), args=(), nobar=False):
        words = list(ptrs) + [0] * (6 - len(ptrs)) + list(args)
        self.raw(OP[op], n, k, words, nobar)

    def raw(self, op, n=0, k=0, words=(), nobar=False, rot=0):
        assert len(words) <= IW - 4, (op, len(words))
        self.ins.append([op, n, k, (NOBAR if nobar else 0) | ((rot % 256) << 8)] + list(words) + [0] * (IW - 4 - len(words)))
        return len(self.ins) - 1

    def array(self):
        return mx.array(np.array(self.ins + [[0] * IW], np.uint32).reshape(-1))


_kernels = {}


def megakernel(prog, table, G=10, TPG=512, _test_unreachable=False, ext=None, tgmem=16):
    """Run one program. Returns the sync words; out[1] != 0 means the grid aborted (results invalid).
    ext: (name, header, cases) model ops (kernels/megakernel/model.py). tgmem: threadgroup scratch bytes."""
    assert G * TPG <= 10 * 1024, "keep <= 1024 threads per GPU core: larger grids may not be co-resident"
    key = (G, TPG, ext[0] if ext else None)   # _test_unreachable: barrier targets can never be met (tests the abort path)
    if key not in _kernels:
        _kernels[key] = mx.fast.metal_kernel(
            name=f"ink_mk_{G}_{TPG}_{ext[0] if ext else 'base'}", input_names=["prog", "ptrs"], output_names=["sync"],
            source=SOURCE.replace("EXT_CASES", ext[2] if ext else ""), header=HEADER + (ext[1] if ext else ""))
    nins = prog.size // IW
    return _kernels[key](inputs=[prog, table], template=[("TPG", TPG), ("NINS", nins), ("BAR_EXTRA", int(_test_unreachable)),
                                                         ("TGMEM", tgmem)],
                         grid=(G * TPG, 1, 1), threadgroup=(TPG, 1, 1), output_shapes=[(16,)],
                         output_dtypes=[mx.uint32], init_value=0)[0]
