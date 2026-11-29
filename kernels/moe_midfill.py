"""Expert-grouped MoE for short midfills (Qwen3-30B-A3B, MLX affine 4-bit, group 64).

Goal: run at the DRAM floor. Each active expert's weights are read once and
applied to all the rows routed to it. Launches per layer: argsort (MLX), offsets,
x permute (MLX copy), gate_up, down, combine.

  gate_up: (expert, 16*WN intermediate cols, row pass) per threadgroup. Each
     simdgroup owns 16 intermediate columns of BOTH gate and up, packed as the two
     16-col halves of one 16x32xOPK NAX (MPP matmul2d) op, so SwiGLU happens in
     registers. Writes act [B, 768] bf16 in expert-sorted row order.
  down: (expert, 32*WN output cols, row pass) per threadgroup. The epilogue scales
     each row by its router score and writes it to its unsorted (token, k) slot.
  combine: out[t] = sum_k ybuf[t*8 + k].

Weights go straight from DRAM into registers as 16-byte vectors (no threadgroup
memory, no barriers). Within each 128-wide K step, K is permuted so each lane's
fragment slots map to 32 consecutive k of one weight row (one uint4, one quant
group). Dequant is a mask + OR that builds two halfs (1024+q) per op, then
(v-1024)*s+b in half2; B is a half operand (bf16 x half -> f32). x and act are
stored pre-permuted in 8-blocks ([0,4,1,5,2,6,3,7]) so the A slots are contiguous.

Knobs (codegen; bench.moe_tune picks them per S -> moe_midfill_tuned.json):
  sched "items": a prepass builds an exact work list of (expert, row block); one
        threadgroup per item x n-tile, so no threadgroup loops over a hot
        expert's blocks (that imbalance cost ~20% at S=256) and none is empty.
        "rp": grid over all experts x RP row passes (v1; kept for comparison).
  MC    16-row chunks per simdgroup sharing each weight load (2 max; 3 no gain,
        4 spills)
  dual  per-threadgroup ladder: a block takes the smallest chunk count that
        covers its rows, so no MMA runs on an all-padding chunk
  RG    row groups: simdgroup (w, g) of WN x RG takes cols w and rows of group g,
        so RG groups stream the same weights at the same time on one core
  KB    K steps loaded per batch; PF prefetch the next batch; OPK 16 or 32

Measured on M5 (see results/moe_kernel_summary.md):
  * MMA under a branch costs ~10% even when the branch is uniform (skip knob).
  * Accumulators must be named MPP destination tensors (codegen per MC); arrays
    of fragments copied into fresh tensors per op spill and run 3-5x slower.
  * MPP-loaded uint4 tensor operands (no ALU dequant, per-group rescale) are
    numerically right but 14-25% slower than this path.
  * Sharing a dequantized B tile through threadgroup memory across simdgroups
    (kernels/moe_staged.py) is 5-10% slower end to end and 30% slower when
    compute-bound (barriers, threadgroup traffic, lower occupancy).
  * At S=256 the kernel sits near padding x MMA-rate: 16-row padding is 1.40x
    the useful MMA work with real routing, and the MMA path sustains ~10.6
    TFLOPS while streaming weights (MPP peak 13.5).

Fragment layout (16x16, 8 elems/lane) is MLX's BaseNAXFrag, confirmed with
cooperative_tensor::get_multidimensional_index:
  qid = lane>>2; row = ((qid&4)|((lane>>1)&3)) + 8*(i>>2); col = ((qid&2)|(lane&1))*4 + (i&3)
For 16x32x16: left[i] = A frag, right[i] / right[8+i] = the two 16-col B frags,
dest[i] / dest[8+i] = the two 16-col C frags. 16x32x32 stacks two such K halves.
"""

import mlx.core as mx

TOPK = 8

HEADER = """
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline uint lower_bound(const device uint32_t* a, uint n, uint v) {
    uint lo = 0, hi = n;
    while (lo < hi) { uint mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

// Dequantize 4 weights of one row into frag slots o..o+3. Slots take nibbles
// (2hf, 2hf+4, 2hf+1, 2hf+5) of the 8-nibble word: one mask + OR builds two halfs
// 1024+q at once (0x6400 = 1024.0h), then (v - 1024) * s + b in half2.
template <typename CT>
inline void deq_slots(thread CT& dst, short o, uint w, short hf, half2 s, half2 b) {
    const uint sh = 8 * hf;
    half2 lo = as_type<half2>(((w >> sh) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 hi = as_type<half2>(((w >> (sh + 4)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    lo = fma(lo, s, b); hi = fma(hi, s, b);
    using E = typename metal::remove_reference_t<decltype(dst[0])>;
    dst[o + 0] = E(lo[0]); dst[o + 1] = E(lo[1]); dst[o + 2] = E(hi[0]); dst[o + 3] = E(hi[1]);
}

// x / act pre-permuted in 8-blocks to [0,4,1,5,2,6,3,7]: slots are contiguous
template <typename CT>
inline void x_slots_p(thread CT& dst, short o, vec<bfloat, 8> v, short hf) {
    dst[o + 0] = v[4 * hf]; dst[o + 1] = v[4 * hf + 1]; dst[o + 2] = v[4 * hf + 2]; dst[o + 3] = v[4 * hf + 3];
}

// matching x slots: 8 consecutive k -> (2hf, 2hf+4, 2hf+1, 2hf+5)
template <typename CT>
inline void x_slots(thread CT& dst, short o, vec<bfloat, 8> v, short hf) {
    dst[o + 0] = v[2 * hf]; dst[o + 1] = v[2 * hf + 4]; dst[o + 2] = v[2 * hf + 1]; dst[o + 3] = v[2 * hf + 5];
}
"""


def _body(gu, mc, kb, pf, skip, opk, xperm):
    """Code for one row block of 16*mc rows starting at `rb` (rows < r1 valid)."""
    lines = []
    asrc = "x" if gu else "act"
    for c in range(mc):
        lines.append(f"""
        auto acc{c} = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
        for (short i = 0; i < 16; i++) acc{c}[i] = 0.0f;
        const uint p{c}0 = rb + {c * 16} + fm, p{c}1 = p{c}0 + 8;
        const bool ok{c}0 = p{c}0 < r1, ok{c}1 = p{c}1 < r1;""")
        if gu:
            lines.append(f"""
        const uint ao{c}0 = (ok{c}0 ? order[p{c}0] / TOPK : 0) * K + fq * 32;
        const uint ao{c}1 = (ok{c}1 ? order[p{c}1] / TOPK : 0) * K + fq * 32;""")
        else:
            lines.append(f"""
        const uint ao{c}0 = (ok{c}0 ? p{c}0 : 0) * K + fq * 32;
        const uint ao{c}1 = (ok{c}1 ? p{c}1 : 0) * K + fq * 32;""")
    lines.append("""
        const device bfloat16_t* sa0p = Sa + ra * KG + (fq >> 1);
        const device bfloat16_t* ba0p = Ba + ra * KG + (fq >> 1);
        const device bfloat16_t* sb0p = Sb + rb_ * KG + (fq >> 1);
        const device bfloat16_t* bb0p = Bb + rb_ * KG + (fq >> 1);
""")
    R = ("a0", "a1", "b0", "b1")
    WP = {"a0": "Wa0", "a1": "Wa1", "b0": "Wb0", "b1": "Wb1"}
    SP = {"a0": ("sa0p", "ba0p", ""), "a1": ("sa0p", "ba0p", "8 * KG + "),
          "b0": ("sb0p", "bb0p", ""), "b1": ("sb0p", "bb0p", "8 * KG + ")}

    def loads(pre, ks, decl):
        out = []
        for j in range(kb):
            for r in R:
                sp, bp, off = SP[r]
                t = "uint4 " if decl else ""
                f = "float " if decl else ""
                out.append(f"{t}{pre}w{j}{r} = {WP[r]}[(({ks}) + {j}) * 4 + fq]; "
                           f"{f}{pre}s{j}{r} = {sp}[{off}(({ks}) + {j}) * 2]; {f}{pre}b{j}{r} = {bp}[{off}(({ks}) + {j}) * 2];")
        return "\n        ".join(out)

    if pf:
        lines.append("        " + loads("n", "0", True) + "\n")
    lines.append(f"""
        for (int kb = 0; kb < KS; kb += {kb}) {{""")
    if pf:
        for j in range(kb):
            for r in R:
                lines.append(f"""
            const uint4 w{j}{r} = nw{j}{r}; const float s{j}{r} = ns{j}{r}, b{j}{r} = nb{j}{r};""")
        lines.append(f"""
            if (kb + {kb} < KS) {{
            {loads("n", f"kb + {kb}", False)}
            }}""")
    else:
        lines.append(f"""
            {loads("", "kb", True)}""")
    for j in range(kb):
        lines.append(f"""
            {{
            const int ks = kb + {j};""")
        for r in R:
            lines.append(f"""
            const half2 hs{r} = half2(half(s{j}{r})), hb{r} = half2(half(b{j}{r}));""")
        lines.append("""
            #pragma unroll
            for (short i = 0; i < 4; i++) {      // word i of each row's uint4: 8 nibbles -> frags 2i, 2i+1""")
        for c in range(mc):
            for h in range(2):
                lines.append(f"""
                const vec<bfloat, 8> X{c}{h} = ok{c}{h} ? *(const device vec<bfloat, 8>*)({asrc} + ao{c}{h} + ks * 128 + i * 8)
                                               : vec<bfloat, 8>(0);""")
        if opk == 16:
            lines.append(f"""
                #pragma unroll
                for (short hf = 0; hf < 2; hf++) {{   // frag slots <- nibbles (2hf, 2hf+4, 2hf+1, 2hf+5) of the word
                    deq_slots(cb, 0, w{j}a0[i], hf, hsa0, hba0); deq_slots(cb, 4, w{j}a1[i], hf, hsa1, hba1);
                    deq_slots(cb, 8, w{j}b0[i], hf, hsb0, hbb0); deq_slots(cb, 12, w{j}b1[i], hf, hsb1, hbb1);""")
            for c in range(mc):
                guard = (f"if (rb + {c * 16} < r1) " if skip == 1 else f"if (simd_broadcast_first(int(rb + {c * 16} < r1))) ") if (skip and c > 0) else ""
                lines.append(f"""
                    {guard}{{ x_slots(ca, 0, X{c}0, hf); x_slots(ca, 4, X{c}1, hf); op.run(ca, cb, acc{c}); }}""")
        else:  # 16x32x32: k-half hf -> left slots 8hf.., right slots 16hf..
            lines.append(f"""
                {{
                #pragma unroll
                for (short hf = 0; hf < 2; hf++) {{
                    deq_slots(cb, 16 * hf + 0, w{j}a0[i], hf, hsa0, hba0); deq_slots(cb, 16 * hf + 4, w{j}a1[i], hf, hsa1, hba1);
                    deq_slots(cb, 16 * hf + 8, w{j}b0[i], hf, hsb0, hbb0); deq_slots(cb, 16 * hf + 12, w{j}b1[i], hf, hsb1, hbb1);
                }}""")
            for c in range(mc):
                lines.append(f"""
                    x_slots(ca, 0, X{c}0, 0); x_slots(ca, 4, X{c}1, 0); x_slots(ca, 8, X{c}0, 1); x_slots(ca, 12, X{c}1, 1);
                    op.run(ca, cb, acc{c});""")
        lines.append("""
                }
            }
            }""")
    lines.append("""
        }
""")
    # epilogue: dest elem i (and 8+i): row fm + 8*(i>>2), col fq*4 + (i&3)
    for c in range(mc):
        for h in range(2):
            if gu and not xperm:
                lines.append(f"""
        if (ok{c}{h}) {{
            vec<bfloat, 4> v;
            for (short j = 0; j < 4; j++) {{
                float g = acc{c}[{h * 4} + j], u = acc{c}[{8 + h * 4} + j];
                v[j] = bfloat(g / (1.0f + metal::exp(-g)) * u);
            }}
            *(device vec<bfloat, 4>*)(act_out + size_t(p{c}{h}) * N + n0 + fq * 4) = v;
        }}""")
            elif gu and h == 0:
                # act stored pre-permuted for the down kernel: each 8-col block as [0,4,1,5,2,6,3,7].
                # Lanes (fq, fq^1) hold cols 0-3 / 4-7 of the block for rows fm, fm+8; swap so each
                # lane owns one full row of the block, then one 16-byte store.
                lines.append(f"""
        {{
            float a0[4], a1[4], snd[4], rcv[4];
            for (short j = 0; j < 4; j++) {{
                float g = acc{c}[j], u = acc{c}[8 + j];
                a0[j] = g / (1.0f + metal::exp(-g)) * u;
                g = acc{c}[4 + j]; u = acc{c}[12 + j];
                a1[j] = g / (1.0f + metal::exp(-g)) * u;
            }}
            const bool hi = fq & 1;
            for (short j = 0; j < 4; j++) {{ snd[j] = hi ? a0[j] : a1[j]; rcv[j] = simd_shuffle_xor(snd[j], 1); }}
            vec<bfloat, 8> v;
            for (short j = 0; j < 4; j++) {{
                v[2 * j] = bfloat(hi ? rcv[j] : a0[j]);
                v[2 * j + 1] = bfloat(hi ? a1[j] : rcv[j]);
            }}
            const bool okr = hi ? ok{c}1 : ok{c}0;
            const uint pr = hi ? p{c}1 : p{c}0;
            if (okr) *(device vec<bfloat, 8>*)(act_out + size_t(pr) * N + n0 + (fq >> 1) * 8) = v;
        }}""")
            elif gu:
                pass
            else:
                lines.append(f"""
        if (ok{c}{h}) {{
            const uint slot = order[p{c}{h}];
            const float s = float(scores[slot]);
            vec<OutT, 4> v0, v1;
            for (short j = 0; j < 4; j++) {{ v0[j] = OutT(acc{c}[{h * 4} + j] * s); v1[j] = OutT(acc{c}[{8 + h * 4} + j] * s); }}
            device OutT* yr = ybuf + size_t(slot) * N + n0 + fq * 4;
            *(device vec<OutT, 4>*)(yr) = v0;
            *(device vec<OutT, 4>*)(yr + 16) = v1;
        }}""")
    return "".join(lines)


def _source(kind, mc, kb=1, pf=1, bt="half", skip=0, opk=16, xperm=1, sched="rp", dual=0):
    """kind: 'gate_up' or 'down'. The B operand's two 16-col halves are weight rows
    (wa, n0 + [0,16)) and (wb, n0 + [0,16)) [gate_up], or (wd, n0 + [0,16)) and
    (wd, n0 + 16 + [0,16)) [down]."""
    gu = kind == "gate_up"
    K, N, cols = (2048, 768, 16) if gu else (768, 2048, 32)
    lines = [f"""
    constexpr int K = {K}, N = {N}, KW = K / 8, KG = K / 64, KS = K / 128;
    const uint lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);   // frag row (m for A, n for B)
    const short fq = (qid & 2) | (lane & 1);          // 32-wide k quarter of each K step
"""]
    if sched == "rp":
        lines.append(f"""
    const uint e = threadgroup_position_in_grid.y;
    const uint2 rr = *(const device uint2*)(offs + 2 * e);   // [r0, r1) from the offsets prepass
    const uint r0 = rr.x, r1 = rr.y;
    if (r0 == r1) return;
    // grid x = n-tile * RP + row pass: the RP threadgroups sharing a weight slice are adjacent in
    // dispatch order (so their reads of it overlap in time), each taking every RP-th 16*MC-row block
    const uint rp = threadgroup_position_in_grid.x % RP;
    const uint n0 = ((threadgroup_position_in_grid.x / RP) * WN + simdgroup_index_in_threadgroup) * {cols};
    if (r0 + rp * 16 * MC >= r1) return;
""")
    else:
        lines.append(f"""
    // grid x = work item (expert, 16*MC-row block) from the items prepass, y = n-tile. Every
    // threadgroup does at most one block; blocks of one expert are adjacent in dispatch order.
    // RG row groups: simdgroup (w, g) = (sg % WN, sg / WN) takes cols w and rows [16*MC*g, +16*MC)
    // of the block; the RG groups stream the same weights at the same time on one core.
    const uint item = items[threadgroup_position_in_grid.x];
    if (item == 0xFFFFFFFFu) return;
    const uint e = item >> 16;
    const uint2 rr = *(const device uint2*)(offs + 2 * e);
    const uint sgw = simdgroup_index_in_threadgroup % WN, sgg = simdgroup_index_in_threadgroup / WN;
    const uint rb0 = rr.x + (item & 0xFFFFu) * (16 * MC * RG) + sgg * 16 * MC;
    if (rb0 >= rr.y) return;
    const uint r1 = min(rr.y, rb0 + 16 * MC);
    const uint n0 = (threadgroup_position_in_grid.y * WN + sgw) * {cols};
""")
    if gu:
        lines.append("""
    const size_t ra = size_t(e) * N + n0 + fm, rb_ = ra;          // gate rows / up rows
    const device uint4* Wa0 = (const device uint4*)(wg + ra * KW);
    const device uint4* Wa1 = Wa0 + 8 * KW / 4;
    const device uint4* Wb0 = (const device uint4*)(wu + rb_ * KW);
    const device uint4* Wb1 = Wb0 + 8 * KW / 4;
    const device bfloat16_t* Sa = sg_; const device bfloat16_t* Ba = bg_;
    const device bfloat16_t* Sb = su_; const device bfloat16_t* Bb = bu_;
""")
    else:
        lines.append("""
    const size_t ra = size_t(e) * N + n0 + fm, rb_ = ra + 16;     // out cols [0,16) / [16,32)
    const device uint4* Wa0 = (const device uint4*)(wd + ra * KW);
    const device uint4* Wa1 = Wa0 + 8 * KW / 4;
    const device uint4* Wb0 = (const device uint4*)(wd + rb_ * KW);
    const device uint4* Wb1 = Wb0 + 8 * KW / 4;
    const device bfloat16_t* Sa = sd; const device bfloat16_t* Ba = bd;
    const device bfloat16_t* Sb = sd; const device bfloat16_t* Bb = bd;
""")
    lines.append("""
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, __OPK__, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<bfloat, BT, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat, BT, float>();

""")
    if sched == "rp":
        lines.append("""
    for (uint rb = r0 + rp * 16 * MC; rb < r1; rb += RP * 16 * MC) {""" + _body(gu, mc, kb, pf, skip, opk, xperm) + """
    }
""")
    elif dual and mc > 1:
        # ladder: a block takes the smallest chunk count covering its rows, so no MMA runs on an
        # all-padding chunk; the branch is per threadgroup, around whole K loops (not per MMA)
        txt = "\n    const uint rb = rb0;\n"
        for m in range(mc, 0, -1):
            cond = f"if (r1 - rb > {16 * (m - 1)}) " if m > 1 else ""
            txt += ("    " if m == mc else "    else ") + cond + "{" + _body(gu, m, kb, pf, skip, opk, xperm) + "\n    }\n"
        lines.append(txt)
    else:
        lines.append("""
    const uint rb = rb0;
    {""" + _body(gu, mc, kb, pf, skip, opk, xperm) + """
    }
""")
    src = "".join(lines).replace("BT", bt).replace("__OPK__", str(opk))
    if xperm:
        src = src.replace("x_slots(", "x_slots_p(")
    return src


# offs[2e], offs[2e+1] = [first, end) of expert e's rows in sorted order
OFFSETS = """
    const uint e = thread_position_in_grid.x;
    const uint B = sorted_e_shape[0];
    if (e < NE) { offs[2 * e] = lower_bound(sorted_e, B, e); offs[2 * e + 1] = lower_bound(sorted_e, B, e + 1); }
"""

# One threadgroup of NE threads: per-expert offsets, then the work-item table for
# blocks of BLK rows: items[k] = (e << 16) | block, experts ascending, blocks of an
# expert adjacent; unused slots = 0xFFFFFFFF. Size bound: NE + ceil(B / BLK).
ITEMS = """
    const uint e = thread_position_in_grid.x;
    const uint B = sorted_e_shape[0];
    const uint NI = NE + (B + BLK - 1) / BLK;   // table size, from the runtime input length (no per-S compile)
    const uint a = lower_bound(sorted_e, B, e), b = lower_bound(sorted_e, B, e + 1);
    offs[2 * e] = a; offs[2 * e + 1] = b;
    const uint nb = (b - a + BLK - 1) / BLK;
    threadgroup uint part[NE / 32];
    const uint incl = simd_prefix_inclusive_sum(nb);
    if (thread_index_in_simdgroup == 31) part[simdgroup_index_in_threadgroup] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0, total = 0;
    for (uint s = 0; s < NE / 32; s++) { if (s < simdgroup_index_in_threadgroup) base += part[s]; total += part[s]; }
    const uint ex = base + incl - nb;
    for (uint j = 0; j < nb; j++) items[ex + j] = (e << 16) | j;
    for (uint k = total + e; k < NI; k += NE) items[k] = 0xFFFFFFFFu;
"""

COMBINE = """
    const uint i = thread_position_in_grid.x;          // over S * 2048 / 4
    const uint t = i / (2048 / 4), c = (i % (2048 / 4)) * 4;
    float4 acc = 0;
    for (int k = 0; k < TOPK; k++) {
        vec<InT, 4> v = *(const device vec<InT, 4>*)(ybuf + (size_t(t) * TOPK + k) * 2048 + c);
        acc += float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    }
    *(device vec<bfloat, 4>*)(out + size_t(t) * 2048 + c) = vec<bfloat, 4>(bfloat(acc[0]), bfloat(acc[1]), bfloat(acc[2]), bfloat(acc[3]));
"""

_k = {}


def _kernel(kind, mc, kb=1, pf=1, bt="half", skip=0, opk=16, xperm=1, sched="rp", dual=0):
    key = (kind, mc, kb, pf, bt, skip, opk, xperm, sched, dual)
    tag = f"mc{mc}_kb{kb}_pf{pf}_{bt}_s{skip}_k{opk}_x{xperm}_{sched}{dual}"
    it = ["items"] if sched == "items" else []
    if key not in _k:
        src = _source(kind, mc, kb, pf, bt, skip, opk, xperm, sched, dual) if kind in ("gate_up", "down") else None
        if kind == "gate_up":
            _k[key] = mx.fast.metal_kernel(
                name=f"moe_gate_up_{tag}", input_names=["x", "order", "offs", *it, "wg", "sg_", "bg_", "wu", "su_", "bu_"],
                output_names=["act_out"], source=src, header=HEADER)
        elif kind == "down":
            _k[key] = mx.fast.metal_kernel(
                name=f"moe_down_{tag}", input_names=["act", "order", "offs", *it, "scores", "wd", "sd", "bd"],
                output_names=["ybuf"], source=src, header=HEADER)
        elif kind == "items":
            _k[key] = mx.fast.metal_kernel(name="moe_items", input_names=["sorted_e"], output_names=["offs", "items"],
                                           source=ITEMS, header=HEADER)
        elif kind == "offsets":
            _k[key] = mx.fast.metal_kernel(name="moe_offsets", input_names=["sorted_e"], output_names=["offs"],
                                           source=OFFSETS, header=HEADER)
        else:
            _k[key] = mx.fast.metal_kernel(name="moe_combine", input_names=["ybuf"], output_names=["out"], source=COMBINE)
    return _k[key]


DEFAULTS = dict(mc=2, kb=2, pf=0, rp=1, opk=16, bt="half", skip=0, xperm=1, sched="rp", dual=0)
_tuned = None


def config_for(S):
    """Knobs for S: the tuned config of the nearest tuned S (moe_midfill_tuned.json,
    written by bench.moe_tune), else DEFAULTS."""
    global _tuned
    if _tuned is None:
        import json
        from pathlib import Path
        f = Path(__file__).with_name("moe_midfill_tuned.json")
        _tuned = {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}
    if not _tuned:
        return dict(DEFAULTS)
    import math
    k = min(_tuned, key=lambda t: abs(math.log(t / S)))
    return {**DEFAULTS, **_tuned[k]}


def moe(sw, x, inds, scores, *, mc=None, mc_dn=None, wn_gu=None, wn_dn=None, kb=None, kb_dn=None, pf=None, bt=None,
        skip=None, rp=None, rp_dn=None, opk=None, xperm=None, sched=None, dual=None, rg=None,
        ybuf_dtype=mx.bfloat16):
    """Routed-expert part of one Qwen3 MoE layer. x [S, 2048] bf16, inds [S, 8]."""
    S = x.shape[0]
    cfg = config_for(S)
    mc = mc or cfg["mc"]
    kb = kb or cfg["kb"]
    pf = cfg["pf"] if pf is None else pf
    bt = bt or cfg["bt"]
    skip = cfg["skip"] if skip is None else skip
    rp = rp or cfg["rp"]
    opk = opk or cfg["opk"]
    xperm = cfg["xperm"] if xperm is None else xperm
    mc_dn = mc_dn or cfg.get("mc_dn", mc)
    rp_dn = rp_dn or cfg.get("rp_dn", rp)
    sched = sched or cfg["sched"]
    dual = cfg["dual"] if dual is None else dual
    rg = rg or cfg.get("rg", 1)
    wn_gu = wn_gu or cfg.get("wn_gu", 4)
    wn_dn = wn_dn or cfg.get("wn_dn", 4)
    if sched != "items":
        rg = 1
    flat = inds.reshape(-1).astype(mx.uint32)
    order = mx.argsort(flat).astype(mx.uint32)
    sorted_e = flat[order]
    B = flat.size
    g, u, d = sw.gate_proj, sw.up_proj, sw.down_proj
    E = g.weight.shape[0]
    kv = (pf, bt, skip, opk, xperm, sched, dual)
    if xperm:   # 8-blocks of k -> [0,4,1,5,2,6,3,7], the kernels' fragment slot order
        x = x.reshape(S, -1, 2, 4).swapaxes(-1, -2).reshape(S, -1)
    if sched == "items":
        def items(m):
            ni = E + -(-B // (16 * m))
            return _kernel("items", 0)(inputs=[sorted_e], template=[("NE", E), ("BLK", 16 * m)],
                                       grid=(E, 1, 1), threadgroup=(E, 1, 1),
                                       output_shapes=[(2 * E,), (ni,)], output_dtypes=[mx.uint32, mx.uint32])
        offs, it_gu = items(mc * rg)
        it_dn = it_gu if mc_dn == mc else items(mc_dn * rg)[1]
        gx_gu, gy_gu = it_gu.size * 32 * wn_gu * rg, 768 // (16 * wn_gu)
        gx_dn, gy_dn = it_dn.size * 32 * wn_dn * rg, 2048 // (32 * wn_dn)
        ex_gu, ex_dn = [it_gu], [it_dn]
    else:
        (offs,) = _kernel("offsets", 0)(
            inputs=[sorted_e], template=[("NE", E)], grid=(E, 1, 1), threadgroup=(E, 1, 1),
            output_shapes=[(2 * E,)], output_dtypes=[mx.uint32])
        gx_gu, gy_gu = 32 * wn_gu * (768 // (16 * wn_gu)) * rp, E
        gx_dn, gy_dn = 32 * wn_dn * (2048 // (32 * wn_dn)) * rp_dn, E
        ex_gu = ex_dn = []
    (act,) = _kernel("gate_up", mc, kb, *kv)(
        inputs=[x, order, offs, *ex_gu, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases],
        template=[("WN", wn_gu), ("MC", mc), ("TOPK", TOPK), ("RP", rp), ("RG", rg)],
        grid=(gx_gu, gy_gu, 1), threadgroup=(32 * wn_gu * (rg if sched == "items" else 1), 1, 1),
        output_shapes=[(B, 768)], output_dtypes=[mx.bfloat16])
    (ybuf,) = _kernel("down", mc_dn, kb_dn or kb, *kv)(
        inputs=[act, order, offs, *ex_dn, scores.reshape(-1), d.weight, d.scales, d.biases],
        template=[("WN", wn_dn), ("MC", mc_dn), ("TOPK", TOPK), ("OutT", ybuf_dtype), ("RP", rp_dn), ("RG", rg)],
        grid=(gx_dn, gy_dn, 1), threadgroup=(32 * wn_dn * (rg if sched == "items" else 1), 1, 1),
        output_shapes=[(B, 2048)], output_dtypes=[ybuf_dtype])
    (out,) = _kernel("combine", 0)(
        inputs=[ybuf], template=[("TOPK", TOPK), ("InT", ybuf_dtype)],
        grid=(S * 2048 // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(S, 2048)], output_dtypes=[mx.bfloat16])
    return out
