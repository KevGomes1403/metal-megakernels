"""Top-k softmax-routed expert ops for T consecutive rows (Qwen3-MoE style: no shared expert; affine 4-bit, group 64).

One family serves the single-token step (T = 1) and the verify pass (T > 1), so a verify row is bit-identical to a decode step by
construction: per row the same lanes add the same terms in the same order. What T > 1 adds is sharing: `moe_plan` lists the
distinct experts of all T rows, and each expert's weights are read once however many rows chose it.

Buffers: x [T, D] bf16 (normalized MLP input), lg [T, E] router logits, idx / wts [T, TK] the chosen experts and their weights,
plan (see moe_plan), act [T, TK, N] bf16, ys [T, TK, D] bf16 (j = the expert's place in its row's top-k list).
"""

from . import ops_q4 as Q
from .core import OpDef
from .ops_mt import _sub

DEVICE = Q.DEVICE
TK = 8


def moe_route(E, T):
    """Per row: the TK largest of softmax(lg) (bf16 probabilities, ties to the higher index as mx.argpartition leaves them) and their
    weights renormalized to sum 1. One simdgroup per row; lane e % 32 holds probability e."""
    per = E // 32
    assert E % 32 == 0 and per <= 16
    bufs = [("lg", "bf16", "r"), ("idx", "u32", "w"), ("wts", "f32", "w")]
    body = _sub("""
        constexpr uint E = @E@, T = @T@, P = @P@, TK = @TK@;
        for (uint t = gsg; t < T; t += nsg) {
            float pr[P];
            float mx_ = -INFINITY;
            for (uint i = 0; i < P; i++) { pr[i] = float(lg[t * E + lane + 32 * i]); mx_ = max(mx_, pr[i]); }
            mx_ = simd_max(mx_);
            float sm = 0.0f;
            for (uint i = 0; i < P; i++) { pr[i] = metal::precise::exp(pr[i] - mx_); sm += pr[i]; }
            sm = simd_sum(sm);
            for (uint i = 0; i < P; i++) pr[i] = rbf(pr[i] / sm);
            float vals[TK]; uint wins[TK];   // the selected (value, expert), largest first
            for (uint k = 0; k < TK; k++) {
                // ties (common: bf16 probabilities) go to the higher expert index, as mx.argpartition's stable sort leaves them last
                float best = -INFINITY; uint be = 0;
                for (uint i = 0; i < P; i++) { const uint e = lane + 32 * i; if (pr[i] > best || (pr[i] == best && e > be)) { best = pr[i]; be = e; } }
                const float tv = simd_max(best);
                const uint win = simd_max(best == tv ? be : 0u);
                for (uint i = 0; i < P; i++) if (lane + 32 * i == win) pr[i] = -INFINITY;
                vals[k] = tv; wins[k] = win;
            }
            // stock's order and rounding: experts from the smallest weight to the largest, the sum accumulated in bf16 one term at a time
            float tot = 0.0f;
            for (uint k = TK; k-- > 0;) tot = rbf(tot + vals[k]);
            if (lane < TK) { idx[t * TK + lane] = wins[TK - 1 - lane]; wts[t * TK + lane] = rbf(vals[TK - 1 - lane] / tot); }
        }""", E=E, T=T, P=per, TK=TK)
    return OpDef(f"moe_route_e{E}_t{T}", bufs, [], body, DEVICE)


def plan_words(T):
    return 1 + 2 * TK * T + TK * T * T


def moe_plan(T, dyn=False):
    """The distinct experts of the T rows, in order of first appearance. With M = TK T:
    plan[0] = U; plan[1 + u] = expert; plan[1 + M + u] = bit mask of the rows that chose it;
    plan[1 + 2 M + u T + t] = its place j in row t's list (rows in the mask).
    dyn: also zeroes the ticket counters c1, c2 of the expert ops that follow. Their item count U N changes from run to run, so they
    cannot number tickets from the loop counter as ops with a fixed item count do."""
    assert TK * T <= 64
    bufs = [("idx", "u32", "r"), ("plan", "u32", "w")] + ([("c1", "u32", "w"), ("c2", "u32", "w")] if dyn else [])
    zero = "if (lane == 0) { c1[0] = 0u; c2[0] = 0u; }" if dyn else ""
    body = _sub("""
        constexpr uint T = @T@, TK = @TK@, M = TK * T;
        if (gsg == 0) {
            uint e[2], first[2], mask[2];
            for (uint h = 0; h < 2; h++) {
                const uint i = lane + 32 * h;
                e[h] = i < M ? idx[i] : 0u; first[h] = i < M ? 1u : 0u; mask[h] = 0u;
                for (uint j = 0; i < M && j < M; j++) if (idx[j] == e[h]) { if (j < i) first[h] = 0u; mask[h] |= 1u << (j / TK); }
            }
            const uint n0 = simd_sum(first[0]);
            uint u[2] = {simd_prefix_exclusive_sum(first[0]), n0 + simd_prefix_exclusive_sum(first[1])};
            const uint U = n0 + simd_sum(first[1]);
            for (uint h = 0; h < 2; h++) if (first[h]) {
                plan[1 + u[h]] = e[h]; plan[1 + M + u[h]] = mask[h];
                for (uint j = 0; j < M; j++) if (idx[j] == e[h]) plan[1 + 2 * M + u[h] * T + j / TK] = j % TK;
            }
            if (lane == 0) plan[0] = U;
            @ZERO@
        }""", T=T, TK=TK, ZERO=zero)
    return OpDef(f"moe_plan_t{T}" + ("_dy" if dyn else ""), bufs, [], body, DEVICE)


def _items(gs, dyn):
    """Loop over items = (distinct expert u, weight row) with u < U; the count is read from the plan."""
    if not dyn:
        return "if (sgi < ACT) for (uint item = worker; item < nit; item += nwork) {"
    return """const uint base = 0;        // moe_plan zeroed the counter
        uint nxt = 0;
        if (sgi < ACT) for (uint item = draw(ctr, base, GS, lane); item < nit; item = nxt) {
            nxt = draw(ctr, base, GS, lane);"""


def _by_count(T):
    """Dispatch on the number of rows sharing an expert to a body with that count fixed at compile time: a data-dependent loop bound
    inside the weight loop would serialize the loads."""
    return " else ".join(f"if (cnt == {c}) {{ constexpr uint C = {c}; ROWS }}" for c in range(1, T + 1))


def _moe_common(T, gs, act):
    return f"""
        constexpr uint T = {T}, TK = {TK}, M = TK * T, GS = {gs}, WPS = 32 / GS, ACT = {act or Q.ACT};
        const uint sub = lane % GS, worker = (tg * ACT + sgi) * WPS + lane / GS, nwork = G * ACT * WPS;
        const uint nit = plan[0] * N;
        HEAD
            const uint u = item / N, row = item % N;
            const size_t wrow = size_t(plan[1 + u]) * N + row;
            uint ts[T], cnt = 0;                       // the rows that chose this expert, and its place in each
            for (uint t = 0, m = plan[1 + M + u]; t < T; t++) if (m & (1u << t)) ts[cnt++] = t;
            uint at[T];
            for (uint c = 0; c < cnt; c++) at[c] = ts[c] * TK + plan[1 + 2 * M + u * T + ts[c]];
            DISPATCH
        }}"""


def moe_gu(D, N, T, gs=16, act=None, dyn=False):
    """act[t, j, r] = swiglu(gate_e[r] . x[t], up_e[r] . x[t]) for every distinct expert e of the rows, e = row t's j-th."""
    bufs = [("wg", "u32", "r"), ("sg", "bf16", "r"), ("bg", "bf16", "r"), ("wu", "u32", "r"), ("su", "bf16", "r"), ("bu", "bf16", "r"),
            ("x", "bf16", "r"), ("plan", "u32", "r"), ("out", "bf16", "w")] + ([("ctr", "u32", "rw")] if dyn else [])
    red = "".join(f"ag[c] += simd_shuffle_xor(ag[c], ushort({o})); au[c] += simd_shuffle_xor(au[c], ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    rows = f"""float ag[C], au[C];
                for (uint c = 0; c < C; c++) {{ ag[c] = 0.0f; au[c] = 0.0f; }}
                for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                    const uint4 qg = *(const device uint4*)(wg + wrow * KW + kk / 8), qu = *(const device uint4*)(wu + wrow * KW + kk / 8);
                    const float s0 = float(sg[wrow * KG + kk / 64]), b0 = float(bg[wrow * KG + kk / 64]);
                    const float s1 = float(su[wrow * KG + kk / 64]), b1 = float(bu[wrow * KG + kk / 64]);
                    for (uint c = 0; c < C; c++) {{
                        float xv[32];
                        load32(x + size_t(ts[c]) * K, kk, xv);
                        float sx = 0.0f;
                        for (int i = 0; i < 32; i++) sx += xv[i];
                        ag[c] += s0 * dotq(qg, xv) + b0 * sx;
                        au[c] += s1 * dotq(qu, xv) + b1 * sx;
                    }}
                }}
                for (uint c = 0; c < C; c++) {{
                    {red}
                    if (sub == 0) out[size_t(at[c]) * N + row] = bfloat16_t(swiglu_bf(rbf(ag[c]), rbf(au[c])));
                }}"""
    body = (f"\n        constexpr uint K = {D}, N = {N}, KW = K / 8, KG = K / 64;" + _moe_common(T, gs, act)).replace("HEAD", _items(gs, dyn))
    body = body.replace("DISPATCH", _by_count(T).replace("ROWS", rows))
    return OpDef(f"moe_gu_t{T}_k{D}_n{N}_g{gs}" + (f"_a{act or Q.ACT}") + ("_dy" if dyn else ""), bufs, [], body, DEVICE)


def moe_down(N_in, D, T, gs=8, act=None, dyn=False):
    """ys[t, j, r] = bf16(down_e[r] . act[t, j]) for every distinct expert e of the rows."""
    bufs = [("w", "u32", "r"), ("sc", "bf16", "r"), ("bi", "bf16", "r"), ("x", "bf16", "r"), ("plan", "u32", "r"), ("out", "bf16", "w")] + (
        [("ctr", "u32", "rw")] if dyn else [])
    red = "".join(f"acc[c] += simd_shuffle_xor(acc[c], ushort({o}));" for o in (1, 2, 4, 8, 16) if o < gs)
    rows = f"""float acc[C];
                for (uint c = 0; c < C; c++) acc[c] = 0.0f;
                for (uint kk = sub * 32; kk < K; kk += GS * 32) {{
                    const uint4 q = *(const device uint4*)(w + wrow * KW + kk / 8);
                    const float s0 = float(sc[wrow * KG + kk / 64]), b0 = float(bi[wrow * KG + kk / 64]);
                    for (uint c = 0; c < C; c++) {{
                        float xv[32];
                        load32(x + size_t(at[c]) * K, kk, xv);
                        float sx = 0.0f;
                        for (int i = 0; i < 32; i++) sx += xv[i];
                        acc[c] += s0 * dotq(q, xv) + b0 * sx;
                    }}
                }}
                for (uint c = 0; c < C; c++) {{
                    {red}
                    if (sub == 0) out[size_t(at[c]) * N + row] = bfloat16_t(acc[c]);
                }}"""
    body = (f"\n        constexpr uint K = {N_in}, N = {D}, KW = K / 8, KG = K / 64;" + _moe_common(T, gs, act)).replace("HEAD", _items(gs, dyn))
    body = body.replace("DISPATCH", _by_count(T).replace("ROWS", rows))
    return OpDef(f"moe_down_t{T}_k{N_in}_n{D}_g{gs}" + (f"_a{act or Q.ACT}") + ("_dy" if dyn else ""), bufs, [], body, DEVICE)


def moe_add(D, T):
    """h[t] = bf16(h[t] + sum_j bf16(ys[t, j] * w[t, j])), the sum accumulated in bf16 over j in the router's order (as stock's)."""
    bufs = [("ys", "bf16", "r"), ("wts", "f32", "r"), ("h", "bf16", "rw")]
    body = _sub("""
        constexpr uint D = @D@, T = @T@, TK = @TK@;
        for (uint i = tg * TPG + tid; i < T * D; i += G * TPG) {
            const uint t = i / D, c = i % D;
            float m = 0.0f;
            for (uint j = 0; j < TK; j++) m = rbf(m + rbf(float(ys[size_t(t * TK + j) * D + c]) * wts[t * TK + j]));
            h[i] = bfloat16_t(float(h[i]) + m);
        }""", D=D, T=T, TK=TK)
    return OpDef(f"moe_add_d{D}_t{T}", bufs, [], body, DEVICE)
