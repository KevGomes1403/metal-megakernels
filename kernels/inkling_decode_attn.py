"""Inkling relative attention for one query token (decode), split over keys.

Replaces the stock L=1 path (a bf16 mask built from the bias table with ~10 small
kernels, then sdpa_vector, then a separate sigmoid-gate multiply) with two kernels:

  pass 1  grid (nsplit, Hkv): a threadgroup takes CH keys of one KV head for all
          GQA query heads, so K/V are read once. Each simdgroup walks keys; a lane
          holds 4 of the 128 dims. Bias at distance d < R from the bias table
          (r @ proj, bf16, as the reference). Online softmax per head; the
          simdgroups merge in threadgroup memory; out: (m, l, o[128]) per split.
  pass 2  grid (Hq): merge the splits with the sink logit, round to bf16, and
          multiply by sigmoid(gate) as the layer does before o_proj.

Key positions: slot j of the returned keys holds position ((j - rot) mod S) + end - S,
with rot = RotatingKVCache._idx for a full rotating buffer (decode writes in place)
and 0 otherwise, as in mlx_lm's _key_positions.
"""

import mlx.core as mx

CH = 128       # keys per threadgroup
NSG = 4        # simdgroups per threadgroup

_PASS1 = """
    constexpr float LOG2E = 1.44269504089f;
    constexpr int D = 128, G = HQ / HKV;
    const uint split = threadgroup_position_in_grid.x;
    const uint kvh = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int S = sizes[0], end = sizes[1], rot = sizes[2], start = sizes[3];
    const int qpos = end - 1;
    const float qs = scale[0] * LOG2E;

    float qv[G][4];
    for (int g = 0; g < G; g++)
        for (int e = 0; e < 4; e++) qv[g][e] = float(q[(kvh * G + g) * D + lane * 4 + e]) * qs;

    float m[G], l[G], o[G][4];
    for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.0f; for (int e = 0; e < 4; e++) o[g][e] = 0.0f; }

    const device T* kh = k + kvh * k_strides[1];
    const device T* vh = v + kvh * v_strides[1];
    const int j0 = split * CH, j1 = min(S, int(j0 + CH));
    for (int j = j0 + sg; j < j1; j += NSG) {
        int pos = j - rot;
        pos = (pos < 0 ? pos + S : pos) + end - S;
        const int d = qpos - pos;
        if (d < 0 || pos < start || (WINDOW > 0 && d >= WINDOW)) continue;
        const vec<T, 4> kk = *(const device vec<T, 4>*)(kh + j * k_strides[2] + lane * 4);
        float s[G];
        for (int g = 0; g < G; g++) {
            float t = 0.0f;
            for (int e = 0; e < 4; e++) t += qv[g][e] * float(kk[e]);
            s[g] = simd_sum(t);
            if (d < R) s[g] += LOG2E * float(bias[(kvh * G + g) * R + d]);
        }
        const vec<T, 4> vv = *(const device vec<T, 4>*)(vh + j * v_strides[2] + lane * 4);
        for (int g = 0; g < G; g++) {
            const float mn = max(m[g], s[g]);
            const float f = fast::exp2(m[g] - mn), p = fast::exp2(s[g] - mn);
            l[g] = l[g] * f + p;
            for (int e = 0; e < 4; e++) o[g][e] = o[g][e] * f + p * float(vv[e]);
            m[g] = mn;
        }
    }

    // merge the NSG simdgroups
    threadgroup float tm[NSG][G], tl[NSG][G], to[NSG][G][D];
    for (int g = 0; g < G; g++) {
        if (lane == 0) { tm[sg][g] = m[g]; tl[sg][g] = l[g]; }
        for (int e = 0; e < 4; e++) to[sg][g][lane * 4 + e] = o[g][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = thread_position_in_threadgroup.x;
    for (uint idx = tid; idx < G * D; idx += NSG * 32) {
        const int g = idx / D, dd = idx % D;
        float mm = -INFINITY;
        for (int i = 0; i < NSG; i++) mm = max(mm, tm[i][g]);
        float ll = 0.0f, oo = 0.0f;
        if (mm > -INFINITY) {
            for (int i = 0; i < NSG; i++) {
                const float f = fast::exp2(tm[i][g] - mm);
                ll += tl[i][g] * f;
                oo += to[i][g][dd] * f;
            }
        }
        const int h = kvh * G + g;
        po[(h * NS + split) * D + dd] = oo;
        if (dd == 0) { pm[h * NS + split] = mm; pl[h * NS + split] = ll; }
    }
"""

_PASS2 = """
    constexpr float LOG2E = 1.44269504089f;
    constexpr int D = 128;
    const uint h = threadgroup_position_in_grid.x;
    const uint dd = thread_position_in_threadgroup.x;
    float mm = LOG2E * float(sinks[h]);
    for (int i = 0; i < NS; i++) mm = max(mm, pm[h * NS + i]);
    float ll = fast::exp2(LOG2E * float(sinks[h]) - mm), oo = 0.0f;
    for (int i = 0; i < NS; i++) {
        const float m = pm[h * NS + i];
        if (m == -INFINITY) continue;
        const float f = fast::exp2(m - mm);
        ll += pl[h * NS + i] * f;
        oo += po[(h * NS + i) * D + dd] * f;
    }
    const float a = float(bfloat16_t(oo / ll));
    const float gt = float(gate[GOFF + h * D + dd]);
    out[h * D + dd] = bfloat16_t(a * (1.0f / (1.0f + metal::precise::exp(-gt))));
"""

_k1 = _k2 = None


def decode_attention(q, keys, values, bias, sinks, gate, goff, *, scale, window, end, rot, start=0):
    """q (Hq, 128) bf16 for one token; keys/values (1, Hkv, S, 128) cache views; bias
    (Hq, R) bf16; sinks (Hq,) bf16; gate: a (1, *) bf16 row holding the output gate at
    column goff. Returns sigmoid(gate) * attention, (1, Hq * 128) bf16."""
    global _k1, _k2
    if _k1 is None:
        _k1 = mx.fast.metal_kernel(name="ink_dec_attn1", input_names=["q", "k", "v", "bias", "sizes", "scale"],
                                   output_names=["po", "pm", "pl"], source=_PASS1, ensure_row_contiguous=False)
        _k2 = mx.fast.metal_kernel(name="ink_dec_attn2", input_names=["po", "pm", "pl", "sinks", "gate"],
                                   output_names=["out"], source=_PASS2)
    Hq = q.shape[0]
    Hkv, S = keys.shape[1], keys.shape[2]
    R = bias.shape[-1]
    ns = (S + CH - 1) // CH
    po, pm, pl = _k1(
        inputs=[q, keys, values, bias, mx.array([S, end, rot, start], mx.int32), mx.array([scale], mx.float32)],
        template=[("T", q.dtype), ("HQ", Hq), ("HKV", Hkv), ("R", R), ("WINDOW", window), ("NS", ns),
                  ("CH", CH), ("NSG", NSG)],
        grid=(ns * NSG * 32, Hkv, 1), threadgroup=(NSG * 32, 1, 1),
        output_shapes=[(Hq, ns, 128), (Hq, ns), (Hq, ns)],
        output_dtypes=[mx.float32] * 3)
    return _k2(inputs=[po, pm, pl, sinks, gate], template=[("NS", ns), ("GOFF", goff)],
               grid=(Hq * 128, 1, 1), threadgroup=(128, 1, 1),
               output_shapes=[(1, Hq * 128)], output_dtypes=[mx.bfloat16])[0]


# Single pass for S <= MAXS: one threadgroup per KV head (all GQA heads), bias for every
# key computed up front into threadgroup memory (bf16, as the reference table), NSG1
# simdgroups walk the keys, merge in threadgroup memory, then sink + bf16 + sigmoid gate.
_ONE = """
    constexpr float LOG2E = 1.44269504089f;
    constexpr int D = 128, G = HQ / HKV, DR = 16;
    const uint kvh = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int S = sizes[0], end = sizes[1], rot = sizes[2], start = sizes[3];
    const int qpos = end - 1;
    const float qs = scale[0] * LOG2E;

    threadgroup bfloat16_t tb[G][MAXS];        // bias by slot
    threadgroup float tm[NSG1][G], tl[NSG1][G], to[NSG1][G][D];
    for (int idx = tid; idx < G * S; idx += NSG1 * 32) {
        const int g = idx / S, j = idx % S;
        int pos = j - rot;
        pos = (pos < 0 ? pos + S : pos) + end - S;
        const int d = qpos - pos;
        float b = 0.0f;
        if (d >= 0 && d < R) {
            const device bfloat16_t* rr = r + (kvh * G + g) * DR;
            for (int i = 0; i < DR; i++) b += float(rr[i]) * float(pp[i * R + d]);
        }
        tb[g][j] = bfloat16_t(b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qv[G][4];
    for (int g = 0; g < G; g++)
        for (int e = 0; e < 4; e++) qv[g][e] = float(q[(kvh * G + g) * D + lane * 4 + e]) * qs;
    float m[G], l[G], o[G][4];
    for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.0f; for (int e = 0; e < 4; e++) o[g][e] = 0.0f; }
    const device T* kh = k + kvh * k_strides[1];
    const device T* vh = v + kvh * v_strides[1];
    for (int j = sg; j < S; j += NSG1) {
        int pos = j - rot;
        pos = (pos < 0 ? pos + S : pos) + end - S;
        const int d = qpos - pos;
        if (d < 0 || pos < start || (WINDOW > 0 && d >= WINDOW)) continue;
        const vec<T, 4> kk = *(const device vec<T, 4>*)(kh + j * k_strides[2] + lane * 4);
        const vec<T, 4> vv = *(const device vec<T, 4>*)(vh + j * v_strides[2] + lane * 4);
        for (int g = 0; g < G; g++) {
            float t = 0.0f;
            for (int e = 0; e < 4; e++) t += qv[g][e] * float(kk[e]);
            const float sc = simd_sum(t) + LOG2E * float(tb[g][j]);
            const float mn = max(m[g], sc);
            const float f = fast::exp2(m[g] - mn), p = fast::exp2(sc - mn);
            l[g] = l[g] * f + p;
            for (int e = 0; e < 4; e++) o[g][e] = o[g][e] * f + p * float(vv[e]);
            m[g] = mn;
        }
    }
    for (int g = 0; g < G; g++) {
        if (lane == 0) { tm[sg][g] = m[g]; tl[sg][g] = l[g]; }
        for (int e = 0; e < 4; e++) to[sg][g][lane * 4 + e] = o[g][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = tid; idx < G * D; idx += NSG1 * 32) {
        const int g = idx / D, dd = idx % D;
        const int h = kvh * G + g;
        const float sk = LOG2E * float(sinks[h]);
        float mm = sk;
        for (int i = 0; i < NSG1; i++) mm = max(mm, tm[i][g]);
        float ll = fast::exp2(sk - mm), oo = 0.0f;
        for (int i = 0; i < NSG1; i++) {
            if (tm[i][g] == -INFINITY) continue;
            const float f = fast::exp2(tm[i][g] - mm);
            ll += tl[i][g] * f;
            oo += to[i][g][dd] * f;
        }
        const float a = float(bfloat16_t(oo / ll));
        const float gt = float(gate[GOFF + h * D + dd]);
        out[h * D + dd] = bfloat16_t(a * (1.0f / (1.0f + metal::precise::exp(-gt))));
    }
"""

MAXS = 1024
NSG1 = 16
_k1s = None


def decode_attention_1p(q, keys, values, r, pp, sinks, gate, goff, *, scale, window, end, rot, start=0):
    """Single-pass decode attention for S <= MAXS keys. r (Hq, 16) relative states and
    pp (16, R) the relative projection (the bias is r . pp[:, d], rounded to bf16)."""
    global _k1s
    if _k1s is None:
        _k1s = mx.fast.metal_kernel(name="ink_dec_attn_1p",
                                    input_names=["q", "k", "v", "r", "pp", "sinks", "gate", "sizes", "scale"],
                                    output_names=["out"], source=_ONE, ensure_row_contiguous=False)
    Hq = q.shape[0]
    Hkv, S = keys.shape[1], keys.shape[2]
    assert S <= MAXS
    return _k1s(
        inputs=[q, keys, values, r, pp, sinks, gate, mx.array([S, end, rot, start], mx.int32),
                mx.array([scale], mx.float32)],
        template=[("T", q.dtype), ("HQ", Hq), ("HKV", Hkv), ("R", pp.shape[-1]), ("WINDOW", window),
                  ("MAXS", MAXS), ("NSG1", NSG1), ("GOFF", goff)],
        grid=(Hkv * NSG1 * 32, 1, 1), threadgroup=(NSG1 * 32, 1, 1),
        output_shapes=[(1, Hq * 128)], output_dtypes=[mx.bfloat16])[0]
