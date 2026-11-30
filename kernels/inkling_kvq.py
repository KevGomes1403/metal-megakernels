"""8-bit KV cache for Inkling's global-attention layers.

Format: symmetric int8 per 128-dim head vector with an fp32 scale, value = q * s, the
dequantized value rounded to bf16 (as the quality study's fake quantization). 8.25 bits per
value: the global cache goes from 32 KiB to 16.5 KiB per token. Sliding-window layers keep
their bf16 RotatingKVCache (fixed 1024 tokens, 168 MB in total).

Only the fused layer path (kernels/inkling_prefill.py) reads these caches; its attention
kernels take (int8 values, scales) for K and V.

    from kernels.inkling_kvq import quantize_global_caches
    cache = quantize_global_caches(make_prompt_cache(model))
"""

import mlx.core as mx
from mlx_lm.models.cache import KVCache

_QUANT = """
    // one simdgroup per (token, head) vector of 128: lane holds 4 values
    const uint vec_id = threadgroup_position_in_grid.x * (TGS / 32) + simdgroup_index_in_threadgroup;
    if (vec_id >= NV) return;
    const uint lane = thread_index_in_simdgroup;
    const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(x + size_t(vec_id) * 128 + lane * 4);
    float m = 0.0f;
    for (int e = 0; e < 4; e++) m = max(m, metal::abs(float(xv[e])));
    m = simd_max(m);
    const float s = m > 0.0f ? m / 127.0f : 1.0f;
    char4 qv;
    for (int e = 0; e < 4; e++) qv[e] = char(metal::clamp(metal::rint(float(xv[e]) / s), -127.0f, 127.0f));
    *(device char4*)(q + size_t(vec_id) * 128 + lane * 4) = qv;
    if (lane == 0) sc[vec_id] = s;
"""

_kq = None


def quantize_heads(x):
    """x (..., 128) bf16 -> (int8 (..., 128), fp32 scales (...))."""
    global _kq
    if _kq is None:
        _kq = mx.fast.metal_kernel(name="ink_kv_quant", input_names=["x"], output_names=["q", "sc"], source=_QUANT)
    nv = x.size // 128
    tgs = 256
    q, sc = _kq(inputs=[x], template=[("NV", nv), ("TGS", tgs)],
                grid=((nv + tgs // 32 - 1) // (tgs // 32) * tgs, 1, 1), threadgroup=(tgs, 1, 1),
                output_shapes=[x.shape, x.shape[:-1]], output_dtypes=[mx.int8, mx.float32])
    return q, sc


def dequantize_heads(q, sc):
    return (q.astype(mx.float32) * sc[..., None]).astype(mx.bfloat16)


class Q8KVCache(KVCache):
    """KVCache with int8 keys/values and fp32 per-(head, token) scales.
    update_and_fetch takes bf16 (B, H, L, 128) and returns ((kq, ks), (vq, vs)) views of the
    first `offset` tokens: kq (B, H, S, 128) int8, ks (B, H, S) fp32."""

    step = 256

    def __init__(self):
        super().__init__()
        self.kq = self.ks = self.vq = self.vs = None

    def update_and_fetch(self, keys, values):
        B, H, L, D = keys.shape
        prev = self.offset
        if self.kq is None or prev + L > self.kq.shape[2]:
            n = ((self.step + L - 1) // self.step) * self.step
            # four distinct arrays: slice assignment updates the Python object in place
            new = [mx.zeros((B, H, n, D), mx.int8), mx.zeros((B, H, n), mx.float32),
                   mx.zeros((B, H, n, D), mx.int8), mx.zeros((B, H, n), mx.float32)]
            if self.kq is not None:
                if prev % self.step:
                    self.kq, self.ks = self.kq[..., :prev, :], self.ks[..., :prev]
                    self.vq, self.vs = self.vq[..., :prev, :], self.vs[..., :prev]
                self.kq = mx.concatenate([self.kq, new[0]], axis=2)
                self.ks = mx.concatenate([self.ks, new[1]], axis=2)
                self.vq = mx.concatenate([self.vq, new[2]], axis=2)
                self.vs = mx.concatenate([self.vs, new[3]], axis=2)
            else:
                self.kq, self.ks, self.vq, self.vs = new
        self.offset += L
        kq, ks = quantize_heads(keys)
        vq, vs = quantize_heads(values)
        self.kq[..., prev:self.offset, :] = kq
        self.ks[..., prev:self.offset] = ks
        self.vq[..., prev:self.offset, :] = vq
        self.vs[..., prev:self.offset] = vs
        o = self.offset
        return (self.kq[..., :o, :], self.ks[..., :o]), (self.vq[..., :o, :], self.vs[..., :o])

    @property
    def keys(self):   # mlx-lm helpers read .keys for size / emptiness checks
        return self.kq

    @keys.setter
    def keys(self, v):
        pass

    @property
    def values(self):
        return self.vq

    @values.setter
    def values(self, v):
        pass

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        return n

    @property
    def state(self):
        o = self.offset
        return self.kq[..., :o, :], self.ks[..., :o], self.vq[..., :o, :], self.vs[..., :o]

    @state.setter
    def state(self, v):
        self.kq, self.ks, self.vq, self.vs = v
        self.offset = self.kq.shape[2]

    def nbytes(self):
        return sum(a.nbytes for a in (self.kq, self.ks, self.vq, self.vs)) if self.kq is not None else 0


def quantize_global_caches(cache):
    """Replace the KVCache (global layers) inside each CacheList with a Q8KVCache."""
    for c in cache:
        if type(c[0]) is KVCache and c[0].offset == 0:
            c.caches = (Q8KVCache(),) + tuple(c.caches[1:])
    return cache
