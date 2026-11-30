"""DSpark speculative decoding for Inkling-2-Mini in MLX (greedy).

Reference: llama.cpp src/models/dflash.cpp, dspark.cpp, common/speculative.cpp and the
--dspark converter (conversion/inkling2.py). The drafter is mtp.safetensors (bf16):
  - context K/V: each draft layer l mixes the target features of every committed token,
    rms_norm(sum_k softmax(fuse_weight)[l, k] * F_k) * dflare_norm, then k/v_proj_ctx
  - target features F: inputs of layer visits 5, 23, 41 and the final norm output (id 48)
  - block [anchor, mask x 7] at positions n..n+7, non-causal attention over the context
    (sliding layers: the 1024 positions before the anchor) plus the block
  - logits of slots 1..7 = target lm head + Markov bias, chained greedily:
    RNN over [state, markov_w1[prev], hidden_i, f_rnn], bias = (unembed @ hidden_out)(m),
    then the target softcap. f_rnn = the Markov mix of the features of token n-1
Verify runs the target on the block, the caches roll back to the accepted prefix:
KV caches are cut, short-conv states are taken from the conv input windows of the verify.
"""

import math

import mlx.core as mx

from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.inkling2 import layers as Lm

TAPS = (5, 23, 41)          # layer visit inputs; the 4th feature is the final norm output
EPS = 1e-6


# ---- target ------------------------------------------------------------------------

class ConvRecorder:
    """Keeps the conv input windows of one forward, so the conv states can roll back."""

    def __init__(self):
        self.windows = None
        self._orig = Lm._conv_state

    def __enter__(self):
        self.windows = []

        def rec(window, lengths, n):
            self.windows.append(window)
            return self._orig(window, lengths, n)

        Lm._conv_state = rec
        return self

    def __exit__(self, *exc):
        Lm._conv_state = self._orig


def target_forward(model, tokens, cache, logit_rows=None):
    """tokens [1, L]. Returns (logits [rows, V] f32, features [L, 4, D])."""
    lm = model.model.language_model
    args = lm.args
    h = lm.embed(tokens)
    dtype = h.dtype
    core, passes = args.loop_core, args.loop_config["num_passes"]
    feats, visit, caches = {}, 0, iter(cache)

    def run(layers, h, bs, bank=None):
        nonlocal visit
        for i, layer in enumerate(layers):
            if visit in TAPS:
                feats[visit] = h
            msgs = None if bank is None else lm.message_input(bank, i)
            h, bs = layer(h, bs, cache=next(caches), conv_mask=None, messages=msgs)
            visit += 1
        return h, bs

    prelude = run(lm.layers[: core.start], h, None)
    h, bs = prelude
    for p in range(passes):
        bank = None
        if p > 0:
            bank = (bs[prelude[1].shape[0] + 1:], Lm.unweighted_rms_norm(h.astype(mx.float32)))
            h, bs = prelude
        h, bs = run(lm.layers[core.start: core.stop], h, bs, bank)
    h, bs = run(lm.layers[core.stop:], h, bs)
    assert visit == 48
    h = lm.final_input(bs, Lm.unweighted_rms_norm(h.astype(mx.float32)))[..., 0, :]
    h = lm.norm(h).astype(dtype)
    F = mx.stack([feats[TAPS[0]], feats[TAPS[1]], feats[TAPS[2]], h], axis=2)[0]
    rows = h[0] if logit_rows is None else h[0, logit_rows]
    return target_logits(model, rows), F


def target_logits(model, h):
    t = model.args.text
    logits = model.lm_head(h).astype(mx.float32)
    logits = mx.tanh(logits / t.final_logit_softcapping) * t.final_logit_softcapping
    return logits[..., : t.unpadded_vocab_size]


def rollback(cache, windows, n_keep, n_new):
    """Keep the first n_keep of the n_new tokens of the last forward."""
    n_drop = n_new - n_keep
    it = iter(windows)
    for c in cache:
        kv, conv = c[0], c[1]
        if n_drop:
            if isinstance(kv, RotatingKVCache) and kv._idx != kv.keys.shape[2]:
                # a one-token update writes in place; undo it while the buffer has not wrapped
                assert n_new == 1 and kv.offset <= kv.max_size and kv._idx >= n_drop
                kv.offset -= n_drop
                kv._idx -= n_drop
            elif isinstance(kv, RotatingKVCache):
                # a multi-token update leaves the buffer in temporal order
                kv.keys = kv.keys[..., : kv._idx - n_drop, :]
                kv.values = kv.values[..., : kv._idx - n_drop, :]
                kv.offset -= n_drop
                kv._idx = kv.keys.shape[2]
            else:
                assert isinstance(kv, KVCache)
                kv.trim(n_drop)
        for i in range(4):
            w = next(it)
            if n_drop:
                conv[i] = w[:, n_keep: n_keep + w.shape[1] - n_new]
    assert next(it, None) is None


# ---- drafter -----------------------------------------------------------------------

class DSparkDrafter:
    def __init__(self, path, model, cfg):
        w = mx.load(str(path))
        self.cfg = cfg
        self.model = model
        self.n_layers = cfg["num_hidden_layers"]
        self.block = cfg["block_size"]
        self.window = cfg["sliding_window_size"]
        self.local = set(cfg["local_layer_ids"])
        self.H, self.HKV, self.HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.theta = float(cfg["rope_theta"])
        self.R = cfg["markov_rank"]
        assert list(cfg["target_layer_ids"]) == [*TAPS, 48]
        self.alpha = mx.softmax(w["fuse_weight"].astype(mx.float32), axis=-1)   # [layers + 1, 4]
        self.L = [{k[len(f"layers.{i}."):]: v for k, v in w.items() if k.startswith(f"layers.{i}.")}
                  for i in range(self.n_layers)]
        self.mask_embed = w["mask_embed"]
        self.norm = w["norm"] if "norm" in w else w["norm.weight"]
        mh = "markov_head."
        self.w1 = w[mh + "markov_w1.weight"]                          # [V_pad, R]
        self.rnn_w = w[mh + "rnn_proj.weight"].astype(mx.float32)     # [3R, 2R + 2D]
        self.rnn_b = w[mh + "rnn_proj.bias"].astype(mx.float32)
        self.ctx_norm = w[mh + "dflare_norm.weight"]
        V = model.args.text.unpadded_vocab_size
        # markov_w2 = unembed @ hidden_out, as the converter folds it (f32, in row chunks)
        ho_w = w[mh + "hidden_out.weight"].astype(mx.float32)
        ho_b = w[mh + "hidden_out.bias"].astype(mx.float32)
        w2, b2 = [], []
        for r in range(0, V, 16384):
            u = model.lm_head.weight[r: min(r + 16384, V)].astype(mx.float32)
            w2.append((u @ ho_w).astype(mx.bfloat16))
            b2.append(u @ ho_b)
            mx.eval(w2[-1], b2[-1])
        self.w2, self.b2 = mx.concatenate(w2), mx.concatenate(b2)                    # [V, R], [V]
        mx.eval(self.alpha, self.rnn_w, self.rnn_b, self.w2, self.b2)
        self.reset()

    def reset(self):
        self.kv = [KVCache() for _ in range(self.n_layers)]
        self.f_rnn = None
        self.n_ctx = 0

    def _rope(self, x, offset):
        return mx.fast.rope(x, self.HD, traditional=False, base=self.theta, scale=1.0, offset=offset)

    def _mix(self, F, k, norm):
        a = self.alpha[k][None, :, None]
        return mx.fast.rms_norm((F.astype(mx.float32) * a).sum(axis=1), norm, EPS)

    def inject(self, F, pos0):
        """Context K/V of committed tokens: F [L, 4, D] at positions pos0..pos0+L-1."""
        assert pos0 == self.n_ctx
        L = F.shape[0]
        for i, lw in enumerate(self.L):
            x = self._mix(F, i, lw["dflare_norm.weight"]).astype(mx.bfloat16)
            k = (x @ lw["self_attn.k_proj_ctx.weight"].T).reshape(1, L, self.HKV, self.HD)
            k = mx.fast.rms_norm(k, lw["self_attn.k_norm_ctx.weight"], EPS).transpose(0, 2, 1, 3)
            v = (x @ lw["self_attn.v_proj_ctx.weight"].T).reshape(1, L, self.HKV, self.HD).transpose(0, 2, 1, 3)
            self.kv[i].update_and_fetch(self._rope(k, pos0), v)
        self.f_rnn = self._mix(F[-1:], self.n_layers, self.ctx_norm)[0]     # [D] f32
        self.n_ctx += L

    def draft(self, anchor, n, nd=None):
        """anchor: [1] int at position n (= n_ctx). Returns the first nd (default 7) greedy draft
        tokens (lazy). The Markov chain is sequential, so it stops after nd steps."""
        assert n == self.n_ctx
        B = self.block
        lm = self.model.model.language_model
        x = mx.concatenate([lm.embed(anchor[None]), mx.broadcast_to(self.mask_embed, (1, B - 1, self.mask_embed.shape[0]))], axis=1)
        for i, lw in enumerate(self.L):
            h = mx.fast.rms_norm(x, lw["input_layernorm.weight"], EPS)
            q = (h @ lw["self_attn.q_proj.weight"].T).reshape(1, B, self.H, self.HD)
            k = (h @ lw["self_attn.k_proj.weight"].T).reshape(1, B, self.HKV, self.HD)
            v = (h @ lw["self_attn.v_proj.weight"].T).reshape(1, B, self.HKV, self.HD).transpose(0, 2, 1, 3)
            q = self._rope(mx.fast.rms_norm(q, lw["self_attn.q_norm.weight"], EPS).transpose(0, 2, 1, 3), n)
            k = self._rope(mx.fast.rms_norm(k, lw["self_attn.k_norm.weight"], EPS).transpose(0, 2, 1, 3), n)
            ck, cv = self.kv[i].keys_and_values() if n else (None, None)
            if ck is not None:
                if i in self.local:
                    ck, cv = ck[..., -self.window:, :], cv[..., -self.window:, :]
                k, v = mx.concatenate([ck, k], axis=2), mx.concatenate([cv, v], axis=2)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.HD ** -0.5)
            x = x + o.transpose(0, 2, 1, 3).reshape(1, B, -1) @ lw["self_attn.o_proj.weight"].T
            h = mx.fast.rms_norm(x, lw["post_attention_layernorm.weight"], EPS)
            g = h @ lw["mlp.gate_proj.weight"].T
            u = h @ lw["mlp.up_proj.weight"].T
            x = x + (g * mx.sigmoid(g) * u) @ lw["mlp.down_proj.weight"].T
        hid = mx.fast.rms_norm(x, self.norm, EPS)[0]                       # [B, D]
        nd = B - 1 if nd is None else nd
        base = self.model.lm_head(hid[1:nd + 1]).astype(mx.float32)[:, : self.w2.shape[0]]
        cap = self.model.args.text.final_logit_softcapping
        R = self.R
        state = mx.zeros((R,), mx.float32)
        prev = anchor
        out = []
        for j in range(nd):
            joint = mx.concatenate([state, self.w1[prev[0]].astype(mx.float32),
                                    hid[j + 1].astype(mx.float32), self.f_rnn])
            jo = self.rnn_w @ joint + self.rnn_b
            gate, cand = mx.sigmoid(jo[:R]), mx.tanh(jo[R: 2 * R])
            state = cand + gate * (state - cand)
            m = mx.tanh(jo[2 * R:])
            bias = (self.w2 @ m.astype(mx.bfloat16)).astype(mx.float32) + self.b2
            col = base[j] + bias
            col = mx.tanh(col / cap) * cap
            prev = mx.argmax(col, keepdims=True).astype(mx.int32)
            out.append(prev)
        return mx.concatenate(out)


# ---- generation --------------------------------------------------------------------

def prefill(model, drafter, prompt, cache, chunk=2048):
    """Returns the first sampled token [1] (the first anchor)."""
    for s in range(0, len(prompt), chunk):
        toks = mx.array(prompt[s: s + chunk])[None]
        logits, F = target_forward(model, toks, cache, logit_rows=slice(-1, None))
        state = [logits, *(x for c in cache for x in (c[0].keys, *c[1].cache))]
        if drafter is not None:
            drafter.inject(F, s)
            state += [drafter.f_rnn, *(kv.keys for kv in drafter.kv), *(kv.values for kv in drafter.kv)]
        mx.eval(state)
    return mx.argmax(logits[-1:], axis=-1).astype(mx.int32)


KV8 = False   # int8 global-layer KV cache (kernels/inkling_kvq.py; needs the fused path)


def _new_cache(model):
    cache = model.make_cache()
    if KV8:
        from kernels.inkling_kvq import quantize_global_caches
        quantize_global_caches(cache)
    return cache


def generate_dspark(model, drafter, prompt, max_tokens, eos=(), K=7):
    """Greedy DSpark. Returns (tokens, per-round accepted counts, prefill s, decode s)."""
    import time
    cache = _new_cache(model)
    drafter.reset()
    t0 = time.perf_counter()
    anchor = prefill(model, drafter, prompt, cache)
    mx.eval(anchor)
    t1 = time.perf_counter()
    n = len(prompt)
    out, rounds = [anchor.item()], []
    while len(out) < max_tokens and out[-1] not in eos:
        drafts = drafter.draft(anchor, n, K)
        block = mx.concatenate([anchor, drafts])[None]
        with ConvRecorder() as rec:
            logits, F = target_forward(model, block, cache)
        preds = mx.argmax(logits, axis=-1).astype(mx.int32)
        mx.eval(drafts, preds, F, *rec.windows)
        d, p = drafts.tolist(), preds.tolist()
        a = 0
        while a < K and d[a] == p[a]:
            a += 1
        rollback(cache, rec.windows, a + 1, K + 1)
        drafter.inject(F[: a + 1], n)
        new = d[:a] + [p[a]]
        rounds.append(a)
        out += new
        n += a + 1
        anchor = mx.array([p[a]], mx.int32)
    t2 = time.perf_counter()
    for i, t in enumerate(out):
        if t in eos:
            out = out[: i + 1]
            break
    return out[:max_tokens], rounds, t1 - t0, t2 - t1


def generate_plain(model, prompt, max_tokens, eos=()):
    import time
    cache = _new_cache(model)
    t0 = time.perf_counter()
    tok = prefill(model, None, prompt, cache)
    mx.eval(tok)
    t1 = time.perf_counter()
    out = [tok.item()]
    while len(out) < max_tokens and out[-1] not in eos:
        logits, _ = target_forward(model, tok[None], cache)
        tok = mx.argmax(logits, axis=-1).astype(mx.int32)
        out.append(tok.item())
    return out, t1 - t0, time.perf_counter() - t1
