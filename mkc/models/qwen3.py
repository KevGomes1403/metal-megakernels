"""Dense decoder family (Qwen3, Qwen2 / 2.5, Llama, Mistral; affine 4-bit mlx_lm weights, head dim 128 or 64) as mkc programs. The
differences are read off the stock module: biases on the attention projections, qk-norm or none, Llama-3 rope frequencies.

`Qwen3Net` binds a model's weights and KV state to a Graph under a name prefix and emits, on demand,
  step():    one single-token decode step (embed, layers, final norm + LM head + argmax / advance),
  verify(T): a T-row forward over consecutive positions (every weight read once; rows bit-identical to single-token steps).
Several nets can live in one Graph (speculation: a draft net unrolled k times + a target net verifying k + 1 rows, one megakernel).
`Qwen3Decoder` is the plain greedy decoder: one net, GPU-side token loop.

Per layer (step): three fused rmsnorm + q4 GEMVs (q, k, v), qk-norm + RoPE + KV write, split-key attention
(two passes), o_proj (+ residual), fused rmsnorm + gate/up + SwiGLU, down (+ residual).
"""

import math

import mlx.core as mx
import numpy as np

from .. import ops_attn as A
from .. import ops_mt as M
from .. import ops_q4 as Q
from ..core import Graph

KNOBS = {"levels": 0, "gemv_rps": 1, "gemv_gs": 32, "glu_rps": 1, "glu_gs": 32, "lm_rps": 1, "lm_gs": 32, "ch": 32, "kb": 2, "act1": 16,   # tunable: bench/mkc_tune_arch.py <arch> --sweep
         "v_rps": 2, "v_glu_rps": 1, "v_act": 24, "v_tmax": 5,   # verify (T-row) GEMVs: rows per worker, active simdgroups (lanes per row follow the single-token knobs)
         "v_xf_rows": 2,              # verify passes of at most this many rows keep activations in fp32 (no per-weight unpack); larger ones
                                      # use bf16 + precomputed input sums (chunk_sums): fp32 [T, 12288] overflows L1 from T = 4
         "nsl": 0,   # > 0: attention chunks are `ch` keys, doubled while a query would have more than `nsl` of them (ops_attn.chunk_len)
         "qs": 1,    # attention items per (kv head, chunk): the GQ queries sharing a kv head are split over this many (never changes bits)
         "bal": 0,   # 1: a matrix whose width does not divide into whole 32-lane steps (K % (32 gs) != 0, e.g. K = 2560) uses fewer lanes
                     # per row (16, 8), so every lane gets the same number of steps. Changes the fp32 summation order of those matrices, in step and verify alike
         "dyn": 1, "v_dyn": 1}   # 1: GEMVs draw row groups from tickets instead of a static stride (single-token / verify ops)


def net_class(model):
    """The net that emits this language model (draft and target of a speculative pair may differ)."""
    if hasattr(model.model.layers[0].mlp, "switch_mlp"):
        from .qwen3moe import Qwen3MoeNet
        return Qwen3MoeNet
    return Qwen3Net


def decoder_class(model):
    """The plain decoder that goes with net_class(model): the reference of a speculative target."""
    if net_class(model) is Qwen3Net:
        return Qwen3Decoder
    from .qwen3moe import Qwen3MoeDecoder
    return Qwen3MoeDecoder


def is_fp16(model):
    return model.model.layers[0].self_attn.q_proj.scales.dtype == mx.float16


class Qwen3Net:
    defaults = KNOBS

    def check_mlp(self, layers):
        assert not any("bias" in L.mlp.gate_proj for L in layers), "MLP biases are not implemented"

    def bind_mlp(self, li, L, W):
        return dict(g=W(L.mlp.gate_proj, "g"), u=W(L.mlp.up_proj, "u"), d=W(L.mlp.down_proj, "d"))

    def shared(self, name, shape, dtype="bf16"):
        """A scratch tensor used by every layer: created on first use."""
        if name not in self._shared:
            self._shared[name] = self.t(name, shape, dtype)
        return self._shared[name]

    def __init__(self, g, model, cache, prefix="", max_new=256, knobs=None, slack=0):
        """Bind `model` (an mlx_lm Qwen3 Model) and its prefilled `cache` to graph `g`. KV capacity: prompt + max_new + slack (+ headroom)."""
        cfg = model.args
        assert g.fp16 == is_fp16(model), "all nets of one graph must share the 16-bit format (build the Graph with fp16=is_fp16(model))"
        kn = self.knobs = {**self.defaults, **(knobs or {})}
        self.cfg_args, self._shared = cfg, {}
        self.g, self.cfg, self.pre, self.m = g, cfg, prefix, model.model
        CH = kn["ch"]
        S = self.offset = cache[0].offset
        self.cap = -(-(S + max_new + slack + 8) // CH) * CH
        self.NSMAX = self.cap // CH + 1
        self.hq, self.hkv, self.D, self.I = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size, cfg.intermediate_size
        dh = self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        assert dh in (64, 128), "the attention ops take 64- or 128-wide heads"
        a0 = model.model.layers[0].self_attn
        rope = a0.rope
        self.qknorm = hasattr(a0, "q_norm")
        self.eps, self.lbase = cfg.rms_norm_eps, math.log2(cfg.rope_theta)
        self.freqs = getattr(rope, "_freqs", None) is not None   # rescaled rotary frequencies (Llama 3): theta_i = pos / _freqs[i]
        assert not getattr(rope, "traditional", False), "traditional rope layout is not implemented"
        assert self.freqs or (type(rope).__name__ == "RoPE" and getattr(rope, "scale", 1.0) == 1.0), f"unsupported rope: {type(rope).__name__}"
        ex = self.ex = lambda n, a, k="weight": g.external(prefix + n, a, k)
        t = self.t = lambda n, s, d="bf16", k="act": g.tensor(prefix + n, s, d, k)
        m = self.m
        emb = m.embed_tokens
        self.raw_emb = not hasattr(emb, "scales")   # an unquantized embedding table
        assert not (self.raw_emb and cfg.tie_word_embeddings), "a tied, unquantized embedding as LM head is not implemented"
        self.E = (ex("emb.w", emb.weight),) if self.raw_emb else (ex("emb.w", emb.weight), ex("emb.s", emb.scales), ex("emb.b", emb.biases))
        lm = emb if cfg.tie_word_embeddings else model.lm_head
        self.LM = self.E if cfg.tie_word_embeddings else (ex("lm.w", lm.weight), ex("lm.s", lm.scales), ex("lm.b", lm.biases))
        self.norm = ex("norm", m.norm.weight)
        self.fq = None
        if self.freqs:
            fq = (1.0 / rope._freqs).astype(mx.float32)
            mx.eval(fq)
            self.fq = ex("rope.fq", fq)
        self.check_mlp(m.layers)
        self.W = []
        self.kv = []
        for li, L in enumerate(m.layers):
            a = L.self_attn
            W = lambda lin, n: (ex(f"{li}.{n}.w", lin.weight), ex(f"{li}.{n}.s", lin.scales), ex(f"{li}.{n}.b", lin.biases))
            self.W.append(dict(q=W(a.q_proj, "q"), k=W(a.k_proj, "k"), v=W(a.v_proj, "v"), o=W(a.o_proj, "o"),
                               ln1=ex(f"{li}.ln1", L.input_layernorm.weight), ln2=ex(f"{li}.ln2", L.post_attention_layernorm.weight),
                               **self.bind_mlp(li, L, W),
                               qn=ex(f"{li}.qn", a.q_norm.weight) if self.qknorm else self.norm, kn=ex(f"{li}.kn", a.k_norm.weight) if self.qknorm else self.norm,
                               bias={n: ex(f"{li}.{n}.bias", lin.bias) for n, lin in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("o", a.o_proj)) if "bias" in lin}))
            self.kv.append((t(f"{li}.kc", (self.hkv, self.cap, dh), "bf16", "state"), t(f"{li}.vc", (self.hkv, self.cap, dh), "bf16", "state")))
        for li, c in enumerate(cache):   # state from the stock cache (after the prefill)
            for dst, src in zip(self.kv[li], (c.keys, c.values)):
                full = mx.zeros((self.hkv, self.cap, dh), src.dtype)
                full[:, :S] = src[0, :, :S]
                mx.eval(full)
                dst.array = full
        hq, hkv, D, I, NSMAX = self.hq, self.hkv, self.D, self.I, self.NSMAX
        self.sc = dict(h=t("h", (D,)), qb=t("qb", (hq * dh,)), kb=t("kb", (hkv * dh,)), vb=t("vb", (hkv * dh,)), qo=t("qo", (hq * dh,)), ao=t("ao", (hq * dh,)),
                       act=t("act", (I,)), po=t("po", (hq, NSMAX, dh), "f32"), pm=t("pm", (hq, NSMAX), "f32"), pl=t("pl", (hq, NSMAX), "f32"))
        self.nwork = g.G * kn["act1"] * (32 // self.gs("lm", self.D))
        self.part = t("part", (2 * self.nwork,), "f32")
        self.h = self.sc["h"]
        self.verify_nwork = {}

    def rope_kw(self):
        return {"fq": self.fq} if self.freqs else {}

    def gs(self, kind, K):
        """Lanes per row of a `kind` (gemv | glu | lm) matrix of width K: this fixes the summation order, so step and verify share it."""
        g = self.knobs[f"{kind}_gs"]
        while self.knobs["bal"] and g > 8 and K % (32 * g):
            g //= 2
        return g

    # -------------------------------------------------------------- the MLP block (adapters with another one override these)
    def mlp_step(self, li, W, st, dk):
        g, kn, D, I, h, act = self.g, self.knobs, self.D, self.I, self.sc["h"], self.sc["act"]
        dy = bool(kn["dyn"])
        wg, wu, wd = W["g"], W["u"], W["d"]
        g.emit(Q.glu_q4(D, rps=kn["glu_rps"], gs=self.gs("glu", D), dyn=dy), wg=wg[0], sg=wg[1], bg=wg[2], wu=wu[0], su=wu[1], bu=wu[2], x=h, nw=W["ln2"], y=act, n=I, eps=self.eps, note=f"L{li}", **dk)
        g.emit(Q.gemv_q4(I, residual=True, rps=kn["gemv_rps"], gs=self.gs("gemv", I), dyn=dy), w=wd[0], sc=wd[1], bi=wd[2], x=act, y=h, n=D, note=f"L{li} down", **dk)

    def mlp_verify(self, li, W, T, st, h, xf, mt, sums):
        g, D, I = self.g, self.D, self.I
        xt = "f32" if xf else "bf16"
        xn, act = self.shared(f"v{T}.xn", (T * D,), xt), self.shared(f"v{T}.act", (T * I,), xt)
        g.emit(M.rmsnorm_mt(D, T, xf), x=h, nw=W["ln2"], y=xn, eps=self.eps, note=f"v L{li} ln2")
        wg, wu, wd = W["g"], W["u"], W["d"]
        g.emit(mt(D, "glu", y32=xf), w0=wg[0], s0=wg[1], b0=wg[2], w1=wu[0], s1=wu[1], b1=wu[2], x=xn, y=act, n=I, note=f"v L{li} glu", **sums(xn, D, "xs3"))
        g.emit(mt(I, "residual"), w0=wd[0], s0=wd[1], b0=wd[2], x=act, y=h, n=D, note=f"v L{li} down", **sums(act, I, "xs4"))

    # -------------------------------------------------------------- single-token step
    def step(self, st, out, lm=True, loop=False):
        """Emit one decode step: token st[1] at position st[0]. lm: also final norm + LM head + argmax (appends to out[st[2]], advances st)."""
        g, kn, sc = self.g, self.knobs, self.sc
        Q.ACT = kn["act1"]
        dy = bool(kn["dyn"])
        dk = dict(st=st) if dy else {}
        hq, hkv, D, I, eps, dh = self.hq, self.hkv, self.D, self.I, self.eps, self.dh
        h, qb, kb, vb, qo, ao, act = sc["h"], sc["qb"], sc["kb"], sc["vb"], sc["qo"], sc["ao"], sc["act"]
        E = self.E
        if self.raw_emb:
            g.emit(Q.embed_raw(D), w=E[0], st=st, y=h, note="embed")
        else:
            g.emit(Q.embed_q4(D), w=E[0], sc=E[1], bi=E[2], st=st, y=h, note="embed")
        for li, (kc, vc) in enumerate(self.kv):
            W = self.W[li]
            for nm, y, n in (("q", qb, hq * dh), ("k", kb, hkv * dh), ("v", vb, hkv * dh)):
                w = W[nm]
                bz = {"bz": W["bias"][nm]} if nm in W["bias"] else {}
                g.emit(Q.gemv_q4(D, norm=True, rps=kn["gemv_rps"], gs=self.gs("gemv", D), dyn=dy, bias=bool(bz)), w=w[0], sc=w[1], bi=w[2], x=h, nw=W["ln1"], y=y, n=n, eps=eps, note=f"L{li} {nm}", **dk, **bz)
            g.emit(A.qkv_post(hq, hkv, self.qknorm, self.freqs, dh), qb=qb, kb=kb, vb=vb, qn=W["qn"], kn=W["kn"], st=st, qo=qo, kc=kc, vc=vc, cap=self.cap, eps=eps, lbase=self.lbase, note=f"L{li}", **self.rope_kw())
            g.emit(A.attn_p1(hq, hkv, kn["ch"], kn["kb"], kn["nsl"], kn["qs"], dh), q=qo, kc=kc, vc=vc, st=st, po=sc["po"], pm=sc["pm"], pl=sc["pl"], cap=self.cap, NSMAX=self.NSMAX, note=f"L{li}")
            g.emit(A.attn_p2(hq, kn["ch"], kn["nsl"], dh), po=sc["po"], pm=sc["pm"], pl=sc["pl"], st=st, out=ao, NSMAX=self.NSMAX, note=f"L{li}")
            w = W["o"]
            bz = {"bz": W["bias"]["o"]} if "o" in W["bias"] else {}
            g.emit(Q.gemv_q4(hq * dh, residual=True, rps=kn["gemv_rps"], gs=self.gs("gemv", hq * dh), dyn=dy, bias=bool(bz)), w=w[0], sc=w[1], bi=w[2], x=ao, y=h, n=D, note=f"L{li} o_proj", **dk, **bz)
            self.mlp_step(li, W, st, dk)
        if lm:
            LM = self.LM
            g.emit(Q.lmhead_q4(D, rps=kn["lm_rps"], gs=self.gs("lm", D), dyn=dy), w=LM[0], sc=LM[1], bi=LM[2], x=h, nw=self.norm, part=self.part, n=self.cfg.vocab_size, eps=eps, note="lm_head", **dk)
            g.emit(Q.ARGMAX_ADVANCE, part=self.part, st=st, out=out, np_=self.nwork, note="argmax + advance")

    # -------------------------------------------------------------- T-row verify
    def verify(self, T, st, dt, lm_from=0):
        """Emit a T-row forward: row 0 = token st[1] at position st[0], row t >= 1 = token dt[t - 1] at st[0] + t. Writes KV for all T positions.
        Returns (part, np_): LM-head partials [T - lm_from, 2 np_] of rows lm_from .. T - 1 (for spec_accept / draft_head)."""
        g, kn = self.g, self.knobs
        # the FMA GEMVs spill registers at T >= 6 (bandwidth 62 -> 27 GB/s measured, bench/mkc_mt_micro.py) and are ALU-bound from T = 4;
        # larger T needs a tensor-unit (simdgroup_matrix) GEMV, which is not bit-identical to the single-token path
        assert T <= kn["v_tmax"], f"verify rows T={T} > v_tmax={kn['v_tmax']}: see the comment in Qwen3Net.verify"
        Q.ACT = kn["act1"]
        hq, hkv, D, I, eps, NSMAX, dh = self.hq, self.hkv, self.D, self.I, self.eps, self.NSMAX, self.dh
        t = lambda n, s, d="bf16": self.t(f"v{T}.{n}", s, d)
        xf = T <= kn["v_xf_rows"]
        xt = "f32" if xf else "bf16"
        h, xn = t("h", (T * D,)), self.shared(f"v{T}.xn", (T * D,), xt)
        qb, kb, vb, qo = t("qb", (T * hq * dh,)), t("kb", (T * hkv * dh,)), t("vb", (T * hkv * dh,)), t("qo", (T * hq * dh,))
        ao = t("ao", (T * hq * dh,), xt)
        po, pm, pl = t("po", (T * hq, NSMAX, dh), "f32"), t("pm", (T * hq, NSMAX), "f32"), t("pl", (T * hq, NSMAX), "f32")
        # lanes per row (gs) fixes the fp32 summation order, so each verify GEMV uses the gs of its single-token counterpart (bit-identical rows);
        # rows per worker (rps) and active simdgroups only change the work distribution and are free
        rps, va = kn["v_rps"], kn["v_act"]
        fam = {"plain": "gemv", "residual": "gemv", "glu": "glu", "lm": "lm"}
        xs_on = not xf
        mt = lambda K, kind="plain", **kw: M.gemv_mt(K, T, kind, self.gs(fam[kind], K), va, kn["v_glu_rps"] if kind == "glu" else rps, dyn=bool(kn["v_dyn"]), xs=xs_on, xf=xf, **kw)

        def sums(x, K, name):
            """xs kwargs for the GEMVs reading x [T, K] (emits the chunk_sums instruction that fills them)."""
            if not xs_on:
                return {}
            s = t(name, (T * K // 32,), "f32")
            g.emit(M.chunk_sums(K, T, xf), x=x, xs=s, note="v sums")
            return {"xs": s}
        E = self.E
        if self.raw_emb:
            g.emit(M.embed_raw_mt(D, T), w=E[0], st=st, dt=dt, y=h, note="v embed")
        else:
            g.emit(M.embed_mt(D, T), w=E[0], sc=E[1], bi=E[2], st=st, dt=dt, y=h, note="v embed")
        for li, (kc, vc) in enumerate(self.kv):
            W = self.W[li]
            g.emit(M.rmsnorm_mt(D, T, xf), x=h, nw=W["ln1"], y=xn, eps=eps, note=f"v L{li} ln1")
            xk = sums(xn, D, "xs1")
            for nm, y, n in (("q", qb, hq * dh), ("k", kb, hkv * dh), ("v", vb, hkv * dh)):
                w = W[nm]
                bz = {"bz": W["bias"][nm]} if nm in W["bias"] else {}
                g.emit(mt(D, bias=bool(bz)), w0=w[0], s0=w[1], b0=w[2], x=xn, y=y, n=n, note=f"v L{li} {nm}", **xk, **bz)
            g.emit(M.qkv_post_mt(hq, hkv, T, self.qknorm, self.freqs, dh), qb=qb, kb=kb, vb=vb, qn=W["qn"], kn=W["kn"], st=st, qo=qo, kc=kc, vc=vc, cap=self.cap, eps=eps, lbase=self.lbase, note=f"v L{li}", **self.rope_kw())
            g.emit(M.attn_p1_mt(hq, hkv, T, kn["ch"], kn["kb"], kn["nsl"], kn["qs"], dh), q=qo, kc=kc, vc=vc, st=st, po=po, pm=pm, pl=pl, cap=self.cap, NSMAX=NSMAX, note=f"v L{li}")
            g.emit(M.attn_p2_mt(hq, T, kn["ch"], xf, kn["nsl"], dh), po=po, pm=pm, pl=pl, st=st, out=ao, NSMAX=NSMAX, note=f"v L{li}")
            w = W["o"]
            bz = {"bz": W["bias"]["o"]} if "o" in W["bias"] else {}
            g.emit(mt(hq * dh, "residual", bias=bool(bz)), w0=w[0], s0=w[1], b0=w[2], x=ao, y=h, n=D, note=f"v L{li} o_proj", **sums(ao, hq * dh, "xs2"), **bz)
            self.mlp_verify(li, W, T, st, h, xf, mt, sums)
        g.emit(M.rmsnorm_mt(D, T, xf), x=h, nw=self.norm, y=xn, eps=eps, note="v final norm")
        nwork = g.G * va * (32 // self.gs("lm", D))
        TL = T - lm_from
        part = t("part", (TL * 2 * nwork,), "f32")
        LM = self.LM
        op = M.gemv_mt(D, TL, "lm", self.gs("lm", D), va, rps, dyn=bool(kn["v_dyn"]), xs=xs_on, xf=xf)
        xlm = {"xs": sums(xn, D, "xs5")["xs"].view(lm_from * D // 32, TL * D // 32)} if xs_on else {}
        g.emit(op, w0=LM[0], s0=LM[1], b0=LM[2], x=xn.view(lm_from * D, TL * D), part=part, n=self.cfg.vocab_size, note="v lm_head", **xlm)
        return part, nwork


class Qwen3Decoder:
    NET = Qwen3Net

    def __init__(self, model, cache, max_new=256, G=10, TPG=1024, knobs=None, **gopts):
        gopts.setdefault("schedule", "levels" if (knobs or {}).get("levels", self.NET.defaults["levels"]) else "none")
        gopts.setdefault("fp16", is_fp16(model))
        g = self.g = Graph("qwen3", G=G, TPG=TPG, **gopts)
        self.net = net = self.NET(g, model, cache, "", max_new, knobs)
        self.cfg, self.max_new, self.cap, self.knobs, self.kv = net.cfg, max_new, net.cap, net.knobs, net.kv
        self.offset = self.pos0 = net.offset
        self.st = g.tensor("st", (8,), "i32", "state")
        self.out = g.tensor("out", (max_new + 8,), "u32", "state")
        self.h = net.h
        net.step(self.st, self.out)
        g.loop(1, stop=(self.st, 2, 1 << 30))
        mx.set_wired_limit(min(24 << 30, mx.device_info()["max_recommended_working_set_size"]))
        self.prog = g.compile()

    def run(self, token, n):
        """Decode n tokens from `token` (the next input) in one launch; returns the generated ids."""
        assert n <= self.max_new
        st = np.array(self.st.array, copy=False)
        st[0], st[1], st[2] = self.offset, token, 0
        self.prog.run(iters=n, stop_limit=n)
        self.offset += n
        return np.array(self.out.array)[:n].tolist()
