"""gpt-oss (20B / 120B family) as an mkc program: batch-1 greedy decode.

Per layer: attention (biased q/k/v/o affine-4bit projections, head dim 64, 64 q / 8 kv heads, YaRN rope, per-head sink logits,
alternating sliding-window (128) and full layers) then a 32-expert top-4 MoE (8-bit affine router with bias, MXFP4 experts with
biases, clamped SwiGLU). The program: embed, 24 layers, final norm + LM head + argmax, GPU-side loop.
"""

import math

import mlx.core as mx
import numpy as np

from .. import ops_gptoss as G_
from .. import ops_q4 as Q
from .. import ops_q35 as N
from ..core import Graph

KNOBS = {"levels": 0, "gemv_rps": 1, "gemv_gs": 16, "lm_rps": 1, "lm_gs": 16, "moe_gs": 16, "ch": 32, "kb": 4, "gsplit": 4, "act1": 16, "dyn": 1}


def _chrono(c, S):
    """(keys, values) [1, hkv, L, hd] of a stock cache in chronological order and the absolute position of the first one."""
    if hasattr(c, "_temporal_order"):
        k, v = c._temporal_order(c.keys), c._temporal_order(c.values)
    else:
        k, v = c.keys[..., :c.offset, :], c.values[..., :c.offset, :]
    return k, v, S - k.shape[2]


class GptOssDecoder:
    def __init__(self, model, cache, max_new=256, G=10, TPG=1024, knobs=None, only_layer=None, h_in=None, **gopts):
        m, cfg = model.model, model.args
        kn = self.knobs = {**KNOBS, **(knobs or {})}
        CH = kn["ch"]
        D, hq, hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        E, TK, I = cfg.num_local_experts, cfg.num_experts_per_tok, cfg.intermediate_size
        self.cfg, self.max_new, self.only_layer = cfg, max_new, only_layer
        S = cache[m.ga_idx].offset
        self.offset = S
        self.cap = -(-(S + max_new + 8) // CH) * CH
        NSMAX = self.cap // CH + 1
        gopts.setdefault("schedule", "levels" if kn["levels"] else "none")
        g = self.g = Graph("gptoss", G=G, TPG=TPG, **gopts)
        ex = g.external
        t = lambda n, s, d="bf16": g.tensor(n, s, d, "act")
        self.st = g.tensor("st", (8,), "i32", "state")
        self.out = g.tensor("out", (max_new + 8,), "u32", "state")
        self.ctr = g.tensor("ctr", (4096,), "u32", "state")
        self._cid = 0
        Q.ACT = kn["act1"]
        eps = cfg.rms_norm_eps
        h = self.h = ex("h", mx.array(h_in.reshape(-1)), "io") if h_in is not None else t("h", (D,))
        xn = t("xn", (D,))
        sc = self.sc = dict(qb=t("qb", (hq * hd,)), kb=t("kb", (hkv * hd,)), vb=t("vb", (hkv * hd,)), qo=t("qo", (hq * hd,)), ao=t("ao", (hq * hd,)),
                            po=t("po", (hq, NSMAX, hd), "f32"), pm=t("pm", (hq, NSMAX), "f32"), pl=t("pl", (hq, NSMAX), "f32"),
                            lg=t("lg", (E,)), idx=t("idx", (TK,), "u32"), wts=t("wts", (TK,), "f32"),
                            act=t("act", (TK * I,)), ys=t("ys", (TK, D)))
        nwork = G * kn["act1"] * (32 // kn["lm_gs"])
        part = t("part", (2 * nwork,), "f32")
        rope0 = m.layers[0].self_attn.rope
        invf = ex("invf", (1.0 / rope0._freqs).astype(mx.float32))
        mscale = float(mx.array(rope0.mscale, dtype=mx.bfloat16))   # MLX scales q, k by the bf16-rounded mscale

        def dy(on=True):
            if not (kn["dyn"] and on):
                return False, {}
            self._cid += 1
            return True, dict(ctr=self.ctr.view(self._cid - 1, 1), st=self.st)

        def lin(K, mod, name, x, y, n, norm=None, res=False):
            d_, dk_ = dy()
            kw = dict(w=ex(f"{name}.w", mod.weight), sc=ex(f"{name}.s", mod.scales), bi=ex(f"{name}.b", mod.biases), x=x, y=y, n=n, **dk_)
            if "bias" in mod:
                kw["bz"] = ex(f"{name}.bz", mod.bias)
            if norm is not None:
                kw.update(nw=norm, eps=eps)
            g.emit(Q.gemv_q4(K, norm=norm is not None, residual=res, rps=kn["gemv_rps"], gs=kn["gemv_gs"], dyn=d_, bias="bias" in mod), note=name, **kw)

        if only_layer is None:
            E_ = (ex("emb.w", m.embed_tokens.weight), ex("emb.s", m.embed_tokens.scales), ex("emb.b", m.embed_tokens.biases))
            g.emit(Q.embed_q4(D), w=E_[0], sc=E_[1], bi=E_[2], st=self.st, y=h, note="embed")
        self.state = {}
        for li, L in enumerate(m.layers):
            if only_layer is not None and li != only_layer:
                continue
            a, mlp = L.self_attn, L.mlp
            ln1, ln2 = ex(f"{li}.ln1", L.input_layernorm.weight), ex(f"{li}.ln2", L.post_attention_layernorm.weight)
            kc, vc = g.tensor(f"{li}.kc", (hkv, self.cap, hd), "bf16", "state"), g.tensor(f"{li}.vc", (hkv, self.cap, hd), "bf16", "state")
            k0, v0, p0 = _chrono(cache[li], S)
            for dst, src in ((kc, k0), (vc, v0)):
                arr = mx.zeros((hkv, self.cap, hd), mx.bfloat16)
                arr[:, p0:S] = src[0]
                mx.eval(arr)
                dst.array = arr
            self.state[li] = (kc, vc)
            win = cfg.sliding_window if m.layer_types[li] == "sliding_attention" else 0
            lin(D, a.q_proj, f"{li}.q", h, sc["qb"], hq * hd, ln1)
            lin(D, a.k_proj, f"{li}.k", h, sc["kb"], hkv * hd, ln1)
            lin(D, a.v_proj, f"{li}.v", h, sc["vb"], hkv * hd, ln1)
            g.emit(G_.qkv_rope(hq, hkv, hd), qb=sc["qb"], kb=sc["kb"], vb=sc["vb"], invf=invf, st=self.st, qo=sc["qo"], kc=kc, vc=vc,
                   cap=self.cap, mscale=mscale, note=f"L{li}")
            g.emit(G_.attn_p1(hq, hkv, hd, CH, kn["kb"], kn["gsplit"]), q=sc["qo"], kc=kc, vc=vc, st=self.st, po=sc["po"], pm=sc["pm"], pl=sc["pl"],
                   cap=self.cap, NSMAX=NSMAX, win=win, note=f"L{li} {'swa' if win else 'full'}")
            g.emit(G_.attn_p2(hq, hd, CH), po=sc["po"], pm=sc["pm"], pl=sc["pl"], sinks=ex(f"{li}.sinks", a.sinks.astype(mx.bfloat16)), st=self.st,
                   out=sc["ao"], NSMAX=NSMAX, win=win, note=f"L{li}")
            lin(hq * hd, a.o_proj, f"{li}.o", sc["ao"], h, D, None, True)
            g.emit(N.RMSNORM, x=h, w=ln2, y=xn, n=D, eps=eps, note=f"L{li} mlp norm")
            r = mlp.router
            g.emit(G_.router_q8(D, E), w=ex(f"{li}.rw", r.weight), sc=ex(f"{li}.rs", r.scales), bi=ex(f"{li}.rb", r.biases), bz=ex(f"{li}.rz", r.bias),
                   x=xn, lg=sc["lg"], note=f"L{li}")
            g.emit(G_.route_top(E, TK), lg=sc["lg"], idx=sc["idx"], wts=sc["wts"], note=f"L{li}")
            ex_ = mlp.experts
            d_, dk_ = dy()
            g.emit(G_.moe_gu_mx(D, I, TK, gs=kn["moe_gs"], dyn=d_), wg=ex(f"{li}.eg", ex_.gate_proj.weight), sg=ex(f"{li}.egs", ex_.gate_proj.scales),
                   bg=ex(f"{li}.egb", ex_.gate_proj.bias), wu=ex(f"{li}.eu", ex_.up_proj.weight), su=ex(f"{li}.eus", ex_.up_proj.scales),
                   bu=ex(f"{li}.eub", ex_.up_proj.bias), x=xn, idx=sc["idx"], act=sc["act"], note=f"L{li}", **dk_)
            d_, dk_ = dy()
            g.emit(G_.moe_down_mx(I, D, TK, gs=kn["moe_gs"], dyn=d_), w=ex(f"{li}.ed", ex_.down_proj.weight), sc=ex(f"{li}.eds", ex_.down_proj.scales),
                   bz=ex(f"{li}.edb", ex_.down_proj.bias), act=sc["act"], idx=sc["idx"], ys=sc["ys"], note=f"L{li}", **dk_)
            g.emit(G_.MOE_COMBINE2, ys=sc["ys"], wts=sc["wts"], h=h, N=D, K=TK, note=f"L{li}")
        if only_layer is None:
            lm = model.lm_head
            d_, dk_ = dy()
            g.emit(Q.lmhead_q4(D, rps=kn["lm_rps"], gs=kn["lm_gs"], dyn=d_), w=ex("lm.w", lm.weight), sc=ex("lm.s", lm.scales), bi=ex("lm.b", lm.biases),
                   x=h, nw=ex("norm", m.norm.weight), part=part, n=cfg.vocab_size, eps=eps, note="lm_head", **dk_)
            g.emit(Q.ARGMAX_ADVANCE, part=part, st=self.st, out=self.out, np_=nwork, note="argmax + advance")
            g.loop(1, stop=(self.st, 2, 1 << 30))
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
        self.prog = g.compile()

    def run(self, token, n):
        """Decode n tokens from `token` in one launch; returns the generated ids."""
        assert n <= self.max_new
        st = np.array(self.st.array, copy=False)
        st[0], st[1], st[2] = self.offset, token, 0
        np.array(self.ctr.array, copy=False)[:] = 0
        self.prog.run(iters=n, stop_limit=n)
        self.offset += n
        return np.array(self.out.array)[:n].tolist()
