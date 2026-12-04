"""Nemotron-H (Nemotron-3-Nano-30B-A3B) as an mkc program: batch-1 greedy decode.

Layer pattern (cfg.hybrid_override_pattern): 'M' Mamba2 mixer, '*' attention (GQA, no rope), 'E' MoE (128 experts top-6 + shared expert),
every block h += mixer(rmsnorm(h)). Program: embed, 52 blocks, final norm + LM head + argmax, GPU-side loop.
"""

import mlx.core as mx
import numpy as np

from .. import ops_gptoss as G_
from .. import ops_nemotron as NM
from .. import ops_q4 as Q
from .. import ops_q35 as N
from ..core import Graph

KNOBS = {"levels": 0, "gemv_rps": 1, "gemv_gs": 16, "lm_rps": 1, "lm_gs": 16, "moe_gs": 16, "ch": 32, "kb": 4, "gsplit": 4, "act1": 16, "dyn": 1}


class NemotronDecoder:
    def __init__(self, model, cache, max_new=256, G=10, TPG=1024, knobs=None, only_layer=None, h_in=None, **gopts):
        m, cfg = model.backbone, model.args
        kn = self.knobs = {**KNOBS, **(knobs or {})}
        CH = kn["ch"]
        D, eps = cfg.hidden_size, cfg.layer_norm_epsilon
        pat = cfg.hybrid_override_pattern
        # mamba dims
        MH, MD, DS, NGR = cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.n_groups
        MI = MH * MD
        CD = MI + 2 * NGR * DS
        hq, hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        E, TK, I, SI = cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size, cfg.moe_shared_expert_intermediate_size
        self.cfg, self.max_new, self.only_layer = cfg, max_new, only_layer
        cidx, c = {}, 0   # layer -> cache index (mamba and attention layers only)
        for li, b in enumerate(pat):
            if b in "M*":
                cidx[li] = c
                c += 1
        first_attn = next((li for li, b in enumerate(pat) if b == "*"), None)
        S = cache[cidx[first_attn]].offset if first_attn is not None else 0
        self.offset = S
        self.cap = -(-(S + max_new + 8) // CH) * CH
        NSMAX = self.cap // CH + 1
        gopts.setdefault("schedule", "levels" if kn["levels"] else "none")
        g = self.g = Graph("nemotron", G=G, TPG=TPG, **gopts)
        ex = g.external
        t = lambda n, s, d="bf16": g.tensor(n, s, d, "act")
        self.st = g.tensor("st", (8,), "i32", "state")
        self.out = g.tensor("out", (max_new + 8,), "u32", "state")
        self.ctr = g.tensor("ctr", (4096,), "u32", "state")
        self._cid = 0
        Q.ACT = kn["act1"]
        h = self.h = ex("h", mx.array(h_in.reshape(-1)), "io") if h_in is not None else t("h", (D,))
        xn = t("xn", (D,))
        proj, cv, ym, yn = t("proj", (MI + CD + MH,)), t("cv", (CD,)), t("ym", (MI,)), t("yn", (MI,))
        qb, kb_, vb, ao = t("qb", (hq * hd,)), t("kb", (hkv * hd,)), t("vb", (hkv * hd,)), t("ao", (hq * hd,))
        po, pm, pl = t("po", (hq, NSMAX, hd), "f32"), t("pm", (hq, NSMAX), "f32"), t("pl", (hq, NSMAX), "f32")
        lg, idx, wts = t("lg", (E,)), t("idx", (TK,), "u32"), t("wts", (TK,), "f32")
        act, ys, sa, sh = t("act", (TK * I,)), t("ys", (TK, D)), t("sa", (SI,)), t("sh", (D,))
        nwork = G * kn["act1"] * (32 // kn["lm_gs"])
        part = t("part", (2 * nwork,), "f32")

        def dy(on=True):
            if not (kn["dyn"] and on):
                return False, {}
            self._cid += 1
            return True, dict(ctr=self.ctr.view(self._cid - 1, 1), st=self.st)

        def lin(K, mod, name, x, y, n, norm=None, res=False, act_=""):
            d_, dk_ = dy()
            kw = dict(w=ex(f"{name}.w", mod.weight), sc=ex(f"{name}.s", mod.scales), bi=ex(f"{name}.b", mod.biases), x=x, y=y, n=n, **dk_)
            if norm is not None:
                kw.update(nw=norm, eps=eps)
            g.emit(Q.gemv_q4(K, norm=norm is not None, residual=res, rps=kn["gemv_rps"], gs=kn["gemv_gs"], dyn=d_, act=act_), note=name, **kw)

        if only_layer is None:
            E_ = (ex("emb.w", m.embeddings.weight), ex("emb.s", m.embeddings.scales), ex("emb.b", m.embeddings.biases))
            g.emit(Q.embed_q4(D), w=E_[0], sc=E_[1], bi=E_[2], st=self.st, y=h, note="embed")
        self.state = {}
        for li, L in enumerate(m.layers):
            if only_layer is not None and li != only_layer:
                continue
            mx_, bt = L.mixer, pat[li]
            ln = ex(f"{li}.ln", L.norm.weight)
            if bt == "M":
                cs0, S0 = cache[cidx[li]][0], cache[cidx[li]][1]
                cs = g.tensor(f"{li}.cs", (3, CD), "bf16", "state", array=mx.array(np.array(cs0.reshape(3, CD).astype(mx.float32))).astype(mx.bfloat16))
                SS = g.tensor(f"{li}.S", (MH, MD, DS), "f32", "state", array=mx.array(np.array(S0.reshape(MH, MD, DS))))
                self.state[li] = (cs, SS)
                lin(D, mx_.in_proj, f"{li}.in", h, proj, MI + CD + MH, ln)
                g.emit(NM.CONV_SILU_B, x=proj.view(MI, CD), cw=ex(f"{li}.cw", mx_.conv1d.weight.reshape(-1)), cb=ex(f"{li}.cb", mx_.conv1d.bias),
                       cs=cs, y=cv, C=CD, note=f"L{li} conv")
                g.emit(NM.ssm_step(MH, MD, DS, NGR), cv=cv, dt=proj.view(MI + CD, MH), alog=ex(f"{li}.alog", mx_.A_log), dtb=ex(f"{li}.dtb", mx_.dt_bias),
                       Dp=ex(f"{li}.D", mx_.D), S=SS, y=ym, note=f"L{li} ssm")
                g.emit(NM.gated_norm(NGR, MI // NGR), y=ym, gate=proj.view(0, MI), w=ex(f"{li}.nw", mx_.norm.weight), out=yn, eps=eps, note=f"L{li}")
                lin(MI, mx_.out_proj, f"{li}.out", yn, h, D, None, True)
            elif bt == "*":
                kc, vc = g.tensor(f"{li}.kc", (hkv, self.cap, hd), "bf16", "state"), g.tensor(f"{li}.vc", (hkv, self.cap, hd), "bf16", "state")
                ck = cache[cidx[li]]
                for dst, src in ((kc, ck.keys), (vc, ck.values)):
                    arr = mx.zeros((hkv, self.cap, hd), mx.bfloat16)
                    arr[:, :S] = src[0, :, :S]
                    mx.eval(arr)
                    dst.array = arr
                self.state[li] = (kc, vc)
                lin(D, mx_.q_proj, f"{li}.q", h, qb, hq * hd, ln)
                lin(D, mx_.k_proj, f"{li}.k", h, kb_, hkv * hd, ln)
                lin(D, mx_.v_proj, f"{li}.v", h, vb, hkv * hd, ln)
                g.emit(NM.kv_store(hkv, hd), kb=kb_, vb=vb, st=self.st, kc=kc, vc=vc, cap=self.cap, note=f"L{li}")
                g.emit(G_.attn_p1(hq, hkv, hd, CH, kn["kb"], kn["gsplit"]), q=qb, kc=kc, vc=vc, st=self.st, po=po, pm=pm, pl=pl,
                       cap=self.cap, NSMAX=NSMAX, win=0, note=f"L{li}")
                g.emit(G_.attn_p2(hq, hd, CH, sinks=False), po=po, pm=pm, pl=pl, st=self.st, out=ao, NSMAX=NSMAX, win=0, note=f"L{li}")
                lin(hq * hd, mx_.o_proj, f"{li}.o", ao, h, D, None, True)
            else:   # 'E'
                g.emit(N.RMSNORM, x=h, w=ln, y=xn, n=D, eps=eps, note=f"L{li} norm")
                g.emit(NM.router_bf16(D, E), w=ex(f"{li}.rw", mx_.gate.weight), x=xn, lg=lg, note=f"L{li}")
                g.emit(NM.route_sigmoid(E, TK, cfg.routed_scaling_factor), lg=lg, eb=ex(f"{li}.eb", mx_.gate.e_score_correction_bias), idx=idx, wts=wts, note=f"L{li}")
                lin(D, mx_.shared_experts.up_proj, f"{li}.su", xn, sa, SI, None, False, "relu2")
                sw = mx_.switch_mlp
                d_, dk_ = dy()
                g.emit(NM.moe_up_relu2(D, I, TK, gs=kn["moe_gs"], dyn=d_), w=ex(f"{li}.f1", sw.fc1.weight), sc=ex(f"{li}.f1s", sw.fc1.scales),
                       bi=ex(f"{li}.f1b", sw.fc1.biases), x=xn, idx=idx, act=act, note=f"L{li}", **dk_)
                d_, dk_ = dy()
                g.emit(N.moe_down(I, D, gs=kn["moe_gs"], topk=TK, dyn=d_), w=ex(f"{li}.f2", sw.fc2.weight), sc=ex(f"{li}.f2s", sw.fc2.scales),
                       bi=ex(f"{li}.f2b", sw.fc2.biases), act=act, idx=idx, ys=ys, note=f"L{li}", **dk_)
                lin(SI, mx_.shared_experts.down_proj, f"{li}.sd", sa, sh, D)
                g.emit(NM.MOE_COMBINE3, ys=ys, wts=wts, sh=sh, h=h, N=D, K=TK, note=f"L{li}")
        if only_layer is None:
            lm = model.lm_head
            d_, dk_ = dy()
            g.emit(Q.lmhead_q4(D, rps=kn["lm_rps"], gs=kn["lm_gs"], dyn=d_), w=ex("lm.w", lm.weight), sc=ex("lm.s", lm.scales), bi=ex("lm.b", lm.biases),
                   x=h, nw=ex("norm", m.norm_f.weight), part=part, n=cfg.vocab_size, eps=eps, note="lm_head", **dk_)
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
