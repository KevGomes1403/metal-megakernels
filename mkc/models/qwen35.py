"""Qwen3.5-A3B-style hybrid MoE (affine 4-bit, mlx_lm weights) as an mkc program: batch-1 greedy decode.

Layers (config.layer_types): gated DeltaNet ("linear_attention": conv + delta rule state) or gated full attention
(head dim 256, partial RoPE); every layer's MLP is a 256-expert top-8 MoE plus a sigmoid-gated shared expert.
The program: embed, 40 layers, final norm + LM head + argmax (advances position, feeds the token back), GPU-side loop.
"""

import math

import mlx.core as mx
import numpy as np

from .. import ops_attn2 as A
from .. import ops_q35 as N
from .. import ops_q4 as Q
from .. import ops_q4v2 as V
from ..core import Graph

KNOBS = {"levels": 0, "gemv_rps": 1, "gemv_gs": 16, "glu_rps": 1, "glu_gs": 16, "lm_rps": 1, "lm_gs": 16, "moe_gs": 16, "ch": 16, "kb": 2, "gdn_rb": 1, "gdn_act": 32, "gsplit": 4, "v2": 0, "dyn": 63, "act1": 16, "fuse_norm": 1, "fuse_conv": 1, "dummy": 0, "free_sb": 0,   # v2: bitmask of ops using the row-stream generator: 1 gemv, 2 shared glu+down, 4 lm head, 8 moe gate/up, 16 moe down
          "act": 16, "depth": 1, "rps": 1, "gs": 32}


class Qwen35Decoder:
    def __init__(self, model, cache, max_new=256, G=10, TPG=1024, knobs=None, only_layer=None, h_in=None, **gopts):
        lm = model.language_model
        m, cfg = lm.model, lm.args
        kn = self.knobs = {**KNOBS, **(knobs or {})}
        CH = kn["ch"]
        D, hq, hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        nv, nk, dvh = cfg.linear_num_value_heads, cfg.linear_num_key_heads, cfg.linear_value_head_dim
        conv_dim = 2 * nk * cfg.linear_key_head_dim + nv * dvh
        self.cfg, self.max_new, self.only_layer = cfg, max_new, only_layer
        full = [i for i in range(cfg.num_hidden_layers) if not m.layers[i].is_linear]
        S = cache[full[0]].offset
        self.offset = S
        self.cap = -(-(S + max_new + 8) // CH) * CH
        NSMAX = self.cap // CH + 1
        gopts.setdefault("schedule", "levels" if kn["levels"] else "none")
        g = self.g = Graph("qwen35", G=G, TPG=TPG, **gopts)
        ex = g.external
        t = lambda n, s, d="bf16": g.tensor(n, s, d, "act")
        self.st = g.tensor("st", (8,), "i32", "state")
        self.out = g.tensor("out", (max_new + 8,), "u32", "state")
        self.ctr = g.tensor("ctr", (4096,), "u32", "state")   # work-ticket counters of dynamically scheduled ops (one word per instruction; zeroed per launch)
        self._cid = 0
        eps, lbase = cfg.rms_norm_eps, math.log2(cfg.rope_theta)
        h = self.h = ex("h", mx.array(h_in.reshape(-1)), "io") if h_in is not None else t("h", (D,))
        xn = t("xn", (D,))
        # scratch
        sc = dict(qkv=t("qkv", (conv_dim,)), z=t("z", (nv * dvh,)), ab=t("ab", (nv,)), bb=t("bb", (nv,)), cv=t("cv", (conv_dim,)),
                  gy=t("gy", (nv * dvh,)), gn=t("gn", (nv * dvh,)), qg=t("qg", (hq * hd * 2,)), kb=t("kb", (hkv * hd,)),
                  vb=t("vb", (hkv * hd,)), qo=t("qo", (hq * hd,)), ao=t("ao", (hq * hd,)),
                  po=t("po", (hq, NSMAX, hd), "f32"), pm=t("pm", (hq, NSMAX), "f32"), pl=t("pl", (hq, NSMAX), "f32"),
                  lg=t("lg", (cfg.num_experts,)), idx=t("idx", (8,), "u32"), wts=t("wts", (8,), "f32"),
                  act8=t("act8", (8 * cfg.moe_intermediate_size,)), ys=t("ys", (8, D)), shact=t("shact", (cfg.shared_expert_intermediate_size,)),
                  sh=t("sh", (D,)), sgl=t("sgl", (1,)))
        self.sc = sc
        nwork = V.n_workers(G, min(kn.get("lm_g", kn["gs"]), 64), kn.get("lm_a", kn["act"])) if (kn["v2"] & 4) else G * kn["act1"] * (32 // kn["lm_gs"])
        part = t("part", (2 * nwork,), "f32")
        W = lambda lin, n: (ex(f"{n}.w", lin.weight), ex(f"{n}.s", lin.scales), ex(f"{n}.b", lin.biases))
        def W2(lin, n):
            # scale+bias packed once per module and cached on it (a second decoder over the same model reuses them);
            # knob free_sb drops the originals (saves 12% of weight memory; the stock model is unusable afterwards)
            if not hasattr(lin, "_sb"):
                lin._sb = V.pack_sb(lin.scales, lin.biases)
                mx.eval(lin._sb)
                if kn["free_sb"]:
                    lin.scales = lin.biases = mx.zeros((1,), mx.bfloat16)
            return (ex(f"{n}.w", lin.weight), ex(f"{n}.sb", lin._sb))
        v2 = kn["v2"]
        Q.ACT = kn["act1"]
        use = lambda bit: bool(v2 & bit)
        gs2 = lambda K: min(32, K // 32)
        # row-stream distribution per op class (gv: linears, sh: shared expert, lm: lm head, gu: moe gate/up, dn: moe down): knob "<cls>_<a|d|p|g>"
        # overrides the global act / depth / rps / gs
        dist = lambda c, K: dict(depth=kn.get(f"{c}_d", kn["depth"]), rps=kn.get(f"{c}_p", kn["rps"]), act=kn.get(f"{c}_a", kn["act"]),
                                 gs=min(kn.get(f"{c}_g", kn["gs"]), K // 32))
        gem = lambda K, norm=False, res=False: Q.gemv_q4(K, norm=norm, residual=res, rps=kn["gemv_rps"], gs=kn["gemv_gs"])

        def dy(bit):
            """(dyn flag, ctr / st kwargs) for an op class dynamically scheduled when knob dyn has `bit`"""
            if not kn["dyn"] & bit:
                return False, {}
            self._cid += 1
            return True, dict(ctr=self.ctr.view(self._cid - 1, 1), st=self.st)

        def lin(op_k, lin_, name, x, y, n, norm=None, res=False, **extra):
            """extra: xo=<tensor> (also store the normalized x), conv=(C, cw, cs) (fuse the depthwise conv + silu into the epilogue); v1 ops only"""
            dyn = bool(kn["dyn"] & 1)
            dkw = {}
            if dyn:
                dkw = dict(ctr=self.ctr.view(self._cid, 1), st=self.st)
                self._cid += 1
            if extra or dyn:
                assert not use(1)
                w = W(lin_, name)
                kw = dict(w=w[0], sc=w[1], bi=w[2], x=x, y=y, n=n, **dkw)
                conv = extra.get("conv")
                if conv:
                    kw.update(cw=conv[1], cs=conv[2])
                if "xo" in extra:
                    kw["xo"] = extra["xo"]
                if norm is not None:
                    kw.update(nw=norm, eps=eps)
                g.emit(Q.gemv_q4(op_k, norm=norm is not None, residual=res, rps=kn["gemv_rps"], gs=kn["gemv_gs"], emit_x="xo" in extra,
                                 conv=conv[0] if conv else 0, dyn=dyn), note=name, **kw)
                return
            if use(1):
                w = W2(lin_, name)
                kw = dict(w0=w[0], s0=w[1], x=x, y=y, n=n)
                op = V.gemv(op_k, norm is not None, res, **dist('gv', op_k))
            else:
                w = W(lin_, name)
                kw = dict(w=w[0], sc=w[1], bi=w[2], x=x, y=y, n=n)
                op = gem(op_k, norm is not None, res)
            if norm is not None:
                kw.update(nw=norm, eps=eps)
            g.emit(op, note=name, **kw)

        if only_layer is None:
            E = (ex("emb.w", m.embed_tokens.weight), ex("emb.s", m.embed_tokens.scales), ex("emb.b", m.embed_tokens.biases))
            g.emit(Q.embed_q4(D), w=E[0], sc=E[1], bi=E[2], st=self.st, y=h, note="embed")
        if kn["dummy"]:   # a v2 op that processes zero rows: shows what its code does to the whole interpreter's registers
            Kd = kn["dummy"]
            w_ = ex("dummy.w", mx.zeros((64, Kd // 8), mx.uint32)); s_ = ex("dummy.s", mx.zeros((64, Kd // 64), mx.uint32))
            g.emit(V.gemv(Kd, **dist('gv', Kd)), w0=w_, s0=s_, x=h, y=sc["sh"], n=0, note="dummy")
        self.state = {}
        for li, L in enumerate(m.layers):
            if only_layer is not None and li != only_layer:
                continue
            ln1, ln2 = ex(f"{li}.ln1", L.input_layernorm.weight), ex(f"{li}.ln2", L.post_attention_layernorm.weight)
            if L.is_linear:
                a = L.linear_attn
                cs0, S0 = cache[li].cache[0], cache[li].cache[1]
                cst = g.tensor(f"{li}.conv", (3, conv_dim), "bf16", "state", mx.array(cs0.reshape(3, conv_dim)))
                Sst = g.tensor(f"{li}.S", (nv, dvh, cfg.linear_key_head_dim), "f32", "state", mx.array(S0.reshape(nv, dvh, -1)))
                self.state[li] = (cst, Sst)
                cwt = ex(f"{li}.cw", a.conv1d.weight.reshape(conv_dim, 4))
                if kn["fuse_conv"]:
                    lin(D, a.in_proj_qkv, f"{li}.qkv", h, sc["cv"], conv_dim, ln1, conv=(conv_dim, cwt, cst))
                else:
                    lin(D, a.in_proj_qkv, f"{li}.qkv", h, sc["qkv"], conv_dim, ln1)
                lin(D, a.in_proj_z, f"{li}.z", h, sc["z"], nv * dvh, ln1)
                lin(D, a.in_proj_a, f"{li}.a", h, sc["ab"], nv, ln1)
                lin(D, a.in_proj_b, f"{li}.b", h, sc["bb"], nv, ln1)
                if not kn["fuse_conv"]:
                    g.emit(N.CONV_SILU, x=sc["qkv"], cw=cwt, cs=cst, y=sc["cv"], C=conv_dim, note=f"L{li}")
                d_, dk_ = dy(32)
                g.emit(N.gdn(nk, nv, rb=kn["gdn_rb"], act=kn["gdn_act"], dyn=d_), **dk_, cq=sc["cv"], a=sc["ab"], b=sc["bb"], alog=ex(f"{li}.alog", a.A_log), dtb=ex(f"{li}.dtb", a.dt_bias),
                       S=Sst, y=sc["gy"], note=f"L{li}")
                g.emit(N.GDN_NORM, y=sc["gy"], z=sc["z"], w=ex(f"{li}.nw", a.norm.weight), out=sc["gn"], nh=nv, eps=eps, note=f"L{li}")
                lin(nv * dvh, a.out_proj, f"{li}.out", sc["gn"], h, D, None, True)
            else:
                a = L.self_attn
                kc, vc = (g.tensor(f"{li}.kc", (hkv, self.cap, hd), "bf16", "state"), g.tensor(f"{li}.vc", (hkv, self.cap, hd), "bf16", "state"))
                for dst, src in zip((kc, vc), (cache[li].keys, cache[li].values)):
                    arr = mx.zeros((hkv, self.cap, hd), mx.bfloat16)
                    arr[:, :S] = src[0, :, :S]
                    mx.eval(arr)
                    dst.array = arr
                self.state[li] = (kc, vc)
                lin(D, a.q_proj, f"{li}.q", h, sc["qg"], hq * hd * 2, ln1)
                lin(D, a.k_proj, f"{li}.k", h, sc["kb"], hkv * hd, ln1)
                lin(D, a.v_proj, f"{li}.v", h, sc["vb"], hkv * hd, ln1)
                rot = int(hd * cfg.partial_rotary_factor)
                g.emit(A.qkv_post(hq, hkv, hd, rot, gate=True), qb=sc["qg"], kb=sc["kb"], vb=sc["vb"], qn=ex(f"{li}.qn", a.q_norm.weight),
                       kn=ex(f"{li}.kn", a.k_norm.weight), st=self.st, qo=sc["qo"], kc=kc, vc=vc, cap=self.cap, eps=eps, lbase=lbase, note=f"L{li}")
                g.emit(A.attn_p1(hq, hkv, hd, CH, kn["kb"], kn["gsplit"]), q=sc["qo"], kc=kc, vc=vc, st=self.st, po=sc["po"], pm=sc["pm"], pl=sc["pl"],
                       cap=self.cap, NSMAX=NSMAX, note=f"L{li}")
                g.emit(A.attn_p2(hq, hd, CH, gate=True, gstride=2 * hd), po=sc["po"], pm=sc["pm"], pl=sc["pl"], st=self.st,
                       gt=sc["qg"].view(hd), out=sc["ao"], NSMAX=NSMAX, note=f"L{li}")
                lin(hq * hd, a.o_proj, f"{li}.o", sc["ao"], h, D, None, True)
            # MoE
            mlp = L.mlp
            if kn["fuse_norm"]:   # the router normalizes h on the fly anyway; it also stores xn for the (later-stage) expert / shared-expert ops
                lin(D, mlp.gate, f"{li}.router", h, sc["lg"], cfg.num_experts, ln2, xo=xn)
            else:
                g.emit(N.RMSNORM, x=h, w=ln2, y=xn, n=D, eps=eps, note=f"L{li} mlp norm")
                lin(D, mlp.gate, f"{li}.router", xn, sc["lg"], cfg.num_experts)
            g.emit(N.ROUTE, lg=sc["lg"], idx=sc["idx"], wts=sc["wts"], E=cfg.num_experts, K=cfg.num_experts_per_tok, note=f"L{li}")
            sw = mlp.switch_mlp
            mi = cfg.moe_intermediate_size
            si = cfg.shared_expert_intermediate_size
            se = mlp.shared_expert
            S2 = lambda m_: W2(m_, "") 
            wgs = {}
            for nm_, mod in (("eg", sw.gate_proj), ("eu", sw.up_proj), ("ed", sw.down_proj), ("sg", se.gate_proj), ("su", se.up_proj), ("sd", se.down_proj)):
                wgs[nm_] = W2(mod, f"{li}.{nm_}") if (use(8) and nm_ in ("eg", "eu")) or (use(16) and nm_ == "ed") or (use(2) and nm_[0] == "s") else W(mod, f"{li}.{nm_}")
            if use(8):
                wg, wu = wgs["eg"], wgs["eu"]
                g.emit(V.moe_gu(D, mi, **dist('gu', D)), w0=wg[0], s0=wg[1], w1=wu[0], s1=wu[1], x=xn, idx=sc["idx"], act=sc["act8"], note=f"L{li}")
            else:
                wg, wu = wgs["eg"], wgs["eu"]
                d_, dk_ = dy(8)
                g.emit(N.moe_gu(D, mi, gs=kn["moe_gs"], dyn=d_), wg=wg[0], sg=wg[1], bg=wg[2], wu=wu[0], su=wu[1], bu=wu[2], x=xn, idx=sc["idx"], act=sc["act8"], note=f"L{li}", **dk_)
            sg_, su_, sd_ = wgs["sg"], wgs["su"], wgs["sd"]
            if use(2):
                g.emit(V.glu(D, norm=False, **dist('sh', D)), w0=sg_[0], s0=sg_[1], w1=su_[0], s1=su_[1], x=xn, y=sc["shact"], n=si, note=f"L{li} shared")
            else:
                d_, dk_ = dy(2)
                g.emit(Q.glu_q4(D, rps=kn["glu_rps"], gs=kn["glu_gs"], norm=False, dyn=d_), wg=sg_[0], sg=sg_[1], bg=sg_[2], wu=su_[0], su=su_[1], bu=su_[2],
                       x=xn, y=sc["shact"], n=si, note=f"L{li} shared", **dk_)
            lin(D, mlp.shared_expert_gate, f"{li}.segate", xn, sc["sgl"], 1)
            wd = wgs["ed"]
            if use(16):
                g.emit(V.moe_down(mi, D, **dist('dn', mi)), w0=wd[0], s0=wd[1], act=sc["act8"], idx=sc["idx"], ys=sc["ys"], note=f"L{li}")
            else:
                d_, dk_ = dy(16)
                g.emit(N.moe_down(mi, D, gs=kn["moe_gs"], dyn=d_), w=wd[0], sc=wd[1], bi=wd[2], act=sc["act8"], idx=sc["idx"], ys=sc["ys"], note=f"L{li}", **dk_)
            if use(2):
                g.emit(V.gemv(si, **dist('sh', si)), w0=sd_[0], s0=sd_[1], x=sc["shact"], y=sc["sh"], n=D, note=f"L{li} shared down")
            else:
                d_, dk_ = dy(2)
                g.emit(Q.gemv_q4(si, rps=kn["gemv_rps"], gs=kn["gemv_gs"], dyn=d_), w=sd_[0], sc=sd_[1], bi=sd_[2], x=sc["shact"], y=sc["sh"], n=D, note=f"L{li} shared down", **dk_)
            g.emit(N.MOE_COMBINE, ys=sc["ys"], wts=sc["wts"], sh=sc["sh"], sgl=sc["sgl"], h=h, N=D, K=cfg.num_experts_per_tok, note=f"L{li}")
        if only_layer is None:
            if use(4):
                hw = W2(lm.lm_head, "lm_head")
                g.emit(V.lmhead(D, **dist('lm', D)), w0=hw[0], s0=hw[1], x=h, nw=ex("norm", m.norm.weight), part=part, n=cfg.vocab_size, eps=eps, note="lm_head")
            else:
                hw = W(lm.lm_head, "lm_head")
                d_, dk_ = dy(4)
                g.emit(Q.lmhead_q4(D, rps=kn["lm_rps"], gs=kn["lm_gs"], dyn=d_), **dk_, w=hw[0], sc=hw[1], bi=hw[2], x=h, nw=ex("norm", m.norm.weight), part=part,
                       n=cfg.vocab_size, eps=eps, note="lm_head")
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
