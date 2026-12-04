"""GLM-4.7-Flash (glm4_moe_lite: MLA attention + dense first layer + 64-expert top-4 sigmoid-routed MoE with a shared expert) as an mkc
program: batch-1 greedy decode. Program: embed, 47 blocks, final norm + LM head + argmax, GPU-side loop."""

import mlx.core as mx
import numpy as np

from .. import ops_gptoss as G_
from .. import ops_mla as ML
from .. import ops_nemotron as NM
from .. import ops_q4 as Q
from .. import ops_q35 as N
from ..core import Graph

KNOBS = {"levels": 0, "gemv_rps": 1, "gemv_gs": 16, "lm_rps": 1, "lm_gs": 16, "moe_gs": 16, "ch": 64, "kb": 2, "gq": 1, "hg_gs": 2, "exact": 1, "v2": 1, "mma": 1, "sht": 0, "hi": 1024, "nhg": 5, "act1": 16, "dyn": 1}


class GlmDecoder:
    def __init__(self, model, cache, max_new=256, G=10, TPG=1024, knobs=None, only_layer=None, h_in=None, **gopts):
        m, cfg = model.model, model.args
        kn = self.knobs = {**KNOBS, **(knobs or {})}
        CH = kn["ch"]
        D, eps = cfg.hidden_size, cfg.rms_norm_eps
        H, NOPE, ROPE, LAT, VD = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank, cfg.v_head_dim
        QS, QL = NOPE + ROPE, cfg.q_lora_rank
        E, TK, I, DI = cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size, cfg.intermediate_size
        SI = I * cfg.n_shared_experts
        self.cfg, self.max_new, self.only_layer = cfg, max_new, only_layer
        S = cache[0].offset
        self.offset = S
        self.cap = -(-(S + max_new + 8) // CH) * CH
        NSMAX = self.cap // CH + 1
        gopts.setdefault("schedule", "levels" if kn["levels"] else "none")
        g = self.g = Graph("glm", G=G, TPG=TPG, **gopts)
        ex = g.external
        t = lambda n, s, d="bf16": g.tensor(n, s, d, "act")
        self.st = g.tensor("st", (8,), "i32", "state")
        self.out = g.tensor("out", (max_new + 8,), "u32", "state")
        self.ctr = g.tensor("ctr", (4096,), "u32", "state")
        self._cid = 0
        Q.ACT = kn["act1"]
        h = self.h = ex("h", mx.array(h_in.reshape(-1)), "io") if h_in is not None else t("h", (D,))
        xn = t("xn", (D,))
        qa, qan, kva, lat = t("qa", (QL,)), t("qan", (QL,)), t("kva", (LAT + ROPE,)), t("lat", (LAT,))
        HP = -(-H // 8) * 8 if kn["mma"] else H   # MMA tiles cover 8 head rows: pad
        q, qpe, ql, ao, ov = t("q", (H * QS,)), t("qpe", (HP * ROPE,)), t("ql", (HP * LAT,)), t("ao", (H * LAT,)), t("ov", (H * VD,))
        po, pm, pl = t("po", (HP, NSMAX, LAT), "f32"), t("pm", (H, NSMAX), "f32"), t("pl", (H, NSMAX), "f32")
        scs, ms_, pes = t("scs", (HP, self.cap), "f32"), t("ms", (2 * H,), "f32"), t("pes", (HP, self.cap), "f32")
        lg, idx, wts = t("lg", (E,)), t("idx", (TK,), "u32"), t("wts", (TK,), "f32")
        act, ys, sa, sh, da = t("act", (TK * I,)), t("ys", (TK, D)), t("sa", (SI,)), t("sh", (D,)), t("da", (DI,))
        nwork = G * kn["act1"] * (32 // kn["lm_gs"])
        part = t("part", (2 * nwork,), "f32")
        scale = float(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** -0.5
        log2base = float(np.log2(np.float32(cfg.rope_theta)))

        def dy(on=True):
            if not (kn["dyn"] and on):
                return False, {}
            self._cid += 1
            return True, dict(ctr=self.ctr.view(self._cid - 1, 1), st=self.st)

        def lin(K, mod, name, x, y, n, norm=None, res=False):
            d_, dk_ = dy()
            kw = dict(w=ex(f"{name}.w", mod.weight), sc=ex(f"{name}.s", mod.scales), bi=ex(f"{name}.b", mod.biases), x=x, y=y, n=n, **dk_)
            if norm is not None:
                kw.update(nw=norm, eps=eps)
            g.emit(Q.gemv_q4(K, norm=norm is not None, residual=res, rps=kn["gemv_rps"], gs=kn["gemv_gs"], dyn=d_), note=name, **kw)

        if only_layer is None:
            E_ = (ex("emb.w", m.embed_tokens.weight), ex("emb.s", m.embed_tokens.scales), ex("emb.b", m.embed_tokens.biases))
            g.emit(Q.embed_q4(D), w=E_[0], sc=E_[1], bi=E_[2], st=self.st, y=h, note="embed")
        self.state = {}
        for li, L in enumerate(m.layers):
            if only_layer is not None and li != only_layer:
                continue
            a, mlp = L.self_attn, L.mlp
            ln1, ln2 = ex(f"{li}.ln1", L.input_layernorm.weight), ex(f"{li}.ln2", L.post_attention_layernorm.weight)
            lc, pc = g.tensor(f"{li}.lc", (self.cap, LAT), "bf16", "state"), g.tensor(f"{li}.pc", (self.cap, ROPE), "bf16", "state")
            for dst, src, w_ in ((lc, cache[li].keys, LAT), (pc, cache[li].values, ROPE)):
                arr = mx.zeros((self.cap, w_), mx.bfloat16)
                arr[:S] = src[0, 0, :S]
                mx.eval(arr)
                dst.array = arr
            self.state[li] = (lc, pc)
            lin(D, a.q_a_proj, f"{li}.qa", h, qa, QL, ln1)
            lin(D, a.kv_a_proj_with_mqa, f"{li}.kva", h, kva, LAT + ROPE, ln1)
            lin(QL, a.q_b_proj, f"{li}.qb", qa, q, H * QS, ex(f"{li}.qaln", a.q_a_layernorm.weight))   # q_a layernorm fused into the GEMV prologue
            g.emit(ML.rope_store(H, QS, NOPE, ROPE, LAT), q=q, kva=kva, kw=ex(f"{li}.kvln", a.kv_a_layernorm.weight), st=self.st, qpe=qpe, lc=lc, pc=pc,
                   log2base=log2base, scale=scale, eps=eps, note=f"L{li}")   # kv_a layernorm fused into the latent cache store
            eq = a.embed_q
            g.emit(ML.head_gemv_q4(H, NOPE, LAT, QS, kn["hg_gs"]), w=ex(f"{li}.eqw", eq.weight), sc=ex(f"{li}.eqs", eq.scales), bi=ex(f"{li}.eqb", eq.biases),
                   x=q, y=ql, note=f"L{li} embed_q")
            if kn["exact"] and kn["mma"]:   # stock-faithful unfused bf16 path on simdgroup matrices
                assert scale == 0.0625   # the score scale must be an exact power of two (it is applied after the MMA)
                g.emit(ML.mla_scores3(H, LAT, ROPE, bool(kn["sht"])), ql=ql, qpe=qpe, lc=lc, pc=pc, st=self.st, sc=scs, pe=pes, cap=self.cap, note=f"L{li}")
                g.emit(ML.mla_probs3(H), st=self.st, pe=pes, sc=scs, cap=self.cap, scale=scale, note=f"L{li}")
                g.emit(ML.mla_pv3(H, LAT, CH, kn["hi"]), sc=scs, lc=lc, st=self.st, po=po, cap=self.cap, NSMAX=NSMAX, note=f"L{li}")
                g.emit(ML.mla_reduce2(H, LAT, CH, kn["hi"]), po=po, st=self.st, out=ao, NSMAX=NSMAX, note=f"L{li}")
            elif kn["exact"] and kn["v2"]:   # stock-faithful unfused bf16 path, keys across lanes
                g.emit(ML.mla_scores2(H, LAT, ROPE, kn["nhg"]), ql=ql, qpe=qpe, lc=lc, pc=pc, st=self.st, sc=scs, cap=self.cap, scale=scale, note=f"L{li}")
                g.emit(ML.mla_probs(H), st=self.st, sc=scs, cap=self.cap, note=f"L{li}")
                g.emit(ML.mla_pv2(H, LAT, CH, kn["kb"], kn["gq"]), sc=scs, lc=lc, st=self.st, po=po, cap=self.cap, NSMAX=NSMAX, note=f"L{li}")
                g.emit(ML.mla_reduce2(H, LAT, CH), po=po, st=self.st, out=ao, NSMAX=NSMAX, note=f"L{li}")
            elif kn["exact"]:   # stock-faithful unfused bf16 path
                g.emit(ML.mla_scores(H, LAT, ROPE, CH, kn["kb"], kn["gq"]), ql=ql, qpe=qpe, lc=lc, pc=pc, st=self.st, sc=scs, cap=self.cap, scale=scale, note=f"L{li}")
                g.emit(ML.mla_pv(H, LAT, CH, kn["kb"], kn["gq"]), sc=scs, lc=lc, st=self.st, po=po, cap=self.cap, NSMAX=NSMAX, note=f"L{li}")
                g.emit(ML.mla_reduce(H, LAT, CH), po=po, st=self.st, out=ao, NSMAX=NSMAX, note=f"L{li}")
            else:
                g.emit(ML.mla_p1(H, LAT, ROPE, CH, kn["kb"], kn["gq"]), ql=ql, qpe=qpe, lc=lc, pc=pc, st=self.st, po=po, pm=pm, pl=pl, NSMAX=NSMAX, scale=scale, note=f"L{li}")
                g.emit(G_.attn_p2(H, LAT, CH, sinks=False), po=po, pm=pm, pl=pl, st=self.st, out=ao, NSMAX=NSMAX, win=0, note=f"L{li}")
            uo = a.unembed_out
            g.emit(ML.head_gemv_q4(H, LAT, VD, LAT, max(1, min(16, LAT // 32))), w=ex(f"{li}.uow", uo.weight), sc=ex(f"{li}.uos", uo.scales), bi=ex(f"{li}.uob", uo.biases),
                   x=ao, y=ov, note=f"L{li} unembed_out")
            lin(H * VD, a.o_proj, f"{li}.o", ov, h, D, None, True)
            if hasattr(mlp, "switch_mlp"):
                g.emit(NM.router_bf16_norm(D, E), w=ex(f"{li}.rw", mlp.gate.weight), x=h, nw=ln2, xo=xn, lg=lg, eps=eps, note=f"L{li} router + mlp norm")
                g.emit(NM.route_sigmoid(E, TK, cfg.routed_scaling_factor), lg=lg, eb=ex(f"{li}.eb", mlp.gate.e_score_correction_bias), idx=idx, wts=wts, note=f"L{li}")
                se = mlp.shared_experts
                d_, dk_ = dy()
                g.emit(Q.glu_q4(D, rps=kn["gemv_rps"], gs=kn["gemv_gs"], norm=False, dyn=d_), wg=ex(f"{li}.sg", se.gate_proj.weight), sg=ex(f"{li}.sgs", se.gate_proj.scales),
                       bg=ex(f"{li}.sgb", se.gate_proj.biases), wu=ex(f"{li}.su", se.up_proj.weight), su=ex(f"{li}.sus", se.up_proj.scales),
                       bu=ex(f"{li}.sub", se.up_proj.biases), x=xn, y=sa, n=SI, note=f"L{li} shared", **dk_)
                sw = mlp.switch_mlp
                d_, dk_ = dy()
                g.emit(N.moe_gu(D, I, gs=kn["moe_gs"], topk=TK, dyn=d_), wg=ex(f"{li}.eg", sw.gate_proj.weight), sg=ex(f"{li}.egs", sw.gate_proj.scales),
                       bg=ex(f"{li}.egb", sw.gate_proj.biases), wu=ex(f"{li}.eu", sw.up_proj.weight), su=ex(f"{li}.eus", sw.up_proj.scales),
                       bu=ex(f"{li}.eub", sw.up_proj.biases), x=xn, idx=idx, act=act, note=f"L{li}", **dk_)
                d_, dk_ = dy()
                g.emit(N.moe_down(I, D, gs=kn["moe_gs"], topk=TK, dyn=d_), w=ex(f"{li}.ed", sw.down_proj.weight), sc=ex(f"{li}.eds", sw.down_proj.scales),
                       bi=ex(f"{li}.edb", sw.down_proj.biases), act=act, idx=idx, ys=ys, note=f"L{li}", **dk_)
                lin(SI, se.down_proj, f"{li}.sd", sa, sh, D)
                g.emit(NM.MOE_COMBINE3, ys=ys, wts=wts, sh=sh, h=h, N=D, K=TK, note=f"L{li}")
            else:   # dense MLP
                d_, dk_ = dy()
                g.emit(Q.glu_q4(D, rps=kn["gemv_rps"], gs=kn["gemv_gs"], norm=True, dyn=d_), wg=ex(f"{li}.dg", mlp.gate_proj.weight), sg=ex(f"{li}.dgs", mlp.gate_proj.scales),
                       bg=ex(f"{li}.dgb", mlp.gate_proj.biases), wu=ex(f"{li}.du", mlp.up_proj.weight), su=ex(f"{li}.dus", mlp.up_proj.scales),
                       bu=ex(f"{li}.dub", mlp.up_proj.biases), x=h, nw=ln2, eps=eps, y=da, n=DI, note=f"L{li} dense", **dk_)
                lin(DI, mlp.down_proj, f"{li}.dd", da, h, D, None, True)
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
