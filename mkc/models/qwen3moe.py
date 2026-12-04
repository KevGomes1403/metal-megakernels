"""Qwen3-MoE (e.g. Qwen3-30B-A3B): the dense Qwen3 attention of `qwen3.py` with a 128-expert top-8 softmax-routed MLP.
Attention-only, so it speculates like a dense model: no recurrent state to roll back."""

from .. import ops_moe as E
from .. import ops_q4 as Q
from .qwen3 import KNOBS as DENSE_KNOBS
from .qwen3 import Qwen3Decoder, Qwen3Net

KNOBS = {**DENSE_KNOBS, "moe_gs": 16, "down_gs": 8, "moe_act": 16}


class Qwen3MoeNet(Qwen3Net):
    defaults = KNOBS

    def check_mlp(self, layers):
        assert all(hasattr(L.mlp, "switch_mlp") for L in layers), "mixed dense and expert layers are not implemented"
        assert getattr(self.cfg_args, "norm_topk_prob", True) and self.cfg_args.num_experts_per_tok == E.TK, "top-8 renormalized routing only"
        self.NE, self.MI = self.cfg_args.num_experts, self.cfg_args.moe_intermediate_size

    def bind_mlp(self, li, L, W):
        sw = L.mlp.switch_mlp
        return dict(r=W(L.mlp.gate, "r"), eg=W(sw.gate_proj, "eg"), eu=W(sw.up_proj, "eu"), ed=W(sw.down_proj, "ed"))

    def moe(self, li, W, T, h, st, note):
        """The expert block over rows h [T, D] (residual added in place)."""
        g, kn, D, NE, MI = self.g, self.knobs, self.D, self.NE, self.MI
        t = lambda n, s, d="bf16": self.shared(f"moe{T}.{n}", s, d)
        xn, lg = t("xn", (T * D,)), t("lg", (T * NE,))
        idx, wts, plan = t("idx", (T * E.TK,), "u32"), t("wts", (T * E.TK,), "f32"), t("plan", (E.plan_words(T),), "u32")
        act, ys = t("act", (T * E.TK, MI)), t("ys", (T * E.TK, D))
        dy = bool(kn["dyn"] if T == 1 else kn["v_dyn"])
        dk = dict(st=st) if dy else {}
        r, eg, eu, ed = W["r"], W["eg"], W["eu"], W["ed"]
        Q.ACT = kn["act1"]
        for row in range(T):   # the router is tiny: one single-token GEMV per row, which also leaves the normalized row for the experts
            g.emit(Q.gemv_q4(D, norm=True, emit_x=True, rps=kn["gemv_rps"], gs=self.gs("gemv", D), dyn=dy), w=r[0], sc=r[1], bi=r[2],
                   x=h.view(row * D, D), nw=W["ln2"], y=lg.view(row * NE, NE), xo=xn.view(row * D, D), n=NE, eps=self.eps, note=f"{note} L{li} router", **dk)
        g.emit(E.moe_route(NE, T), lg=lg, idx=idx, wts=wts, note=f"{note} L{li}")
        c = (g.ticket(), g.ticket()) if dy else ()
        g.emit(E.moe_plan(T, dy), idx=idx, plan=plan, note=f"{note} L{li}", **dict(zip(("c1", "c2"), c)))
        g.emit(E.moe_gu(D, MI, T, kn["moe_gs"], kn["moe_act"], dy), wg=eg[0], sg=eg[1], bg=eg[2], wu=eu[0], su=eu[1], bu=eu[2], x=xn, plan=plan, out=act, note=f"{note} L{li}",
               **({"ctr": c[0]} if dy else {}))
        g.emit(E.moe_down(MI, D, T, kn["down_gs"], kn["moe_act"], dy), w=ed[0], sc=ed[1], bi=ed[2], x=act, plan=plan, out=ys, note=f"{note} L{li}",
               **({"ctr": c[1]} if dy else {}))
        g.emit(E.moe_add(D, T), ys=ys, wts=wts, h=h, note=f"{note} L{li}")

    def mlp_step(self, li, W, st, dk):
        self.moe(li, W, 1, self.sc["h"], st, "s")

    def mlp_verify(self, li, W, T, st, h, xf, mt, sums):
        self.moe(li, W, T, h, st, "v")


class Qwen3MoeDecoder(Qwen3Decoder):
    NET = Qwen3MoeNet
