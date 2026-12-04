"""Speculative decoding in ONE megakernel: a draft net and a target net share a Graph, so a whole round is one pass over one
instruction stream, and the GPU-side loop repeats rounds with no host involvement.

One round (k drafts, T = k + 1 verify rows):
    draft step 0           2-row draft forward over [last accepted token, pending token] -> d_1 (row 0 supplies the KV the draft is
                           missing when every draft of the previous round was accepted; the weights are read once either way)
    draft steps 1 .. k-1   single-token steps of the draft net over its own argmax -> d_2 .. d_k
    verify                 T-row target forward over [pending, d_1 .. d_k]; every weight is read once; KV written for all T positions
    accept                 per-row argmax of the target; m = leading drafts equal to the target's choice; emit m + 1 tokens;
                           pos += m + 1, pending = target's token m, draft state restarted from the same point
    loop
No KV rollback is needed (attention-only nets): positions past the accepted prefix are rewritten by the next round before they are read.
The output is exactly the target's greedy decode (verify rows are bit-identical to single-token steps; see tests/test_mkc_mt.py).

    uv run python -m bench.mkc_spec --target models/mlx/Qwen3-8B-4bit --draft models/mlx/Qwen3-0.6B-4bit --k 3
"""

import mlx.core as mx
import numpy as np

from . import ops_mt as M
from .core import Graph
from .models.qwen3 import is_fp16, net_class


def emit_draft(g, drf, k, sd0, dtd, sd, dt):
    """The drafting half of a round: k drafts into dt[0 .. k - 1]. Inputs: sd0 = [pos - 1, token at pos - 1, -, round], dtd[0] = pending."""
    part, np_ = drf.verify(2, sd0, dtd, lm_from=1)
    g.emit(M.DRAFT_HEAD, part=part, sd0=sd0, sd=sd, dt=dt, np_=np_, note="d head")
    for _ in range(k - 1):
        drf.step(sd, dt)


class SpecDecoder:
    """drafter="model": `draft` (a Qwen3 net) drafts k tokens per round (a 2-row first step + k - 1 single-token steps), unrolled in the
    same graph; needs `prompt_ids` (the S prompt tokens). drafter="ngram": prompt-lookup over the token history (also needs
    `prompt_ids`); no draft weights, no draft cost."""

    def __init__(self, target, tcache, draft=None, dcache=None, k=3, max_new=256, G=10, TPG=1024, tknobs=None, dknobs=None, schedule="levels",
                 drafter="model", prompt_ids=None, ngram=(4, 2), **gopts):
        self.k, self.T, self.max_new, self.drafter = k, k + 1, max_new, drafter
        gopts.setdefault("fp16", is_fp16(target))
        g = self.g = Graph("spec", G=G, TPG=TPG, schedule=schedule, **gopts)
        T = self.T
        self.tgt = net_class(target)(g, target, tcache, "t.", max_new, tknobs, slack=T)
        self.offset = self.tgt.offset
        assert prompt_ids is not None and len(prompt_ids) == self.offset, "prompt_ids: the tokens the prefilled caches hold"
        self.tokens = [int(t) for t in prompt_ids]   # the tokens at positions 0 .. offset - 1 (the draft restarts one position back)
        self.sv = g.tensor("sv", (8,), "i32", "state")      # target: [pos of row 0, pending token, emitted, round]
        self.dt = g.tensor("dt", (16,), "u32", "state")     # draft tokens d_1 .. d_k
        self.out = g.tensor("out", (max_new + 2 * T + 8,), "u32", "state")
        self.stats = g.tensor("stats", (16,), "u32", "state")   # rounds by accepted length
        if drafter == "model":
            self.drf = net_class(draft)(g, draft, dcache, "d.", max_new, dknobs, slack=T)
            assert self.tgt.offset == self.drf.offset, "target and draft caches must hold the same prompt"
            self.sd0 = g.tensor("sd0", (8,), "i32", "state")    # draft 2-row step: [pos - 1, token there, -, round]
            self.dtd = g.tensor("dtd", (4,), "u32", "state")    #                   [pending token]
            self.sd = g.tensor("sd", (8,), "i32", "state")      # draft single-token steps: same words as sv
            emit_draft(g, self.drf, k, self.sd0, self.dtd, self.sd, self.dt)
        else:
            assert drafter == "ngram"
            self.hist_len = self.offset + max_new + 2 * T + 16
            h0 = np.zeros(self.hist_len, np.uint32)
            h0[: self.offset] = prompt_ids
            self.hist = g.tensor("hist", (self.hist_len,), "u32", "state", init=mx.array(h0))
            g.emit(M.ngram_draft(k, *ngram), hist=self.hist, sv=self.sv, dt=self.dt, note="ngram draft")
        part, np_ = self.tgt.verify(T, self.sv, self.dt)
        kw = dict(sd0=self.sd0, dtd=self.dtd) if drafter == "model" else dict(hist=self.hist)
        g.emit(M.spec_accept(T, drafter == "model", drafter == "ngram"), part=part, dt=self.dt, sv=self.sv, out=self.out, stats=self.stats, np_=np_, note="accept", **kw)
        g.loop(1, stop=(self.sv, 2, 1 << 30))
        self.prog = g.compile()

    def reset(self, token):
        """Host side of a launch: `token` is the pending input at position self.offset (which a caller may move back to replay)."""
        w = np.array(self.sv.array, copy=False)
        w[0], w[1], w[2], w[3] = self.offset, token, 0, 0
        if self.drafter == "model":
            w = np.array(self.sd0.array, copy=False)
            w[0], w[1], w[2], w[3] = self.offset - 1, self.tokens[self.offset - 1], 0, 0
            np.array(self.dtd.array, copy=False)[0] = token
        else:
            np.array(self.hist.array, copy=False)[self.offset] = token
        np.array(self.dt.array, copy=False)[:] = 0
        np.array(self.stats.array, copy=False)[:] = 0

    def run(self, token, n, overshoot=False):
        """Generate n tokens following `token` (the pending input at the current offset): the same ids greedy decoding of the target gives.
        Rounds emit 1..k+1 tokens, so the last one may pass n. overshoot=True returns every token emitted (>= n; they are all valid output);
        otherwise exactly n, and the extra ones are recomputed by the next call."""
        assert n <= self.max_new
        self.reset(token)
        self.prog.run(iters=n, stop_limit=n)
        self.emitted = int(np.array(self.sv.array)[2])
        n = self.emitted if overshoot else n
        out = np.array(self.out.array)[:n].tolist()
        self.tokens[self.offset:] = [int(token)] + out[:-1]
        self.offset += n
        return out

    def accept_histogram(self):
        """Rounds by number of accepted drafts [0 .. k] in the last run."""
        return np.array(self.stats.array)[: self.T].tolist()
