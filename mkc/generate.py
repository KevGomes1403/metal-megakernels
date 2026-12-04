"""Prompt in, text out: stock MLX prefill, then the megakernel decodes in chunked launches.

    uv run python -m mkc qwen35 "Explain why the sky is blue." --max-tokens 200
    uv run python -m mkc gptoss --raw "def fibonacci(n):" --max-tokens 64

The decoder is bound to one prompt (it imports the prefilled KV / recurrent state and sizes its caches for
prompt + max_tokens), so each call builds a graph, compiles the kernel (cached by source) and builds the weight table.
Decoding is greedy; EOS is detected on the host between chunks of `chunk` tokens (tokens after EOS in the last chunk are discarded).
"""
import argparse
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from .archs import arch
from .harness import profiles as P


def eos_ids(tok):
    ids = getattr(tok, "eos_token_ids", None)
    if ids is None:
        ids = [tok.eos_token_id]
    return {int(i) for i in ids if i is not None}


def prefill(lm, ids, step=2048):
    """Stock MLX prefill in `step`-token pieces. Returns (cache, first generated token)."""
    cache = make_prompt_cache(lm)
    for i in range(0, len(ids) - 1, step):
        j = min(i + step, len(ids) - 1)
        lm(mx.array(ids[i:j])[None], cache=cache)
        mx.eval([c.state for c in cache])
    first = int(mx.argmax(lm(mx.array(ids[-1:])[None], cache=cache)[0, -1]))
    mx.eval([c.state for c in cache])
    return cache, first


class Engine:
    """Loads a model once; `generate` yields text segments as they decode."""

    def __init__(self, name, path=None, knobs=None, draft=None, ngram=False, k=2):
        """draft: path of a small same-vocabulary model, or ngram=True: speculative decoding (Qwen3 dense targets), k drafts per round.
        Output is identical to plain greedy decoding either way."""
        self.name = name
        default, self.Dec, pick = arch(name)
        self.model, self.tok = load(path or default)
        # the model's tuning profile (python -m mkc tune), overridden by explicit knobs
        self.knobs = {**P.knobs(path or default), **(knobs or {})}
        self.draft_knobs = {}
        if draft:
            tk, self.draft_knobs = P.spec_knobs(path or default, draft)
            self.spec_knobs = {**tk, **(knobs or {})}
        else:
            self.spec_knobs = self.knobs
        self.lm = pick(self.model)
        self.eos = eos_ids(self.tok)
        self.k, self.ngram, self.draft = k, ngram, (load(draft)[0] if draft else None)
        assert not (self.draft or ngram) or name in ("qwen3", "qwen2", "llama", "mistral", "dense", "qwen3moe"), "speculation: dense or Qwen3-MoE targets"
        self.last_hist = None

    def encode(self, prompt, chat=True):
        t = self.tok
        if chat and getattr(t, "chat_template", None):
            return list(t.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True))
        return list(t.encode(prompt))

    def generate(self, prompt, max_tokens=256, chat=True, chunk=16, stats=None):
        """Yield decoded text pieces. `stats` (a dict) receives prompt_tokens, new_tokens, prefill_s, setup_s, decode_s."""
        ids = self.encode(prompt, chat)
        t0 = time.perf_counter()
        cache, first = prefill(self.lm, ids)
        t1 = time.perf_counter()
        if self.draft is not None or self.ngram:
            from .spec import SpecDecoder
            if self.ngram:
                dec = SpecDecoder(self.model, cache, k=self.k, max_new=max_tokens + chunk + 8, tknobs=self.knobs, drafter="ngram", prompt_ids=ids)
            else:
                dcache, _ = prefill(self.draft, ids)
                dec = SpecDecoder(self.model, cache, self.draft, dcache, k=self.k, max_new=max_tokens + chunk + 8, tknobs=self.spec_knobs,
                                  dknobs=self.draft_knobs, prompt_ids=ids)
        else:
            dec = self.Dec(self.model, cache, max_new=max_tokens + chunk + 8, knobs=self.knobs)
        dec.prog.run(iters=1, compile_only=True)   # pay the kernel compile before timing decode
        t2 = time.perf_counter()
        det = self.tok.detokenizer
        det.reset()
        out, done = [], first in self.eos
        if not done:
            out.append(first)
            det.add_token(first)
            seg = det.last_segment   # read once: the property consumes the pending text
            if seg:
                yield seg
        accepted = []   # speculation: rounds by number of accepted drafts, over all launches (each launch counts from zero)
        while not done and len(out) < max_tokens:
            want = min(chunk, max_tokens - len(out))
            spec = self.draft is not None or self.ngram   # a speculative round may pass the chunk: its extra tokens are valid output, keep them
            new = dec.run(out[-1], want, overshoot=True)[: max_tokens - len(out)] if spec else dec.run(out[-1], want)
            if spec:
                accepted = [a + b for a, b in zip(accepted or [0] * dec.T, dec.accept_histogram())]
            for t in new:
                if t in self.eos:
                    done = True
                    break
                out.append(t)
                det.add_token(t)
                seg = det.last_segment
                if seg:
                    yield seg
        det.finalize()
        seg = det.last_segment
        if seg:
            yield seg
        if stats is not None:
            stats.update(accept_hist=accepted or None, prompt_tokens=len(ids), new_tokens=len(out), prefill_s=t1 - t0, setup_s=t2 - t1, decode_s=time.perf_counter() - t2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arch", help="qwen3 | qwen2 | llama | qwen3moe | qwen35 | gptoss | nemotron | glm")
    ap.add_argument("prompt")
    ap.add_argument("--model", default=None, help="model directory (default: the arch's model under models/mlx)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--raw", action="store_true", help="no chat template")
    ap.add_argument("--chunk", type=int, default=16, help="tokens per megakernel launch (EOS is checked between launches)")
    ap.add_argument("--knobs", default="", help="k=v,... overrides for the architecture's tuning knobs")
    ap.add_argument("--draft", default=None, help="speculative decoding with this small model (dense and qwen3moe targets; e.g. models/mlx/Qwen3-0.6B-4bit)")
    ap.add_argument("--ngram", action="store_true", help="speculative decoding with the in-kernel n-gram (prompt lookup) drafter")
    ap.add_argument("--k", type=int, default=2, help="drafts per round (verify rows = k + 1, max 5)")
    a = ap.parse_args()
    knobs = {k: int(v) for k, v in (kv.split("=") for kv in a.knobs.split(",") if kv)}
    eng = Engine(a.arch, a.model, knobs, a.draft, a.ngram, a.k)
    st = {}
    for seg in eng.generate(a.prompt, a.max_tokens, not a.raw, a.chunk, st):
        sys.stdout.write(seg)
        sys.stdout.flush()
    print()
    print(f"[{st['prompt_tokens']} prompt tokens, prefill {st['prefill_s']:.2f}s (stock MLX); setup {st['setup_s']:.2f}s; "
          f"{st['new_tokens']} tokens decoded in {st['decode_s']:.2f}s = {st['new_tokens'] / st['decode_s']:.1f} tok/s]"
          + (f" [accepted drafts per round: {st['accept_hist']}]" if st.get("accept_hist") else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
