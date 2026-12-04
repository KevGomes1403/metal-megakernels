"""Can speculative decoding pay off for a target at all? A byte count on the model's real routing: no timing, no draft model.

    uv run python -m mkc applicability gptoss-20b,qwen35-35b [--tokens 256]

A verify pass over T tokens reads the shared weights once, but in a mixture-of-experts layer it reads every expert that any of the T
tokens routes to. With B(T) the weight bytes of a T-token pass, a speculation round that emits n tokens costs at least B(T) against
n B(1) for plain decoding, so even with a free drafter it needs n > B(T) / B(1) tokens per round to break even, and with a perfect
drafter (n = T) it cannot be faster than T B(1) / B(T). Dense targets have B(T) = B(1). The bound is optimistic: it ignores the
drafter's own time and the extra arithmetic of a multi-row pass.
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from . import cases as C

TS = (2, 3, 4, 5)
OUT = C.ROOT / "results/applicability.json"


def verify_bytes(shared, layers, T):
    """Mean weight bytes of a T-token pass over the recorded positions. layers: [(expert indices [L, k], bytes per expert)]."""
    L = len(layers[0][0]) if layers else T
    total = [shared + sum(len(np.unique(inds[p: p + T])) * e for inds, e in layers) for p in range(L - T + 1)]
    return float(np.mean(total))


def bounds(shared, layers, ts=TS):
    b1 = verify_bytes(shared, layers, 1)
    out = {}
    for T in ts:
        r = verify_bytes(shared, layers, T) / b1
        out[T] = dict(bytes_ratio=r, break_even_tokens=r, max_speedup=T / r)
    return b1, out


def record(lm, ids, chunk=64):
    """Run stock MLX over `ids` and note which experts every position uses in every expert layer, and each layer's bytes per expert."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import switch_layers as S
    from mlx_lm.models.cache import make_prompt_cache

    seen, order = {}, []
    originals = {cls: cls.__call__ for cls in (S.SwitchGLU, S.SwitchMLP)}

    def patched(cls):
        def call(self, x, indices):
            if id(self) not in seen:
                seen[id(self)] = (self, [])
                order.append(id(self))
            seen[id(self)][1].append(indices)
            return originals[cls](self, x, indices)
        return call

    try:
        for cls in originals:
            cls.__call__ = patched(cls)
        cache = make_prompt_cache(lm)
        for i in range(0, len(ids), chunk):
            mx.eval(lm(mx.array(ids[i: i + chunk])[None], cache=cache))
            for key in order:
                mx.eval(seen[key][1])
    finally:
        for cls, f in originals.items():
            cls.__call__ = f

    size = lambda m: sum(a.nbytes for _, a in tree_flatten(m.parameters()))
    layers, expert_total = [], 0
    for key in order:
        mod, calls = seen[key]
        experts = max(a.shape[0] for _, a in tree_flatten(mod.parameters()) if a.ndim >= 3)
        inds = np.concatenate([np.array(a).reshape(-1, a.shape[-1]) for a in calls])
        layers.append((inds, size(mod) / experts))
        expert_total += size(mod)
    shared = size(lm) - expert_total
    inner = getattr(lm, "model", None)
    emb = getattr(inner, "embed_tokens", None) or getattr(inner, "embeddings", None)
    if emb is not None and hasattr(lm, "lm_head"):
        shared -= size(emb)          # only one row of the embedding table is read (a tied table is read whole, as the LM head)
    return shared, layers


def measure(key, tokens):
    from mlx_lm import load

    from mkc.archs import arch
    name, path = C.MODELS[key]
    _, _, pick = arch(name)
    model, tok = load(str(C.ROOT / path))
    out = {}
    for text in ("corpus", "chat"):
        ids = C.prompt_ids(tok, f"corpus{tokens}") if text == "corpus" else (C.prompt_ids(tok, "summarize") + C.prompt_ids(tok, "code"))[:tokens]
        shared, layers = record(pick(model), ids)
        b1, t = bounds(shared, layers)
        out[text] = dict(tokens=len(ids), expert_layers=len(layers), shared_mb=shared / 1e6, bytes_per_token_mb=b1 / 1e6,
                         shared_fraction=shared / b1, T={str(k): v for k, v in t.items()})
    return out


def table(results):
    lines = [f"{'target':<16} {'text':<7} {'MB/token':>9} {'shared':>7} " + " ".join(f"{f'T={T}: need / max':>18}" for T in TS)]
    for key, r in results.items():
        for text, v in r.items():
            cells = " ".join(f"{f'{v['T'][str(T)]['break_even_tokens']:.2f} / {v['T'][str(T)]['max_speedup']:.2f}x':>18}" for T in TS)
            lines.append(f"{key:<16} {text:<7} {v['bytes_per_token_mb']:9.0f} {v['shared_fraction']:6.0%} {cells}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc applicability")
    ap.add_argument("models", help="comma-separated registry keys")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one:                              # one model per process: its memory is returned before the next loads
        print("RESULT " + json.dumps(measure(a.models, a.tokens)))
        return
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    keys = a.models.split(",")
    for key in keys:
        p = subprocess.run([sys.executable, "-m", "mkc", "applicability", key, "--tokens", str(a.tokens), "--one"], cwd=C.ROOT, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if p.returncode or line is None:
            print(f"{key}: FAILED\n{(p.stdout + p.stderr)[-2000:]}")
            continue
        results[key] = json.loads(line[7:])
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(table({k: results[k] for k in keys if k in results}))
    print("\nneed: tokens per round needed to break even with a free drafter (= bytes of a T-token pass / bytes of one token).")
    print("max:  speedup over plain decode with a perfect, free drafter (every one of T tokens accepted).")


if __name__ == "__main__":
    main()
