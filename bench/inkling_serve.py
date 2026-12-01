"""Run mlx_lm's chat CLI or OpenAI-compatible server with the fused Inkling kernels.

Wraps mlx_lm's `load` so every loaded model gets kernels/inkling_prefill.patch() and,
unless --bf16-kv, the int8 global-layer KV cache. The server is forced to serve requests
one at a time: its batch caches would bypass the single-stream fused path.

    # interactive chat in the terminal
    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_serve chat --model data/inkling/hf

    # streaming OpenAI-compatible server on :8080
    third_party/mlx-lm-inkling/.venv/bin/python -m bench.inkling_serve server --model data/inkling/hf --port 8080

Any other flags are passed through to mlx_lm.chat / mlx_lm.server.
"""

import sys

from kernels.inkling_kvq import quantize_global_caches
from kernels.inkling_prefill import patch


def _wrap_load(load, kv8):
    def wrapped(*a, **kw):
        out = load(*a, **kw)
        model = out[0]
        if getattr(model, "model_type", "") == "inkling2" or hasattr(model.model, "language_model"):
            patch(model)
            if kv8:
                make = model.make_cache
                model.make_cache = lambda: quantize_global_caches(make())
            print(f"[inkling_serve] fused kernels on, KV cache {'int8 (global layers)' if kv8 else 'bf16'}",
                  file=sys.stderr, flush=True)
        return out
    return wrapped


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("chat", "server"):
        print(__doc__)
        sys.exit(1)
    mode = sys.argv.pop(1)
    kv8 = "--bf16-kv" not in sys.argv
    if not kv8:
        sys.argv.remove("--bf16-kv")
    if mode == "chat":
        import mlx_lm.chat as m
        m.load = _wrap_load(m.load, kv8)
        m.main()
    else:
        import mlx_lm.server as m
        m.load = _wrap_load(m.load, kv8)
        orig = m.ModelProvider._load

        def _load(self, *a, **kw):
            orig(self, *a, **kw)
            self.is_batchable = False
        m.ModelProvider._load = _load
        m.main()


if __name__ == "__main__":
    main()
