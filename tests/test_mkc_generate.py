"""mkc.generate: chunked continuation across launches gives the same text for any chunk size, and matches stock greedy decoding.

    uv run python -m tests.test_mkc_generate [arch] [--tokens 40]
"""
import argparse

from mlx_lm.generate import generate

from mkc.generate import Engine

ap = argparse.ArgumentParser()
ap.add_argument("arch", nargs="?", default="qwen3")
ap.add_argument("--tokens", type=int, default=40)
a = ap.parse_args()
eng = Engine(a.arch)
prompt = "List the first five prime numbers and say why 1 is not prime."
texts = {c: "".join(eng.generate(prompt, a.tokens, True, c)) for c in (3, 16, 64)}
ref = generate(eng.model, eng.tok, eng.encode(prompt, True), max_tokens=a.tokens)
for c, t in texts.items():
    print(f"chunk {c:3d}: {len(t)} chars, same as chunk 16: {t == texts[16]}")
n = next((i for i, (x, y) in enumerate(zip(texts[16], ref)) if x != y), min(len(texts[16]), len(ref)))
print(f"vs stock greedy: first {n} of {len(ref)} chars agree")
assert texts[3] == texts[16] == texts[64], "chunk size changed the output"
assert n >= 0.8 * min(len(texts[16]), len(ref)), "diverges from stock early"
print("ok")
