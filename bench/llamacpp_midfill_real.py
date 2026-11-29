"""llama.cpp midfill with *real* text (llama-bench uses random tokens, which route
uniformly and touch ~all experts). Uses llama-server's prompt cache: send prefix P,
then P + S fresh tokens with n_predict=1, and read the server's own timings
(prompt_n = new tokens processed, prompt_ms). Same token ids as the MLX runs.

    uv run python -m bench.llamacpp_midfill_real
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from .common import save
from .e2e_mlx import corpus_tokens
from .model_bytes import MODEL

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "third_party/llama.cpp/build/bin/llama-server"
GGUF = ROOT / "models/gguf/Qwen3-30B-A3B-Q4_K_M.gguf"
PORT = 8093


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ids = corpus_tokens(AutoTokenizer.from_pretrained(str(MODEL)), 30000)
    proc = subprocess.Popen([str(SERVER), "-m", str(GGUF), "-fa", "on", "-c", "16384", "-np", "1",
                             "--host", "127.0.0.1", "--port", str(PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
                break
            except Exception:
                time.sleep(1)
        rows = []
        print(f"{'P':>6} {'S':>5} {'prompt_n':>8} {'prompt ms':>9}  (median of 3)")
        for P in (0, 8192):
            prefix = ids[:P]
            for si, S in enumerate((8, 16, 32, 64, 128, 256, 1024)):
                ms, ns = [], []
                for rep in range(4):
                    if P:
                        post("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True})
                    # distinct start per request so the slot never shares a prefix with the last one
                    start = 10000 + rep * 2000 + si * 13
                    t = post("/completion", {"prompt": prefix + ids[start:start + S], "n_predict": 1,
                                             "cache_prompt": True, "temperature": 0})["timings"]
                    if rep:  # rep 0 is warmup
                        ms.append(t["prompt_ms"])
                        ns.append(t["prompt_n"])
                ms.sort()
                rows.append({"P": P, "S": S, "prompt_n": ns, "prompt_ms": ms[1], "all_ms": ms})
                print(f"{P:6d} {S:5d} {min(ns):8d} {ms[1]:9.1f}")
                assert min(ns) == S, f"cache reuse leaked into new tokens: {ns}"
        save("llamacpp_midfill_real", {"rows": rows})
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
