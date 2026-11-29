"""llama.cpp baselines (llama-bench, Metal, flash attention on) on the same grid as
e2e_mlx: cold prefill sweep, decode at depth, midfill (prefill S tokens at depth P).

llama-bench uses random tokens (not real text), f16 KV, ubatch 512 by default.
MBU/MFU use the GGUF's own byte counts (Q4_K_M is heavier than MLX 4-bit).

    uv run python -m bench.e2e_llamacpp [cold decode midfill]
"""

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .common import N_EXPERTS, TOPK, save
from .model_bytes import account, prefill_flops

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "third_party/llama.cpp/build/bin/llama-bench"
GGUF = ROOT / "models/gguf/Qwen3-30B-A3B-Q4_K_M.gguf"
BW, PEAK = 128e9, 15.5e12

GRIDS = {
    "cold": ["-p", "512,1024,2048,4096,8192,16384,32000", "-n", "0", "-r", "3"],
    "decode": ["-p", "0", "-n", "128", "-d", "0,512,1024,2048,4096,8192,16384,32000", "-r", "2"],
    "midfill": ["-p", "64,256,1024,4096", "-n", "0", "-d", "0,2048,8192,16384,24576", "-r", "2"],
}


def gguf_bytes():
    sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
    from gguf import GGUFReader

    cat = defaultdict(int)
    for t in GGUFReader(str(GGUF)).tensors:
        n = t.name
        c = ("experts" if "_exps" in n else "embed" if n.startswith("token_embd")
             else "lm_head" if n.startswith("output.") else "dense")
        cat[c] += int(t.n_bytes)
    return dict(cat), cat["dense"] + cat["lm_head"] + cat["experts"] * TOPK / N_EXPERTS


def bench(args):
    cmd = [str(BENCH), "-m", str(GGUF), "-fa", "1", "-o", "json", *args]
    print(" ".join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main():
    cats, wbytes = gguf_bytes()
    kv = account()["kv_bytes_per_token"]  # f16 KV: same size as MLX bf16
    res = {"gguf_categories": cats, "decode_weight_bytes": wbytes}
    for name in sys.argv[1:] or list(GRIDS):
        rows = bench(GRIDS[name])
        for r in rows:
            P, S, N = r["n_depth"], r["n_prompt"], r["n_gen"]
            sec = r["avg_ns"] / 1e9
            if N:  # decode at depth P
                ms = sec / N * 1e3
                r["derived"] = {"ITL_ms": ms, "MBU": (wbytes + (P + N / 2) * kv) / (ms / 1e3) / BW,
                                "floor_ms": (wbytes + P * kv) / BW * 1e3}
                print(f"decode  depth {P:6d}: {r['avg_ts']:6.1f} tok/s  ITL {ms:6.2f} ms  MBU {r['derived']['MBU']:.1%}")
            else:
                r["derived"] = {"ttft_s": sec, "MFU": prefill_flops(S, P) / sec / PEAK}
                print(f"prefill P {P:6d} S {S:6d}: {r['avg_ts']:7.0f} tok/s  {sec*1e3:8.1f} ms  MFU {r['derived']['MFU']:.1%}")
        res[name] = rows
    save("e2e_llamacpp" + ("_" + "_".join(sys.argv[1:]) if sys.argv[1:] else ""), res)


if __name__ == "__main__":
    main()
