"""Shared timing / result helpers for the microbenchmark suite.

Timing model: wall clock around mx.eval(). Each timed "iteration" enqueues
enough work (R launches) that the per-eval sync cost is amortized; results are
reported per launch. Where a benchmark wants to isolate sync/dispatch cost, it
says so explicitly.
"""

import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Qwen3-30B-A3B shapes (from models/mlx/Qwen3-30B-A3B-4bit/config.json)
HIDDEN = 2048
MOE_INTER = 768
N_EXPERTS = 128
TOPK = 8
N_LAYERS = 48
Q_DIM = 32 * 128
KV_DIM = 4 * 128
VOCAB = 151936
GROUP = 64
BITS = 4
# bytes/param for affine 4-bit, group 64, bf16 scale+bias: 0.5 + 4/64
QBYTES_PER_PARAM = 0.5 + 4 / GROUP
EXPERT_PARAMS = 3 * MOE_INTER * HIDDEN  # gate + up + down


def timeit(fn, *, warmup=3, iters=10):
    """fn() enqueues work and returns array(s). Returns seconds per call stats."""
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t0)
    ts.sort()
    q = lambda p: ts[round(p * (len(ts) - 1))]
    return {"median": statistics.median(ts), "p10": q(0.1), "p90": q(0.9), "min": ts[0], "n": len(ts)}


def scale(stats, k):
    """Divide timing stats by k (per-launch numbers from a batch of k)."""
    return {key: (v / k if key != "n" else v) for key, v in stats.items()}


def env_info():
    sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    return {
        "hw_model": sh("sysctl -n hw.model"),
        "chip": sh("sysctl -n machdep.cpu.brand_string"),
        "macos": platform.mac_ver()[0],
        "mlx": mx.__version__,
        "device": {k: v for k, v in mx.device_info().items()},
        "power": sh("pmset -g batt | head -1"),
        "lowpowermode": sh("pmset -g | grep -i lowpowermode"),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps({"env": env_info(), **data}, indent=2))
    print(f"\n-> wrote {out}")


def fmt_bytes(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024


def clamp(v, lo, hi):
    return max(lo, min(hi, v))
