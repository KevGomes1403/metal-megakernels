"""Sustained-load check: does throughput drift over 60s (thermal / power throttling)?

Runs 60s of a bandwidth-bound load (1GB streaming read) and 60s of a compute-bound
load (bf16 4096^2 matmul, dependent chain), sampling throughput ~every 0.5s.
"""

import subprocess
import time

import mlx.core as mx

from .bandwidth import read
from .common import save

DUR = 60.0


def sustain(step, work_per_step, unit):
    samples, t_start = [], time.perf_counter()
    while time.perf_counter() - t_start < DUR:
        t0 = time.perf_counter()
        n = 0
        while time.perf_counter() - t0 < 0.5:
            mx.eval(step())
            n += 1
        dt = time.perf_counter() - t0
        samples.append((round(t0 - t_start, 2), n * work_per_step / dt))
    vals = [v for _, v in samples]
    first, last = sum(vals[:10]) / 10, sum(vals[-20:]) / 20
    print(f"  first 5s: {first:.1f} {unit}   last 10s: {last:.1f} {unit}   min: {min(vals):.1f}   "
          f"drift: {(last / first - 1) * 100:+.1f}%")
    return {"unit": unit, "samples": samples, "first5s": first, "last10s": last, "min": min(vals)}


def main():
    therm = lambda: subprocess.run("pmset -g therm", shell=True, capture_output=True, text=True).stdout
    before = therm()
    buf = mx.random.randint(0, 2**31, ((1 << 30) // 4,), dtype=mx.uint32)
    off, dummy = mx.array([0], dtype=mx.uint32), mx.zeros((1,), dtype=mx.uint32)
    a = (mx.random.normal((4096, 4096)) / 64).astype(mx.bfloat16)
    mx.eval(buf, off, dummy, a)
    print("== 60s streaming read (1GB) ==")
    bw = sustain(lambda: read(buf, off, dummy, (1 << 30) // 16, 655360), (1 << 30) / 1e9, "GB/s")
    print("== 60s bf16 matmul 4096 ==")
    def chain4():
        b = a
        for _ in range(4):
            b = b @ a
        return b

    mm = sustain(chain4, 4 * 2 * 4096**3 / 1e12, "TFLOPS")
    save("thermal", {"bandwidth": bw, "matmul": mm, "pmset_therm_before": before, "pmset_therm_after": therm()})


if __name__ == "__main__":
    main()
