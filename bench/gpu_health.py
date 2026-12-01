"""GPU health check before benchmarking: idle utilization and raw copy bandwidth.

A stuck GPU workload from a dead process (see memory: metal-persistent-kernel-hang) shows
as high idle utilization and ~4 GB/s copies instead of ~120.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.gpu_health
"""

import re
import subprocess
import time

import mlx.core as mx


def utilization():
    out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True,
                         text=True).stdout
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else -1


def copy_gbps():
    a = mx.random.normal((256 << 20,)).astype(mx.float32)
    mx.eval(a)
    ts = []
    for _ in range(5):
        mx.synchronize()
        t = time.perf_counter()
        mx.eval(a * 1.0001)
        ts.append(time.perf_counter() - t)
    return 2 * a.nbytes / min(ts) / 1e9


def check(min_gbps=80):
    u = [utilization() for _ in range(3)]
    bw = copy_gbps()
    ok = bw >= min_gbps
    print(f"GPU idle utilization samples {u}, copy {bw:.0f} GB/s -> {'OK' if ok else 'DEGRADED'}", flush=True)
    return ok


if __name__ == "__main__":
    check()
