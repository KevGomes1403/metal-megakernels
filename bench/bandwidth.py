"""Memory bandwidth microbenchmarks.

1. Read bandwidth vs transfer size (64KB .. 2GB), custom Metal kernel, uint4 loads.
   - cold/dep:   each launch reads a fresh region (rotating through a 4GB buffer,
                 so nothing is cache-resident) and depends on the previous launch.
                 This is the realistic "one kernel in a decode step" number.
   - cold/indep: same, but launches have no dependency -> MLX may overlap them.
   - hot/dep:    same region every launch -> shows cache (SLC) effects.
2. Peak copy (read+write) bandwidth, and mx.sum as an MLX-kernel reference.
NOTE: binding a Metal buffer >=256MB adds ~15us to every dispatch on this machine
(measured; threshold between 128MB and 256MB). So reads <=64MB come from a pool of
128MB buffers (like real per-layer tensors); only larger reads use the 4GB buffer.

3. Scattered expert-like reads: 8 chunks of one expert's size
   (gate+up+down @ 4-bit) at random offsets, vs one contiguous read, vs 8 dependent
   single-chunk launches.
"""

import random

import mlx.core as mx

from .common import EXPERT_PARAMS, QBYTES_PER_PARAM, TOPK, clamp, fmt_bytes, save, scale, timeit

BUF_BYTES = 4 << 30
POOL_BUF = 128 << 20
POOL_N = 16  # 2GB of 128MB buffers
VEC = 16  # bytes per uint4
TG = 256

READ_SRC = """
    uint gid = thread_position_in_grid.x;
    uint nthreads = threads_per_grid.x;
    const device uint4* p = (const device uint4*)(buf) + off[0];
    uint4 acc = uint4(0);
    for (uint i = gid; i < NVEC; i += nthreads) acc ^= p[i];
    if (acc.x == 0xDEADBEEFu && acc.y == 0x0BADF00Du) out[0] = acc.z + dep[0];
"""

COPY_SRC = """
    uint gid = thread_position_in_grid.x;
    uint nthreads = threads_per_grid.x;
    const device uint4* s = (const device uint4*)(src);
    device uint4* d = (device uint4*)(out);
    for (uint i = gid; i < NVEC; i += nthreads) d[i] = s[i];
"""

SCATTER_SRC = """
    uint gid = thread_position_in_grid.x;
    uint nthreads = threads_per_grid.x;
    const device uint4* p = (const device uint4*)(buf);
    uint4 acc = uint4(0);
    for (uint i = gid; i < NCHUNK * CVEC; i += nthreads) {
        uint c = i / CVEC;
        acc ^= p[offs[c] + (i - c * CVEC)];
    }
    if (acc.x == 0xDEADBEEFu && acc.y == 0x0BADF00Du) out[0] = acc.z + dep[0];
"""

read_k = mx.fast.metal_kernel(name="bw_read", input_names=["buf", "off", "dep"], output_names=["out"], source=READ_SRC)
copy_k = mx.fast.metal_kernel(name="bw_copy", input_names=["src"], output_names=["out"], source=COPY_SRC)
scatter_k = mx.fast.metal_kernel(
    name="bw_scatter", input_names=["buf", "offs", "dep"], output_names=["out"], source=SCATTER_SRC
)


def read(buf, off, dep, nvec, threads):
    return read_k(
        inputs=[buf, off, dep],
        template=[("NVEC", nvec)],
        grid=(threads, 1, 1),
        threadgroup=(min(TG, threads), 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.uint32],
    )[0]


def thread_options(nvec):
    """Grid sizes to try; best one is reported (we want achievable peak)."""
    opts = [t for t in (10 * 1024, 40 * 1024, 160 * 1024, 640 * 1024) if t < nvec]
    return opts + [nvec] if nvec <= 640 * 1024 else opts


def bench_read_size(bigbuf, pool_bufs, size, dummy, iters):
    nvec = size // VEC
    if size <= POOL_BUF // 2:
        per = POOL_BUF // size
        locs = [(pool_bufs[(i // per) % POOL_N], (i % per) * nvec) for i in range(per * POOL_N)]
    else:
        locs = [(bigbuf, i * nvec) for i in range(max(1, BUF_BYTES // size - 1))]
    locs = locs[:: max(1, len(locs) // 4096)]  # cap pool of offset arrays; still covers >=2GB or whole buffer
    offs = [(b, mx.array([o], dtype=mx.uint32)) for b, o in locs]
    mx.eval([o for _, o in offs])
    n = len(offs)
    R = clamp(256 * 2**20 // size, 1, 1024)  # launches per eval

    def run(threads, mode):
        state = {"i": 0}

        def fn():
            dep = dummy
            outs = []
            for _ in range(R):
                b, off = offs[0] if mode == "hot" else offs[state["i"] % n]
                state["i"] += 1
                o = read(b, off, dep if mode != "cold_indep" else dummy, nvec, threads)
                if mode != "cold_indep":
                    dep = o
                outs.append(o)
            return outs if mode == "cold_indep" else dep

        return scale(timeit(fn, warmup=2, iters=iters), R)

    best_t, best = None, None
    for t in thread_options(nvec):
        s = run(t, "cold_dep")
        if best is None or s["median"] < best["median"]:
            best_t, best = t, s
    res = {"bytes": size, "threads": best_t, "launches_per_eval": R,
           "buffer": "128MB pool" if size <= POOL_BUF // 2 else "4GB"}
    for mode in ("cold_dep", "cold_indep", "hot_dep"):
        s = best if mode == "cold_dep" else run(best_t, mode)
        res[mode] = {"sec_per_launch": s, "GBps": size / s["median"] / 1e9}
    return res


def main():
    print("allocating 4GB buffer ...")
    buf = mx.random.randint(0, 2**31, (BUF_BYTES // 4,), dtype=mx.uint32)
    dummy = mx.zeros((1,), dtype=mx.uint32)
    pool_bufs = [mx.random.randint(0, 2**31, (POOL_BUF // 4,), dtype=mx.uint32) for _ in range(POOL_N)]
    mx.eval(buf, dummy, pool_bufs)

    expert_bytes = int(EXPERT_PARAMS * QBYTES_PER_PARAM) // VEC * VEC
    sizes = sorted({64 << 10 << k for k in range(16)} | {expert_bytes, TOPK * expert_bytes})
    print(f"\n== read bandwidth vs size (expert = {fmt_bytes(expert_bytes)}) ==")
    print(f"{'size':>9} {'threads':>8} {'cold/dep':>10} {'cold/indep':>11} {'hot/dep':>9}  us/launch(cold/dep)")
    sweep = []
    for size in sizes:
        r = bench_read_size(buf, pool_bufs, size, dummy, iters=8 if size >= 256 << 20 else 12)
        sweep.append(r)
        g = lambda m: r[m]["GBps"]
        print(
            f"{fmt_bytes(size):>9} {r['threads']:>8} {g('cold_dep'):>8.1f}GB/s {g('cold_indep'):>9.1f}GB/s "
            f"{g('hot_dep'):>7.1f}GB/s  {r['cold_dep']['sec_per_launch']['median']*1e6:9.1f}"
        )

    print("\n== copy (read+write) and mx.sum reference ==")
    copy = []
    for size in (256 << 20, 1 << 30):
        nvec = size // VEC
        src = buf[: size // 4]
        best = None
        for t in (40 * 1024, 160 * 1024, 640 * 1024):
            fn = lambda: copy_k(
                inputs=[src], template=[("NVEC", nvec)], grid=(t, 1, 1), threadgroup=(TG, 1, 1),
                output_shapes=[(size // 4,)], output_dtypes=[mx.uint32],
            )[0]
            s = timeit(fn, warmup=2, iters=8)
            if best is None or s["median"] < best[1]["median"]:
                best = (t, s)
        bw = 2 * size / best[1]["median"] / 1e9
        copy.append({"bytes": size, "threads": best[0], "sec": best[1], "GBps_rw": bw})
        print(f"copy {fmt_bytes(size):>8}: {bw:6.1f} GB/s (read+write)")
    sums = []
    for size in (256 << 20, 2 << 30):
        x = buf[: size // 4]
        s = timeit(lambda: mx.sum(x), warmup=2, iters=8)
        sums.append({"bytes": size, "sec": s, "GBps": size / s["median"] / 1e9})
        print(f"mx.sum {fmt_bytes(size):>6}: {sums[-1]['GBps']:6.1f} GB/s")

    print(f"\n== expert-like scattered reads: {TOPK} x {fmt_bytes(expert_bytes)} ==")
    cvec = expert_bytes // VEC
    slots = POOL_BUF // expert_bytes  # experts per 128MB buffer
    rng = random.Random(0)
    routings = []  # (buffer, offsets of 8 random experts within it)
    for i in range(512):
        routings.append((pool_bufs[i % POOL_N],
                         mx.array([s * cvec for s in rng.sample(range(slots), TOPK)], dtype=mx.uint32)))
    single_offs = [(b, mx.array([int(v)], dtype=mx.uint32)) for b, r in routings[:64] for v in r.tolist()]
    per = POOL_BUF // (TOPK * expert_bytes)
    contig_offs = [(pool_bufs[i % POOL_N], mx.array([(i // POOL_N % per) * TOPK * cvec], dtype=mx.uint32))
                   for i in range(per * POOL_N)]
    mx.eval([r for _, r in routings], [o for _, o in single_offs], [o for _, o in contig_offs])
    R = 64
    scatter = {}
    for t in (40 * 1024, 160 * 1024, TOPK * cvec):
        st = {"i": 0}

        def fn_scatter():
            dep = dummy
            for _ in range(R):
                b, r = routings[st["i"] % len(routings)]
                dep = scatter_k(
                    inputs=[b, r, dep],
                    template=[("NCHUNK", TOPK), ("CVEC", cvec)], grid=(t, 1, 1), threadgroup=(TG, 1, 1),
                    output_shapes=[(1,)], output_dtypes=[mx.uint32],
                )[0]
                st["i"] += 1
            return dep

        s = scale(timeit(fn_scatter, iters=10), R)
        if "one_kernel_scattered" not in scatter or s["median"] < scatter["one_kernel_scattered"]["sec"]["median"]:
            scatter["one_kernel_scattered"] = {"threads": t, "sec": s}
    best_t = scatter["one_kernel_scattered"]["threads"]

    st = {"i": 0}

    def fn_contig():
        dep = dummy
        for _ in range(R):
            dep = read(*contig_offs[st["i"] % len(contig_offs)], dep, TOPK * cvec, best_t)
            st["i"] += 1
        return dep

    scatter["one_kernel_contiguous"] = {"threads": best_t, "sec": scale(timeit(fn_contig, iters=10), R)}

    best_single = None
    for t in thread_options(cvec):
        st = {"i": 0}

        def fn_sep():
            dep = dummy
            for _ in range(R):
                for _ in range(TOPK):
                    dep = read(*single_offs[st["i"] % len(single_offs)], dep, cvec, t)
                    st["i"] += 1
            return dep

        s = scale(timeit(fn_sep, iters=10), R)
        if best_single is None or s["median"] < best_single[1]["median"]:
            best_single = (t, s)
    scatter["eight_dependent_kernels"] = {"threads": best_single[0], "sec": best_single[1]}

    total = TOPK * expert_bytes
    for k, v in scatter.items():
        v["GBps"] = total / v["sec"]["median"] / 1e9
        print(f"{k:>24}: {v['sec']['median']*1e6:8.1f} us per token-layer  ({v['GBps']:6.1f} GB/s)")

    print("\n== launch cost vs size of bound buffer (64KB read) ==")
    bind = []
    off0 = mx.array([0], dtype=mx.uint32)
    mx.eval(off0)
    for b, label in ((pool_bufs[0], "128MB"), (buf, "4GB")):
        def fn_bind(b=b):
            dep = dummy
            for _ in range(500):
                dep = read(b, off0, dep, 4096, 4096)
            return dep
        s = scale(timeit(fn_bind, iters=8), 500)
        bind.append({"buffer": label, "sec_per_launch": s})
        print(f"{label:>6} buffer: {s['median']*1e6:6.2f} us/launch")

    save("bandwidth", {"bind_cost": bind, "read_sweep": sweep, "copy": copy, "mx_sum": sums,
                       "expert_bytes": expert_bytes, "scatter": scatter})


if __name__ == "__main__":
    main()
