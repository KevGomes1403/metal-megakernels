"""Raw streaming ceiling on the mkc runtime: read-only sums of a 400 MB buffer with different access patterns.
    uv run python -m bench.mkc_stream_micro
"""
import time

import mlx.core as mx

from mkc.core import Graph, OpDef

from .gpu_health import check

NB = 400 << 20
buf = mx.random.randint(0, 1 << 30, (NB // 4,)).astype(mx.uint32)
mx.eval(buf)
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])


def op(name, body):
    return OpDef(name, [("w", "u32", "r"), ("o", "f32", "w")], [("nwords", "u")], body)


def pat(U, contiguous, half):
    # U uint4 loads per lane per step. contiguous: the simdgroup's U * 512 B block is contiguous (lane stride 16 B within each
    # 512 B row of the block); else lane-major (each lane reads U adjacent uint4 = 16 U contiguous bytes).
    sg_div = 2 if half else 1
    return f"""
        const device uint4* wv = (const device uint4*)w;
        const uint nv = nwords / 4;
        const uint my_sg = {'hgsg' if half else 'gsg'}, n_sg = {'hnsg' if half else 'nsg'};
        float acc = 0.0f;
        if (!{int(half)} || sgi < TPG / 64) {{
            const uint blocks = nv / (32 * {U});
            for (uint b = my_sg; b < blocks; b += n_sg) {{
                uint4 q[{U}];
                for (uint u = 0; u < {U}; u++) q[u] = wv[{'(b * ' + str(U) + ' + u) * 32 + lane' if contiguous else '(b * 32 + lane) * ' + str(U) + ' + u'}];
                for (uint u = 0; u < {U}; u++) acc += float(q[u].x ^ q[u].y ^ q[u].z ^ q[u].w);
            }}
        }}
        acc = simd_sum(acc);
        if (lane == 0) o[gsg] = acc;"""


out = mx.zeros((10 * 1024 // 32 + 8,), mx.float32)
mx.eval(out)
res = []
check()
for U in (1, 2, 4, 8):
    for contiguous in (True, False):
        for half in (False, True):
            g = Graph("s")
            g.emit(op(f"s{U}{int(contiguous)}{int(half)}", pat(U, contiguous, half)), w=g.external("w", buf), o=g.external("o", out, "io"), nwords=NB // 4)
            p = g.compile()
            p.run(compile_only=True)
            ts = []
            for _ in range(9):
                t0 = time.perf_counter(); p.run(); ts.append(time.perf_counter() - t0)
            res.append((NB / min(ts) / 1e9, U, contiguous, half))
for gb, U, c, h in sorted(res, reverse=True):
    print(f"{gb:6.1f} GB/s  U={U} {'sg-contiguous' if c else 'lane-major   '} {'half-sg' if h else 'all-sg '}")
check()
