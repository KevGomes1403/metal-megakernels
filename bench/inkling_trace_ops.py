"""Per-segment GPU time of one Inkling prefill chunk, from a one-op-per-buffer trace.

Record with bench/inkling_trace_target.py and MLX_MAX_OPS_PER_BUFFER=0 (MLX commits when
ops > limit, so 0 gives one op per command buffer), then:

    python3 -m bench.inkling_trace_ops traces/ink_op1

Independent command buffers overlap on the GPU, and a cheap kernel's interval can span a
long one. Each instant goes to the most recently started active interval.

Each layer visit is cut at fixed anchor kernels:
  attn_in   post-MLP conv of the previous visit .. relative_attention (norms, depth attention,
            message gates, q/k/v/r/gate/sink projections, k/v convs, clips, bias table)
  attn      relative_attention
  post_attn relative_attention .. expert_routing (gate, o_proj, conv, residual, depth
            attention, message gate, norm, router GEMM)
  route     expert_routing .. first gather_qmm (sort, row gather)
  experts   gather_qmm gate_up .. gather_qmm down (incl. SwiGLU)
  combine   down gather_qmm .. post-MLP conv (unsort, cast, weight, sum over top-8)
"""

import json
import re
import sys
from collections import defaultdict

from .trace_parse import intervals


def parse(label):
    m = re.match(r"(.*?):(.*?)\s+\(python", label)
    if not m:  # unlabeled buffer (e.g. a blit or wait)
        return label.strip(), label.strip()
    return m.group(1).strip(), m.group(2).strip().split(" & ")[-1]


def regions(base):
    iv = intervals(base + ".trace")
    meta = json.load(open(base + ".regions.json"))
    clusters, end = [[iv[0]]], iv[0]["start"] + iv[0]["dur"]
    for x in iv[1:]:
        if x["start"] - end > 1.5e9:
            clusters.append([])
        clusters[-1].append(x)
        end = max(end, x["start"] + x["dur"])
    mk = next(c for c in clusters if len(c) <= 4)
    off = mk[0]["start"] - meta["marker_ns"]
    for r in meta["regions"]:
        lo, hi = r["t0"] + off, r["t1"] + off
        yield r, [(x["start"], x["dur"], *parse(x["label"])) for x in iv if lo - 2e6 <= x["start"] < hi]


HEAVY = {"attn": 3, "expert_mm": 2, "gemm": 1}


def owned(R):
    """Wall time owned by each interval. A heavy kernel (attention, expert matmul, GEMM) owns
    any instant it is active in, so small ops that overlap it count as hidden (glue times are
    lower bounds). Otherwise the latest-started active interval owns the instant."""
    ev = sorted([(s, 1, i) for i, (s, d, *_) in enumerate(R)] + [(s + d, -1, i) for i, (s, d, *_) in enumerate(R)])
    pri = [HEAVY.get(kind(k), 0) for *_, k in R]
    own, act, t0 = [0.0] * len(R), [], None
    for t, typ, i in ev:
        if act and t0 is not None:
            own[max(act, key=lambda j: (pri[j], R[j][0]))] += t - t0
        t0 = t
        act.append(i) if typ == 1 else act.remove(i)
    return own


def kind(k):
    for pat, name in (("gather_qmm", "expert_mm"), ("relative_attention", "attn"), ("steel_gemm", "gemm"),
                      ("depth_attention", "depth_attn"), ("depthwise_conv", "conv"), (r"^rms", "rms"),
                      ("expert_routing|mbsort|uint32", "route"), ("gather_front", "row_gather"),
                      ("reduce", "reduce"), (r"copy", "copy/cast"), (r"^[A-Z][a-z]?f4I|^[A-Z]f4", "fused_ew")):
        if re.search(pat, k):
            return name
    return "elementwise"


def segments(R, own):
    seg = defaultdict(float)
    kinds = defaultdict(float)
    by = defaultdict(lambda: defaultdict(float))
    cur, n_qmm = "prelude", 0
    for i, (s, d, prim, k) in enumerate(R):
        kd = kind(k)
        if kd == "attn":
            cur = "attn"
        elif cur == "attn":
            cur = "post_attn"
        if "expert_routing" in k:
            cur = "route"
        if kd == "expert_mm":
            n_qmm += 1
            cur = "experts"
        elif cur == "experts" and n_qmm % 2 == 0:
            cur = "combine"
        if kd == "conv" and cur == "combine":
            cur = "attn_in"
        seg[cur] += own[i]
        kinds[kd] += own[i]
        by[cur][kd] += own[i]
    return seg, kinds, by


def main():
    base = sys.argv[1]
    for r, R in regions(base):
        if not r["name"].endswith("#1"):
            continue
        own = owned(R)
        span = (max(s + d for s, d, *_ in R) - R[0][0]) / 1e6
        seg, kinds, by = segments(R, own)
        print(f"\n{r['name']}: {len(R)} kernels, span {span:.0f} ms, owned {sum(own)/1e6:.0f} ms")
        for name, t in sorted(seg.items(), key=lambda x: -x[1]):
            parts = ", ".join(f"{k} {v/1e6:.0f}" for k, v in sorted(by[name].items(), key=lambda x: -x[1]) if v > 5e6)
            print(f"  {name:10s} {t/1e6:7.0f} ms  {t/sum(own):5.1%}   [{parts}]")
        print("  by kernel kind: " + ", ".join(f"{k} {v/1e6:.0f}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])))
        n = defaultdict(int)
        for *_, k in R:
            n[kind(k)] += 1
        print("  kernel counts: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
