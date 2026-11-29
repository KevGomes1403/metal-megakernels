"""Map trace regions to the names trace_target wrote, and summarize each.

    python -m bench.trace_report traces/stock      # expects traces/stock.trace + .regions.json
    python -m bench.trace_report traces/ops --labels

Stock run: busy / span / GPU-idle fraction per region (the gaps a megakernel removes).
Ops run (MLX_MAX_OPS_PER_BUFFER=1, debug labels): per-op GPU time by primitive name.
Note: with one op per command buffer the *gaps* are inflated by per-buffer commit
cost; use ops runs only for per-op durations, stock runs for idle fraction.
"""

import json
import re
import sys
from collections import defaultdict

from .trace_parse import busy_ns, intervals


def op_name(label):
    """Trace label is "<command buffer label>:<encoder label>  (python (pid)) 0x...".
    Patched debug MLX: encoder label = kernel name(s) ("+"-joined). Otherwise the encoder
    label is the default "Compute Command N" and we fall back to the primitive name."""
    m = re.match(r"(.*?):(.*?)\s+\(python", label)
    if not m:
        return label.strip()
    cbuf, enc = m.group(1).strip(), m.group(2).strip()
    if enc and not enc.startswith("Compute Command"):
        # Instruments joins label snapshots with " & "; the patch joins kernels with "+".
        # An interval can hold several kernels (one primitive may dispatch more than one),
        # so label it with the full ordered set rather than guessing which one dominated.
        ks = []
        for k in enc.split(" & ")[-1].split("+"):
            if k not in ks:
                ks.append(k)
        return " + ".join(ks)
    return re.sub(r"^Command Buffer \d+", "", cbuf).strip() or cbuf


def main():
    base = sys.argv[1]
    labels = "--labels" in sys.argv
    meta_all = json.load(open(base + ".regions.json"))
    names = meta_all["regions"]
    iv = intervals(base + ".trace")
    # marker: first interval with >=1.5s of idle before and after it
    ends = [x["start"] + x["dur"] for x in iv]
    mk = next(i for i in range(1, len(iv) - 1)
              if iv[i]["start"] - max(ends[:i]) > 1.5e9 and iv[i + 1]["start"] - ends[i] > 1.5e9)
    offset = iv[mk]["start"] - meta_all["marker_ns"]  # trace_time = perf_counter + offset
    reg = []
    for m in names:
        lo, hi = m["t0"] + offset, m["t1"] + offset
        reg.append([x for x in iv if x["start"] >= lo - 2e6 and x["start"] < hi])
    assert all(reg), "empty region: clock alignment failed"
    out = []
    groups = defaultdict(list)
    for meta, r in zip(names, reg):
        span = (max(x["start"] + x["dur"] for x in r) - r[0]["start"]) / 1e6
        busy = busy_ns(r) / 1e6
        row = {**meta, "n_intervals": len(r), "span_ms": span, "busy_ms": busy, "idle_frac": 1 - busy / span}
        if labels:
            agg = defaultdict(lambda: [0.0, 0])
            for x in r:
                a = agg[op_name(x["label"])]
                a[0] += x["dur"] / 1e6
                a[1] += 1
            row["ops"] = sorted(([k, v[0], v[1]] for k, v in agg.items()), key=lambda t: -t[1])
        out.append(row)
        groups[meta["name"].split("#")[0]].append(row)

    for g, rows in groups.items():
        r = min(rows, key=lambda x: x["span_ms"])  # best rep
        per = f"  per token {r['span_ms']/r['tokens']:.2f} ms (busy {r['busy_ms']/r['tokens']:.2f})" if "tokens" in r else ""
        print(f"{g:>22}: span {r['span_ms']:8.2f} ms  busy {r['busy_ms']:8.2f} ms  GPU idle {r['idle_frac']:5.1%}  "
              f"cmdbufs {r['n_intervals']}{per}")
        if labels:
            tot = sum(o[1] for o in r["ops"])
            for name, ms, n in r["ops"][:14]:
                print(f"        {ms:8.2f} ms {ms/tot:6.1%}  {n:5d}x  {name}")
    json.dump(out, open(base + ".report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
