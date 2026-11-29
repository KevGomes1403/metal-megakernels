"""Parse `xctrace export` of the metal-gpu-intervals table into GPU intervals, split
into regions by idle gaps, and summarize busy time / idle fraction / per-label time.

xctrace XML interns repeated values: the first occurrence of a value carries id="N",
later rows refer to it with ref="N". We resolve that generically.

    python -m bench.trace_parse traces/X.trace [--gap-ms 300] [--labels]
"""

import argparse
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

XPATH = '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]'


def export(trace):
    out = Path(trace).with_suffix(".gpu_intervals.xml")
    if not out.exists():
        with open(out, "w") as fh:
            subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", XPATH],
                           stdout=fh, stderr=subprocess.DEVNULL, check=True)
    return out


def rows(xml_path):
    root = ET.parse(xml_path).getroot()
    schema = root.find(".//schema")
    cols = [c.findtext("mnemonic") for c in schema.findall("col")]
    interned = {}

    def val(e):
        if "ref" in e.attrib:
            return interned[e.attrib["ref"]]
        v = {"text": (e.text or "").strip(), "fmt": e.attrib.get("fmt", ""), "tag": e.tag,
             "children": [val(c) for c in e]}
        if "id" in e.attrib:
            interned[e.attrib["id"]] = v
        return v

    for r in root.iter("row"):
        vals = [val(e) for e in r]
        yield dict(zip(cols, vals))


def intervals(trace, process_substr="python"):
    out = []
    for r in rows(export(trace)):
        proc = r.get("process", {})
        pname = proc.get("fmt", "") if proc else ""
        if process_substr not in pname.lower():
            continue
        lab = r.get("event-label") or {}
        out.append({
            "start": int(r["start"]["text"]), "dur": int(r["duration"]["text"]),
            "label": lab.get("fmt") or lab.get("text", ""),
            "channel": (r.get("channel-name") or {}).get("fmt", ""),
            "depth": int((r.get("event-depth") or {}).get("text") or 0),
            "cmdbuf": (r.get("cmdbuffer-id") or {}).get("text", ""),
        })
    out.sort(key=lambda x: x["start"])
    return out


def regions(iv, gap_ns):
    reg, cur = [], []
    for x in iv:
        if cur and x["start"] - max(c["start"] + c["dur"] for c in cur[-50:]) > gap_ns:
            reg.append(cur)
            cur = []
        cur.append(x)
    if cur:
        reg.append(cur)
    return reg


def busy_ns(iv):
    """Union of intervals (they can overlap / nest)."""
    tot, end = 0, -1
    for x in sorted(iv, key=lambda x: x["start"]):
        s, e = x["start"], x["start"] + x["dur"]
        if s > end:
            tot += e - s
            end = e
        elif e > end:
            tot += e - end
            end = e
    return tot


def summarize(iv, labels=False, top=25):
    span = max(x["start"] + x["dur"] for x in iv) - iv[0]["start"]
    b = busy_ns(iv)
    s = {"n": len(iv), "span_ms": span / 1e6, "busy_ms": b / 1e6, "idle_frac": 1 - b / span}
    if labels:
        agg = defaultdict(lambda: [0, 0])
        for x in iv:
            agg[x["label"]][0] += x["dur"]
            agg[x["label"]][1] += 1
        s["labels"] = sorted(((k, v[0] / 1e6, v[1]) for k, v in agg.items()), key=lambda t: -t[1])[:top]
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--gap-ms", type=float, default=300)
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--dump", type=int, default=0, help="print first N intervals")
    a = ap.parse_args()
    iv = intervals(a.trace)
    for x in iv[: a.dump]:
        print(x)
    for i, r in enumerate(regions(iv, a.gap_ms * 1e6)):
        s = summarize(r, a.labels)
        print(f"region {i}: {s['n']} intervals, span {s['span_ms']:.2f} ms, busy {s['busy_ms']:.2f} ms, "
              f"idle {s['idle_frac']:.1%}")
        for lab, ms, n in s.get("labels", []):
            print(f"    {ms:8.2f} ms  {n:5d}x  {lab}")
