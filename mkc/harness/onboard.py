"""One command from a model directory to a gated, tuned, scored megakernel; and what is supported, without touching the GPU.

    uv run python -m mkc models                                      # every directory under models/mlx: adapter, or why not
    uv run python -m mkc onboard models/mlx/NAME [--draft models/mlx/SMALL] [--no-tune]

onboard: read config.json -> pick an adapter or list exactly what is missing -> register (profiles/registry.json, so every later
scorecard covers it) -> correctness gate -> autotune decode (and the speculative pair) -> score -> for every case that is not a win,
run the roofline and keep the report in results/onboard/. It stops at the first wrong output and unregisters the model.
Anything left in the report is the agent's work queue (.claude/skills/mkc-optimization-loop).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from . import cases as C
from .scorecard import LEDGER, score

DENSE = ("qwen3", "qwen2", "llama", "mistral")
ADAPTERS = {**{t: t for t in DENSE}, "qwen3_moe": "qwen3moe", "qwen3_5_moe": "qwen35", "gpt_oss": "gptoss", "nemotron_h": "nemotron", "glm4_moe_lite": "glm"}


def has_tensor(model_dir, name):
    """Is `name` in any of the directory's safetensors files? Reads only their headers."""
    for f in Path(model_dir).glob("model*.safetensors"):
        with f.open("rb") as fh:
            if name in json.loads(fh.read(int.from_bytes(fh.read(8), "little"))):
                return True
    return False


def inspect(model_dir):
    """config.json -> (adapter or None, list of reasons it cannot run). Static: reads no weights."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    cfg = {**cfg, **cfg.get("text_config", {})} if "text_config" in cfg else cfg
    mt = cfg.get("model_type", "?")
    arch = ADAPTERS.get(mt) or ADAPTERS.get(mt.replace("_text", ""))
    why = []
    if not list(Path(model_dir).glob("model*.safetensors")):
        why.append("no model*.safetensors: mlx_lm cannot load it (older uploads name the file weights.*.safetensors)")
    if C.missing_shards(model_dir):
        why.append(f"incomplete download: {len(C.missing_shards(model_dir))} weight files missing")
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if arch is None:
        return None, why + [f"no adapter for model_type '{mt}'"]
    if not q.get("bits"):
        why.append("not quantized: the ops read 4-bit MLX weights")
    if arch in DENSE or arch == "qwen3moe":
        if (q.get("bits"), q.get("group_size"), q.get("mode", "affine")) != (4, 64, "affine"):
            why.append(f"quantization {q.get('bits')}-bit group {q.get('group_size')} {q.get('mode', 'affine')}: dense ops need affine 4-bit, group 64")
        if any(isinstance(v, dict) for v in q.values()):
            why.append("per-layer quantization overrides")
        hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        if hd not in (64, 128):
            why.append(f"head_dim {hd}: the attention ops take 64 or 128")
        rs = cfg.get("rope_scaling") or {}
        if (rs.get("rope_type") or rs.get("type") or "default") not in ("default", "llama3"):
            why.append(f"rope scaling '{rs.get('rope_type') or rs.get('type')}'")
        if cfg.get("mlp_bias"):
            why.append("MLP biases")
        if cfg.get("rope_traditional"):
            why.append("traditional rope layout")
        if cfg.get("use_sliding_window") or "sliding_attention" in (cfg.get("layer_types") or []):
            why.append("sliding-window attention in the dense adapter")
        if cfg.get("tie_word_embeddings") and not has_tensor(model_dir, "model.embed_tokens.scales"):
            why.append("tied, unquantized embedding used as the LM head")
        for k in ("hidden_size", "intermediate_size"):
            if cfg[k] % 64:
                why.append(f"{k} {cfg[k]} is not a multiple of 64")
    return arch, why


def key_of(model_dir):
    return re.sub(r"-(instruct|it|chat)|-\d+bit|-mlx", "", Path(model_dir).name.lower())


def relative(model_dir):
    p = Path(model_dir).resolve()
    return str(p.relative_to(C.ROOT)) if p.is_relative_to(C.ROOT) else str(p)


def registered(model_dir):
    return next((k for k, (_, d) in C.MODELS.items() if (C.ROOT / d).resolve() == Path(model_dir).resolve()), None)


def list_models(argv=None):
    root = C.ROOT / "models/mlx"
    print(f"{'directory':<38} {'key':<22} {'adapter':<9} status")
    for d in sorted(p for p in root.iterdir() if (p / "config.json").exists()):
        arch, why = inspect(d)
        key = registered(d)
        status = "under test" if key and C.available(key) else "ready to onboard" if arch and not why else "unsupported: " + "; ".join(why)
        print(f"{d.name:<38} {key or '-':<22} {arch or '-':<9} {status}")


def run(*args):
    print(f"\n$ python -m {' '.join(args)}", flush=True)
    return subprocess.run([sys.executable, "-m", *args], cwd=C.ROOT).returncode


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mkc onboard")
    ap.add_argument("model_dir")
    ap.add_argument("--name", default="", help="registry key (default: derived from the directory name)")
    ap.add_argument("--draft", default="", help="directory of a small model with the same tokenizer: also onboard the speculative pair")
    ap.add_argument("--no-tune", action="store_true")
    a = ap.parse_args(argv)
    added = []

    def add(model_dir, name=""):
        key = registered(model_dir)
        if key:
            return key
        arch, why = inspect(model_dir)
        if why or not arch:
            raise SystemExit(f"{model_dir} cannot run yet:\n  - " + "\n  - ".join(why))
        key = name or key_of(model_dir)
        assert key not in C.MODELS, f"key '{key}' is taken: pass --name"
        C.register(key, arch, relative(model_dir))
        added.append(key)
        print(f"registered {key} (adapter {arch})")
        return key

    key = add(a.model_dir, a.name)
    dkey = add(a.draft) if a.draft else None
    if dkey:
        cfg = [json.loads((C.ROOT / C.MODELS[k][1] / "config.json").read_text()) for k in (key, dkey)]
        assert C.MODELS[key][0] in (*DENSE, "qwen3moe") and C.MODELS[dkey][0] in DENSE, "speculation: dense or Qwen3-MoE target, dense draft"
        assert cfg[0]["vocab_size"] == cfg[1]["vocab_size"], "target and draft have different vocabularies"
        C.register_pair(key, dkey)

    # 1. correctness before anything is tuned: a quick run of the decode gate
    for k in [x for x in (dkey, key) if x in added]:
        print(f"\ncorrectness gate: {k}", flush=True)
        rows, failed = score([k], ("decode",), quick=True, note="onboard: first gate")
        wrong = [r for r in rows if not r["correct"]]
        if failed or wrong:
            for x in added:
                C.unregister(x)
            what = "its output differs from stock MLX: the adapter computes something else" if wrong else "it did not run (traceback above)"
            raise SystemExit(f"{k}: {what}. Unregistered.")
    # 2. tune
    if not a.no_tune:
        for k in [x for x in (dkey, key) if x in added]:
            run("mkc", "tune", k)
        if dkey:
            run("mkc", "tune", key, "--spec", "--ctx", "700")
    # 3. score, and diagnose what is not a win
    keys = ",".join(dict.fromkeys(added + [key]))
    wrong = run("mkc", "scorecard", "--models", keys, "--note", "onboard")
    latest = {}
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r["model"].split("+")[0] in keys.split(",") and not r["quick"]:
            latest[r["model"], r["case"]] = r
    left = [r for r in latest.values() if r["verdict"] != "win"]
    out = C.ROOT / "results/onboard"
    out.mkdir(parents=True, exist_ok=True)
    for k in sorted({r["model"] for r in left if r["kind"] == "decode"}):
        ctx = max(int(r["case"][3:]) for r in left if r["model"] == k)
        run("mkc", "roofline", k, "--ctx", str(ctx), "--json", str(out / f"{k}_roofline_ctx{ctx}.json"))
    report = [f"{key}: {len(latest)} cases, {len(latest) - len(left)} faster than stock, {len(left)} not"] + [
        f"  {r['model']} {r['case']}: {r['speedup']:.3f}x ({r['lo']:.3f}-{r['hi']:.3f}) {r['verdict']}" for r in left]
    (out / f"{key}.txt").write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report))
    raise SystemExit(wrong)


if __name__ == "__main__":
    main()
