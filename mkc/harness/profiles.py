"""Per-model tuning profiles, written by the autotuner and read by every harness entry point: profiles/<model dir name>.json
    {"knobs": {...}, "spec": {"<draft dir name>": {"tknobs": {...}, "dknobs": {...}}}, "notes": [...]}
"knobs" holds only what differs from the adapter's defaults; a pair's "tknobs" / "dknobs" only what differs from each model's "knobs"."""
import json
from pathlib import Path

from .cases import ROOT

DIR = ROOT / "profiles"


def path(model_dir):
    return DIR / f"{Path(model_dir).name}.json"


def load(model_dir):
    p = path(model_dir)
    return json.loads(p.read_text()) if p.exists() else {}


def knobs(model_dir):
    return load(model_dir).get("knobs", {})


def spec_knobs(model_dir, draft_dir):
    """(target knobs, draft knobs) of a speculative pair: each model's decode profile with the pair's own overrides."""
    s = load(model_dir).get("spec", {}).get(Path(draft_dir).name, {})
    return {**knobs(model_dir), **s.get("tknobs", {})}, {**knobs(draft_dir), **s.get("dknobs", {})}


def save(model_dir, **updates):
    DIR.mkdir(exist_ok=True)
    d = load(model_dir)
    for k, v in updates.items():
        if k == "spec":
            d.setdefault("spec", {}).update(v)
        else:
            d[k] = v
    path(model_dir).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
