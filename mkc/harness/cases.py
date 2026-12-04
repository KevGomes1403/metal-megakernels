"""What the system must be good at. A model entry is all the harness needs to know about a model: its architecture adapter and
directory. A spec pair adds a draft model with the same tokenizer. Entries come from the table below and from profiles/registry.json
(written by `python -m mkc onboard`); either way a registered model is under every gate."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODELS = {   # key -> (architecture adapter in mkc/archs.py, model directory)
    "qwen3-0.6b": ("qwen3", "models/mlx/Qwen3-0.6B-4bit"),
    "qwen3-4b": ("qwen3", "models/mlx/Qwen3-4B-4bit"),
    "qwen3-8b": ("qwen3", "models/mlx/Qwen3-8B-4bit"),
    "qwen2.5-1.5b": ("qwen2", "models/mlx/Qwen2.5-1.5B-Instruct-4bit"),
    "qwen2.5-7b": ("qwen2", "models/mlx/Qwen2.5-7B-Instruct-4bit"),
    "llama3.2-3b": ("llama", "models/mlx/Llama-3.2-3B-Instruct-4bit"),
    "qwen3-30b-moe": ("qwen3moe", "models/mlx/Qwen3-30B-A3B-4bit"),
    "qwen35-35b": ("qwen35", "models/mlx/Qwen3.5-35B-A3B-4bit"),
    "gptoss-20b": ("gptoss", "models/mlx/gpt-oss-20b-MXFP4-Q4"),
    "nemotron-30b": ("nemotron", "models/mlx/Nemotron-3-Nano-30B-A3B-4bit"),
    "glm47-flash": ("glm", "models/mlx/GLM-4.7-Flash-4bit"),
}

SPEC_PAIRS = {"qwen3-30b-moe": "qwen3-0.6b", "qwen3-4b": "qwen3-0.6b", "qwen3-8b": "qwen3-0.6b", "qwen2.5-7b": "qwen2.5-1.5b"}   # target -> draft

REGISTRY = ROOT / "profiles/registry.json"


def _registry():
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {"models": {}, "pairs": {}}


def _save(reg):
    REGISTRY.parent.mkdir(exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=1, sort_keys=True) + "\n")


def register(key, arch, model_dir):
    reg = _registry()
    reg["models"][key] = [arch, model_dir]
    _save(reg)
    MODELS[key] = (arch, model_dir)


def register_pair(target, draft):
    reg = _registry()
    reg["pairs"][target] = draft
    _save(reg)
    SPEC_PAIRS[target] = draft


def unregister(key):
    reg = _registry()
    reg["models"].pop(key, None)
    reg["pairs"] = {t: d for t, d in reg["pairs"].items() if key not in (t, d)}
    _save(reg)
    MODELS.pop(key, None)


MODELS.update({k: tuple(v) for k, v in _registry()["models"].items()})
SPEC_PAIRS.update(_registry()["pairs"])

DECODE_CTX = (64, 512, 2000)
DECODE_TOKENS, PROBES, SPEC_TOKENS = 32, 6, 96     # gated (and timed) greedy tokens per case; extra short prompts per model
SPEC_KS = (1, 2, 3)
SPEC_PROMPTS = ("corpus700", "code", "table", "summarize", "explain")   # corpus<N>: raw source text of N tokens; others: chat tasks


def missing_shards(model_dir):
    """Weight files the safetensors index names that are not there (a partial download)."""
    index = Path(model_dir) / "model.safetensors.index.json"
    if not index.exists():
        return []
    return sorted(f for f in set(json.loads(index.read_text())["weight_map"].values()) if not (Path(model_dir) / f).exists())


def available(key):
    d = ROOT / MODELS[key][1]
    return (d / "config.json").exists() and bool(list(d.glob("model*.safetensors"))) and not missing_shards(d)


def chat_task(name):
    """The chat prompts, frozen in prompts.json: a benchmark input must not change when a file of the repo is edited."""
    return json.loads((ROOT / "mkc/harness/prompts.json").read_text())[name]


def prompt_ids(tok, name):
    if name.startswith("corpus"):
        from bench.e2e_mlx import corpus_tokens
        return list(corpus_tokens(tok, int(name[6:])))
    return list(tok.apply_chat_template([{"role": "user", "content": chat_task(name)}], add_generation_prompt=True, tokenize=True, enable_thinking=False))
