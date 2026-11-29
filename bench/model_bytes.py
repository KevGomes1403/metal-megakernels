"""Bytes / FLOPs accounting for the MLX 4-bit Qwen3-30B-A3B checkpoint.

Reads safetensors headers only (no weights loaded) and splits tensors into:
  experts (switch_mlp.*), embed, lm_head, and everything else ("dense": attention,
  router, norms). Decode reads dense + lm_head + TOPK/N_EXPERTS of experts per token
  (per-layer distinct experts; one token uses exactly 8 per layer), plus KV.
"""

import json
import struct
from functools import lru_cache
from pathlib import Path

from .common import N_EXPERTS, TOPK

MODEL = Path(__file__).resolve().parent.parent / "models/mlx/Qwen3-30B-A3B-4bit"
DT_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I32": 4, "U8": 1}


@lru_cache
def account(model_dir=MODEL):
    cfg = json.loads((model_dir / "config.json").read_text())
    bits = cfg["quantization"]["bits"]
    cats = {k: {"bytes": 0, "params": 0} for k in ("experts", "embed", "lm_head", "dense")}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            numel = 1
            for d in meta["shape"]:
                numel *= d
            nbytes = numel * DT_BYTES[meta["dtype"]]
            cat = ("experts" if "switch_mlp" in name else "embed" if "embed_tokens" in name
                   else "lm_head" if name.startswith("lm_head") else "dense")
            cats[cat]["bytes"] += nbytes
            if name.endswith(".weight"):
                # packed uint32 -> 32/bits params per element; unquantized (norms) count as-is
                cats[cat]["params"] += numel * (32 // bits) if meta["dtype"] == "U32" else numel
    L, kvh, hd, nh = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_attention_heads"]
    frac = TOPK / N_EXPERTS
    return {
        "categories": cats,
        "decode_weight_bytes": cats["dense"]["bytes"] + cats["lm_head"]["bytes"] + frac * cats["experts"]["bytes"],
        "active_params": cats["dense"]["params"] + cats["lm_head"]["params"] + frac * cats["experts"]["params"],
        "kv_bytes_per_token": L * 2 * kvh * hd * 2,  # K+V, bf16
        "layers": L, "heads": nh, "head_dim": hd,
    }


def decode_bytes(depth):
    a = account()
    return a["decode_weight_bytes"] + depth * a["kv_bytes_per_token"]


def prefill_flops(new, cached=0):
    """Linear FLOPs (2 * active params per token) + causal attention FLOPs (QK^T and PV)
    for `new` tokens attending to `cached` + causal part of themselves."""
    a = account()
    lin = 2 * a["active_params"] * new
    attn = 4 * a["layers"] * a["heads"] * a["head_dim"] * new * (cached + new / 2)
    return lin + attn


if __name__ == "__main__":
    a = account()
    for k, v in a["categories"].items():
        print(f"{k:>8}: {v['bytes']/1e9:6.2f} GB  {v['params']/1e9:6.2f} B params")
    print(f"decode weight bytes/token: {a['decode_weight_bytes']/1e9:.3f} GB")
    print(f"active params/token: {a['active_params']/1e9:.2f} B")
    print(f"KV bytes/token: {a['kv_bytes_per_token']/1e3:.1f} KB")
    for d in (0, 8192, 32768):
        print(f"decode floor @ depth {d:5d}: {decode_bytes(d)/128e9*1e3:5.2f} ms/token at 128 GB/s")
