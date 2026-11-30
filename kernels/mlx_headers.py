"""Inline MLX Metal headers (from third_party/mlx, v0.32.5) for mx.fast.metal_kernel.

The installed MLX ships only a compiled metallib, so a custom kernel that reuses MLX's
NAX tiles or quantized loaders gets their source text here. `#include "mlx/..."` lines
are resolved recursively, each file once; utils.h (and what it pulls in) is skipped,
since metal_kernel prepends it. Function constants become macros the caller defines.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "third_party/mlx"
PRELUDE = {"mlx/backend/metal/kernels/utils.h", "mlx/backend/metal/kernels/bf16.h",
           "mlx/backend/metal/kernels/bf16_math.h", "mlx/backend/metal/kernels/complex.h",
           "mlx/backend/metal/kernels/defines.h", "mlx/backend/metal/kernels/logging.h"}


def inline(*paths, fc_macros=None):
    """Source text of the headers (repo-relative 'mlx/...' paths) with their includes.
    fc_macros: {constant name: macro} for `constant bool X [[function_constant(n)]];`."""
    seen, out = set(PRELUDE), []

    def visit(rel):
        if rel in seen:
            return
        seen.add(rel)
        src = (ROOT / rel).read_text()
        for line in src.splitlines():
            m = re.match(r'\s*#include "(mlx/[^"]+)"', line)
            if m:
                visit(m.group(1))
                continue
            if line.strip() == "#pragma once":
                continue
            fm = re.match(r"\s*constant bool (\w+) \[\[function_constant\(\d+\)\]\];", line)
            if fm and fc_macros and fm.group(1) in fc_macros:
                out.append(f"constant constexpr bool {fm.group(1)} = {fc_macros[fm.group(1)]};")
                continue
            out.append(line)

    for p in paths:
        visit(p)
    return "\n".join(out)
