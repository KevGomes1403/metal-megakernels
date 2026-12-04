"""The optimization harness: cases, gates (correctness and speed against stock MLX), diagnosis (roofline), tuning, results ledger.

    uv run python -m mkc scorecard            every case, one process per model; appends results/scorecard/ledger.jsonl
    uv run python -m mkc roofline qwen3-8b    per-op-class bandwidth against the weight-byte floor (any architecture)
    uv run python -m mkc tune qwen3-8b        in-situ knob search; writes profiles/<model>.json

See .claude/skills/mkc-optimization-loop/SKILL.md for the loop an agent runs on top of these.
"""
