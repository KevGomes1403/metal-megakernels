"""    python -m mkc <arch> "prompt" [...]     generate text (mkc.generate)
    python -m mkc scorecard [...]            correctness and speed of every case against stock MLX (mkc.harness)
    python -m mkc verify [...]               the correctness gates alone (after changing the compiler, an op or the gate)
    python -m mkc results                    the latest trustworthy measurement of every case, as markdown tables
    python -m mkc roofline <model> [...]     per-op-class bandwidth against the weight floor
    python -m mkc tune <model> [...]         in-situ knob search, writes profiles/<model>.json
    python -m mkc models                     which local models run, and what the others are missing
    python -m mkc onboard <dir> [...]        new model -> gated, tuned, scored, diagnosed
    python -m mkc improve [...]              unattended: score -> tune the worst case -> verify or revert -> report
    python -m mkc applicability <models>     can speculation pay off for a target at all (byte count on real routing)
"""
import sys

if len(sys.argv) > 1 and sys.argv[1] in ("scorecard", "verify", "results", "roofline", "tune", "onboard", "models", "improve", "applicability"):
    import importlib

    if sys.argv[1] == "models":
        importlib.import_module("mkc.harness.onboard").list_models(sys.argv[2:])
    else:
        importlib.import_module(f"mkc.harness.{sys.argv[1]}").main(sys.argv[2:])
else:
    from .generate import main

    main()
