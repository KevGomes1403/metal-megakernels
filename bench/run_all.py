"""Run the whole microbenchmark suite, each module in its own process (clean memory).

    uv run python -m bench.run_all            # everything (~15 min)
    uv run python -m bench.run_all bandwidth  # a subset
"""

import subprocess
import sys

SUITE = ["bandwidth", "compute", "overhead", "persistent", "thermal"]

if __name__ == "__main__":
    for name in sys.argv[1:] or SUITE:
        print(f"\n######## bench.{name} ########", flush=True)
        r = subprocess.run([sys.executable, "-m", f"bench.{name}"])
        if r.returncode:
            print(f"bench.{name} failed with exit code {r.returncode}")
