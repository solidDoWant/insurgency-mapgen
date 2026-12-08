#!/usr/bin/env python3
"""Write a demo sweep folder for the dashboard screenshots: made-up trials, each seed a copy of the synthetic run.

Usage: make-dashboard-demo-sweep.py OUT_DIR
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "report"))

import sweep_fixture  # noqa: E402

STATES = ("done", "done", "pruned", "done", "failed", "done", "done", "pruned", "done", "done", "done", "running")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    sweep_fixture.make_sweep(Path(argv[1]), states=STATES, seeds=(1, 2, 3))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
