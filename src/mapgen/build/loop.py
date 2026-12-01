"""The whole build loop for one spec: an ordered list of steps that stops at the first failure.

The steps themselves (lint, build, remote build, validate, gate, report) live in the command line
module; this module only runs them in order and records the outcome in ``loop.json``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

SCHEMA = {"name": "loop", "version": 1}
LOOP_FILE = "loop.json"
# The gate for the example spec: the whole loop fits in this many minutes.
BUDGET_MINUTES = 30


@dataclass(frozen=True)
class Step:
    """One step: its name and what it does; it returns a process exit status (0 is success)."""

    name: str
    run: Callable[[], int]


def run_steps(steps: Sequence[Step], progress: Callable[[str], None]) -> list[dict[str, object]]:
    """Run the steps in order until one fails; the rest are listed as ``skipped``."""
    results: list[dict[str, object]] = []
    failed = False
    for step in steps:
        if failed:
            results.append({"step": step.name, "status": "skipped"})
            continue
        progress(f"loop: {step.name}")
        status = step.run()
        results.append({"step": step.name, "status": "passed" if status == 0 else "failed"})
        failed = status != 0
    return results


def loop_document(map_name: str, results: Sequence[dict[str, object]]) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "map": map_name,
        "passed": all(r["status"] == "passed" for r in results),
        "steps": list(results),
    }


def write_loop(out: Path, document: dict[str, object]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    target = out / LOOP_FILE
    target.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return target
