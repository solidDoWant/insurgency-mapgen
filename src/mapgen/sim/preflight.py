"""The checks that must pass before a training run on a device: a run costs GPU hours, and a mistake that a check on
the CPU finds in minutes has cost whole runs.

`run` plays the check files at the checkout's commit and writes the result into the run folder. `refusal` says why a
run may not start: no record, a failed one, another commit, or changed files. The CPU smoke runs need no record."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.sim import ledger

ROOT: Final = Path(__file__).resolve().parents[3]
RECORD_NAME: Final = "checks.json"
# The checks of the simulator's rules, of the stages' exams and of what passes between the levels.
CHECKS: Final = (
    "tests/sim/test_ledger.py",
    "tests/sim/test_parity_guard.py",
    "tests/sim/test_parity_moves.py",
    "tests/sim/test_parity_puppets.py",
    "tests/sim/test_parity_pickup.py",
    "tests/sim/test_parity_sight.py",
    "tests/sim/test_reference_inputs.py",
    "tests/sim/test_declared_metrics.py",
    "tests/sim/test_declared_metrics_movement.py",
    "tests/sim/test_declared_metrics_shooting.py",
    "tests/sim/test_declared_metrics_positional.py",
    "tests/sim/test_declared_metrics_aim.py",
    "tests/sim/test_declared_metrics_walking.py",
    "tests/sim/test_order_values.py",
    "tests/sim/test_learnability_judge.py",
    "tests/sim/test_learnability_walk.py",
    "tests/sim/test_learnability_ladders.py",
    "tests/sim/test_learnability_turn.py",
    "tests/sim/test_learnability_static_fire.py",
    "tests/sim/test_learnability_track.py",
    "tests/sim/test_stage_handover_movement.py",
    "tests/sim/test_stage_handover_aim.py",
    "tests/sim/test_stage_handover_aim_rest.py",
    "tests/sim/test_stage_handover_sequence.py",
    "tests/sim/test_stage_handover_positional.py",
)
# The levels whose rules a run plays, by the `curriculum` of its config (None: the single level-0 stage). A bot of
# level 1 or 2 is played by the levels below it.
PLAYED: Final[dict[str | None, frozenset[str]]] = {
    None: frozenset({"level0"}),
    "level0": frozenset({"level0"}),
    "level1": frozenset({"level0", "level1"}),
    "level2": frozenset({"level0", "level1", "level2"}),
}


def _git(root: Path, *arguments: str) -> str | None:
    try:
        done = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def code_state(root: Path = ROOT) -> tuple[str | None, bool]:
    """The commit of the checkout (None outside one) and whether its tracked files are as committed."""
    commit = _git(root, "rev-parse", "HEAD")
    return commit or None, _git(root, "status", "--porcelain", "--untracked-files=no") == ""


def run(run_dir: Path, root: Path = ROOT, checks: tuple[str, ...] = CHECKS) -> bool:
    """Plays the checks and records the result in `run_dir`. True when they passed on a clean commit."""
    commit, clean = code_state(root)
    # On the CPU, also where a device is present: the checks need none, and it may be busy with another run.
    cpu = {**os.environ, "JAX_PLATFORMS": "cpu"}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", *checks], cwd=root, check=False, env=cpu)
    # A commit or an edit made while the checks ran would leave their result without a commit.
    same = (commit, clean) == code_state(root)
    passed = done.returncode == 0 and commit is not None and clean and same
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {"commit": commit or "unknown", "clean": clean and same, "passed": passed, "checks": list(checks)}
    (run_dir / RECORD_NAME).write_bytes(dumps(record))
    return passed


def refusal(run_dir: Path, backend: str, root: Path = ROOT, checks: tuple[str, ...] = CHECKS) -> str | None:
    """Why a run in `run_dir` on JAX's `backend` may not start, or None when it may."""
    if backend == "cpu":
        return None
    path = run_dir / RECORD_NAME
    commit, clean = code_state(root)
    record: Any = None
    if path.is_file():
        with contextlib.suppress(ValueError):
            record = json.loads(path.read_text(encoding="utf-8"))
    if commit is None or not clean:
        return "the code is not a clean git checkout, so no check result can stand for it"
    reason = None
    if not isinstance(record, dict):
        reason = f"{path} is missing or cannot be read"
    elif record.get("passed") is not True:
        reason = f"the checks in {path} did not pass"
    elif record.get("commit") != commit:
        reason = f"the checks in {path} ran on commit {record.get('commit')}, and the code is at {commit}"
    elif left_out := sorted(set(checks) - set(record.get("checks", []))):
        reason = f"{path} has no result of {', '.join(left_out)}"
    return None if reason is None else f"{reason}: run `mapgen sim preflight --run-dir {run_dir}` first"


def placeholders(curriculum: str | None) -> list[str]:
    """The rules with a guessed value that a run of `curriculum` plays, one line each."""
    levels = PLAYED[curriculum]
    return [
        f"{row['id']}: {row['rule']}"
        for row in ledger.load()
        if row["source"] == "placeholder" and levels & set(row["used_by"])
    ]


__all__ = ["CHECKS", "PLAYED", "RECORD_NAME", "code_state", "placeholders", "refusal", "run"]
