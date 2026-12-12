"""trainer/run.sh restarts a crashed trainer, a limited number of times."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "trainer" / "run.sh"


def _run(tmp_path: Path, exits: list[int], limit: int = 3) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the script with a fake `uv` that exits with the next code of `exits` on each call."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    plan = tmp_path / "plan"
    plan.write_text("".join(f"{code}\n" for code in exits), encoding="utf-8")
    fake = bin_dir / "uv"
    fake.write_text(
        f'#!/usr/bin/env bash\necho "$*" >> {calls}\ncode=$(head -n1 {plan})\ntail -n +2 {plan} > {plan}.rest\n'
        f'mv {plan}.rest {plan}\nexit "${{code:-0}}"\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "MAPGEN_RESTART_DELAY": "0",
        "MAPGEN_RESTART_LIMIT": str(limit),
    }
    done = subprocess.run(
        ["bash", str(SCRIPT), str(tmp_path / "config.yaml")],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return done, lines


def test_a_trainer_that_crashes_once_is_started_again_and_the_run_finishes(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [1, 0])
    assert done.returncode == 0
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert "restart 1 of 3" in done.stderr


def test_a_clean_exit_is_not_restarted(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [0, 1])
    assert done.returncode == 0
    assert len(calls) == 1


def test_a_crash_loop_stops_after_the_limit_with_a_message_and_the_exit_code(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [7, 7, 7, 7, 7], limit=3)
    assert len(calls) == 4  # the first start and three restarts
    assert done.returncode == 7
    assert "not restarting again" in done.stderr
