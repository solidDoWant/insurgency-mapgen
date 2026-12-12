"""trainer/run.sh restarts a crashed trainer, a limited number of times."""

from __future__ import annotations

import os
import signal
import subprocess
import time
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
    assert "restart 1 of at most 5" in done.stderr


def test_a_clean_exit_is_not_restarted(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [0, 1])
    assert done.returncode == 0
    assert len(calls) == 1


def test_a_crash_loop_stops_after_the_limit_with_a_message_and_the_exit_code(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [7, 7, 7, 7, 7], limit=3)
    assert len(calls) == 4  # the first start and three restarts
    assert done.returncode == 7
    assert "not restarting again" in done.stderr


def _fake_uv(tmp_path: Path, body: str) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "uv"
    fake.write_text(f"#!/usr/bin/env bash\necho started >> {tmp_path / 'calls'}\n{body}\n", encoding="utf-8")
    fake.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "MAPGEN_RESTART_DELAY": "0"}


def _wait_for(path: Path, text: str) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if path.exists() and text in path.read_text(encoding="utf-8"):
            return
        time.sleep(0.05)
    raise AssertionError(f"{text!r} never appeared in {path}")


def test_a_stop_during_training_ends_the_run_with_zero_and_starts_no_trainer(tmp_path: Path) -> None:
    env = _fake_uv(tmp_path, "exec sleep 60")
    process = subprocess.Popen(["bash", str(SCRIPT), "c.yaml"], env=env, stderr=subprocess.PIPE, text=True)
    _wait_for(tmp_path / "calls", "started")
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 0
    assert (tmp_path / "calls").read_text(encoding="utf-8").count("started") == 1


def test_a_stop_during_the_restart_delay_starts_no_new_trainer(tmp_path: Path) -> None:
    env = {**_fake_uv(tmp_path, "exit 1"), "MAPGEN_RESTART_DELAY": "60"}
    process = subprocess.Popen(["bash", str(SCRIPT), "c.yaml"], env=env, stderr=subprocess.PIPE, text=True)
    _wait_for(tmp_path / "calls", "started")
    time.sleep(1)  # the crash is seen and the delay has begun
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 0
    assert (tmp_path / "calls").read_text(encoding="utf-8").count("started") == 1


def test_a_trainer_stopped_by_a_signal_is_a_deliberate_stop(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [143, 0])
    assert done.returncode == 0
    assert len(calls) == 1


def test_a_config_error_exit_is_not_restarted(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [2, 0])
    assert done.returncode == 2
    assert len(calls) == 1


def test_crashes_beyond_the_lifetime_limit_stop_even_when_the_hourly_limit_is_not_reached(tmp_path: Path) -> None:
    env = {**_fake_uv(tmp_path, "exit 1"), "MAPGEN_RESTART_LIMIT": "100", "MAPGEN_RESTART_TOTAL": "2"}
    done = subprocess.run(
        ["bash", str(SCRIPT), "c.yaml"], env=env, check=False, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 1
    assert (tmp_path / "calls").read_text(encoding="utf-8").count("started") == 3
    assert "in this run" in done.stderr


def test_a_limit_that_is_not_a_whole_number_is_an_error(tmp_path: Path) -> None:
    env = {**_fake_uv(tmp_path, "exit 0"), "MAPGEN_RESTART_WINDOW": "an hour"}
    done = subprocess.run(
        ["bash", str(SCRIPT), "c.yaml"], env=env, check=False, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 2
    assert not (tmp_path / "calls").exists()
    assert "MAPGEN_RESTART_WINDOW" in done.stderr


def test_a_trainer_that_fails_after_a_stop_request_keeps_its_exit_code_and_is_not_restarted(tmp_path: Path) -> None:
    env = _fake_uv(tmp_path, 'trap "exit 1" TERM\nwhile true; do sleep 0.1; done')
    process = subprocess.Popen(["bash", str(SCRIPT), "c.yaml"], env=env, stderr=subprocess.PIPE, text=True)
    _wait_for(tmp_path / "calls", "started")
    time.sleep(0.5)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 1
    assert (tmp_path / "calls").read_text(encoding="utf-8").count("started") == 1


def test_a_command_that_cannot_run_is_not_restarted(tmp_path: Path) -> None:
    done, calls = _run(tmp_path, [127, 0])
    assert done.returncode == 127
    assert len(calls) == 1
