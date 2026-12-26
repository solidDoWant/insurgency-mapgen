"""A worker with a thread that never ends does not keep the pytest run alive."""

import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from tests import worker_exit

ROOT = Path(__file__).resolve().parent.parent

STUCK_THREAD_TEST = textwrap.dedent(
    """
    import threading


    def test_starts_a_thread_that_never_ends():
        threading.Thread(target=threading.Event().wait).start()


    def test_passes():
        assert True
    """
)


def timed_run(folder: Path, test: str) -> tuple[float, "subprocess.CompletedProcess[str]"]:
    """The seconds and the result of a run of the test file `test` with two workers."""
    folder.mkdir()
    (folder / "test_file.py").write_text(test)
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-p", "tests.worker_exit", "-p", "no:cacheprovider", str(folder)],
        check=False,
        cwd=folder,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    return time.monotonic() - start, result


def test_a_worker_with_a_thread_that_never_ends_does_not_hang_the_run(tmp_path: Path) -> None:
    plain, _ = timed_run(tmp_path / "plain", "def test_one():\n    pass\n\n\ndef test_two():\n    pass\n")
    stuck, result = timed_run(tmp_path / "stuck", STUCK_THREAD_TEST)
    assert result.returncode == 0, result.stdout
    assert "2 passed" in result.stdout
    # xdist waits 10 s for a worker that does not exit; a worker that leaves at once costs far less. The start of the
    # run takes seconds on a busy machine, so the same run without the thread tells what it costs.
    assert stuck - plain < 8, (stuck, plain)


LEFTOVER_CHILD_TEST = textwrap.dedent(
    """
    import subprocess
    import sys


    def test_starts_a_child_that_never_ends():
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    """
)


def run_pytest(
    tmp_path: Path, *args: str, env_extra: dict[str, str] | None = None
) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.worker_exit", "-p", "no:cacheprovider", *args, str(tmp_path)],
        check=False,
        cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", **(env_extra or {})},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_leftover_thread_fails_a_run_without_workers_and_is_named(tmp_path: Path) -> None:
    (tmp_path / "test_stuck.py").write_text(STUCK_THREAD_TEST)
    result = run_pytest(tmp_path, "-p", "no:xdist")
    assert result.returncode == 3, result.stdout + result.stderr
    assert "LEFTOVERS" in result.stderr
    assert "non-daemon" in result.stderr


def test_a_leftover_child_process_fails_the_run_and_is_named(tmp_path: Path) -> None:
    (tmp_path / "test_child.py").write_text(LEFTOVER_CHILD_TEST)
    result = run_pytest(tmp_path, "-p", "no:xdist")
    assert result.returncode == 3, result.stdout + result.stderr
    assert "child process" in result.stderr
    assert "time.sleep(600)" in result.stderr


def test_a_clean_run_exits_zero_and_reports_no_leftovers(tmp_path: Path) -> None:
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = run_pytest(tmp_path, "-n", "2")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LEFTOVERS" not in result.stderr


def test_a_failing_test_keeps_its_exit_status(tmp_path: Path) -> None:
    (tmp_path / "test_bad.py").write_text("def test_bad():\n    assert False\n")
    result = run_pytest(tmp_path, "-p", "no:xdist")
    assert result.returncode == 1, result.stdout + result.stderr


SPAWN_POOL_TEST = textwrap.dedent(
    """
    import multiprocessing


    def double(value):
        return value * 2


    def test_spawn_pool_run_leaves_nothing_behind():
        with multiprocessing.get_context("spawn").Pool(2) as pool:
            assert pool.map(double, [1, 2, 3]) == [2, 4, 6]
    """
)


def test_a_spawn_pool_run_exits_zero_without_leftovers(tmp_path: Path) -> None:
    (tmp_path / "test_spawn.py").write_text(SPAWN_POOL_TEST)
    for args in (["-p", "no:xdist"], ["-n", "2"]):
        result = run_pytest(tmp_path, *args)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "LEFTOVERS" not in result.stderr


def test_an_allowed_pattern_is_not_a_leftover(tmp_path: Path) -> None:
    (tmp_path / "test_child.py").write_text(LEFTOVER_CHILD_TEST)
    (tmp_path / "test_stuck.py").write_text(STUCK_THREAD_TEST)
    result = run_pytest(tmp_path, "-p", "no:xdist", env_extra={"MAPGEN_LEFTOVER_ALLOW": "time.sleep\\(600\\), Thread-"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LEFTOVERS" not in result.stderr


def test_the_command_line_of_a_child_that_only_just_started_is_read_again(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [b"", b"", b"python\0-c\0pass\0"]
    monkeypatch.setattr(Path, "read_bytes", lambda _path: answers.pop(0))
    assert worker_exit.child_command(1) == "python -c pass"
    assert answers == []
