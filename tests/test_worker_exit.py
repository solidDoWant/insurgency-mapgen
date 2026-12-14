"""A worker with a thread that never ends does not keep the pytest run alive."""

import subprocess
import sys
import textwrap
import time
from pathlib import Path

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


def test_a_worker_with_a_thread_that_never_ends_does_not_hang_the_run(tmp_path: Path) -> None:
    (tmp_path / "test_stuck.py").write_text(STUCK_THREAD_TEST)
    start = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "-p", "tests.worker_exit", "-p", "no:cacheprovider", str(tmp_path)],
        check=False,
        cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed = time.monotonic() - start
    assert result.returncode == 0, result.stdout
    # xdist waits 10 s for a worker that does not exit; a worker that leaves at once costs far less.
    assert elapsed < 8, elapsed
    assert "2 passed" in result.stdout


LEFTOVER_CHILD_TEST = textwrap.dedent(
    """
    import subprocess
    import sys


    def test_starts_a_child_that_never_ends():
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    """
)


def run_pytest(tmp_path: Path, *args: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.worker_exit", "-p", "no:cacheprovider", *args, str(tmp_path)],
        check=False,
        cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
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
