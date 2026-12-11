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
