"""A test that takes its xdist worker down (out of memory) costs that test alone (tests/crash_recovery.py)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# The first test starts a pool as the trainers do, then its worker is killed as the kernel kills one for memory.
CRASH = """
import multiprocessing, os, signal
from concurrent.futures import ProcessPoolExecutor

def test_a_takes_its_worker_down():
    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    open("pool.pid", "w").write(str(pool.submit(os.getpid).result()))
    os.kill(os.getpid(), signal.SIGKILL)

def test_b_of_the_same_file_still_runs():
    pass
"""


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize(("workers", "later"), [(1, 0), (1, 3), (2, 3)])
def test_the_tests_after_a_crashed_worker_still_run(tmp_path: Path, workers: int, later: int) -> None:
    (tmp_path / "test_crash.py").write_text(CRASH)
    for i in range(later):
        (tmp_path / f"test_later_{i}.py").write_text(f"def test_later_{i}():\n    pass\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "MAPGEN_"))}
    env["PYTHONPATH"] = str(ROOT)
    files = ["test_crash.py", *(f"test_later_{i}.py" for i in range(later))]
    log = tmp_path / "log"
    # To a file: what survives the worker holds a pipe open, and reading it would wait for that.
    with log.open("w") as out:
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", "-p", "tests.crash_recovery", "-p", "no:cacheprovider",
             "-n", str(workers), "--dist", "loadgroup", "--rootdir", str(tmp_path), *files],
            cwd=tmp_path, env=env, stdout=out, stderr=out, timeout=120, check=False,
        )  # fmt: skip
    text = log.read_text()
    assert run.returncode == 1, text
    assert f"1 failed, {later + 1} passed" in text, text
    assert text.count("replacing crashed worker") == 1, text
    assert not _alive(int((tmp_path / "pool.pid").read_text())), text
