"""`xdist_group` keeps the tests of a group on one worker."""

import os
import subprocess
import sys
from pathlib import Path


def test_the_tests_of_one_group_run_in_one_worker_process(tmp_path: Path) -> None:
    record = tmp_path / "pids"
    probe = Path(__file__).with_name("xdist_group_probe.py")
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", "--dist", "loadgroup", "-p", "no:cacheprovider", "-q", str(probe)],
        env={**os.environ, "XDIST_PROBE_FILE": str(record)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(record.read_text(encoding="utf-8").split()) == 6
    assert len(set(record.read_text(encoding="utf-8").split())) == 1
