"""A stage that its hang guard stops names the test files that it did not finish, as failures."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GATE_OFF = {"MEMORY_GATE_SETTLE": "0", "MEMORY_SAMPLE_AFTER": "0"}


@pytest.mark.parametrize("workers", [[], ["-n", "1"]], ids=["one process", "one worker"])
def test_a_stopped_stage_names_every_file_it_did_not_finish(tmp_path: Path, workers: list[str]) -> None:
    (tmp_path / "test_a.py").write_text(
        "import pytest\ndef test_done(): ...\n@pytest.mark.skip\ndef test_skipped(): ...\n"
    )
    slow = "import time\ndef test_quick(): ...\ndef test_hangs(): time.sleep(300)\ndef test_never(): ...\n"
    (tmp_path / "test_b.py").write_text(slow)
    (tmp_path / "test_c.py").write_text("def test_never(): ...\ndef test_neither(): ...\n")
    # The hooks of this repository, in a folder that has none of its fixtures to load.
    (tmp_path / "conftest.py").write_text(
        "from tests.conftest import pytest_collection_finish, pytest_runtest_logreport\n"
    )
    # The guard stops the run once the slow test is under way: its setup is the sixth report.
    guard = (
        f'cd "{tmp_path}"; "$@" & run=$!; '
        'for _ in $(seq 1200); do grep -q test_hangs "$MAPGEN_TEST_TIMES_FILE" 2>/dev/null && break; sleep 0.1; done; '
        "kill -INT $run; wait $run; exit 124"
    )
    pytest_run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path), *workers]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "MAPGEN_"))}
    env |= {**GATE_OFF, "MEMORY_GATE_DIR": str(tmp_path / "gate"), "MEMORY_CGROUP_DIR": str(tmp_path / "none")}
    # A run started in the background ignores SIGINT, and so would the stage that it starts here.
    done = subprocess.run(
        [
            "env",
            "--default-signal=INT",
            str(ROOT / "scripts/ci/stage-memory.sh"),
            "none",
            "bash",
            "-mc",
            guard,
            "guard",
            *pytest_run,
        ],
        env={**env, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 124
    assert done.stdout.splitlines()[-3:] == [
        "=== 4 tests in 2 files did not run: the stage stopped first ===",
        "FAILED test_b.py - did not run: 2 of 3 tests",
        "FAILED test_c.py - did not run: 2 of 2 tests",
    ], done.stdout + done.stderr


def test_a_stage_stopped_before_its_collection_says_that_no_test_ran(tmp_path: Path) -> None:
    script = str(ROOT / "scripts/ci/stage-not-run.sh")
    done = subprocess.run([script, tmp_path / "plan", tmp_path / "times"], capture_output=True, text=True, check=True)
    assert done.stdout.startswith("=== no test ran:")
