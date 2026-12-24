"""A stage with one worker plays each test file in a process of its own, and no file is left out on the way."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = str(ROOT / "scripts/ci/pytest-each-file.sh")


def _command(tmp_path: Path, files: list[str]) -> tuple[list[str], dict[str, str]]:
    # The hooks of this repository, in a folder that has none of its fixtures to load.
    (tmp_path / "conftest.py").write_text(
        "from tests.conftest import pytest_collection_finish, pytest_runtest_logreport, pytest_sessionfinish\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "MAPGEN_"))}
    env |= {"PYTHONPATH": str(ROOT), "MAPGEN_PYTEST_EXIT_FILE": str(tmp_path / "exit")}
    env["MAPGEN_TEST_PLAN_FILE"] = str(tmp_path / "plan")
    pytest_run = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path)]
    return [SCRIPT, *pytest_run, "-n", "1", "--", *files], env


def _run(tmp_path: Path, files: list[str]) -> subprocess.CompletedProcess[str]:
    command, env = _command(tmp_path, files)
    return subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)


def _write(tmp_path: Path, name: str, body: str) -> None:
    (tmp_path / name).write_text(f"import os\nfrom pathlib import Path\n{body}")


def _note_pid(name: str) -> str:
    return f'def test_one():\n    Path("{name}.pid").write_text(str(os.getpid()))\n'


def test_each_file_gets_a_process_and_a_failure_does_not_stop_the_others(tmp_path: Path) -> None:
    _write(tmp_path, "test_a.py", _note_pid("a"))
    _write(tmp_path, "test_b.py", "def test_bad():\n    assert False\n")
    _write(tmp_path, "test_c.py", _note_pid("c"))
    done = _run(tmp_path, ["test_a.py", "test_b.py", "test_c.py"])
    assert done.returncode == 1, done.stdout + done.stderr
    assert (tmp_path / "a.pid").read_text() != (tmp_path / "c.pid").read_text()
    assert (tmp_path / "exit").read_text() == "1\n"


def test_a_file_with_nothing_to_run_does_not_fail_the_stage(tmp_path: Path) -> None:
    _write(tmp_path, "test_a.py", "")
    _write(tmp_path, "test_b.py", "def test_ok():\n    pass\n")
    done = _run(tmp_path, ["test_a.py", "test_b.py"])
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_file_that_cannot_be_read_leaves_no_word_that_every_test_ran(tmp_path: Path) -> None:
    _write(tmp_path, "test_a.py", "import no_such_module\n")
    _write(tmp_path, "test_b.py", "def test_ok():\n    pass\n")
    done = _run(tmp_path, ["test_a.py", "test_b.py"])
    assert done.returncode != 0
    assert not (tmp_path / "exit").exists() or (tmp_path / "exit").read_text() != "0\n"


def test_a_stopped_run_starts_no_further_file_and_names_the_ones_it_left(tmp_path: Path) -> None:
    _write(tmp_path, "test_a.py", 'def test_hangs():\n    Path("started").touch()\n    __import__("time").sleep(300)\n')
    _write(tmp_path, "test_b.py", 'def test_never():\n    Path("b.ran").touch()\n')
    command, env = _command(tmp_path, ["test_a.py", "test_b.py"])
    # A shell without a terminal starts its background jobs with SIGINT ignored, so `env` turns it on again.
    with subprocess.Popen(
        ["env", "--default-signal=INT", *command],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as run:
        for _ in range(1200):
            if (tmp_path / "started").exists():
                break
            time.sleep(0.1)
        # As the hang guard does: the signal goes to the script and to the pytest it runs.
        os.killpg(run.pid, signal.SIGINT)
        out, err = run.communicate(timeout=60)
    assert run.returncode == 130, out + err
    assert not (tmp_path / "b.ran").exists()
    assert "pytest-each-file: not run: test_b.py" in err
    assert "test_b.py::not-started" in (tmp_path / "plan").read_text().splitlines()
