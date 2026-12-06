"""With MAPGEN_FAST_EXIT=1 the pytest controller ends right after its summary, keeping the exit status."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"

SAMPLE = """
import atexit
from pathlib import Path

atexit.register(lambda: Path("atexit-ran").write_text("yes"))

def test_passes():
    pass

def test_fails():
    assert {fails}
"""


def run(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, *, fast: bool, passes: bool) -> int:
    if fast:
        monkeypatch.setenv("MAPGEN_FAST_EXIT", "1")
    else:
        monkeypatch.delenv("MAPGEN_FAST_EXIT", raising=False)
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makepyfile(test_sample=SAMPLE.format(fails=passes))
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.stdout.fnmatch_lines(["*passed*" if passes else "*1 failed, 1 passed*"])
    return int(result.ret)


def test_passing_session_exits_zero_without_interpreter_shutdown(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(pytester, monkeypatch, fast=True, passes=True) == 0
    assert not (pytester.path / "atexit-ran").exists()


def test_failing_session_still_exits_with_the_failure_status(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run(pytester, monkeypatch, fast=True, passes=False) == 1
    assert not (pytester.path / "atexit-ran").exists()


def test_exit_is_normal_without_the_variable(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run(pytester, monkeypatch, fast=False, passes=True) == 0
    assert (pytester.path / "atexit-ran").exists()
